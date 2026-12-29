"""Minimal stdlib-only torrent metadata validator and BEP-19 HTTPS web-seed downloader.

Zero external torrent dependencies, zero upload/seeding, strict TLS + host allowlist,
single-writer lock via download_imagenet.lock, and plan-compatible download_manifest.json output.
"""
import argparse
from collections import deque
import email.utils
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import ssl
import struct
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

try:
    import download_imagenet
except ImportError:
    from scripts import download_imagenet

Unsafe = download_imagenet.Unsafe
require = download_imagenet.require

SAFE_NAME_RE = re.compile(r"[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*")
INT_BODY_RE = re.compile(rb"^(?:0|-?[1-9][0-9]*)$")
LEN_PREFIX_RE = re.compile(rb"^(?:0|[1-9][0-9]*)$")
MAX_BENCODE_DEPTH = 64
READ_CHUNK = 65536
CHECKPOINT_BYTES = 16 * 1024 * 1024
DEFAULT_WEBSEED_HOSTS = ("archive.org", "*.archive.org", "image-net.org", "www.image-net.org")
PEER_BLOCK_SIZE = 16384
PEER_MAX_PIPELINE = 64
PEER_MAX_WORKERS = 6
PEER_CONNECT_TIMEOUT = 5.0
PEER_IO_TIMEOUT = 15.0
PEER_POLL_TIMEOUT = 2.0
PEER_MAX_MSG_LEN = 2 * 1024 * 1024


def _bdecode_at(data: bytes, pos: int, depth: int = 0, capture_info: bool = False):
    require(depth <= MAX_BENCODE_DEPTH, "Bencode nesting too deep")
    require(pos < len(data), "Truncated bencode")
    tag = data[pos : pos + 1]
    if tag == b"i":
        end = data.find(b"e", pos + 1)
        require(end != -1, "Unterminated bencode integer")
        body = data[pos + 1 : end]
        require(INT_BODY_RE.fullmatch(body) is not None, "Invalid bencode integer")
        return int(body.decode("ascii")), end + 1, None
    if tag == b"l":
        pos += 1
        items = []
        while True:
            require(pos < len(data), "Unterminated bencode list")
            if data[pos : pos + 1] == b"e":
                return items, pos + 1, None
            val, pos, _ = _bdecode_at(data, pos, depth + 1, False)
            items.append(val)
    if tag == b"d":
        pos += 1
        mapping = {}
        prev_key = None
        info_slice = None
        while True:
            require(pos < len(data), "Unterminated bencode dict")
            if data[pos : pos + 1] == b"e":
                return mapping, pos + 1, info_slice
            require(48 <= data[pos] <= 57, "Bencode dict key must be byte string")
            key, pos, _ = _bdecode_at(data, pos, depth + 1, False)
            require(prev_key is None or key > prev_key, "Unsorted or duplicate bencode dict keys")
            prev_key = key
            val_start = pos
            val, pos, _ = _bdecode_at(data, pos, depth + 1, False)
            val_end = pos
            if capture_info and key == b"info":
                info_slice = data[val_start:val_end]
            mapping[key] = val
    if 48 <= data[pos] <= 57:
        colon = data.find(b":", pos)
        require(colon != -1, "Unterminated bencode byte string length")
        len_bytes = data[pos:colon]
        require(LEN_PREFIX_RE.fullmatch(len_bytes) is not None, "Invalid bencode byte string length")
        length = int(len_bytes.decode("ascii"))
        start = colon + 1
        end = start + length
        require(end <= len(data), "Truncated bencode byte string")
        return data[start:end], end, None
    raise Unsafe("Invalid bencode token")


def bdecode(data: bytes):
    obj, pos, _ = _bdecode_at(data, 0, 0, False)
    require(pos == len(data), "Trailing bytes in bencode")
    return obj


def parse_torrent(path: Path):
    require(path.is_file(), "Missing torrent file")
    data = path.read_bytes()
    require(len(data) > 0 and data[:1] == b"d", "Torrent root must be a bencoded dictionary")
    root_dict, pos, raw_info = _bdecode_at(data, 0, 0, capture_info=True)
    require(pos == len(data), "Trailing bytes after torrent dictionary")
    require(isinstance(root_dict, dict) and raw_info is not None, "Missing info dictionary")
    info = root_dict.get(b"info")
    require(isinstance(info, dict), "Invalid info dictionary")
    require(b"files" not in info, "Multi-file torrents are not supported")

    raw_name = info.get(b"name")
    require(isinstance(raw_name, bytes), "Missing info.name")
    try:
        name = raw_name.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise Unsafe("Invalid UTF-8 in info.name") from exc
    require(SAFE_NAME_RE.fullmatch(name) is not None, "Unsafe torrent filename")

    length = info.get(b"length")
    piece_length = info.get(b"piece length")
    pieces = info.get(b"pieces")
    require(isinstance(length, int) and not isinstance(length, bool) and length > 0, "Invalid info.length")
    require(
        isinstance(piece_length, int) and not isinstance(piece_length, bool) and piece_length > 0,
        "Invalid info.piece length",
    )
    require(isinstance(pieces, bytes) and len(pieces) > 0 and len(pieces) % 20 == 0, "Invalid info.pieces")
    total_pieces = math.ceil(length / piece_length)
    require(len(pieces) == 20 * total_pieces, "Piece hash count mismatch")

    info_hash = hashlib.sha1(raw_info).hexdigest()
    return {
        "meta": root_dict,
        "info": info,
        "info_hash": info_hash,
        "raw_info_hash": hashlib.sha1(raw_info).digest(),
        "name": name,
        "length": length,
        "piece_length": piece_length,
        "pieces": pieces,
        "total_pieces": total_pieces,
    }


def _host_matches_pattern(host: str, pattern: str) -> bool:
    host = host.lower()
    pat = pattern.strip().lower()
    if not pat:
        return False
    if pat.startswith("*.") and len(pat) > 2:
        domain = pat[2:]
        return host.endswith("." + domain) and len(host) > len(domain) + 1
    return host == pat


def is_allowed_webseed_host(host: str, allowed_hosts=None) -> bool:
    host = host.lower()
    if not any(_host_matches_pattern(host, pat) for pat in DEFAULT_WEBSEED_HOSTS):
        return False
    if allowed_hosts is None:
        return True
    return any(_host_matches_pattern(host, pat) for pat in allowed_hosts)


def check_webseed_url(url: str, allowed_hosts=None) -> str:
    try:
        u = urllib.parse.urlsplit(url)
    except ValueError as exc:
        raise Unsafe("Invalid web-seed URL") from exc
    require(not u.username and not u.password, "No embedded credentials")
    host = (u.hostname or "").lower()
    require(bool(host), "Missing web-seed host")
    local = (
        u.scheme == "http"
        and host == "127.0.0.1"
        and (allowed_hosts is None or any(_host_matches_pattern(host, pat) for pat in allowed_hosts))
    )
    approved_https = u.scheme == "https" and is_allowed_webseed_host(host, allowed_hosts=allowed_hosts)
    require(local or approved_https, "Unapproved web-seed protocol or host")
    return host


class WebSeedRedirect(urllib.request.HTTPRedirectHandler):
    def __init__(self, allowed_redirect_hosts=None):
        self.allowed_redirect_hosts = allowed_redirect_hosts

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        absolute = urllib.parse.urljoin(req.full_url, newurl)
        check_webseed_url(absolute, allowed_hosts=self.allowed_redirect_hosts)
        return super().redirect_request(req, fp, code, msg, headers, absolute)


class TrackerRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        absolute = urllib.parse.urljoin(req.full_url, newurl)
        u = urllib.parse.urlsplit(absolute)
        host = (u.hostname or "").lower()
        require((u.scheme == "https" and bool(host)) or (u.scheme == "http" and host == "127.0.0.1"),
                "Unapproved tracker redirect")
        return super().redirect_request(req, fp, code, msg, headers, absolute)


def build_webseed_opener(allowed_redirect_hosts=None):
    ctx = ssl.create_default_context()
    return urllib.request.build_opener(
        urllib.request.HTTPSHandler(context=ctx),
        WebSeedRedirect(allowed_redirect_hosts),
    )


def extract_webseed_urls(torrent, allowed_hosts=None):
    raw_list = torrent["meta"].get(b"url-list")
    candidates = []
    if isinstance(raw_list, bytes):
        candidates = [raw_list]
    elif isinstance(raw_list, list):
        candidates = [item for item in raw_list if isinstance(item, bytes)]
    approved = []
    hosts = []
    rejected_count = 0
    name = torrent["name"]
    for raw in candidates:
        try:
            url = raw.decode("utf-8")
        except UnicodeDecodeError:
            rejected_count += 1
            continue
        if url.endswith("/"):
            url = url + name
        try:
            host = check_webseed_url(url, allowed_hosts=allowed_hosts)
        except Unsafe:
            rejected_count += 1
            continue
        if url not in approved:
            approved.append(url)
        if host not in hosts:
            hosts.append(host)
    return approved, hosts, rejected_count


def extract_tracker_urls(torrent):
    meta = torrent["meta"]
    urls = []
    if isinstance(meta.get(b"announce"), bytes):
        urls.append(meta[b"announce"])
    alist = meta.get(b"announce-list")
    if isinstance(alist, list):
        for tier in alist:
            if isinstance(tier, list):
                for item in tier:
                    if isinstance(item, bytes):
                        urls.append(item)
            elif isinstance(tier, bytes):
                urls.append(tier)
    out = []
    for raw in urls:
        try:
            u = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if u not in out:
            out.append(u)
    return out


def _percent_encode_bytes(raw: bytes) -> str:
    return "".join(f"%{b:02X}" for b in raw)


def probe_trackers(torrent, max_trackers: int = 2, timeout: float = 4.0):
    results = []
    raw_info_hash = torrent["raw_info_hash"]
    length = torrent["length"]
    peer_id = b"-PY3120-" + os.urandom(12)
    for url in extract_tracker_urls(torrent)[:max_trackers]:
        try:
            u = urllib.parse.urlsplit(url)
        except ValueError:
            continue
        host = (u.hostname or "").lower()
        if not host:
            continue
        if u.scheme in ("http", "https"):
            if u.scheme == "http" and host != "127.0.0.1":
                results.append({"scheme": u.scheme, "host": host, "reachable": False, "reason": "http_disallowed"})
                continue
            sep = "&" if u.query else "?"
            query = (
                f"info_hash={_percent_encode_bytes(raw_info_hash)}"
                f"&peer_id={_percent_encode_bytes(peer_id)}"
                f"&port=0&uploaded=0&downloaded=0&left={length}&compact=1&numwant=0"
            )
            probe_url = f"{url}{sep}{query}"
            req = urllib.request.Request(probe_url, headers={"User-Agent": "osr-research-probe/1.0"})
            opener = urllib.request.build_opener(
                urllib.request.HTTPSHandler(context=ssl.create_default_context()),
                TrackerRedirect(),
            )
            try:
                with opener.open(req, timeout=timeout) as resp:
                    payload = resp.read(65536)
                decoded = bdecode(payload)
                complete = decoded.get(b"complete") if isinstance(decoded, dict) else None
                incomplete = decoded.get(b"incomplete") if isinstance(decoded, dict) else None
                results.append(
                    {
                        "scheme": u.scheme,
                        "host": host,
                        "reachable": True,
                        "complete": complete if isinstance(complete, int) else None,
                        "incomplete": incomplete if isinstance(incomplete, int) else None,
                    }
                )
            except Exception as exc:
                results.append(
                    {"scheme": u.scheme, "host": host, "reachable": False, "reason": type(exc).__name__}
                )
        elif u.scheme == "udp" and u.port:
            tx_id = struct.unpack("!I", os.urandom(4))[0]
            sock = None
            try:
                sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                sock.settimeout(timeout)
                req_pkt = struct.pack("!QII", 0x41727101980, 0, tx_id)
                sock.sendto(req_pkt, (host, u.port))
                resp_pkt, _ = sock.recvfrom(16)
                if len(resp_pkt) == 16:
                    action, resp_tx, conn_id = struct.unpack("!IIQ", resp_pkt)
                    if action == 0 and resp_tx == tx_id:
                        scrape_tx = struct.unpack("!I", os.urandom(4))[0]
                        scrape_pkt = struct.pack("!QII", conn_id, 2, scrape_tx) + raw_info_hash
                        sock.sendto(scrape_pkt, (host, u.port))
                        sresp, _ = sock.recvfrom(64)
                        complete = incomplete = None
                        if len(sresp) >= 20:
                            s_action, s_tx = struct.unpack("!II", sresp[:8])
                            if s_action == 2 and s_tx == scrape_tx:
                                complete, _completed, incomplete = struct.unpack("!III", sresp[8:20])
                        results.append(
                            {
                                "scheme": "udp",
                                "host": host,
                                "reachable": True,
                                "complete": complete,
                                "incomplete": incomplete,
                            }
                        )
                        continue
                results.append({"scheme": "udp", "host": host, "reachable": False, "reason": "bad_reply"})
            except Exception as exc:
                results.append({"scheme": "udp", "host": host, "reachable": False, "reason": type(exc).__name__})
            finally:
                if sock is not None:
                    sock.close()
    return results


def _parse_compact_peers(raw: bytes) -> list[tuple[str, int]]:
    out = []
    limit = len(raw) - (len(raw) % 6)
    for pos in range(0, limit, 6):
        ip = socket.inet_ntoa(raw[pos : pos + 4])
        port = struct.unpack("!H", raw[pos + 4 : pos + 6])[0]
        out.append((ip, port))
    return out


def _valid_ipv4_peer(ip: str, port: int) -> bool:
    if isinstance(port, bool) or not isinstance(port, int) or port <= 0 or port > 65535:
        return False
    if not isinstance(ip, str) or not ip or ip == "0.0.0.0":
        return False
    try:
        socket.inet_aton(ip)
    except OSError:
        return False
    return True


def announce_peers(
    torrent,
    *,
    left: int | None = None,
    numwant: int = 100,
    timeout: float = 5.0,
    peer_id: bytes | None = None,
) -> list[tuple[str, int]]:
    raw_info_hash = torrent["raw_info_hash"]
    left_val = torrent["length"] if left is None else max(0, int(left))
    pid = peer_id if peer_id is not None else (b"-PY3120-" + os.urandom(12))
    peers: list[tuple[str, int]] = []
    seen: set[tuple[str, int]] = set()

    def _add_peer(ip: str, port: int):
        if _valid_ipv4_peer(ip, port) and (ip, port) not in seen:
            seen.add((ip, port))
            peers.append((ip, port))

    for url in extract_tracker_urls(torrent):
        try:
            u = urllib.parse.urlsplit(url)
        except ValueError:
            continue
        host = (u.hostname or "").lower()
        if not host:
            continue
        if u.scheme in ("http", "https"):
            if u.scheme == "http" and host != "127.0.0.1":
                continue
            sep = "&" if u.query else "?"
            query = (
                f"info_hash={_percent_encode_bytes(raw_info_hash)}"
                f"&peer_id={_percent_encode_bytes(pid)}"
                f"&port=6881&uploaded=0&downloaded=0&left={left_val}&compact=1&numwant={int(numwant)}"
            )
            announce_url = f"{url}{sep}{query}"
            req = urllib.request.Request(announce_url, headers={"User-Agent": "osr-research-client/1.0"})
            opener = urllib.request.build_opener(
                urllib.request.HTTPSHandler(context=ssl.create_default_context()),
                TrackerRedirect(),
            )
            try:
                with opener.open(req, timeout=timeout) as resp:
                    payload = resp.read(262144)
                decoded = bdecode(payload)
                if not isinstance(decoded, dict):
                    continue
                raw_peers = decoded.get(b"peers")
                if isinstance(raw_peers, bytes):
                    for ip, port in _parse_compact_peers(raw_peers):
                        _add_peer(ip, port)
                elif isinstance(raw_peers, list):
                    for item in raw_peers:
                        if not isinstance(item, dict):
                            continue
                        raw_ip = item.get(b"ip")
                        raw_port = item.get(b"port")
                        if isinstance(raw_ip, bytes):
                            try:
                                ip = raw_ip.decode("utf-8")
                            except UnicodeDecodeError:
                                continue
                        elif isinstance(raw_ip, str):
                            ip = raw_ip
                        else:
                            continue
                        if isinstance(raw_port, int) and not isinstance(raw_port, bool):
                            _add_peer(ip, raw_port)
            except Exception:
                continue
        elif u.scheme == "udp" and u.port:
            sock = None
            try:
                infos = socket.getaddrinfo(host, u.port, socket.AF_INET, socket.SOCK_DGRAM)
                if not infos:
                    continue
                target = infos[0][4]
                sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                sock.settimeout(timeout)
                tx_id = struct.unpack("!I", os.urandom(4))[0]
                sock.sendto(struct.pack("!QII", 0x41727101980, 0, tx_id), target)
                resp_pkt, _ = sock.recvfrom(16)
                if len(resp_pkt) != 16:
                    continue
                action, resp_tx, conn_id = struct.unpack("!IIQ", resp_pkt)
                if action != 0 or resp_tx != tx_id:
                    continue
                ann_tx = struct.unpack("!I", os.urandom(4))[0]
                key = struct.unpack("!I", os.urandom(4))[0]
                ann_pkt = struct.pack(
                    "!QII20s20sQQQIIIiH",
                    conn_id,
                    1,
                    ann_tx,
                    raw_info_hash,
                    pid,
                    0,
                    left_val,
                    0,
                    0,
                    0,
                    key,
                    int(numwant),
                    6881,
                )
                sock.sendto(ann_pkt, target)
                aresp, _ = sock.recvfrom(4096)
                if len(aresp) < 20:
                    continue
                r_action, r_tx, _interval, _leechers, _seeders = struct.unpack("!IIIII", aresp[:20])
                if r_action != 1 or r_tx != ann_tx:
                    continue
                for ip, port in _parse_compact_peers(aresp[20:]):
                    _add_peer(ip, port)
            except Exception:
                continue
            finally:
                if sock is not None:
                    sock.close()
    return peers


def piece_bounds(idx: int, piece_length: int, total_length: int):
    offset = idx * piece_length
    length = min(piece_length, total_length - offset)
    return offset, length


def verified_bytes_from_bitmask(bitmask: str, piece_length: int, total_length: int) -> int:
    if not bitmask:
        return 0
    last_len = total_length - (len(bitmask) - 1) * piece_length
    return bitmask[:-1].count("1") * piece_length + (last_len if bitmask[-1] == "1" else 0)


def find_plan_entry(plan_path: Path, filename: str):
    require(plan_path is not None and plan_path.is_file(), "Missing resource plan")
    plan = json.loads(plan_path.read_text(encoding="utf-8-sig"))
    matches = [e for e in plan["resources"] if e.get("filename") == filename]
    require(len(matches) == 1, "Torrent filename not found in plan")
    return matches[0]


def normalize_expected_info_hash(expected_info_hash: str | None) -> str | None:
    if expected_info_hash is None:
        return None
    expected = expected_info_hash.strip().lower()
    require(re.fullmatch(r"[a-f0-9]{40}", expected) is not None, "Invalid expected info_hash")
    return expected


def validate_torrent_against_plan(torrent, entry, expected_info_hash: str | None = None):
    name = torrent["name"]
    length = torrent["length"]
    info_hash = torrent["info_hash"]
    require(name == entry["filename"], "Torrent filename mismatch with plan")
    if entry.get("expected_bytes") is not None:
        require(length == entry["expected_bytes"], "Torrent length mismatch with plan")
    if "maximum_bytes" in entry and entry["maximum_bytes"] is not None:
        require(length <= entry["maximum_bytes"], "Torrent length exceeds maximum_bytes")
    require(
        re.fullmatch("[a-f0-9]{64}", entry.get("sha256") or "")
        or re.fullmatch("[a-f0-9]{32}", entry.get("md5") or ""),
        "Missing verified checksum in plan",
    )
    require(entry.get("provider") in download_imagenet.ALLOWED | {"127.0.0.1"}, "Unknown provider")
    require(entry.get("require_tls", True) is True, "TLS is required")
    if entry.get("require_range_resume"):
        require(not entry.get("allow_small_whole", False), "Cannot combine require_range_resume with allow_small_whole")
    expected = normalize_expected_info_hash(expected_info_hash)
    if expected is not None:
        require(info_hash == expected, "Torrent info_hash mismatch")
    plan_ih = entry.get("info_hash") or entry.get("torrent_info_hash")
    if plan_ih:
        require(info_hash == plan_ih.lower(), "Torrent info_hash mismatch with plan")


def verify_file_pieces(path: Path, torrent) -> list[str]:
    pieces = torrent["pieces"]
    piece_length = torrent["piece_length"]
    total_length = torrent["length"]
    total_pieces = torrent["total_pieces"]
    if not path.is_file():
        return ["0"] * total_pieces
    file_size = path.stat().st_size
    flags = ["0"] * total_pieces
    with path.open("rb") as f:
        for idx in range(total_pieces):
            offset, plen = piece_bounds(idx, piece_length, total_length)
            if offset + plen > file_size:
                continue
            f.seek(offset)
            data = f.read(plen)
            if len(data) == plen and hashlib.sha1(data).digest() == pieces[idx * 20 : (idx + 1) * 20]:
                flags[idx] = "1"
    return flags


def read_exact(resp, count: int, *, piece_timeout: float = 300.0) -> bytes:
    buf = bytearray()
    deadline = time.monotonic() + piece_timeout if piece_timeout and piece_timeout > 0 else None
    while len(buf) < count:
        if deadline is not None and time.monotonic() > deadline:
            raise TimeoutError("Piece read stall")
        chunk = resp.read(min(READ_CHUNK, count - len(buf)))
        if not chunk:
            raise ConnectionError("Unexpected EOF")
        buf.extend(chunk)
    return bytes(buf)


def _parse_retry_after(raw: str | None) -> int | None:
    if not raw:
        return None
    val = raw.strip()
    if not val:
        return None
    if val.isdigit():
        return max(0, int(val))
    try:
        dt = email.utils.parsedate_to_datetime(val)
    except (TypeError, ValueError):
        return None
    if dt is None:
        return None
    if dt.tzinfo is None:
        import datetime as _dt
        dt = dt.replace(tzinfo=_dt.timezone.utc)
    delta = math.ceil(dt.timestamp() - time.time())
    return max(0, delta)


def _sanitized_diag_error(exc: BaseException) -> tuple[str, dict[str, object]]:
    reason = getattr(exc, "reason", None)
    details: dict[str, object] = {"exc": type(exc).__name__}
    if reason is not None:
        details["reason"] = type(reason).__name__
    errno_val = getattr(exc, "errno", None)
    if errno_val is None and reason is not None:
        errno_val = getattr(reason, "errno", None)
    if isinstance(errno_val, int):
        details["errno"] = errno_val
    winerr = getattr(exc, "winerror", None)
    if winerr is None and reason is not None:
        winerr = getattr(reason, "winerror", None)
    if isinstance(winerr, int):
        details["winerror"] = winerr
    return " ".join(f"{k}={v}" for k, v in details.items()), details


def _emit_diag(event: str, **fields: object) -> None:
    parts = [f"OSR_DIAG event={event}"]
    for k, v in fields.items():
        if v is not None:
            parts.append(f"{k}={v}")
    print(" ".join(parts), file=sys.stderr, flush=True)


def contiguous_batches(bitmask: list[str], batch_pieces: int):
    batches = []
    cur = []
    for idx, flag in enumerate(bitmask):
        if flag == "0":
            if cur and (idx != cur[-1] + 1 or len(cur) >= batch_pieces):
                batches.append(cur)
                cur = []
            cur.append(idx)
        else:
            if cur:
                batches.append(cur)
                cur = []
    if cur:
        batches.append(cur)
    return batches


def load_or_init_tstate(tstate_path: Path, torrent, hosts: list[str], rejected_count: int) -> dict:
    total_pieces = torrent["total_pieces"]
    if tstate_path.exists():
        tstate = download_imagenet._read_json_retry(tstate_path, {})
        require(tstate.get("filename") == torrent["name"], "Torrent state filename mismatch")
        require(tstate.get("info_hash") == torrent["info_hash"], "Torrent state info_hash mismatch")
        require(tstate.get("expected_bytes") == torrent["length"], "Torrent state length mismatch")
        require(tstate.get("piece_length") == torrent["piece_length"], "Torrent state piece_length mismatch")
        bitmask = tstate.get("bitmask", "")
        require(
            isinstance(bitmask, str) and len(bitmask) == total_pieces and set(bitmask) <= {"0", "1"},
            "Corrupt torrent bitmask",
        )
        tstate["webseed_hosts"] = hosts
        tstate["rejected_webseed_count"] = rejected_count
        return tstate
    return {
        "filename": torrent["name"],
        "info_hash": torrent["info_hash"],
        "expected_bytes": torrent["length"],
        "piece_length": torrent["piece_length"],
        "total_pieces": total_pieces,
        "bitmask": "0" * total_pieces,
        "verified_pieces": 0,
        "current_bytes": 0,
        "status": "initialized",
        "last_error": None,
        "updated": download_imagenet.now(),
        "webseed_hosts": hosts,
        "rejected_webseed_count": rejected_count,
        "tracker_probe": [],
    }


def _fetch_batch_into_part(
    opener,
    urls: list[str],
    batch: list[int],
    torrent,
    part_file,
    bitmask: list[str],
    tstate: dict,
    tstate_path: Path,
    stop: Path,
    retries: int,
    states: dict | None = None,
    manifest_path: Path | None = None,
    manifest_entry: dict | None = None,
    stop_event: threading.Event | None = None,
):
    piece_length = torrent["piece_length"]
    total_length = torrent["length"]
    pieces = torrent["pieces"]
    first_off, _ = piece_bounds(batch[0], piece_length, total_length)
    last_off, last_len = piece_bounds(batch[-1], piece_length, total_length)
    range_start = first_off
    range_end = last_off + last_len - 1
    expected_span = range_end - range_start + 1

    verified_pieces = bitmask.count("1")
    current_bytes = verified_bytes_from_bitmask("".join(bitmask), piece_length, total_length)

    def _should_stop() -> bool:
        return stop.exists() or (stop_event is not None and stop_event.is_set())

    def _checkpoint(status: str, error: str | None = None, flush_part: bool = False):
        if flush_part:
            part_file.flush()
            os.fsync(part_file.fileno())
        now_ts = download_imagenet.now()
        tstate["bitmask"] = "".join(bitmask)
        tstate["verified_pieces"] = verified_pieces
        tstate["current_bytes"] = current_bytes
        tstate["status"] = status
        tstate["last_error"] = error
        tstate["updated"] = now_ts
        download_imagenet.save(tstate_path, tstate)
        if manifest_entry is not None and manifest_path is not None and states is not None:
            manifest_entry["current_bytes"] = current_bytes
            manifest_entry["verified_pieces"] = verified_pieces
            manifest_entry["status"] = status
            manifest_entry["last_error"] = error
            manifest_entry["updated"] = now_ts
            download_imagenet.save(manifest_path, states)
        print(
            f"OSR_PROGRESS status={status} verified_pieces={verified_pieces}/{torrent['total_pieces']} "
            f"current_bytes={current_bytes}/{total_length}",
            file=sys.stderr,
            flush=True,
        )

    last_exc = None
    for url in urls:
        attempts = 0
        while True:
            if _should_stop():
                return False
            req = urllib.request.Request(
                url,
                headers={"Accept-Encoding": "identity", "Range": f"bytes={range_start}-{range_end}"},
            )
            retry_after_s: int | None = None
            try:
                resp = opener.open(req, timeout=45)
            except urllib.error.HTTPError as exc:
                code = exc.code
                retry_after_s = _parse_retry_after(exc.headers.get("Retry-After") if exc.headers else None)
                exc.close()
                _emit_diag("http_error", status=code, retry_after=retry_after_s, batch_start=batch[0])
                if code == 416:
                    raise Unsafe("HTTP 416 range error") from None
                if code in (401, 403):
                    raise Unsafe(f"HTTP {code} authorization denied") from None
                if code not in (408, 429, 500, 502, 503, 504):
                    last_exc = Unsafe(f"HTTP {code}")
                    break
                last_exc = OSError(f"HTTP {code}")
                if retry_after_s is not None and retry_after_s > 15:
                    break
            except Unsafe:
                raise
            except (OSError, http.client.HTTPException) as exc:
                reason = getattr(exc, "reason", None)
                diag_line, _ = _sanitized_diag_error(exc)
                _emit_diag("transport_error", stage="open", batch_start=batch[0], info=diag_line.replace(" ", ","))
                if isinstance(exc, ssl.SSLCertVerificationError) or isinstance(reason, ssl.SSLCertVerificationError):
                    raise Unsafe("TLS certificate verification failed") from None
                last_exc = exc
            else:
                pieces_since_checkpoint = 0
                bytes_since_checkpoint = 0
                try:
                    with resp:
                        headers = resp.headers
                        require(
                            headers.get("Content-Encoding", "identity") == "identity",
                            "Content encoding changed",
                        )
                        require(resp.status == 206, "Server ignored Range request")
                        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", headers.get("Content-Range", ""))
                        require(match is not None, "Missing Content-Range")
                        begin, end, total = map(int, match.groups())
                        require(
                            begin == range_start and end == range_end and total == total_length,
                            "Invalid Content-Range",
                        )
                        require(
                            int(headers.get("Content-Length", -1)) == expected_span,
                            "Content-Length mismatch",
                        )
                        for idx in batch:
                            if bitmask[idx] == "1":
                                _, plen = piece_bounds(idx, piece_length, total_length)
                                _ = read_exact(resp, plen)
                                continue
                            offset, plen = piece_bounds(idx, piece_length, total_length)
                            pdata = read_exact(resp, plen)
                            require(
                                hashlib.sha1(pdata).digest() == pieces[idx * 20 : (idx + 1) * 20],
                                f"Piece {idx} SHA-1 mismatch",
                            )
                            part_file.seek(offset)
                            part_file.write(pdata)
                            bitmask[idx] = "1"
                            verified_pieces += 1
                            current_bytes += plen
                            pieces_since_checkpoint += 1
                            bytes_since_checkpoint += plen
                            stop_now = _should_stop()
                            if bytes_since_checkpoint >= CHECKPOINT_BYTES or idx == batch[-1] or stop_now:
                                _checkpoint("downloading", None, flush_part=True)
                                pieces_since_checkpoint = 0
                                bytes_since_checkpoint = 0
                                if stop_now:
                                    return False
                        if pieces_since_checkpoint > 0:
                            _checkpoint("downloading", None, flush_part=True)
                            pieces_since_checkpoint = 0
                            bytes_since_checkpoint = 0
                        return True
                except Unsafe:
                    if pieces_since_checkpoint > 0:
                        _checkpoint("downloading", None, flush_part=True)
                    raise
                except (OSError, http.client.HTTPException) as exc:
                    if pieces_since_checkpoint > 0:
                        _checkpoint("downloading", None, flush_part=True)
                    diag_line, _ = _sanitized_diag_error(exc)
                    _emit_diag("transport_error", stage="read", batch_start=batch[0], info=diag_line.replace(" ", ","))
                    last_exc = exc
                except BaseException:
                    if pieces_since_checkpoint > 0:
                        _checkpoint("downloading", None, flush_part=True)
                    raise

            attempts += 1
            if attempts > retries:
                break
            if manifest_entry is not None:
                manifest_entry["retry_count"] = int(manifest_entry.get("retry_count", 0)) + 1
            _checkpoint("retry", type(last_exc).__name__, flush_part=False)
            sleep_secs = min(60, 2 ** (attempts - 1))
            if retry_after_s is not None and retry_after_s > 0:
                sleep_secs = min(60, max(sleep_secs, retry_after_s))
            for _ in range(sleep_secs):
                if _should_stop():
                    return False
                time.sleep(1)

    if isinstance(last_exc, Unsafe):
        raise last_exc
    if last_exc is not None:
        raise last_exc
    raise Unsafe("No approved web-seed available")


class _StopRequested(Exception):
    pass


class _BadPeerError(Exception):
    pass


def _recv_exact_peer(sock: socket.socket, count: int, stop: Path, timeout: float = PEER_IO_TIMEOUT) -> bytes:
    buf = bytearray()
    deadline = time.monotonic() + timeout
    while len(buf) < count:
        if stop.exists():
            raise _StopRequested()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Peer I/O timeout")
        sock.settimeout(min(PEER_POLL_TIMEOUT, remaining))
        try:
            chunk = sock.recv(count - len(buf))
        except socket.timeout:
            if stop.exists():
                raise _StopRequested()
            if time.monotonic() >= deadline:
                raise TimeoutError("Peer I/O timeout")
            continue
        if not chunk:
            raise ConnectionError("Peer disconnected")
        buf.extend(chunk)
    return bytes(buf)


def _fetch_via_peer_wire(
    *,
    torrent,
    part_file,
    bitmask: list[str],
    tstate: dict,
    tstate_path: Path,
    stop: Path,
    retries: int,
    states: dict | None = None,
    manifest_path: Path | None = None,
    manifest_entry: dict | None = None,
) -> bool:
    piece_length = torrent["piece_length"]
    total_length = torrent["length"]
    total_pieces = torrent["total_pieces"]
    pieces = torrent["pieces"]
    raw_info_hash = torrent["raw_info_hash"]
    peer_id = b"-PY3120-" + os.urandom(12)

    coord_lock = threading.Lock()
    io_lock = threading.Lock()
    pending_pieces = deque(idx for idx, flag in enumerate(bitmask) if flag == "0")
    if not pending_pieces:
        return True
    in_progress_pieces: set[int] = set()
    bad_peers: set[tuple[str, int]] = set()
    state_box = {
        "verified_pieces": bitmask.count("1"),
        "current_bytes": verified_bytes_from_bitmask("".join(bitmask), piece_length, total_length),
        "pieces_since_checkpoint": 0,
        "bytes_since_checkpoint": 0,
        "last_error": None,
    }

    def _checkpoint_locked(status: str, error: str | None = None, flush_part: bool = False):
        if flush_part:
            part_file.flush()
            os.fsync(part_file.fileno())
        now_ts = download_imagenet.now()
        tstate["bitmask"] = "".join(bitmask)
        tstate["verified_pieces"] = state_box["verified_pieces"]
        tstate["current_bytes"] = state_box["current_bytes"]
        tstate["acquisition_method"] = "torrent_peer_wire"
        tstate["status"] = status
        tstate["last_error"] = error
        tstate["updated"] = now_ts
        download_imagenet.save(tstate_path, tstate)
        if manifest_entry is not None and manifest_path is not None and states is not None:
            manifest_entry["current_bytes"] = state_box["current_bytes"]
            manifest_entry["verified_pieces"] = state_box["verified_pieces"]
            manifest_entry["acquisition_method"] = "torrent_peer_wire"
            manifest_entry["status"] = status
            manifest_entry["last_error"] = error
            manifest_entry["updated"] = now_ts
            download_imagenet.save(manifest_path, states)

    with io_lock:
        _checkpoint_locked("downloading", None, flush_part=False)

    def _peer_worker(ip: str, port: int):
        sock = None
        current_piece: int | None = None
        try:
            if stop.exists():
                return
            sock = socket.create_connection((ip, port), timeout=PEER_CONNECT_TIMEOUT)
            sock.settimeout(PEER_IO_TIMEOUT)
            handshake = b"\x13BitTorrent protocol" + (b"\x00" * 8) + raw_info_hash + peer_id
            sock.sendall(handshake)
            resp = _recv_exact_peer(sock, 68, stop, timeout=PEER_CONNECT_TIMEOUT)
            if resp[:20] != b"\x13BitTorrent protocol" or resp[28:48] != raw_info_hash:
                raise ConnectionError("Invalid BEP-3 handshake")
            if resp[48:68] == peer_id:
                raise ConnectionError("Self-connection rejected")

            # Download-only: advertise INTERESTED (id=2), never BITFIELD/HAVE/UNCHOKE/PIECE.
            sock.sendall(struct.pack("!IB", 1, 2))

            peer_choking = True
            peer_have = [False] * total_pieces
            received_bitfield = False
            last_useful_ts = time.monotonic()

            piece_buf: bytearray | None = None
            piece_len = 0
            total_blocks = 0
            next_block_to_req = 0
            received_blocks: list[bool] = []
            received_block_count = 0
            in_flight: dict[tuple[int, int], int] = {}

            def _release_current_piece():
                nonlocal current_piece, piece_buf, in_flight
                if current_piece is not None:
                    with coord_lock:
                        in_progress_pieces.discard(current_piece)
                        if bitmask[current_piece] == "0":
                            pending_pieces.appendleft(current_piece)
                    current_piece = None
                piece_buf = None
                in_flight.clear()

            def _fill_pipeline():
                nonlocal next_block_to_req
                if current_piece is None:
                    return
                while next_block_to_req < total_blocks and len(in_flight) < PEER_MAX_PIPELINE:
                    boff = next_block_to_req * PEER_BLOCK_SIZE
                    blen = min(PEER_BLOCK_SIZE, piece_len - boff)
                    sock.sendall(struct.pack("!IBIII", 13, 6, current_piece, boff, blen))
                    in_flight[(current_piece, boff)] = blen
                    next_block_to_req += 1

            def _maybe_checkout_piece():
                nonlocal current_piece, piece_buf, piece_len, total_blocks, next_block_to_req
                nonlocal received_blocks, received_block_count, in_flight
                if peer_choking or current_piece is not None:
                    return True
                with coord_lock:
                    if not pending_pieces and not in_progress_pieces:
                        return False
                    chosen = None
                    for idx in pending_pieces:
                        if peer_have[idx]:
                            chosen = idx
                            break
                    if chosen is not None:
                        pending_pieces.remove(chosen)
                        in_progress_pieces.add(chosen)
                        current_piece = chosen
                if current_piece is not None:
                    _, piece_len = piece_bounds(current_piece, piece_length, total_length)
                    piece_buf = bytearray(piece_len)
                    total_blocks = math.ceil(piece_len / PEER_BLOCK_SIZE)
                    next_block_to_req = 0
                    received_blocks = [False] * total_blocks
                    received_block_count = 0
                    in_flight = {}
                    _fill_pipeline()
                return True

            while not stop.exists():
                if not _maybe_checkout_piece():
                    return
                if current_piece is None and received_bitfield and not peer_choking:
                    with coord_lock:
                        if not pending_pieces and not in_progress_pieces:
                            return
                        any_needed = any(peer_have[p] for p in pending_pieces)
                        any_in_prog = any(peer_have[p] for p in in_progress_pieces)
                    if not any_needed and not any_in_prog:
                        return

                if current_piece is None and time.monotonic() - last_useful_ts > PEER_IO_TIMEOUT:
                    return

                raw_len = _recv_exact_peer(sock, 4, stop, timeout=PEER_IO_TIMEOUT)
                (msg_len,) = struct.unpack("!I", raw_len)
                if msg_len == 0:
                    continue
                if msg_len > PEER_MAX_MSG_LEN:
                    raise ValueError("Oversized BEP-3 message")
                payload = _recv_exact_peer(sock, msg_len, stop, timeout=PEER_IO_TIMEOUT)
                msg_id = payload[0]
                body = payload[1:]

                if msg_id == 0:  # CHOKE
                    peer_choking = True
                    _release_current_piece()
                elif msg_id == 1:  # UNCHOKE
                    peer_choking = False
                    last_useful_ts = time.monotonic()
                elif msg_id in (2, 3, 6, 8, 9):  # INTERESTED / NOT_INTERESTED / REQUEST (zero upload) / CANCEL / PORT
                    pass
                elif msg_id == 4:  # HAVE
                    if len(body) != 4:
                        raise ValueError("Invalid HAVE length")
                    (p_idx,) = struct.unpack("!I", body)
                    if 0 <= p_idx < total_pieces:
                        peer_have[p_idx] = True
                        last_useful_ts = time.monotonic()
                elif msg_id == 5:  # BITFIELD
                    expected_bf_len = (total_pieces + 7) // 8
                    if len(body) != expected_bf_len:
                        raise ValueError("Invalid BITFIELD length")
                    for idx in range(total_pieces):
                        if (body[idx >> 3] >> (7 - (idx & 7))) & 1:
                            peer_have[idx] = True
                    received_bitfield = True
                    last_useful_ts = time.monotonic()
                elif msg_id == 7:  # PIECE
                    if len(body) < 8:
                        raise ValueError("Invalid PIECE message")
                    p_idx, boff = struct.unpack("!II", body[:8])
                    block = body[8:]
                    if current_piece is None or p_idx != current_piece:
                        continue
                    expected_blen = in_flight.get((p_idx, boff))
                    if expected_blen is None or len(block) != expected_blen:
                        continue
                    del in_flight[(p_idx, boff)]
                    block_idx = boff // PEER_BLOCK_SIZE
                    if not received_blocks[block_idx]:
                        piece_buf[boff : boff + len(block)] = block
                        received_blocks[block_idx] = True
                        received_block_count += 1
                    last_useful_ts = time.monotonic()
                    if received_block_count == total_blocks:
                        digest_ok = hashlib.sha1(piece_buf).digest() == pieces[p_idx * 20 : (p_idx + 1) * 20]
                        if not digest_ok:
                            with coord_lock:
                                bad_peers.add((ip, port))
                            _release_current_piece()
                            raise _BadPeerError(f"Piece {p_idx} SHA-1 mismatch")
                        offset_in_file, _ = piece_bounds(p_idx, piece_length, total_length)
                        with io_lock:
                            if bitmask[p_idx] == "0":
                                part_file.seek(offset_in_file)
                                part_file.write(piece_buf)
                                bitmask[p_idx] = "1"
                                state_box["verified_pieces"] += 1
                                state_box["current_bytes"] += piece_len
                                state_box["pieces_since_checkpoint"] += 1
                                state_box["bytes_since_checkpoint"] += piece_len
                                if (
                                    state_box["bytes_since_checkpoint"] >= CHECKPOINT_BYTES
                                    or state_box["verified_pieces"] == total_pieces
                                    or stop.exists()
                                ):
                                    _checkpoint_locked("downloading", None, flush_part=True)
                                    state_box["pieces_since_checkpoint"] = 0
                                    state_box["bytes_since_checkpoint"] = 0
                        with coord_lock:
                            in_progress_pieces.discard(p_idx)
                        current_piece = None
                        piece_buf = None
                        in_flight.clear()
                    else:
                        _fill_pipeline()
                else:
                    # Ignore BEP-10 extended or unknown messages safely
                    pass
        except (_StopRequested, _BadPeerError) as exc:
            if isinstance(exc, _BadPeerError):
                with io_lock:
                    state_box["last_error"] = "BadPeerPieceHash"
            return
        except Exception as exc:
            with io_lock:
                state_box["last_error"] = type(exc).__name__
            return
        finally:
            if current_piece is not None:
                with coord_lock:
                    in_progress_pieces.discard(current_piece)
                    if bitmask[current_piece] == "0":
                        pending_pieces.appendleft(current_piece)
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass

    for attempt in range(retries + 1):
        if stop.exists():
            with io_lock:
                if state_box["pieces_since_checkpoint"] > 0:
                    _checkpoint_locked("downloading", None, flush_part=True)
                    state_box["pieces_since_checkpoint"] = 0
                    state_box["bytes_since_checkpoint"] = 0
            return False

        with io_lock:
            left_bytes = total_length - state_box["current_bytes"]
        candidates = [p for p in announce_peers(torrent, left=left_bytes, peer_id=peer_id) if p not in bad_peers]

        if candidates:
            candidate_iter = iter(candidates)
            active_threads: list[threading.Thread] = []
            while True:
                active_threads = [t for t in active_threads if t.is_alive()]
                with coord_lock:
                    done = not pending_pieces and not in_progress_pieces
                if done or stop.exists():
                    break
                while len(active_threads) < PEER_MAX_WORKERS and not stop.exists():
                    with coord_lock:
                        if not pending_pieces and not in_progress_pieces:
                            break
                    try:
                        ip, port = next(candidate_iter)
                    except StopIteration:
                        break
                    with coord_lock:
                        if (ip, port) in bad_peers:
                            continue
                    t = threading.Thread(target=_peer_worker, args=(ip, port), daemon=True)
                    t.start()
                    active_threads.append(t)
                if not active_threads:
                    break
                for t in active_threads:
                    t.join(timeout=0.2)
            for t in active_threads:
                t.join(timeout=2.0)

        with io_lock:
            if state_box["pieces_since_checkpoint"] > 0:
                _checkpoint_locked("downloading", None, flush_part=True)
                state_box["pieces_since_checkpoint"] = 0
                state_box["bytes_since_checkpoint"] = 0
            finished = state_box["verified_pieces"] == total_pieces

        if stop.exists():
            return False
        if finished:
            return True

        if attempt >= retries:
            break
        with io_lock:
            if manifest_entry is not None:
                manifest_entry["retry_count"] = int(manifest_entry.get("retry_count", 0)) + 1
            err_label = state_box["last_error"] or ("NoPeersAvailable" if not candidates else "PeerSwarmIncomplete")
            _checkpoint_locked("retry", err_label, flush_part=False)
        for _ in range(min(60, 2 ** attempt)):
            if stop.exists():
                return False
            time.sleep(1)

    if bad_peers and (not candidates or all(c in bad_peers for c in candidates)):
        raise Unsafe("All available BEP-3 peers failed piece SHA-1 verification")
    raise Unsafe("No valid BEP-3 peers available")


def is_writer_lock_held(root: Path) -> bool:
    lock_path = root / "writer.lock"
    if not lock_path.exists():
        return False
    try:
        with lock_path.open("a+b") as f:
            f.seek(0)
            try:
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                    try:
                        f.seek(0)
                        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
                    except OSError:
                        pass
                else:
                    import fcntl
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    try:
                        fcntl.flock(f, fcntl.LOCK_UN)
                    except OSError:
                        pass
            except OSError:
                return True
    except OSError:
        return True
    return False


def execute(args):
    root = download_imagenet.live_path(args.root)
    for key in ("torrent", "plan"):
        if getattr(args, key, None):
            download_imagenet.live_path(getattr(args, key))
    require(not root.is_relative_to(Path(__file__).resolve().parents[1]), "Use external storage")
    expected_ih = normalize_expected_info_hash(args.expected_info_hash)
    manifest = root / "download_manifest.json"
    stop = root / "STOP"

    if args.action == "status":
        states = download_imagenet._read_json_retry(manifest, {})
        torrents = {}
        partial_dir = root / "partial"
        if partial_dir.is_dir():
            for p in sorted(partial_dir.glob("*.torrent_state.json")):
                tdata = download_imagenet._read_json_retry(p, {})
                torrents[p.name] = {k: v for k, v in tdata.items() if k != "bitmask"}
        lock_held = is_writer_lock_held(root)
        effective_statuses = {}
        for k, v in states.items():
            raw_st = v.get("status")
            if raw_st in ("downloading", "checking", "retry", "verifying") and not lock_held:
                effective_statuses[k] = "interrupted"
            else:
                effective_statuses[k] = raw_st
        out = {
            "manifest": {k: {x: y for x, y in v.items() if x != "chunks"} for k, v in states.items()},
            "torrents": torrents,
            "writer_lock_held": lock_held,
            "effective_statuses": effective_statuses,
        }
        print(json.dumps(out, indent=2))
        return

    if args.action == "stop":
        if root.exists():
            stop.touch()
        return

    root.mkdir(parents=True, exist_ok=True)
    with download_imagenet.lock(root):
        states = download_imagenet._read_json_retry(manifest, {})

        if args.action == "verify":
            require(states, "No recorded resources")
            if args.torrent:
                torrent = parse_torrent(args.torrent)
                if expected_ih is not None:
                    require(torrent["info_hash"] == expected_ih, "Torrent info_hash mismatch")
                name = torrent["name"]
                entry = None
                if args.plan:
                    entry = find_plan_entry(args.plan, name)
                    validate_torrent_against_plan(torrent, entry, expected_ih)
                require(name in states, "Resource not recorded in manifest")
                s = states[name]
                require(s["status"] == "complete", "Incomplete resource")
                final = download_imagenet.completed_path(root, name, s)
                actual_sha256 = download_imagenet.validate(
                    final,
                    s,
                    verify_jpegs=entry.get("verify_jpegs") if entry and "verify_jpegs" in entry else None,
                    expected_image_count=entry.get("expected_image_count") if entry else None,
                )
                flags = verify_file_pieces(final, torrent)
                require("0" not in flags, "Final file failed torrent piece verification")
                print(name, actual_sha256)
                return
            for key, s in states.items():
                require(s["status"] == "complete", "Incomplete resource")
                print(key, download_imagenet.validate(download_imagenet.completed_path(root, key, s), s))
            return

        require(args.torrent is not None and args.plan is not None, "Require --torrent and --plan")
        torrent = parse_torrent(args.torrent)
        name = torrent["name"]
        length = torrent["length"]
        entry = find_plan_entry(args.plan, name)
        validate_torrent_against_plan(torrent, entry, expected_ih)

        for folder in ("partial", "completed", "logs"):
            (root / folder).mkdir(exist_ok=True)

        part = root / "partial" / (name + ".part")
        tpart = root / "partial" / (name + ".torrent.part")
        tstate_path = root / "partial" / (name + ".torrent_state.json")
        final = root / "completed" / name
        require(
            download_imagenet.live_path(tpart).is_relative_to(root)
            and download_imagenet.live_path(tstate_path).is_relative_to(root)
            and download_imagenet.live_path(final).is_relative_to(root),
            "Unsafe output",
        )

        allowed_webseed_hosts = entry.get("allowed_webseed_hosts")
        allowed_webseed_redirect_hosts = entry.get("allowed_webseed_redirect_hosts") or allowed_webseed_hosts
        approved_urls, hosts, rejected_count = extract_webseed_urls(torrent, allowed_hosts=allowed_webseed_hosts)
        allow_peer_wire = bool(entry.get("allow_peer_wire", False))
        tracker_urls = extract_tracker_urls(torrent)

        fixed = dict(
            resource_id=name,
            dataset_version="ILSVRC2012 CLS-LOC",
            provider=entry["provider"],
            filename=name,
            expected_bytes=int(length),
            sha256=entry.get("sha256"),
            md5=entry.get("md5"),
            partial_path=str(part),
            final_path=str(final),
        )

        def _sync_manifest_entry(
            status_val: str,
            tstate_obj: dict,
            error: str | None = None,
            verified_sha256: str | None = None,
            acquisition_method: str | None = None,
        ):
            s_obj = states.setdefault(
                name,
                dict(
                    **fixed,
                    current_bytes=int(tstate_obj["current_bytes"]),
                    chunks=[],
                    validator=None,
                    retry_count=0,
                    last_error=None,
                    verified_sha256=None,
                ),
            )
            method = (
                acquisition_method
                or tstate_obj.get("acquisition_method")
                or s_obj.get("acquisition_method")
                or ("torrent_webseed" if approved_urls else "torrent_peer_wire")
            )
            tstate_obj["acquisition_method"] = method
            s_obj.update(
                current_bytes=int(tstate_obj["current_bytes"]),
                verified_pieces=int(tstate_obj["verified_pieces"]),
                total_pieces=int(torrent["total_pieces"]),
                piece_length=int(torrent["piece_length"]),
                torrent_partial_path=str(tpart),
                torrent_state_path=str(tstate_path),
                acquisition_method=method,
                torrent_info_hash=torrent["info_hash"],
                status=status_val,
                last_error=error,
                updated=tstate_obj["updated"],
            )
            if verified_sha256 is not None:
                s_obj["verified_sha256"] = verified_sha256
            if "verify_jpegs" in entry:
                s_obj["verify_jpegs"] = bool(entry["verify_jpegs"])
            if "expected_image_count" in entry and entry["expected_image_count"] is not None:
                s_obj["expected_image_count"] = int(entry["expected_image_count"])
            return s_obj

        if args.action == "recheck":
            if (
                final.exists()
                and final.stat().st_size == length
                and name in states
                and states[name].get("status") in ("complete", "verifying")
                and states[name].get("expected_bytes") == length
                and not tpart.exists()
            ):
                flags = verify_file_pieces(final, torrent)
                require("0" not in flags, "Completed file failed torrent piece verification")
                tstate = load_or_init_tstate(tstate_path, torrent, hosts, rejected_count)
                tstate["bitmask"] = "".join(flags)
                tstate["verified_pieces"] = flags.count("1")
                tstate["current_bytes"] = verified_bytes_from_bitmask(
                    tstate["bitmask"], torrent["piece_length"], length
                )
                target_status = "complete" if states[name].get("status") == "complete" else "verifying"
                tstate["status"] = target_status
                tstate["last_error"] = None
                tstate["updated"] = download_imagenet.now()
                download_imagenet.save(tstate_path, tstate)
                print(
                    json.dumps(
                        {
                            "filename": name,
                            "status": target_status,
                            "verified_pieces": tstate["verified_pieces"],
                            "total_pieces": torrent["total_pieces"],
                            "current_bytes": tstate["current_bytes"],
                            "expected_bytes": length,
                        },
                        indent=2,
                    )
                )
                return
            tstate = load_or_init_tstate(tstate_path, torrent, hosts, rejected_count)
            if tpart.is_file() and tpart.stat().st_size > length:
                with tpart.open("r+b") as tf:
                    tf.truncate(length)
            flags = verify_file_pieces(tpart, torrent)
            tstate["bitmask"] = "".join(flags)
            tstate["verified_pieces"] = flags.count("1")
            tstate["current_bytes"] = verified_bytes_from_bitmask(
                tstate["bitmask"], torrent["piece_length"], length
            )
            tstate["status"] = "rechecked"
            tstate["last_error"] = None
            tstate["updated"] = download_imagenet.now()
            download_imagenet.save(tstate_path, tstate)
            if name in states:
                require(
                    all(states[name].get(k) == v for k, v in fixed.items()),
                    "Resource plan changed. Preserve existing state.",
                )
                _sync_manifest_entry("rechecked", tstate)
                download_imagenet.save(manifest, states)
            print(
                json.dumps(
                    {
                        "filename": name,
                        "verified_pieces": tstate["verified_pieces"],
                        "total_pieces": torrent["total_pieces"],
                        "current_bytes": tstate["current_bytes"],
                        "expected_bytes": length,
                    },
                    indent=2,
                )
            )
            return

        if name in states:
            require(
                all(states[name].get(k) == v for k, v in fixed.items()),
                "Resource plan changed. Preserve existing state.",
            )

        if args.action == "init":
            if (
                final.exists()
                and name in states
                and states[name].get("status") == "complete"
                and states[name].get("expected_bytes") == length
            ):
                print(
                    json.dumps(
                        {
                            "filename": name,
                            "status": "complete",
                            "verified_pieces": torrent["total_pieces"],
                            "total_pieces": torrent["total_pieces"],
                            "current_bytes": length,
                            "expected_bytes": length,
                        },
                        indent=2,
                    )
                )
                return
            require(bool(approved_urls) or (allow_peer_wire and bool(tracker_urls)), "No approved HTTPS web-seed URL")
            tstate = load_or_init_tstate(tstate_path, torrent, hosts, rejected_count)
            init_method = "torrent_webseed" if approved_urls else "torrent_peer_wire"
            tstate["status"] = "initialized"
            tstate["acquisition_method"] = init_method
            tstate["last_error"] = None
            tstate["updated"] = download_imagenet.now()
            download_imagenet.save(tstate_path, tstate)
            _sync_manifest_entry("initialized", tstate, acquisition_method=init_method)
            download_imagenet.save(manifest, states)
            print(
                json.dumps(
                    {
                        "filename": name,
                        "status": "initialized",
                        "verified_pieces": tstate["verified_pieces"],
                        "total_pieces": torrent["total_pieces"],
                        "current_bytes": tstate["current_bytes"],
                        "expected_bytes": length,
                    },
                    indent=2,
                )
            )
            return

        # args.action == "start"
        require(args.batch_pieces > 0, "Invalid batch_pieces")
        stop.unlink(missing_ok=True)

        if (
            final.exists()
            and final.stat().st_size == length
            and name in states
            and states[name].get("expected_bytes") == length
            and (
                states[name].get("status") == "complete"
                or (
                    not tpart.exists()
                    and states[name].get("status") == "verifying"
                    and tstate_path.is_file()
                    and load_or_init_tstate(tstate_path, torrent, hosts, rejected_count).get("verified_pieces") == torrent["total_pieces"]
                )
            )
        ):
            tstate_final = load_or_init_tstate(tstate_path, torrent, hosts, rejected_count)
            now_ts = download_imagenet.now()
            if states[name].get("status") != "complete":
                tstate_final["status"] = "verifying"
                tstate_final["updated"] = now_ts
                download_imagenet.save(tstate_path, tstate_final)
                states[name]["status"] = "verifying"
                states[name]["updated"] = now_ts
                download_imagenet.save(manifest, states)
            actual_sha256 = download_imagenet.validate(
                final,
                states[name],
                verify_jpegs=entry.get("verify_jpegs") if "verify_jpegs" in entry else None,
                expected_image_count=entry.get("expected_image_count"),
            )
            flags = verify_file_pieces(final, torrent)
            require("0" not in flags, "Completed file failed torrent piece verification")
            done_ts = download_imagenet.now()
            tstate_final["bitmask"] = "".join(flags)
            tstate_final["verified_pieces"] = torrent["total_pieces"]
            tstate_final["current_bytes"] = length
            tstate_final["status"] = "complete"
            tstate_final["verified_sha256"] = actual_sha256
            tstate_final["last_error"] = None
            tstate_final["updated"] = done_ts
            download_imagenet.save(tstate_path, tstate_final)
            _sync_manifest_entry(
                "complete",
                tstate_final,
                error=None,
                verified_sha256=actual_sha256,
            )
            download_imagenet.save(manifest, states)
            print(name, "verified", actual_sha256)
            return

        tstate = load_or_init_tstate(tstate_path, torrent, hosts, rejected_count)
        active_method = "torrent_webseed" if approved_urls else ("torrent_peer_wire" if allow_peer_wire else "torrent_webseed")
        tstate["status"] = "checking"
        tstate["acquisition_method"] = active_method
        tstate["last_error"] = None
        tstate["updated"] = download_imagenet.now()
        download_imagenet.save(tstate_path, tstate)
        s = _sync_manifest_entry("checking", tstate, acquisition_method=active_method)
        download_imagenet.save(manifest, states)

        stop_event = threading.Event()
        prev_handlers: list[tuple[int, object]] = []
        if threading.current_thread() is threading.main_thread():
            def _handle_stop_signal(_signum, _frame):
                stop_event.set()
            for sig_name in ("SIGTERM", "SIGBREAK"):
                sig_obj = getattr(signal, sig_name, None)
                if sig_obj is not None:
                    try:
                        prev_handlers.append((sig_obj, signal.signal(sig_obj, _handle_stop_signal)))
                    except (ValueError, OSError):
                        pass

        try:
            require(bool(approved_urls) or (allow_peer_wire and bool(tracker_urls)), "No approved HTTPS web-seed URL")
            bitmask = list(tstate["bitmask"])
            if tstate["verified_pieces"] > 0:
                require(tpart.is_file(), "Missing torrent partial file. Run recheck.")

            if not args.skip_tracker_probe and "0" in bitmask:
                tstate["tracker_probe"] = probe_trackers(torrent)
                tstate["updated"] = download_imagenet.now()
                download_imagenet.save(tstate_path, tstate)

            batches = contiguous_batches(bitmask, args.batch_pieces)
            if batches:
                mode = "r+b" if tpart.exists() else "w+b"
                with tpart.open(mode) as pf:
                    use_peer_wire = not approved_urls
                    if approved_urls:
                        opener = build_webseed_opener(allowed_redirect_hosts=allowed_webseed_redirect_hosts)
                        try:
                            for batch in batches:
                                if stop.exists() or stop_event.is_set():
                                    now_ts = download_imagenet.now()
                                    tstate["status"] = "paused"
                                    tstate["updated"] = now_ts
                                    download_imagenet.save(tstate_path, tstate)
                                    s["status"] = "paused"
                                    s["updated"] = now_ts
                                    download_imagenet.save(manifest, states)
                                    return
                                completed_batch = _fetch_batch_into_part(
                                    opener=opener,
                                    urls=approved_urls,
                                    batch=batch,
                                    torrent=torrent,
                                    part_file=pf,
                                    bitmask=bitmask,
                                    tstate=tstate,
                                    tstate_path=tstate_path,
                                    stop=stop,
                                    retries=args.retries,
                                    states=states,
                                    manifest_path=manifest,
                                    manifest_entry=s,
                                    stop_event=stop_event,
                                )
                                if not completed_batch:
                                    now_ts = download_imagenet.now()
                                    tstate["status"] = "paused"
                                    tstate["updated"] = now_ts
                                    download_imagenet.save(tstate_path, tstate)
                                    s["status"] = "paused"
                                    s["updated"] = now_ts
                                    download_imagenet.save(manifest, states)
                                    return
                        except (Unsafe, OSError, http.client.HTTPException):
                            if not allow_peer_wire or stop.exists() or stop_event.is_set():
                                raise
                            use_peer_wire = True

                    if use_peer_wire and "0" in bitmask:
                        require(allow_peer_wire, "No approved HTTPS web-seed URL")
                        active_method = "torrent_peer_wire"
                        completed_swarm = _fetch_via_peer_wire(
                            torrent=torrent,
                            part_file=pf,
                            bitmask=bitmask,
                            tstate=tstate,
                            tstate_path=tstate_path,
                            stop=stop,
                            retries=args.retries,
                            states=states,
                            manifest_path=manifest,
                            manifest_entry=s,
                        )
                        if not completed_swarm:
                            now_ts = download_imagenet.now()
                            tstate["status"] = "paused"
                            tstate["acquisition_method"] = active_method
                            tstate["updated"] = now_ts
                            download_imagenet.save(tstate_path, tstate)
                            s["status"] = "paused"
                            s["acquisition_method"] = active_method
                            s["updated"] = now_ts
                            download_imagenet.save(manifest, states)
                            return

            require("0" not in bitmask, "Incomplete torrent pieces")
            require(tpart.stat().st_size == length, "Partial torrent length mismatch")
            now_ts = download_imagenet.now()
            tstate["status"] = "verifying"
            tstate["acquisition_method"] = active_method
            tstate["updated"] = now_ts
            download_imagenet.save(tstate_path, tstate)
            s["status"] = "verifying"
            s["acquisition_method"] = active_method
            s["updated"] = now_ts
            download_imagenet.save(manifest, states)

            actual_sha256 = download_imagenet.validate(
                tpart,
                fixed,
                verify_jpegs=entry.get("verify_jpegs"),
                expected_image_count=entry.get("expected_image_count"),
            )
            os.replace(tpart, final)

            now_ts = download_imagenet.now()
            tstate["status"] = "complete"
            tstate["acquisition_method"] = active_method
            tstate["verified_sha256"] = actual_sha256
            tstate["last_error"] = None
            tstate["updated"] = now_ts
            _sync_manifest_entry(
                "complete",
                tstate,
                error=None,
                verified_sha256=actual_sha256,
                acquisition_method=active_method,
            )
            download_imagenet.save(manifest, states)
            download_imagenet.save(tstate_path, tstate)
            print(name, "verified", actual_sha256)
        except KeyboardInterrupt:
            now_ts = download_imagenet.now()
            tstate["status"] = "paused"
            tstate["updated"] = now_ts
            download_imagenet.save(tstate_path, tstate)
            s["status"] = "paused"
            s["updated"] = now_ts
            download_imagenet.save(manifest, states)
            return
        except Exception as exc:
            err_msg = str(exc) if isinstance(exc, Unsafe) else type(exc).__name__
            now_ts = download_imagenet.now()
            tstate["status"] = "blocked"
            tstate["last_error"] = err_msg
            tstate["updated"] = now_ts
            download_imagenet.save(tstate_path, tstate)
            s["status"] = "blocked"
            s["last_error"] = err_msg
            s["updated"] = now_ts
            download_imagenet.save(manifest, states)
            raise
        finally:
            for sig_obj, old_h in prev_handlers:
                try:
                    signal.signal(sig_obj, old_h)
                except (ValueError, OSError):
                    pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["start", "init", "status", "stop", "recheck", "verify"])
    parser.add_argument("--root", type=Path, default=download_imagenet.DEFAULT)
    parser.add_argument("--torrent", type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--expected-info-hash", type=str)
    parser.add_argument("--approved", action="store_true")
    parser.add_argument("--retries", type=int, choices=range(0, 9), default=4)
    parser.add_argument("--batch-pieces", type=int, default=32)
    parser.add_argument("--skip-tracker-probe", action="store_true")
    try:
        execute(parser.parse_args())
    except Exception as error:
        sys.exit(str(error) if isinstance(error, Unsafe) else type(error).__name__)
