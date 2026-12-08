"""Minimal stdlib-only torrent metadata validator and BEP-19 HTTPS web-seed downloader.

Zero external torrent dependencies, zero upload/seeding, strict TLS + host allowlist,
single-writer lock via download_imagenet.lock, and plan-compatible download_manifest.json output.
"""
import argparse
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import re
import socket
import ssl
import struct
import sys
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


def is_allowed_webseed_host(host: str) -> bool:
    return host == "archive.org" or host.endswith(".archive.org") or host in {"image-net.org", "www.image-net.org"}


def check_webseed_url(url: str) -> str:
    try:
        u = urllib.parse.urlsplit(url)
    except ValueError as exc:
        raise Unsafe("Invalid web-seed URL") from exc
    require(not u.username and not u.password, "No embedded credentials")
    host = (u.hostname or "").lower()
    require(bool(host), "Missing web-seed host")
    local = u.scheme == "http" and host == "127.0.0.1"
    approved_https = u.scheme == "https" and is_allowed_webseed_host(host)
    require(local or approved_https, "Unapproved web-seed protocol or host")
    return host


class WebSeedRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        absolute = urllib.parse.urljoin(req.full_url, newurl)
        check_webseed_url(absolute)
        return super().redirect_request(req, fp, code, msg, headers, absolute)


class TrackerRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        absolute = urllib.parse.urljoin(req.full_url, newurl)
        u = urllib.parse.urlsplit(absolute)
        host = (u.hostname or "").lower()
        require((u.scheme == "https" and bool(host)) or (u.scheme == "http" and host == "127.0.0.1"),
                "Unapproved tracker redirect")
        return super().redirect_request(req, fp, code, msg, headers, absolute)


def build_webseed_opener():
    ctx = ssl.create_default_context()
    return urllib.request.build_opener(urllib.request.HTTPSHandler(context=ctx), WebSeedRedirect())


def extract_webseed_urls(torrent):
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
            host = check_webseed_url(url)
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


def piece_bounds(idx: int, piece_length: int, total_length: int):
    offset = idx * piece_length
    length = min(piece_length, total_length - offset)
    return offset, length


def verified_bytes_from_bitmask(bitmask: str, piece_length: int, total_length: int) -> int:
    total = 0
    for idx, flag in enumerate(bitmask):
        if flag == "1":
            _, plen = piece_bounds(idx, piece_length, total_length)
            total += plen
    return total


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


def read_exact(resp, count: int) -> bytes:
    buf = bytearray()
    while len(buf) < count:
        chunk = resp.read(min(READ_CHUNK, count - len(buf)))
        if not chunk:
            raise ConnectionError("Unexpected EOF")
        buf.extend(chunk)
    return bytes(buf)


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
        tstate = json.loads(tstate_path.read_text(encoding="utf-8"))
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
):
    piece_length = torrent["piece_length"]
    total_length = torrent["length"]
    pieces = torrent["pieces"]
    first_off, _ = piece_bounds(batch[0], piece_length, total_length)
    last_off, last_len = piece_bounds(batch[-1], piece_length, total_length)
    range_start = first_off
    range_end = last_off + last_len - 1
    expected_span = range_end - range_start + 1

    last_exc = None
    for url in urls:
        attempts = 0
        while True:
            if stop.exists():
                return False
            req = urllib.request.Request(
                url,
                headers={"Accept-Encoding": "identity", "Range": f"bytes={range_start}-{range_end}"},
            )
            try:
                resp = opener.open(req, timeout=30)
            except urllib.error.HTTPError as exc:
                code = exc.code
                exc.close()
                if code == 416:
                    raise Unsafe("HTTP 416 range error") from None
                if code in (401, 403):
                    raise Unsafe(f"HTTP {code} authorization denied") from None
                if code not in (408, 429, 500, 502, 503, 504):
                    last_exc = Unsafe(f"HTTP {code}")
                    break
                last_exc = OSError(f"HTTP {code}")
            except Unsafe:
                raise
            except (OSError, http.client.HTTPException) as exc:
                last_exc = exc
            else:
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
                            part_file.flush()
                            os.fsync(part_file.fileno())
                            bitmask[idx] = "1"
                            tstate["bitmask"] = "".join(bitmask)
                            tstate["verified_pieces"] = bitmask.count("1")
                            tstate["current_bytes"] = verified_bytes_from_bitmask(
                                tstate["bitmask"], piece_length, total_length
                            )
                            tstate["status"] = "downloading"
                            tstate["last_error"] = None
                            tstate["updated"] = download_imagenet.now()
                            download_imagenet.save(tstate_path, tstate)
                            if stop.exists():
                                return False
                        return True
                except Unsafe:
                    raise
                except (OSError, http.client.HTTPException) as exc:
                    last_exc = exc

            attempts += 1
            if attempts > retries:
                break
            for _ in range(min(60, 2 ** (attempts - 1))):
                if stop.exists():
                    return False
                time.sleep(1)

    if isinstance(last_exc, Unsafe):
        raise last_exc
    if last_exc is not None:
        raise last_exc
    raise Unsafe("No approved web-seed available")


def execute(args):
    root = args.root.resolve()
    require(not root.is_relative_to(Path(__file__).resolve().parents[1]), "Use external storage")
    expected_ih = normalize_expected_info_hash(args.expected_info_hash)
    manifest = root / "download_manifest.json"
    stop = root / "STOP"

    if args.action == "status":
        states = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
        torrents = {}
        partial_dir = root / "partial"
        if partial_dir.is_dir():
            for p in sorted(partial_dir.glob("*.torrent_state.json")):
                torrents[p.name] = json.loads(p.read_text(encoding="utf-8"))
        out = {
            "manifest": {k: {x: y for x, y in v.items() if x != "chunks"} for k, v in states.items()},
            "torrents": torrents,
        }
        print(json.dumps(out, indent=2))
        return

    if args.action == "stop":
        if root.exists():
            stop.touch()
        return

    root.mkdir(parents=True, exist_ok=True)
    with download_imagenet.lock(root):
        states = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}

        if args.action == "verify":
            require(states, "No recorded resources")
            if args.torrent:
                torrent = parse_torrent(args.torrent)
                if expected_ih is not None:
                    require(torrent["info_hash"] == expected_ih, "Torrent info_hash mismatch")
                name = torrent["name"]
                if args.plan:
                    entry = find_plan_entry(args.plan, name)
                    validate_torrent_against_plan(torrent, entry, expected_ih)
                require(name in states, "Resource not recorded in manifest")
                s = states[name]
                require(s["status"] == "complete", "Incomplete resource")
                final = Path(s["final_path"])
                actual_sha256 = download_imagenet.validate(final, s)
                flags = verify_file_pieces(final, torrent)
                require("0" not in flags, "Final file failed torrent piece verification")
                print(name, actual_sha256)
                return
            for key, s in states.items():
                require(s["status"] == "complete", "Incomplete resource")
                print(key, download_imagenet.validate(Path(s["final_path"]), s))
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
            tpart.resolve().is_relative_to(root)
            and tstate_path.resolve().is_relative_to(root)
            and final.resolve().is_relative_to(root),
            "Unsafe output",
        )

        approved_urls, hosts, rejected_count = extract_webseed_urls(torrent)

        if args.action == "recheck":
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

        # args.action == "start"
        require(args.batch_pieces > 0, "Invalid batch_pieces")
        stop.unlink(missing_ok=True)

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
        if name in states:
            require(
                all(states[name].get(k) == v for k, v in fixed.items()),
                "Resource plan changed. Preserve existing state.",
            )

        if (
            final.exists()
            and name in states
            and states[name].get("status") == "complete"
            and states[name].get("expected_bytes") == length
        ):
            actual_sha256 = download_imagenet.validate(final, states[name])
            flags = verify_file_pieces(final, torrent)
            require("0" not in flags, "Completed file failed torrent piece verification")
            states[name]["verified_sha256"] = actual_sha256
            states[name]["updated"] = download_imagenet.now()
            download_imagenet.save(manifest, states)
            print(name, "verified", actual_sha256)
            return

        require(bool(approved_urls), "No approved HTTPS web-seed URL")
        tstate = load_or_init_tstate(tstate_path, torrent, hosts, rejected_count)
        bitmask = list(tstate["bitmask"])
        if tstate["verified_pieces"] > 0:
            require(tpart.is_file(), "Missing torrent partial file. Run recheck.")

        if not args.skip_tracker_probe and "0" in bitmask:
            tstate["tracker_probe"] = probe_trackers(torrent)
            tstate["updated"] = download_imagenet.now()
            download_imagenet.save(tstate_path, tstate)

        opener = build_webseed_opener()
        try:
            batches = contiguous_batches(bitmask, args.batch_pieces)
            if batches:
                mode = "r+b" if tpart.exists() else "w+b"
                with tpart.open(mode) as pf:
                    for batch in batches:
                        if stop.exists():
                            tstate["status"] = "paused"
                            tstate["updated"] = download_imagenet.now()
                            download_imagenet.save(tstate_path, tstate)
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
                        )
                        if not completed_batch:
                            tstate["status"] = "paused"
                            tstate["updated"] = download_imagenet.now()
                            download_imagenet.save(tstate_path, tstate)
                            return

            require("0" not in bitmask, "Incomplete torrent pieces")
            require(tpart.stat().st_size == length, "Partial torrent length mismatch")
            tstate["status"] = "verifying"
            tstate["updated"] = download_imagenet.now()
            download_imagenet.save(tstate_path, tstate)

            actual_sha256 = download_imagenet.validate(tpart, fixed)
            os.replace(tpart, final)

            s = states.setdefault(
                name,
                dict(
                    **fixed,
                    current_bytes=int(length),
                    chunks=[],
                    validator=None,
                    retry_count=0,
                    last_error=None,
                    verified_sha256=actual_sha256,
                ),
            )
            s.update(
                current_bytes=int(length),
                status="complete",
                last_error=None,
                verified_sha256=actual_sha256,
                updated=download_imagenet.now(),
                acquisition_method="torrent_webseed",
                torrent_info_hash=torrent["info_hash"],
            )
            download_imagenet.save(manifest, states)

            tstate["status"] = "complete"
            tstate["verified_sha256"] = actual_sha256
            tstate["last_error"] = None
            tstate["updated"] = download_imagenet.now()
            download_imagenet.save(tstate_path, tstate)
            print(name, "verified", actual_sha256)
        except KeyboardInterrupt:
            tstate["status"] = "paused"
            tstate["updated"] = download_imagenet.now()
            download_imagenet.save(tstate_path, tstate)
            return
        except Exception as exc:
            tstate["status"] = "blocked"
            tstate["last_error"] = str(exc) if isinstance(exc, Unsafe) else type(exc).__name__
            tstate["updated"] = download_imagenet.now()
            download_imagenet.save(tstate_path, tstate)
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["start", "status", "stop", "recheck", "verify"])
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
