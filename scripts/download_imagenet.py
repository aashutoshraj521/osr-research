"""Standalone, single-writer, checkpointed transfers. No dataset URLs in state."""
import argparse
import contextlib
import datetime
import gzip
import hashlib
import http.client
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request

CHUNK = 4 * 1024 * 1024
DEFAULT = Path("D:/OSR-Datasets/downloads")
ALLOWED = {"image-net.org","www.image-net.org"}


class Unsafe(Exception):
    """Protocol or local integrity failure. Do not automatically retry."""


def require(ok, message):
    if not ok:
        raise Unsafe(message)


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def digest(path, algorithm="sha256"):
    with path.open("rb") as f:
        return hashlib.file_digest(f,algorithm).hexdigest()


def save(path, value):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf8") as f:
        json.dump(value,f,indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,path)


@contextlib.contextmanager
def lock(root):
    with (root/"writer.lock").open("a+b") as f:
        f.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError:
            raise Unsafe("Another writer holds this directory") from None
        yield  # Closing the handle also releases the lock after a crash.


def check_url(url):
    u = urllib.parse.urlsplit(url)
    local = u.hostname=="127.0.0.1" and u.scheme=="http"
    require(local or (u.scheme=="https" and u.hostname in ALLOWED), "Unapproved provider or protocol")
    require(not u.username and not u.password, "No embedded credentials")
    return u.hostname


class Redirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_url(newurl)
        return super().redirect_request(req,fp,code,msg,headers,newurl)


def validate(path, state):
    require(path.stat().st_size == state["expected_bytes"],"Length mismatch")
    actual = digest(path)
    expected = state.get("verified_sha256") or state.get("sha256")
    require(not expected or actual == expected,"SHA-256 mismatch")
    if state.get("md5"):
        require(digest(path,"md5")==state["md5"],"Provider MD5 mismatch")
    require(expected or state.get("md5"),"Trusted digest needed before finalization")
    if state["filename"].endswith((".tar",".tar.gz",".tgz")):
        if state["filename"].endswith((".gz",".tgz")):
            with gzip.open(path,"rb") as gz:
                while gz.read(CHUNK):
                    pass
        count = 0
        with tarfile.open(path,"r:*") as tf:
            for member in tf:
                name = member.name.replace("\\","/")
                require(not name.startswith("/") and ":" not in name and ".." not in PurePosixPath(name).parts
                        and (member.isdir() or member.isfile()), "Unsafe archive member")
                count += int(member.isfile())
        require(count>0,"Empty archive")
    return actual


def validator(headers):
    etag = headers.get("ETag","")
    if etag.startswith('"') and etag.endswith('"'):
        return ["ETag",etag]
    if headers.get("Last-Modified"):
        return ["Last-Modified",headers["Last-Modified"]]
    return None


def fetch(url, part, state, update, stop, allow_whole):
    offset = state["current_bytes"]
    total = state["expected_bytes"]
    require(part.stat().st_size==offset if part.exists() else not offset, "Partial size changed")
    if offset == total:
        return
    headers = {"Accept-Encoding":"identity","Range":f"bytes={offset}-"}
    if offset:
        require(state["validator"],"No remote validator. Preserve partial and request a separate restart.")
        headers["If-Range"] = state["validator"][1]
    request = urllib.request.Request(url,headers=headers)
    try:
        response = urllib.request.build_opener(Redirect()).open(request,timeout=30)
    except urllib.error.HTTPError as exc:
        code = exc.code
        exc.close()
        if code==416:
            raise Unsafe("HTTP 416. Recheck artifact size and identity. Partial retained.") from None
        if code in (401,403):
            raise Unsafe("Authorization expired or denied. Refresh authorized URL and rerun.") from None
        if code not in (408,429,500,502,503,504):
            raise Unsafe(f"HTTP {code}") from None
        raise OSError(f"HTTP {code}") from None
    with response as resp:
        h = resp.headers
        require(h.get("Content-Encoding","identity")=="identity","Content encoding changed")
        identity = validator(h)
        if offset:
            require(resp.status==206,"Server ignored Range or validator changed. Partial preserved.")
            require(identity==state["validator"],"Remote validator changed")
        if resp.status==206:
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",h.get("Content-Range",""))
            require(match is not None,"Missing Content-Range")
            begin,end,length = map(int,match.groups())
            require(begin==offset and offset<=end<total and length==total,"Invalid Content-Range")
            require(identity is not None,"No ETag or Last-Modified for safe continuation")
        else:
            require(resp.status==200 and not offset and allow_whole and total<=32*1024**2,
                    "Byte resume unavailable. Whole-file exception requires approval for small files.")
            end=total-1
            identity=None
        require(int(h.get("Content-Length",-1))==end-offset+1,"Content-Length mismatch")
        state["validator"]=identity
        update("downloading")
        with part.open("ab") as f:
            while offset<=end:
                if stop.exists():
                    return
                data = resp.read(min(CHUNK,end+1-offset))
                if not data:
                    raise ConnectionError("Unexpected EOF")
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
                offset += len(data)
                state["chunks"].append([len(data),hashlib.sha256(data).hexdigest()])
                state["current_bytes"]=offset
                update("downloading")


def reconcile(part,state):
    # If power failed after fsync but before manifest replacement, keep the
    # uncommitted suffix separately and resume at the last verified boundary.
    require(part.exists() or state["current_bytes"]==0,"Missing partial file")
    if not part.exists():
        return
    pos = 0
    with part.open("rb") as f:
        for size,expected in state["chunks"]:
            block=f.read(size)
            require(len(block)==size and hashlib.sha256(block).hexdigest()==expected,
                    "Partial chunk checksum mismatch. Preserved for inspection.")
            pos+=size
        require(pos==state["current_bytes"],"Inconsistent manifest offset")
        extra=f.read(CHUNK+1)
    if extra:
        require(len(extra)<=CHUNK,"Unknown partial file. Preserved for inspection.")
        with part.with_suffix(f".orphan-{time.time_ns()}").open("xb") as f:
            f.write(extra)
            f.flush()
            os.fsync(f.fileno())
        with part.open("r+b") as f:
            f.truncate(pos)


def execute(args):
    root=args.root.resolve()
    require(not root.is_relative_to(Path(__file__).resolve().parents[1]),"Use external storage")
    manifest=root/"download_manifest.json"
    stop=root/"STOP"
    if args.action=="status":
        states=json.loads(manifest.read_text()) if manifest.exists() else {}
        print(json.dumps({k:{x:y for x,y in v.items() if x!="chunks"} for k,v in states.items()},indent=2))
        return
    if args.action=="stop":
        if root.exists():
            stop.touch()
        return
    if args.action=="run":
        require(args.approved and args.plan,"Require approved resource plan")
    if args.action=="register":
        require(args.plan and args.file,"Require resource plan and local file")
    root.mkdir(parents=True,exist_ok=True)
    with lock(root):
        states=json.loads(manifest.read_text()) if manifest.exists() else {}
        if args.action=="verify":
            require(states,"No recorded resources")
            for key,s in states.items():
                require(s["status"]=="complete","Incomplete resource")
                print(key,validate(Path(s["final_path"]),s))
            return
        if args.action=="register":
            src=args.file
            require(src.is_file(),"Missing local source file")
            name=src.name
            require(re.fullmatch(r"[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*",name),"Invalid filename")
            plan=json.loads(args.plan.read_text(encoding="utf-8-sig"))
            matches=[e for e in plan["resources"] if e.get("filename")==name]
            require(len(matches)==1,"Filename not found in plan")
            entry=matches[0]
            size=src.stat().st_size
            require(size>0,"Empty source file")
            if entry.get("expected_bytes") is not None:
                require(size==entry["expected_bytes"],"Length mismatch")
            if "maximum_bytes" in entry and entry["maximum_bytes"] is not None:
                require(size<=entry["maximum_bytes"],"Resource exceeds approved size")
            part=root/"partial"/(name+".part")
            final=root/"completed"/name
            require(part.resolve().is_relative_to(root) and final.resolve().is_relative_to(root),"Unsafe output")
            fixed=dict(resource_id=name,dataset_version="ILSVRC2012 CLS-LOC",provider=entry["provider"],
                       filename=name,expected_bytes=int(size),sha256=entry.get("sha256"),
                       md5=entry.get("md5"),partial_path=str(part),final_path=str(final))
            require(fixed["expected_bytes"]>0 and (re.fullmatch("[a-f0-9]{64}",fixed["sha256"] or "")
                    or re.fullmatch("[a-f0-9]{32}",fixed["md5"] or "")),"Missing verified size or checksum")
            require(fixed["provider"] in ALLOWED | {"127.0.0.1"},"Unknown provider")
            actual_sha256=validate(src,fixed)
            if name in states:
                require(all(states[name].get(k)==v for k,v in fixed.items()),
                        "Resource plan changed. Preserve existing state.")
            for folder in ("partial","completed","logs"):
                (root/folder).mkdir(exist_ok=True)
            reuse_final=False
            if final.exists():
                try:
                    reuse_final=(validate(final,fixed)==actual_sha256)
                except (Unsafe,OSError,EOFError,tarfile.TarError,gzip.BadGzipFile):
                    reuse_final=False
            if not reuse_final:
                tmp=final.with_name(f".{name}.{os.getpid()}.{time.time_ns()}.part")
                try:
                    with src.open("rb") as rf,tmp.open("wb") as wf:
                        while buf:=rf.read(CHUNK):
                            wf.write(buf)
                        wf.flush()
                        os.fsync(wf.fileno())
                    require(validate(tmp,fixed)==actual_sha256,"Staged file verification mismatch")
                    os.replace(tmp,final)
                finally:
                    tmp.unlink(missing_ok=True)
            s=states.setdefault(name,dict(**fixed,current_bytes=int(size),chunks=[],validator=None,
                                          retry_count=0,last_error=None,verified_sha256=actual_sha256))
            s.update(current_bytes=int(size),status="complete",last_error=None,
                     verified_sha256=actual_sha256,updated=now(),acquisition_method="local_register")
            save(manifest,states)
            if args.move and src.resolve()!=final.resolve():
                src.unlink()
            print(name,"registered",actual_sha256)
            return
        stop.unlink(missing_ok=True)
        for folder in ("partial","completed","logs"):
            (root/folder).mkdir(exist_ok=True)
        plan=json.loads(args.plan.read_text(encoding="utf-8-sig"))
        for entry in plan["resources"]:
            if stop.exists():
                return
            name=entry["filename"]
            require(re.fullmatch(r"[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*",name),"Invalid filename")
            part=root/"partial"/(name+".part")
            final=root/"completed"/name
            require(part.resolve().is_relative_to(root) and final.resolve().is_relative_to(root),"Unsafe output")
            completed_local=(final.exists() and name in states and bool(states[name].get("expected_bytes"))
                             and states[name].get("status")=="complete")
            size = entry.get("expected_bytes") or states.get(name,{}).get("expected_bytes")
            if not size and not completed_local:
                url = os.environ.get(entry.get("url_env",""),"") or entry.get("url","")
                require(check_url(url)==entry["provider"],"Unexpected provider")
                request = urllib.request.Request(url,method="HEAD",headers={"Accept-Encoding":"identity"})
                for attempt in range(args.retries+1):
                    if stop.exists():
                        return
                    try:
                        with urllib.request.build_opener(Redirect()).open(request,timeout=30) as reply:
                            require(reply.status==200 and "text/html" not in reply.headers.get("Content-Type",""),
                                    "Check authorized archive URL")
                            size = int(reply.headers.get("Content-Length","0"))
                        break
                    except (OSError,http.client.HTTPException) as exc:
                        if isinstance(exc,urllib.error.HTTPError):
                            exc.close()
                            if exc.code not in (408,429,500,502,503,504):
                                raise Unsafe(f"HEAD HTTP {exc.code}. Check authorized URL.") from None
                        if attempt==args.retries:
                            raise
                        time.sleep(min(60,2**attempt))
                require(0 < size <= entry["maximum_bytes"],"Unverified or excessive download length")
            if "maximum_bytes" in entry:
                require(size <= entry["maximum_bytes"],"Resource exceeds approved size")
            fixed=dict(resource_id=name,dataset_version="ILSVRC2012 CLS-LOC",provider=entry["provider"],
                       filename=name,expected_bytes=int(size),sha256=entry.get("sha256"),
                       md5=entry.get("md5"),partial_path=str(part),final_path=str(final))
            require(fixed["expected_bytes"]>0 and (re.fullmatch("[a-f0-9]{64}",fixed["sha256"] or "")
                    or re.fullmatch("[a-f0-9]{32}",fixed["md5"] or "")), "Missing verified size or checksum")
            require(fixed["provider"] in ALLOWED | {"127.0.0.1"},"Unknown provider")
            if name not in states:
                require(not part.exists(),"Untracked partial preserved")
            s=states.setdefault(name,dict(**fixed,current_bytes=0,chunks=[],validator=None,retry_count=0,
                                          last_error=None,verified_sha256=None))
            require(all(s[k]==v for k,v in fixed.items()),"Resource plan changed. Preserve existing state.")
            def update(status,error=None):
                s.update(status=status,last_error=error,updated=now())
                save(manifest,states)
            try:
                if not final.exists():
                    update("checking")
                    require(not s.get("verified_sha256") or part.exists(),"Completed file missing")
                    reconcile(part,s)
                    if s["current_bytes"]<s["expected_bytes"]:
                        url=os.environ.get(entry.get("url_env",""),"") or entry.get("url","")
                        require(check_url(url)==s["provider"],"Unexpected provider")
                    attempts=0
                    while s["current_bytes"]<s["expected_bytes"]:
                        if stop.exists():
                            update("paused")
                            return
                        try:
                            fetch(url,part,s,update,stop,entry.get("allow_small_whole",False))
                        except (OSError,http.client.HTTPException) as exc:
                            if stop.exists():
                                update("paused")
                                return
                            attempts+=1
                            s["retry_count"]+=1
                            update("retry",type(exc).__name__)
                            if attempts>args.retries:
                                raise
                            for _ in range(min(60,2**(attempts-1))):
                                if stop.exists():
                                    break
                                time.sleep(1)
                    update("verifying")
                    s["verified_sha256"]=validate(part,s)
                    os.replace(part,final)
                else:
                    s["verified_sha256"]=validate(final,s)
                s["current_bytes"]=s["expected_bytes"]
                update("complete")
                print(name,"verified",s["verified_sha256"])
            except KeyboardInterrupt:
                update("paused")
                return
            except Exception as exc:
                update("blocked",str(exc) if isinstance(exc,Unsafe) else type(exc).__name__)
                raise


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["run","status","stop","verify","register"])
    parser.add_argument("--root",type=Path,default=DEFAULT)
    parser.add_argument("--plan",type=Path)
    parser.add_argument("--file",type=Path)
    parser.add_argument("--move",action="store_true")
    parser.add_argument("--approved",action="store_true")
    parser.add_argument("--retries",type=int,choices=range(0,9),default=4)
    try:
        execute(parser.parse_args())
    except Exception as error:
        sys.exit(str(error) if isinstance(error,Unsafe) else type(error).__name__)
