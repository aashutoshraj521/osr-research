"""Run from repository root. One writer per destination."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from vision import Models, initialize, sha, HASH, torch
from storage import inventory, ingest, decode, write
from instance import extract, verify
import argparse
import sqlite3
import json
import time
import hashlib
import subprocess
import platform
import shutil
import traceback
import yaml
from pathlib import Path
from importlib import metadata


def git(folder, *args):
    return subprocess.check_output(["git","-C",str(folder),*args], text=True).strip()


def duplicate_index(db):
    # Five disjoint bands guarantee a shared band for any 64-bit pair at distance <=4.
    db.executescript("""
    DROP TABLE IF EXISTS bands;
    CREATE TABLE bands(k integer, id text, dh text, digest text, split text);
    CREATE INDEX lookup ON bands(k);
    CREATE TABLE IF NOT EXISTS pairs(a text,b text,d integer,exact integer,crossing integer);
    DELETE FROM pairs;
    """)
    for sid, blob in db.execute("SELECT id,data FROM sources ORDER BY id"):
        r = json.loads(blob)
        if r["error"]:
            continue
        h = int(r["dhash"],16)
        keys = [(i<<13) | ((h>>(13*i)) & 8191) for i in range(5)]
        for other, dh, digest, split in db.execute("SELECT DISTINCT id,dh,digest,split FROM bands WHERE k IN (?,?,?,?,?)",keys):
            d = (h ^ int(dh,16)).bit_count()
            if d <= 4:
                exact = digest == r["sha"]
                db.execute("INSERT INTO pairs VALUES(?,?,?,?,?)",(sid,other,d,exact,exact and split != r["split"]))
        db.executemany("INSERT INTO bands VALUES(?,?,?,?,?)",[(k,sid,r["dhash"],r["sha"],r["split"]) for k in keys])
    db.execute("DROP TABLE bands")
    db.commit()


def run(cfg, smoke, root, a, b, db, provenance):
    start = time.monotonic()
    classes, items = inventory(cfg, smoke)
    print("Inventory",len(items),flush=True)
    for folder in (a/"metadata", b/"annotations"):
        write(folder/"class_mapping.json",json.dumps(classes, sort_keys=True).encode())
    for i,item in enumerate(items,1):
        sid = item[0]
        old = db.execute("SELECT data FROM sources WHERE id=?", (sid,)).fetchone()
        if old:
            row = json.loads(old[0])
            if not row["error"]:
                for path, key, digest in [(item[3],"image","sha"),(item[4],"xml","xml_sha")]:
                    if sha(path) != row[digest]:
                        raise ValueError(f"Input changed {path}")
                    if not (a/row[key]).exists() or sha(a/row[key]) != row[digest]:
                        write(a/row[key],path.read_bytes())
            continue
        try:
            row = ingest(item, classes, a)
            db.execute("INSERT INTO sources VALUES(?,?)",(sid,json.dumps(row)))
        except Exception:
            db.execute("INSERT INTO errors VALUES(?,?)",(sid,traceback.format_exc()))
            db.commit()
            raise
        if i%1000 == 0:
            db.commit()
            print("Ingest",i,i/(time.monotonic()-start),"images/s",flush=True)
    db.commit()
    duplicate_index(db)
    models = None
    processed = reused = 0
    for i,(sid,blob) in enumerate(db.execute("SELECT id,data FROM sources ORDER BY id"),1):
        row = json.loads(blob)
        if row["error"]:
            continue
        pending = []
        for box in row["boxes"]:
            iid = box["instance_id"]
            old = db.execute("SELECT data FROM instances WHERE id=?", (iid,)).fetchone()
            if old:
                try:
                    verify(b,json.loads(old[0]))
                    reused += 1
                    continue
                except (OSError, ValueError):
                    db.execute("DELETE FROM instances WHERE id=?",(iid,))
            pending.append(box)
        if not pending:
            continue
        if models is None:
            models = Models(Path(cfg["repo"]).resolve(),Path(cfg["weights"]))
        try:
            rgb = decode((a/row["image"]).read_bytes())[0]
            models.encode(rgb)
        except Exception:
            db.execute("INSERT INTO errors VALUES(?,?)",(sid,traceback.format_exc()))
            db.commit()
            continue
        for box in pending:
            iid = box["instance_id"]
            try:
                rec = extract(models,b,rgb,row,box,classes)
                db.execute("INSERT INTO instances VALUES(?,?,?)",(iid,sid,json.dumps(rec,allow_nan=False)))
                processed += 1
            except Exception:
                traceback.print_exc()
                db.execute("INSERT INTO errors VALUES(?,?)",(iid,traceback.format_exc()))
            db.commit()
        if smoke or i%100 == 0:
            print(i,sid,processed,"new",reused,"reused",processed/(time.monotonic()-start),"objects/s",flush=True)
    print("Inferred",processed,"reused",reused,flush=True)
    from reports import audit
    audit(a,b,db,classes,provenance,start,len(items))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,default=Path("configs/production.yaml"))
    parser.add_argument("--smoke",action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    if cfg["reproducibility"]["master_seed"] != 42:
        raise ValueError("Master seed")
    initialize()
    base = Path(cfg["destination"]).resolve()
    if base.is_relative_to(Path.cwd()) or any(base.is_relative_to(Path(cfg[k]).resolve()) for k in
            ("train_images","validation_images","train_xml","validation_xml","weights","repo")):
        raise ValueError("Unsafe destination")
    smoke_root = base/"smoke-v1.1"
    root = smoke_root if args.smoke else base
    a,b = root/"ImageNet-BBox",root/"ImageNet-Instance-Foreground"
    repo = Path(cfg["repo"]).resolve()
    revision = git(repo,"rev-parse","HEAD")
    if revision != "e696978d60352dc9a26b12631cd91781502c6546" or git(repo,"status","--porcelain","-uno"):
        raise ValueError("HQ source mismatch")
    for name,digest in HASH.items():
        if sha(Path(cfg["weights"])/name) != digest:
            raise ValueError(name)
    provenance = dict(smoke=args.smoke,config_sha256=sha(args.config), git=git(".","rev-parse","HEAD"),
                      source={str(p):sha(p) for p in sorted(Path("src").glob("*.py"))},
                      hq_revision=revision,weights=HASH,python=platform.python_version(),
                      gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,
                      packages={d.name:d.version for d in metadata.distributions() if d.name},
                      master_seed=42, rng="Python MT19937, NumPy MT19937, torch CPU MT19937 / CUDA Philox",
                      derived_seeds=[],seed_v1="SHA256 compact UTF8 JSON [42,operation,source,instance,run,epoch,stream], first 32 bits unsigned big endian",
                      determinism="cuDNN deterministic, benchmark off, warn_only; see runtime log for kernel warnings",
                      decoder="Pillow EXIF transpose RGB",peer_gt="unavailable",root=str(root))
    signature = hashlib.sha256(json.dumps({k:v for k,v in provenance.items() if k!="git"},sort_keys=True).encode()).hexdigest()
    root.mkdir(parents=True,exist_ok=True)
    if not args.smoke:
        proof = json.loads((smoke_root/"passed.json").read_text())
        if any(proof[k]!=provenance[k] for k in ("source","config_sha256","weights","packages","hq_revision")):
            raise ValueError("Repeat smoke with current configuration")
        estimate = int(proof["bytes_per_source"]*1331167*1.25)
        print("Projected bytes with 25% allowance",estimate,"free",shutil.disk_usage(root).free)
        if not (root/"state.sqlite").exists() and shutil.disk_usage(root).free < estimate:
            raise OSError("Insufficient projected space")
    if not (root/"state.sqlite").exists() and (a.exists() or b.exists()):
        raise FileExistsError("Unmanaged dataset at destination")
    if args.smoke:
        (root/"passed.json").unlink(missing_ok=True)
    db = sqlite3.connect(root/"state.sqlite")
    db.executescript("""
    CREATE TABLE IF NOT EXISTS signature(value text);
    CREATE TABLE IF NOT EXISTS sources(id text primary key,data text);
    CREATE TABLE IF NOT EXISTS instances(id text primary key,sid text,data text);
    CREATE INDEX IF NOT EXISTS source_instances ON instances(sid);
    CREATE TABLE IF NOT EXISTS errors(id text,error text);
    """)
    if not db.execute("SELECT * FROM signature").fetchone():
        db.execute("INSERT INTO signature VALUES(?)",(signature,))
        db.commit()
    if db.execute("SELECT value FROM signature").fetchone()[0] != signature:
        raise ValueError("Run signature changed; use a fresh destination")
    write(b/"config.yaml",args.config.read_bytes())
    run(cfg,args.smoke,root,a,b,db,provenance)


if __name__ == "__main__":
    main()
