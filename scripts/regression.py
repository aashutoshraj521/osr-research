"""Compare seven v1.1 and v1.2 samples, including an isolated diagnostic replay."""
import argparse
import json
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from storage import load_final_sample, np, sha, write, decode
from PIL import Image
import pyarrow.parquet as pq
import yaml


def pixels(path):
    with Image.open(path) as im:
        return np.array(im)


def indexed(path):
    table = pq.read_table(path)
    rows = {r["instance_id"]: r for r in table.to_pylist()}
    if len(rows) != table.num_rows or len(rows) != 7:
        raise ValueError(path)
    return rows


def compare(config, *, read_only=False):
    cfg = yaml.safe_load(config.read_text())
    base = Path(cfg["destination"])
    legacy, current = [base/f"smoke-v1.{i}" for i in (1, 2)]
    old, new = [p/"ImageNet-Instance-Foreground" for p in (legacy, current)]
    proof = json.loads((current/"passed.json").read_text())
    a = indexed(old/"annotations/metadata.parquet")
    f = indexed(old/"annotations/final_image_manifest.parquet")
    b = indexed(new/"annotations/metadata.parquet")
    if a.keys() != b.keys() or f.keys() != b.keys():
        raise ValueError("Mismatched instance IDs")
    for iid, row in b.items():
        im, mask, _ = load_final_sample(new, iid)
        np.testing.assert_array_equal(im, pixels(old/f[iid]["image"]))
        np.testing.assert_array_equal(mask, pixels(old/f[iid]["mask"]))
        for key in a[iid].keys() & row.keys():
            if a[iid][key] != row[key]:
                raise ValueError((iid, key, a[iid][key], row[key]))
    if any((new/d).exists() for d in ("masks","foregrounds","components/embeddings")):
        raise ValueError("Unexpected intermediate directory")
    files = {p.relative_to(new).as_posix() for p in new.rglob("*.png")}
    if files != {r["final_image_path"] for r in b.values()} | {"reports/contact.png"}:
        raise ValueError(files)
    with sqlite3.connect((current/"state.sqlite").resolve().as_uri()+"?mode=ro", uri=True) as db:
        if db.execute("SELECT count(*),count(mask_packed) FROM instances").fetchone() != (7,0):
            raise ValueError("SQLite not compacted")
    iid = next(k for k,r in a.items() if r["connected_component_count"]>1)
    with tempfile.TemporaryDirectory(prefix="osr-check-") as tmp:
        subprocess.run([sys.executable,"src/build.py","--config",str(config),"--smoke",
                        "--diagnose-instance",iid,"--diagnose-out",tmp],check=True)
        diag = Path(tmp)/iid
        for name, prefix in (("raw","raw"),("component_filtered","filtered"),("boundary_expanded","expanded")):
            for directory, key in (("masks","mask"),("foregrounds","fg")):
                np.testing.assert_array_equal(pixels(diag/directory/(name+".png")),
                                              pixels(old/a[iid][prefix+"_"+key+"_path"]))
        with np.load(diag/"components/embeddings.npz") as x, np.load(old/a[iid]["component_embeddings_path"]) as y:
            if set(x.files)!=set(y.files):
                raise ValueError("Diagnostic IDs differ")
            for k in x.files:
                np.testing.assert_array_equal(x[k],y[k])
        np.testing.assert_array_equal(pixels(diag/"final_rgb.png"),pixels(old/f[iid]["image"]))
    def size(root):
        return sum(p.stat().st_size for p in root.rglob("*") if p.is_file() and p.name not in ("passed.json","regression.json"))
    before, after = size(legacy), size(current)
    result = dict(matched=len(b),run_id=proof["run_id"],commit=proof["git"],sources=5,
                  shared_fields=len(a[iid].keys() & b[iid].keys()),diagnostics_checked=1,
                  v11_bytes=before,v12_bytes=after,saved_bytes=before-after,
                  savings_percent=round(100*(1-after/before),2))
    if after >= before:
        raise ValueError("No storage reduction")
    payload = json.dumps(result,indent=2).encode()
    if not read_only:
        write(current/"regression.json",payload)
        write(Path("docs/storage/regression.json"),payload)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,default=Path("configs/production.yaml"))
    parser.add_argument("--read-only", action="store_true", help="Preserve the published regression reports")
    args = parser.parse_args()
    compare(args.config, read_only=args.read_only)
