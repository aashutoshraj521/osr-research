"""Offline candidate inventory. Finalize only once official images and mappings verify."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tarfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from storage import inventory_annotations, loadmat, write, sha
import yaml


def check(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f,"md5").hexdigest()!=expected:
            raise ValueError(f"Reference MD5 mismatch: {path}")
    return sha(path)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--finalize",action="store_true")
    args=parser.parse_args()
    cfg=yaml.safe_load(args.config.read_text())
    out=Path(cfg["destination"])/"inventory"
    if out.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("Keep inventory outside repository")
    dev=Path(cfg["devkit"])
    mat=dev/"meta.mat"
    truth=dev/"ILSVRC2012_validation_ground_truth.txt"
    archive=Path(cfg.get("devkit_archive",Path(cfg["download_root"])/"completed/ILSVRC2012_devkit_t12.tar.gz"))
    devkit_hash=check(archive,"fa75699e90414af021442c21a62c3abf")
    with tarfile.open(archive) as tf:
        for path in (mat,truth):
            matches=[m for m in tf if m.isfile() and Path(m.name).name==path.name]
            if len(matches)!=1 or tf.extractfile(matches[0]).read()!=path.read_bytes():
                raise ValueError(f"Unverified devkit file: {path.name}")
    synsets=loadmat(mat,squeeze_me=True,struct_as_record=False)["synsets"]
    labels={int(s.ILSVRC2012_ID):s.WNID for s in synsets if s.num_children==0}
    validation={f"ILSVRC2012_val_{n:08d}":labels[int(i)] for n,i in enumerate(truth.read_text().split(),1)}
    if set(labels)!=set(range(1,1001)) or len(set(labels.values()))!=1000 or len(validation)!=50000:
        raise ValueError("Incomplete devkit")
    hashes={mat.name:sha(mat),truth.name:sha(truth),"devkit_archive":devkit_hash}
    report={"sha256":hashes}
    for split in ("train","validation"):
        key=split+"_xml"
        path=Path(cfg[key])
        hashes[key]=check(path,"9271167e2176350e65cfe4e546f14b17" if split=="train" else "f4cd18b5ea29fe6bbea62ec9c20d80f0")
        r=inventory_annotations(path,set(labels.values()),split,validation if split=="validation" else None)
        report[key+"_count"]=r["total_xml_files"]
        prefix="val" if split=="validation" else split
        for field in ("candidate_eligible_images","candidate_valid_boxes"):
            report[prefix+"_"+field]=r[field]
        write(out/(split+".json"),json.dumps(r).encode())
    write(out/"candidates.json",json.dumps(report,indent=2).encode())
    print(report)
    if args.finalize:
        for key,md5 in [("validation_archive","29b22e2961454d5413ddabcf34fc5622"),
                        ("train_archive","1d675b47d978889d74fa0da5fadfb00e")]:
            hashes[key]=check(Path(cfg[key]),md5)
        write(out/"verified.json",json.dumps(report,indent=2).encode())


if __name__=="__main__":
    main()
