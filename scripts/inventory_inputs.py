"""Offline candidate inventory. Finalize only once official images and mappings verify."""
import argparse
import csv
import hashlib
import io
import json
import re
import sys
import tarfile
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from workspace import live_path, check_config_paths
from storage import _safe_member_filename, inventory_annotations, loadmat, sha, verify_validation_archive, write  # noqa: E402

OFFICIAL_DEVKIT_MD5 = "fa75699e90414af021442c21a62c3abf"
OFFICIAL_XML_MD5 = {
    "train": "9271167e2176350e65cfe4e546f14b17",
    "validation": "f4cd18b5ea29fe6bbea62ec9c20d80f0",
}
WNID_RE = re.compile(r"n\d{8}")


def check(path: Path, expected: str) -> str:
    with path.open("rb") as f:
        if hashlib.file_digest(f, "md5").hexdigest() != expected:
            raise ValueError(f"Reference MD5 mismatch: {path}")
    return sha(path)


def _validate_and_sync_devkit(
    archive: Path,
    mat: Path,
    truth: Path,
    expected_md5: str | None,
) -> str:
    if not archive.is_file():
        raise FileNotFoundError(f"Devkit archive not found: {archive}")
    devkit_hash = check(archive, expected_md5) if expected_md5 is not None else sha(archive)
    regular_members: list[tuple[str, tarfile.TarInfo]] = []
    with tarfile.open(archive, "r:*") as tf:
        for member in tf:
            clean = member.name.replace("\\", "/")
            if not clean or clean.startswith("/") or ":" in clean or ".." in Path(clean).parts:
                raise ValueError(f"Unsafe devkit tar member path: {member.name!r}")
            if member.isdir():
                continue
            if not member.isfile():
                raise ValueError(f"Unsafe devkit tar member type: {member.name!r}")
            _safe_member_filename(member.name)
            regular_members.append((clean, member))

        for path in (mat, truth):
            target_suffix = f"data/{path.name}"
            matches = [
                m
                for clean, m in regular_members
                if clean == target_suffix or clean.endswith("/" + target_suffix)
            ]
            if len(matches) != 1:
                raise ValueError(f"Missing or ambiguous devkit file: {target_suffix}")
            stream = tf.extractfile(matches[0])
            if stream is None:
                raise ValueError(f"Unable to read devkit member: {matches[0].name}")
            with stream:
                data = stream.read()
            if path.exists():
                if path.read_bytes() != data:
                    raise ValueError(f"Unverified devkit file: {path.name}")
            else:
                write(path, data)
    return devkit_hash


def _sanitize_aggregate(obj: object, home_str: str) -> object:
    if isinstance(obj, dict):
        return {
            k: _sanitize_aggregate(v, home_str)
            for k, v in obj.items()
            if k not in ("candidate_stems", "xml_source")
        }
    if isinstance(obj, list):
        return [_sanitize_aggregate(v, home_str) for v in obj]
    if isinstance(obj, str):
        sanitized = obj.replace(home_str, "<home>").replace(home_str.replace("\\", "/"), "<home>")
        sanitized = re.sub(r"[A-Za-z]:[/\\]Users[/\\][^/\\]+", "<user_home>", sanitized)
        return sanitized
    return obj


def _build_class_distribution_csv(
    labels: dict[int, str],
    train_res: dict,
    val_res: dict,
) -> bytes:
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow(["wnid", "ilsvrc2012_id", "train_images", "train_boxes", "val_images", "val_boxes"])
    train_img = train_res.get("candidate_wnid_counts", {})
    train_box = train_res.get("candidate_wnid_box_counts", {})
    val_img = val_res.get("candidate_wnid_counts", {})
    val_box = val_res.get("candidate_wnid_box_counts", {})
    for cid, wnid in sorted(labels.items(), key=lambda item: item[1]):
        writer.writerow([
            wnid,
            cid,
            int(train_img.get(wnid, 0)),
            int(train_box.get(wnid, 0)),
            int(val_img.get(wnid, 0)),
            int(val_box.get(wnid, 0)),
        ])
    return buf.getvalue().encode("utf8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--finalize", action="store_true")
    parser.add_argument("--aggregate-out", type=Path, default=None)
    parser.add_argument("--verify-validation-archive", type=Path, default=None)
    parser.add_argument("--expected-count", type=int, default=50000)
    parser.add_argument("--expected-bytes", type=int, default=6744924160)
    parser.add_argument("--expected-md5", type=str, default="29b22e2961454d5413ddabcf34fc5622")
    parser.add_argument("--expected-sha256", type=str, default=None)
    parser.add_argument("--allow-noncanonical-filename", action="store_true")
    args = parser.parse_args()
    for value in vars(args).values():
        if isinstance(value, Path):
            live_path(value)

    if args.verify_validation_archive is not None:
        try:
            summary = verify_validation_archive(
                args.verify_validation_archive,
                expected_bytes=args.expected_bytes,
                expected_md5=args.expected_md5 or None,
                expected_sha256=args.expected_sha256 or None,
                expected_count=args.expected_count,
                strict_filename=not args.allow_noncanonical_filename,
            )
        except (OSError, ValueError, tarfile.TarError) as exc:
            print(json.dumps({"error": str(exc)}), file=sys.stderr)
            sys.exit(1)
        print(json.dumps(summary, indent=2))
        return

    if args.config is None:
        parser.error("--config is required unless --verify-validation-archive is provided")

    cfg = yaml.safe_load(args.config.read_text(encoding="utf8"))
    repo_root = Path(__file__).resolve().parents[1]
    check_config_paths(cfg)
    out = live_path(cfg["inventory_dir"]) if cfg.get("inventory_dir") else live_path(cfg["destination"]) / "inventory"
    if out.resolve().is_relative_to(repo_root):
        raise ValueError("Keep inventory outside repository")

    dev = Path(cfg["devkit"])
    if dev.resolve().is_relative_to(repo_root):
        raise ValueError("Keep devkit outside repository")
    mat = dev / "meta.mat"
    truth = dev / "ILSVRC2012_validation_ground_truth.txt"

    archive: Path | None = None
    if cfg.get("devkit_archive"):
        archive = Path(cfg["devkit_archive"])
    elif cfg.get("download_root"):
        candidate = Path(cfg["download_root"]) / "completed" / "ILSVRC2012_devkit_t12.tar.gz"
        if candidate.is_file() or not (mat.is_file() and truth.is_file()):
            archive = candidate

    hashes: dict[str, str] = {}
    if archive is not None:
        expected_devkit_md5 = cfg["devkit_md5"] if "devkit_md5" in cfg else OFFICIAL_DEVKIT_MD5
        hashes["devkit_archive"] = _validate_and_sync_devkit(archive, mat, truth, expected_devkit_md5)
    elif not (mat.is_file() and truth.is_file()):
        raise FileNotFoundError(f"Missing devkit files under {dev} and no devkit_archive provided")

    synsets = loadmat(mat, squeeze_me=True, struct_as_record=False)["synsets"]
    labels = {int(s.ILSVRC2012_ID): str(s.WNID).strip() for s in synsets if int(s.num_children) == 0}
    if (
        set(labels) != set(range(1, 1001))
        or len(labels) != 1000
        or len(set(labels.values())) != 1000
        or any(not WNID_RE.fullmatch(w) for w in labels.values())
    ):
        raise ValueError("Incomplete or invalid devkit class mapping")

    gt_tokens = [line.strip() for line in truth.read_text(encoding="utf8").splitlines() if line.strip()]
    if len(gt_tokens) != 50000:
        raise ValueError(f"Incomplete validation ground truth: expected 50000 labels, got {len(gt_tokens)}")
    validation: dict[str, str] = {}
    for n, tok in enumerate(gt_tokens, 1):
        if not re.fullmatch(r"\d+", tok):
            raise ValueError(f"Invalid validation ground truth class ID at index {n}: {tok!r}")
        cid = int(tok)
        if cid not in labels:
            raise ValueError(f"Validation ground truth class ID out of range 1..1000 at index {n}: {cid}")
        validation[f"ILSVRC2012_val_{n:08d}"] = labels[cid]
    if list(validation.keys()) != [f"ILSVRC2012_val_{n:08d}" for n in range(1, 50001)]:
        raise ValueError("Validation ground truth key ordering mismatch")

    hashes[mat.name] = sha(mat)
    hashes[truth.name] = sha(truth)

    report: dict[str, object] = {
        "sha256": hashes,
        "official_class_count": len(labels),
        "validation_ground_truth_count": len(validation),
    }
    split_results: dict[str, dict] = {}
    wnid_set = set(labels.values())
    for split in ("train", "validation"):
        key = split + "_xml"
        path = Path(cfg[key])
        md5_key = key + "_md5"
        expected_md5 = cfg[md5_key] if md5_key in cfg else OFFICIAL_XML_MD5[split]
        if path.is_file():
            hashes[key] = check(path, expected_md5) if expected_md5 is not None else sha(path)
        expected_count = cfg.get(f"{split}_expected_xml")
        r = inventory_annotations(
            path,
            wnid_set,
            split,
            validation if split == "validation" else None,
            expected_count=expected_count,
        )
        split_results[split] = r
        report[key + "_count"] = r["total_xml_files"]
        prefix = "val" if split == "validation" else split
        for field in (
            "candidate_eligible_images",
            "candidate_excluded_images",
            "candidate_valid_boxes",
            "candidate_rejected_objects",
            "candidate_mismatched_label_objects",
            "candidate_invalid_box_objects",
            "exclusion_reasons",
        ):
            report[prefix + "_" + field] = r[field]
        report[prefix + "_represented_wnids"] = len(r["candidate_wnid_counts"])
        write(out / (split + ".json"), json.dumps(r).encode("utf8"))

    class_dist_bytes = _build_class_distribution_csv(labels, split_results["train"], split_results["validation"])
    write(out / "class_distribution.csv", class_dist_bytes)
    write(out / "candidates.json", json.dumps(report, indent=2).encode("utf8"))

    if args.aggregate_out is not None:
        agg_report = _sanitize_aggregate(report, str(Path.home()))
        write(args.aggregate_out / "candidates_summary.json", json.dumps(agg_report, indent=2).encode("utf8"))
        write(args.aggregate_out / "class_distribution.csv", class_dist_bytes)

    print(report)
    if args.finalize:
        for key, md5 in [
            ("validation_archive", "29b22e2961454d5413ddabcf34fc5622"),
            ("train_archive", "1d675b47d978889d74fa0da5fadfb00e"),
        ]:
            hashes[key] = check(Path(cfg[key]), md5)
        write(out / "verified.json", json.dumps(report, indent=2).encode("utf8"))


if __name__ == "__main__":
    main()
