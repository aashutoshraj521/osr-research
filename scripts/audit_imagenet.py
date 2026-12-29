"""Read-only ImageNet CLS-LOC archive audit with external, resumable evidence."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import csv
import hashlib
import io
from itertools import combinations, islice
import json
from pathlib import Path, PurePosixPath
import re
import sqlite3
import sys
import tarfile
import time
import xml.etree.ElementTree as ET

from PIL import __version__ as pillow_version

from download_imagenet import digests, lock, save
from download_torrent import verified_bytes_from_bitmask

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from workspace import live_path
from source_geometry import decode_evidence, project  # noqa: E402

TRAIN = "ILSVRC2012_img_train.tar"
VAL = "ILSVRC2012_img_val.tar"
DEVKIT = "ILSVRC2012_devkit_t12.tar.gz"
TRAIN_XML = "ILSVRC2012_bbox_train_v2.tar.gz"
VAL_XML = "ILSVRC2012_bbox_val_v3.tgz"
EXPECTED = {
    TRAIN: (147897477120, "1d675b47d978889d74fa0da5fadfb00e"),
    VAL: (6744924160, "29b22e2961454d5413ddabcf34fc5622"),
    DEVKIT: (2568145, "fa75699e90414af021442c21a62c3abf"),
    TRAIN_XML: (20861852, "9271167e2176350e65cfe4e546f14b17"),
    VAL_XML: (2221290, "f4cd18b5ea29fe6bbea62ec9c20d80f0"),
}
EXPECTED_IMAGES = {"train": 1281167, "validation": 50000}
EXPECTED_XML = {"train": 544546, "validation": 50000}
TRAIN_STEM = re.compile(r"(n[0-9]{8})_[0-9]+")
VAL_STEM = re.compile(r"ILSVRC2012_val_([0-9]{8})")
TRAIN_INFO_HASH = "a306397ccf9c2ead27155983c254227c0fd938e2"
IO_ERRORS = (OSError, ValueError, tarfile.TarError)
IMAGE_ERRORS = (OSError, ValueError, SyntaxError, TypeError, OverflowError)


def identity(path):
    stat = path.stat()
    return [str(path.resolve()), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def unchanged(path, fingerprint):
    if identity(path) != fingerprint:
        raise ValueError(f"Source changed while verifying {path.name}. Rerun with the current snapshot.")


def artifact(path, name, output):
    expected_bytes, md5 = EXPECTED[name]
    result = {"expected_bytes": expected_bytes, "expected_md5": md5, "present": path.is_file()}
    if not path.is_file():
        return result
    fingerprint = identity(path)
    receipt_path = output / (name + ".hash.json")
    receipt = read_json(receipt_path) if receipt_path.is_file() else {}
    if receipt.get("identity") != fingerprint:
        print(f"Hashing {name} ({fingerprint[3]:,} B)", flush=True)
        sha256, actual_md5 = digests(path)
        unchanged(path, fingerprint)
        receipt = {"identity": fingerprint, "md5": actual_md5, "sha256": sha256}
        save(receipt_path, receipt)
    return result | {
        "actual_bytes": fingerprint[3], "actual_md5": receipt["md5"],
        "local_sha256": receipt["sha256"],
        "reference_match": (fingerprint[3], receipt["md5"]) == (expected_bytes, md5),
    }


def tar_path(name):
    path = PurePosixPath(name.replace("\\", "/"))
    if path.is_absolute() or not path.name or ".." in path.parts or ":" in name:
        raise ValueError(f"Unsafe tar path {name!r}")
    return path


def load_information(archive, extracted):
    from scipy.io import loadmat

    members = {}
    count = 0
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            count += 1
            name = tar_path(member.name)
            if member.isdir():
                continue
            if not member.isfile() or name in members:
                raise ValueError(f"Unsafe or duplicate devkit member: {name}")
            members[name] = tar.extractfile(member).read()
    files = {}
    parsed = {}
    for name in ("meta.mat", "ILSVRC2012_validation_ground_truth.txt"):
        data, = (value for path, value in members.items() if path.parts[-2:] == ("data", name))
        parsed[name] = data
        path = extracted / name
        files[name] = {
            "bytes": len(data), "local_sha256": hashlib.sha256(data).hexdigest(),
            "extracted_copy_matches": path.is_file() and path.read_bytes() == data,
        }
    synsets = loadmat(io.BytesIO(parsed["meta.mat"]), squeeze_me=True, struct_as_record=False)["synsets"]
    leaves = [(int(s.ILSVRC2012_ID), str(s.WNID).strip()) for s in synsets if int(s.num_children) == 0]
    classes = dict(leaves)
    if (
        len(leaves) != 1000 or set(classes) != set(range(1, 1001))
        or len(set(classes.values())) != 1000 or any(not re.fullmatch(r"n[0-9]{8}", w) for w in classes.values())
    ):
        raise ValueError("Devkit leaf class IDs or WNIDs are invalid")
    labels = [classes[int(row)] for row in parsed["ILSVRC2012_validation_ground_truth.txt"].splitlines()]
    if len(labels) != EXPECTED_IMAGES["validation"] or set(Counter(labels).values()) != {50}:
        raise ValueError("Expected exactly 50 ordered validation labels per WNID")
    return classes, labels, {"members": count, "class_count": len(classes), "label_count": len(labels), "files": files}


def partial_snapshot(root, path):
    state = read_json(root / "partial" / (TRAIN + ".torrent_state.json"))
    mask = state["bitmask"]
    prefix = len(mask) - len(mask.lstrip("1"))
    verified = verified_bytes_from_bitmask(mask, state["piece_length"], state["expected_bytes"])
    if (
        state["filename"] != TRAIN or state["info_hash"] != TRAIN_INFO_HASH
        or state["expected_bytes"] != EXPECTED[TRAIN][0] or state["piece_length"] != 2097152
        or state["total_pieces"] != 70524 or len(mask) != state["total_pieces"]
        or mask != "1" * prefix + "0" * (len(mask) - prefix)
        or verified != state["current_bytes"] or prefix != state["verified_pieces"]
        or verified > path.stat().st_size
    ):
        raise ValueError("Training partial lacks an internally consistent contiguous torrent checkpoint")
    return verified


def member_end(member):
    return member.offset_data + ((member.size + 511) // 512) * 512


def check_tar_end(tar, handle, limit):
    handle.seek(tar.offset)
    if tar.offset + 1024 > limit or handle.read(1024) != bytes(1024):
        raise ValueError(f"Missing two zero tar end-of-archive blocks at byte {tar.offset}")


def image_units(archive, split, class_set, labels, limit, partial):
    units, issues, seen = [], [], set()
    batch = []
    with archive.open("rb") as handle, tarfile.open(fileobj=handle, mode="r:") as tar:
        for member in tar:
            tar.members.clear()
            if member_end(member) > limit:
                if partial:
                    return units, issues, {"first_incomplete_member": member.name, "offset": member.offset}
                raise ValueError(f"Truncated member {member.name}")
            name = tar_path(member.name)
            if member.isdir():
                continue
            match = VAL_STEM.fullmatch(name.stem)
            if split == "train":
                valid = name.suffix == ".tar" and name.stem in class_set
            else:
                valid = name.suffix == ".JPEG" and match and 1 <= int(match[1]) <= len(labels)
            if len(name.parts) != 1 or not member.isfile() or not valid:
                issues.append([member.name, "UNEXPECTED_MEMBER"])
            elif name.stem in seen:
                issues.append([member.name, "DUPLICATE_MEMBER"])
            else:
                seen.add(name.stem)
                if split == "train":
                    units.append((name.stem, (member.offset_data, member_end(member)), ()))
                else:
                    batch.append((name.stem, labels[int(match[1]) - 1], member.offset_data, member.size))
                    if len(batch) == 1000:
                        units.append((str(len(units)), None, tuple(batch)))
                        batch.clear()
            if partial and member_end(member) + 512 > limit:
                return units, issues, {"first_incomplete_member": None, "offset": member_end(member)}
        if not partial:
            check_tar_end(tar, handle, limit)
    if batch:
        units.append((str(len(units)), None, tuple(batch)))
    return units, issues, None


def inspect_images(job):
    archive, unit = job
    key, span, batch = unit
    counts, issues, seen, records = Counter(), [], set(), []
    with archive.open("rb") as handle:
        def inspect(stem, wnid, offset, size):
            counts["discovered"] += 1
            if stem in seen:
                issues.append([stem + ".JPEG", "DUPLICATE_FILENAME"])
                counts["duplicate_filenames"] += 1
                return
            seen.add(stem)
            try:
                handle.seek(offset)
                data = handle.read(size)
                if len(data) != size:
                    raise OSError("Short image member")
                rgb, (width, height), orientation, image_format, warnings = decode_evidence(data)
                if min(width, height, *rgb.shape[:2]) <= 0 or rgb.shape[2:] != (3,):
                    raise ValueError("Invalid RGB image dimensions")
                records.append((stem, wnid, width, height, int(orientation)))
                counts["decoded"] += 1
                counts["format_" + image_format] += 1
                if image_format != "JPEG":
                    issues.append([stem + ".JPEG", "NON_JPEG_FORMAT", image_format])
                if warnings:
                    counts["decoder_warning_images"] += 1
                    issues.append([stem + ".JPEG", "DECODER_WARNING", *warnings])
            except IMAGE_ERRORS as exc:
                records.append((stem, wnid, None, None, None))
                counts["decode_failures"] += 1
                issues.append([stem + ".JPEG", "DECODE_ERROR", f"{type(exc).__name__}: {exc}"])

        if span is None:
            for stem, wnid, offset, size in batch:
                inspect(stem, wnid, offset, size)
        else:
            start, end = span
            try:
                handle.seek(start)
                with tarfile.open(fileobj=handle, mode="r:") as tar:
                    for member in tar:
                        tar.members.clear()
                        if member_end(member) > end:
                            raise ValueError(f"Nested member exceeds its class boundary: {member.name}")
                        name = tar_path(member.name)
                        if member.isdir():
                            continue
                        match = TRAIN_STEM.fullmatch(name.stem)
                        if (not member.isfile() or len(name.parts) != 1 or name.suffix != ".JPEG"
                                or not match or match[1] != key):
                            counts["unexpected_files"] += 1
                            issues.append([member.name, "UNEXPECTED_IMAGE_MEMBER"])
                            continue
                        inspect(name.stem, key, member.offset_data, member.size)
                    check_tar_end(tar, handle, end)
                counts["readable_class_archives"] = 1
            except IO_ERRORS as exc:
                counts["unreadable_class_archives"] = 1
                issues.append([key + ".tar", "TAR_ERROR", f"{type(exc).__name__}: {exc}"])
    return key, counts, issues, records


def audit_images(db, archive, split, classes, labels, limit, partial, workers):
    units, outer_issues, boundary = image_units(archive, split, classes, labels, limit, partial)
    finished = {row[0] for row in db.execute("SELECT unit FROM units")}
    remaining = iter(unit for unit in units if unit[0] not in finished)
    done = len(finished)
    print(f"{split}: {done:,}/{len(units):,} units verified in checkpoint", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while jobs := list(islice(remaining, 2 * workers)):
            for key, counts, issues, records in pool.map(inspect_images, ((archive, unit) for unit in jobs)):
                with db:
                    db.executemany("INSERT INTO images VALUES (?, ?, ?, ?, ?)", records)
                    db.execute("INSERT INTO units VALUES (?, ?, ?)", (key, json.dumps(counts), json.dumps(issues)))
                done += 1
            if done == len(units) or done // 20 != (done - len(jobs)) // 20:
                print(f"{split}: {done:,}/{len(units):,} units verified", flush=True)
    total = Counter()
    issues = list(outer_issues)
    for counts, detail in db.execute("SELECT counts, issues FROM units"):
        total.update(json.loads(counts))
        issues.extend(json.loads(detail))
    by_class = {wnid: [seen, decoded] for wnid, seen, decoded in db.execute(
        "SELECT wnid, count(*), count(width) FROM images GROUP BY wnid"
    )}
    missing = []
    if split == "validation":
        seen = {r[0] for r in db.execute("SELECT stem FROM images")}
        missing = [f"ILSVRC2012_val_{n:08d}.JPEG" for n in range(1, len(labels) + 1)
                   if f"ILSVRC2012_val_{n:08d}" not in seen]
    return {
        "partial": partial, "boundary": boundary, "units": len(units), "counts": total,
        "class_counts": by_class, "issues": issues, "missing_validation_names": missing,
        "unobserved_train_classes": sorted(classes - {u[0] for u in units}) if split == "train" else [],
    }


def overlap(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def audit_annotations(path, split, class_set, labels, db, image_scope, output):
    receipt_path = output / (split + "-annotations.json")
    identity_key = [identity(path), image_scope, signature()]
    if receipt_path.exists():
        receipt = read_json(receipt_path)
        if receipt["identity"] == identity_key:
            return receipt["result"]
    total, by_class, failures = Counter(), {}, []
    seen = set()
    with tarfile.open(path, "r:gz") as tar:
        for member in tar:
            tar.members.clear()
            name = tar_path(member.name)
            if member.isdir():
                continue
            if not member.isfile() or name.suffix != ".xml":
                failures.append([member.name, "UNEXPECTED_XML_ARCHIVE_MEMBER"])
                total["unexpected_members"] += 1
                continue
            stem = name.stem
            total["annotation_files"] += 1
            try:
                if stem in seen:
                    raise ValueError("DUPLICATE_XML_STEM")
                seen.add(stem)
                if split == "train":
                    match = TRAIN_STEM.fullmatch(stem)
                    wnid = match[1] if match else None
                    if wnid not in class_set or len(name.parts) < 2 or name.parent.name != wnid:
                        raise ValueError("INVALID_TRAIN_XML_WNID_OR_PATH")
                else:
                    match = VAL_STEM.fullmatch(stem)
                    if not match or not 1 <= int(match[1]) <= len(labels):
                        raise ValueError("INVALID_VALIDATION_XML_ID")
                    wnid = labels[int(match[1]) - 1]
                root = ET.fromstring(tar.extractfile(member).read())
                if root.tag != "annotation":
                    raise ValueError("INVALID_XML_ROOT")
                if PurePosixPath(root.findtext("filename", "").strip()).stem != stem:
                    raise ValueError("XML_ID_MISMATCH")
                dims = tuple(int(root.findtext("size/" + k, "")) for k in ("width", "height"))
                if min(dims) <= 0:
                    raise ValueError("INVALID_XML_DIMENSIONS")
            except (ET.ParseError, ValueError) as exc:
                total["invalid_annotations"] += 1
                failures.append([member.name, str(exc)])
                continue
            per_class = by_class.setdefault(wnid, Counter())
            per_class["annotations"] += 1
            total["structurally_valid_annotations"] += 1
            image = db.execute("SELECT width, height, orientation FROM images WHERE stem = ?", (stem,)).fetchone()
            findings = []
            if image is None:
                code = "orphaned_annotations" if image_scope and (
                    not image_scope["partial"] or wnid in image_scope["scanned_classes"]
                ) else "unverified_image_joins"
                total[code] += 1
                if code == "orphaned_annotations":
                    failures.append([stem, code])
            elif image[0] is None:
                total["unreadable_associated_images"] += 1
            else:
                total["checked_image_joins"] += 1
                if dims != image[:2]:
                    total["dimension_mismatches"] += 1
                    findings.append(["XML_IMAGE_DIMENSION_MISMATCH", dims, image[:2]])
            strict_boxes, candidates, projected = [], 0, 0
            for index, obj in enumerate(root.findall("object")):
                total["objects"] += 1
                object_wnid = obj.findtext("name")
                try:
                    if object_wnid not in class_set:
                        raise ValueError("INVALID_OBJECT_WNID")
                    if object_wnid != wnid:
                        raise ValueError("TARGET_MISMATCH")
                    box = [int(obj.findtext("bndbox/" + k, "")) for k in ("xmin", "ymin", "xmax", "ymax")]
                    if box[2] <= box[0] or box[3] <= box[1]:
                        raise ValueError("NONPOSITIVE_BOX")
                except ValueError as exc:
                    total["invalid_candidate_boxes"] += 1
                    findings.append([index, str(exc), object_wnid])
                    continue
                candidates += 1
                within = 0 <= box[0] < box[2] <= dims[0] and 0 <= box[1] < box[3] <= dims[1]
                if not within:
                    total["out_of_xml_bounds_boxes"] += 1
                    findings.append([index, "OUT_OF_XML_BOUNDS", box, dims])
                if image is not None and image[0] is not None:
                    try:
                        # Dry-run the frozen projection. Archive bytes and raw coordinates are preserved.
                        corrected = project(box, image[:2], dims, image[2])
                    except ValueError as exc:
                        total["invalid_projected_boxes"] += 1
                        findings.append([index, str(exc), box, dims, image])
                    else:
                        projected += 1
                        if within:
                            strict_boxes.append(corrected)
            if candidates:
                total["candidate_images"] += 1
                total["candidate_boxes"] += candidates
                total["candidate_multi_box_images" if candidates > 1 else "candidate_one_box_images"] += 1
                per_class["candidate_images"] += 1
                per_class["candidate_boxes"] += candidates
            else:
                total["annotations_without_target_box"] += 1
            if projected:
                total["policy_eligible_images"] += 1
                total["policy_eligible_boxes"] += projected
                total["policy_multi_box_images" if projected > 1 else "policy_one_box_images"] += 1
                per_class["policy_eligible_images"] += 1
                per_class["policy_eligible_boxes"] += projected
            if strict_boxes:
                total["in_bounds_eligible_boxes"] += len(strict_boxes)
                if any(overlap(a, b) for a, b in combinations(strict_boxes, 2)):
                    total["images_with_overlapping_boxes"] += 1
            if findings:
                failures.append([stem, findings])
            if total["annotation_files"] % 100000 == 0:
                print(f"{split}: {total['annotation_files']:,} XMLs inspected", flush=True)
    image_stems = sum(1 for (stem,) in db.execute("SELECT stem FROM images") if stem not in seen)
    result = {
        "counts": total, "by_class": by_class, "issues": failures,
        "images_without_xml_in_scanned_scope": image_stems,
    }
    unchanged(path, identity_key[0])
    save(receipt_path, {"identity": identity_key, "result": result})
    return result


def signature():
    return hashlib.sha256(
        Path(__file__).read_bytes() + (REPO / "src/source_geometry.py").read_bytes()
        + repr((sys.version, pillow_version)).encode()
    ).hexdigest()


def open_checkpoint(output, split, snapshot):
    key = hashlib.sha256(json.dumps(snapshot, sort_keys=True).encode()).hexdigest()[:24]
    path = output / f"{split}-{key}.sqlite"
    db = sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS units (unit TEXT PRIMARY KEY, counts TEXT, issues TEXT);
        CREATE TABLE IF NOT EXISTS images (
            stem TEXT PRIMARY KEY, wnid TEXT, width INTEGER, height INTEGER, orientation INTEGER
        );
    """)
    return db


def write_class_counts(path, classes, results):
    columns = ("annotations", "candidate_images", "candidate_boxes", "policy_eligible_images", "policy_eligible_boxes")
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["wnid", "ilsvrc2012_id", *(
            f"{split}_{field}" for split in ("train", "validation")
            for field in ("images_observed", "images_decoded", *columns)
        )])
        for cid, wnid in sorted(classes.items(), key=lambda row: row[1]):
            row = [wnid, cid]
            for split in ("train", "validation"):
                images = results[split].get("images")
                annotations = results[split].get("annotations")
                row.extend(images["class_counts"].get(wnid, ("", "")) if images else ("", ""))
                stats = annotations["by_class"].get(wnid, {}) if annotations else {}
                row.extend(
                    stats.get(column, 0) if annotations and (
                        not column.startswith("policy_") or images and (
                            not images["partial"] or wnid not in images["unobserved_train_classes"]
                        )
                    ) else "" for column in columns
                )
            writer.writerow(row)
    tmp.replace(path)


def run(args):
    started = time.monotonic()
    root = live_path(args.download_root)
    completed = root / "completed"
    output = live_path(args.output)
    with lock(output):
        archives = {name: completed / name for name in EXPECTED}
        if args.validation_xml:
            archives[VAL_XML] = args.validation_xml
        for name in (DEVKIT, VAL, VAL_XML, TRAIN_XML, TRAIN):
            if name == DEVKIT or name in (
                (VAL, VAL_XML) if args.split == "validation" else
                (TRAIN, TRAIN_XML) if args.split == "train" else EXPECTED
            ):
                print(f"{name}: auditing availability", flush=True)
        dev = artifact(archives[DEVKIT], DEVKIT, output)
        if not dev.get("reference_match"):
            raise ValueError("A reference-matched CLS-LOC devkit is required for class and label reconciliation")
        classes, labels, details = load_information(archives[DEVKIT], root.parent / "devkit/data")
        class_set = set(classes.values())
        results = {"train": {}, "validation": {}}
        for split, image_name, xml_name in (("validation", VAL, VAL_XML), ("train", TRAIN, TRAIN_XML)):
            if args.split != "both" and args.split != split:
                continue
            print(f"{split}: start", flush=True)
            summary = results[split]
            archive = archives[image_name]
            summary["image_artifact"] = artifact(archive, image_name, output)
            summary["xml_artifact"] = artifact(archives[xml_name], xml_name, output)
            partial = False
            limit = None
            if archive.is_file():
                limit = archive.stat().st_size
            elif split == "train" and args.audit_partial:
                archive = root / "partial" / (TRAIN + ".torrent.part")
                if archive.is_file():
                    limit = partial_snapshot(root, archive)
                    partial = True
            snapshot = [split, identity(archive) if limit else None, limit, partial, dev["local_sha256"], signature()]
            scope = None
            with closing(open_checkpoint(output, split, snapshot)) as db:
                if limit:
                    images = audit_images(db, archive, split, class_set, labels, limit, partial, args.workers)
                    unchanged(archive, snapshot[1])
                    if partial and limit != partial_snapshot(root, archive):
                        raise ValueError("Training partial checkpoint changed during the audit")
                    summary["images"] = images
                    scope = {
                        "snapshot": snapshot, "partial": partial,
                        "scanned_classes": sorted(class_set - set(images["unobserved_train_classes"])),
                    }
                    save(output / (split + "-images.json"), summary)
                if summary["xml_artifact"]["present"]:
                    summary["annotations"] = audit_annotations(
                        archives[xml_name], split, class_set, labels, db, scope, output,
                    )
            save(output / (split + "-summary.json"), summary)
        for split in results:
            if not results[split] and (output / (split + "-summary.json")).is_file():
                results[split] = read_json(output / (split + "-summary.json"))
        write_class_counts(output / "class-coverage.csv", classes, results)
        save(output / "summary.json", {
            "devkit": dev | details, "splits": results, "runtime_seconds": round(time.monotonic() - started, 2),
            "expected_images": EXPECTED_IMAGES, "expected_xml": EXPECTED_XML,
        })
        print(f"Saved audit evidence in {output} ({time.monotonic() - started:.1f}s)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-root", type=Path, default=Path("C:/OSR-Training/acquisition/downloads"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-xml", type=Path, help="Optional authorized local validation XML archive")
    parser.add_argument("--split", choices=("train", "validation", "both"), default="both")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--audit-partial", action="store_true", help="Inspect whole class tars within the saved prefix")
    args = parser.parse_args()
    for value in vars(args).values():
        if isinstance(value, Path):
            live_path(value)
    output = live_path(args.output)
    root = live_path(args.download_root)
    if output.is_relative_to(REPO) or output.is_relative_to(root) or root.is_relative_to(output):
        parser.error("Keep audit evidence outside Git and the managed download tree")
    if not 1 <= args.workers <= 16:
        parser.error("--workers must be between 1 and 16")
    output.mkdir(parents=True, exist_ok=True)
    run(args)


if __name__ == "__main__":
    main()
