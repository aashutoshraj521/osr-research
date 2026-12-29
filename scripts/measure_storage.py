"""Capacity only. No network, new labels, benchmark scoring or model selection."""
import argparse
import csv
import json
import sqlite3
import sys
import tarfile
import tempfile
import threading
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from workspace import DATASET_ROOT, live_path, check_config_paths
from build import (
    build_methodology,
    git,
    initialize,
    methodology_digest,
    resolve_methodology,
    run,
)  # Imports vision/torch before pyarrow on Windows
from vision import expected_hashes, np, seed, sha
from storage import selective_extract_from_tar, write

import pyarrow.parquet as pq
import yaml


def sizes(root):
    file_sizes = []
    for p in root.rglob("*"):
        try:
            if p.is_file():
                file_sizes.append(p.stat().st_size)
        except FileNotFoundError:
            pass  # concurrent atomic replacement
    return sum(file_sizes), sum((n + 4095) // 4096 * 4096 for n in file_sizes)


def measure(
    config_path: Path = Path("configs/production.yaml"),
    output_path: Path | None = None,
    smoke_dir: Path | None = None,
):
    cfg = yaml.safe_load(live_path(config_path).read_text(encoding="utf-8"))
    check_config_paths(cfg)
    schema_version, preprocessing_version, filtering_strategy, expansion_strategy = resolve_methodology(cfg)
    methodology = build_methodology(schema_version, preprocessing_version, filtering_strategy, expansion_strategy)
    methodology_sha = methodology_digest(methodology)
    active_weights = expected_hashes(filtering_strategy)

    if output_path is None:
        if schema_version == "1.3.0" and filtering_strategy == "C0":
            output_path = Path("docs/storage/sample_v13_c0.json")
        elif schema_version == "1.3.0":
            output_path = Path("docs/storage/sample_v13.json")
        else:
            output_path = Path("docs/storage/sample_v12.json")

    repo_root = Path(__file__).resolve().parents[1]
    protected_samples = [
        (repo_root / "docs/storage/sample.json").resolve(),
        (repo_root / "docs/storage/sample_v12.json").resolve(),
        (repo_root / "docs/storage/sample_v13.json").resolve(),
    ]
    if output_path.resolve() in protected_samples:
        raise ValueError(f"Refusing to overwrite historical {output_path.resolve()}")

    parquet_compression = str(cfg.get("parquet_compression", "zstd"))
    base = live_path(cfg.get("destination") or DATASET_ROOT)
    default_smoke_name = (
        "smoke-v1.3-c0"
        if (schema_version == "1.3.0" and filtering_strategy == "C0")
        else ("smoke-v1.3" if schema_version == "1.3.0" else "smoke-v1.2")
    )
    smoke_root = live_path(smoke_dir) if smoke_dir is not None else (base / str(cfg.get("smoke_dir", default_smoke_name)))

    proof = json.loads((smoke_root / "passed.json").read_text(encoding="utf-8"))
    for k, digest in proof["source"].items():
        if sha(live_path(k)) != digest:
            raise ValueError("Run smoke on current code first")
    if not (smoke_root / "regression.json").exists():
        raise ValueError("Regression required")
    initialize()
    import timm

    classes = set((Path(timm.__file__).parent / "data/_info/imagenet_synsets.txt").read_text().split())
    with tarfile.open(cfg["validation_archive"], "r:") as t:
        images = {Path(m.name).stem for m in t if m.isfile() and m.name.endswith(".JPEG")}
    if images != {f"ILSVRC2012_val_{i:08d}" for i in range(1, 50001)}:
        raise ValueError("Validation inventory")
    xml_dir = Path(cfg["smoke_xml"])
    local = {p.stem: p for p in xml_dir.glob("*.xml")}
    population = []
    boxes = multi = 0
    seen = set()
    with tarfile.open(cfg["validation_xml_archive"]) as t:
        for member in t:
            if not member.isfile() or not member.name.endswith(".xml"):
                continue
            sid = Path(member.name).stem
            raw = t.extractfile(member).read()
            if sid in seen or sid not in images or (sid in local and local[sid].read_bytes() != raw):
                raise ValueError(sid)
            seen.add(sid)
            xml = ET.fromstring(raw)
            w, h = (int(xml.findtext("size/" + k)) for k in ("width", "height"))
            labels = {a.findtext("name") for a in xml.findall("object")}
            if len(labels) != 1:
                multi += 1
                continue
            label = labels.pop()
            if label not in classes or min(w, h) <= 0 or Path(xml.findtext("filename", sid)).stem != sid:
                continue
            areas = []
            for obj in xml.findall("object"):
                x, y, u, v = [int(obj.findtext("bndbox/" + k)) for k in ("xmin", "ymin", "xmax", "ymax")]
                if x < u and y < v:
                    areas.append((u - x) * (v - y))
            if areas:
                boxes += len(areas)
                population.append((len(areas), w * h, max(areas), sid, label))

    # A randomized systematic draw in ordered strata. No knowledge of model output at selection.
    run_tag = (
        "v1.3-c0"
        if (schema_version == "1.3.0" and filtering_strategy == "C0")
        else ("v1.3" if schema_version == "1.3.0" else "v1.2")
    )
    derived = seed("capacity", run=run_tag, stream="validation")
    rng = np.random.Generator(np.random.PCG64(derived))
    population.sort(key=lambda r: (min(r[0], 4), r[1] // 50000, r[2] // 10000, r[3]))
    n = 128
    selected = [population[int((i + offset) * len(population) / n)] for offset in [rng.random()] for i in range(n)]
    ids = [r[3] for r in selected]
    audit_name = f"capacity-{run_tag}"
    audit = base / audit_name
    audit.mkdir(parents=True, exist_ok=True)
    write(audit / "selection.json", json.dumps(dict(seed=derived, ids=ids), indent=2).encode())
    print("Local XML", len(local), "archived", len(seen), "single-label proxy", len(population), boxes, flush=True)
    with tempfile.TemporaryDirectory(dir=base, prefix="measure-") as temp:
        tmp = Path(temp)
        stage = tmp / "input"
        paths = selective_extract_from_tar(cfg["validation_archive"], ids, stage, nested=False)
        if set(paths) != set(ids):
            raise ValueError("Incomplete selective read")
        labels_path = tmp / "labels.csv"
        with labels_path.open("w", newline="") as f:
            out = csv.writer(f)
            out.writerow(["image_id", "wnid"])
            out.writerows((r[3], r[4]) for r in selected)
        xml_stage = tmp / "xml"
        selected_ids = set(ids)
        with tarfile.open(cfg["validation_xml_archive"]) as tf:
            for member in tf:
                sid = Path(member.name).stem
                if member.isfile() and sid in selected_ids and member.name.endswith(".xml"):
                    write(xml_stage / (sid + ".xml"), tf.extractfile(member).read())
        cfg.update(smoke_xml=str(xml_stage), smoke_images=str(stage), smoke_labels=str(labels_path), smoke_ids=ids)
        root = tmp / "sample"
        root.mkdir()
        a, b = root / "ImageNet-BBox", root / "ImageNet-Instance-Foreground"
        peak = [0, 0, 0]
        stop = threading.Event()

        def monitor():
            while not stop.wait(0.15):
                logical, allocated = sizes(tmp)
                peak[0] = max(peak[0], logical)
                peak[1] = max(peak[1], allocated)
                if (root / "state.sqlite").exists():
                    peak[2] = max(peak[2], (root / "state.sqlite").stat().st_size)

        db = sqlite3.connect(root / "state.sqlite")
        watcher = threading.Thread(target=monitor)
        watcher.start()
        try:
            run(
                cfg,
                True,
                root,
                a,
                b,
                db,
                dict(
                    smoke=True,
                    run_id=audit_name,
                    schema_version=schema_version,
                    preprocessing_version=preprocessing_version,
                    component_filtering_strategy=filtering_strategy,
                    boundary_expansion_strategy=expansion_strategy,
                    feature_extractor_architecture=methodology["feature_extractor_architecture"],
                    feature_extractor_checkpoint=methodology["feature_extractor_checkpoint"],
                    similarity_threshold=methodology["similarity_threshold"],
                    methodology=methodology,
                    methodology_sha256=methodology_sha,
                    parquet_compression=parquet_compression,
                    master_seed=42,
                    derived_seed=derived,
                    weights=active_weights,
                    git=git(".", "rev-parse", "HEAD"),
                ),
            )
        finally:
            stop.set()
            watcher.join()
            db.close()

        parquet = b / "annotations/metadata.parquet"
        with pq.ParquetFile(parquet) as pf:
            col = pf.schema.names.index("mask_packed")
            compressed = sum(pf.metadata.row_group(i).column(col).total_compressed_size for i in range(pf.num_row_groups))
            rows = pf.read().to_pylist()
        good = [r for r in rows if r["final_image_path"]]
        m = len(good)
        jpeg, xml, png = [sizes(path)[0] for path in (a / "images", a / "annotations", b / "images")]
        blobs = sum(len(r["mask_packed"]) for r in good)
        state = (root / "state.sqlite").stat().st_size
        logical, allocated = sizes(root)
        rest = logical - state - jpeg - xml - png - compressed

        def summary(values):
            return [round(float(x), 5) for x in np.percentile(values, [0, 25, 50, 75, 100])]

        is_v13 = schema_version == "1.3.0" or (good and good[0].get("canvas_size") is None)
        five_num = dict(
            source_pixels=summary([r[1] for r in selected]),
            largest_box_pixels=summary([r[2] for r in selected]),
            boxes_per_source=summary([r[0] for r in selected]),
        )
        if is_v13:
            five_num.update(
                stored_height=summary([int(r["stored_height"]) for r in good]),
                stored_width=summary([int(r["stored_width"]) for r in good]),
                tight_rect_pixels=summary([int(r["crop_h"]) * int(r["crop_w"]) for r in good]),
                occupancy=summary([int(r["foreground_pixel_count"]) / (int(r["crop_h"]) * int(r["crop_w"])) for r in good]),
                counterfactual_square_occupancy=summary(
                    [int(r["foreground_pixel_count"]) / (max(int(r["crop_h"]), int(r["crop_w"])) ** 2) for r in good]
                ),
            )
        else:
            five_num.update(
                canvas=summary([r["canvas_size"] for r in good]),
                occupancy=summary([r["foreground_pixel_count"] / r["canvas_size"] ** 2 for r in good]),
                tight_rect_occupancy=summary(
                    [int(r["foreground_pixel_count"]) / (int(r["crop_h"]) * int(r["crop_w"])) for r in good]
                ),
            )

        rates = dict(
            bytes_per_jpeg=jpeg / n,
            bytes_per_xml=xml / n,
            bytes_per_final_rgb_png=png / m,
            bytes_per_final_mask_row=compressed / m,
            bytes_per_mask_blob=blobs / m,
            linear_qc_per_source=rest / n,
            linear_qc_per_instance=0,
        )
        result = dict(
            schema_version=schema_version,
            preprocessing_version=preprocessing_version,
            component_filtering_strategy=filtering_strategy,
            boundary_expansion_strategy=expansion_strategy,
            zero_dinov2=(filtering_strategy == "C0"),
            storage_layout="native_tight_rect_v1" if is_v13 else "centered_square_v1.2",
            method="Systematic random start after sorting by count capped at four, source area bin 50000, largest box area bin 10000 and ID. Validation XML with one unique recognized WNID. Labels provisional.",
            master_seed=42,
            derived_seed=derived,
            rng="NumPy PCG64",
            operation="capacity",
            run=run_tag,
            stream="validation",
            selected_ids_sha256=sha(audit / "selection.json"),
            archive_images=len(images),
            local_xml=len(local),
            archive_xml=len(seen),
            multiple_or_no_label=multi,
            unmatched_local_xml=len(local.keys() - seen),
            annotation_proxy=dict(val_candidate_eligible_images=len(population), val_candidate_valid_boxes=boxes),
            sample_sources=n,
            sample_instances=m,
            commit=proof["git"],
            rates=rates,
            five_number_summary=five_num,
            bytes=dict(
                jpeg=jpeg,
                xml=xml,
                rgb=png,
                mask_column=compressed,
                uncompressed_masks=blobs,
                other=rest,
                sqlite=state,
                sqlite_observed_peak=peak[2],
                final_logical=logical,
                cluster_rounded=allocated,
                input_stage=sizes(stage)[0] + sizes(xml_stage)[0],
                observed_peak=max(peak[0], sizes(tmp)[0]),
                observed_peak_rounded=max(peak[1], sizes(tmp)[1]),
            ),
        )
        write(output_path, (json.dumps(result, indent=2) + "\n").encode("utf-8"))
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/production.yaml"))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--smoke-dir", type=Path, default=None)
    args = parser.parse_args()
    for value in vars(args).values():
        if isinstance(value, Path):
            live_path(value)
    measure(config_path=args.config, output_path=args.output, smoke_dir=args.smoke_dir)
