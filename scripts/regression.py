"""Compare smoke cohorts across v1.1 / v1.2 (square), v1.3 C2, and v1.3 C0 (native tight rectangular), including method-aware diagnostic replay."""
import argparse
import json
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch  # noqa: F401 — import torch before numpy/pyarrow on Windows
from workspace import build_destination, check_config_paths, live_path
from build import build_methodology, methodology_digest, resolve_methodology
from instance import diagnose_instance
from storage import decode, load_final_sample, np, unpack_mask, write
from vision import Models, expected_hashes, expand, initialize, sha
from PIL import Image
import pyarrow.parquet as pq
import yaml

INVARIANT_FIELDS_V13 = (
    "crop_bbox_xyxy",
    "crop_x0",
    "crop_y0",
    "crop_w",
    "crop_h",
    "orig_width",
    "orig_height",
    "foreground_pixel_count",
    "raw_mask_area_px",
    "component_filtered_mask_area_px",
    "expanded_mask_area_px",
    "accepted_component_ids",
    "rejected_component_ids",
    "component_similarity_scores",
    "boundary_expansion_radius_px",
    "source_image_id",
    "wnid",
    "class_id",
    "class_name",
    "qc_status",
    "disposition",
)

NULL_SQUARE_FIELDS_V13 = (
    "canvas_size",
    "pad_top",
    "pad_bottom",
    "pad_left",
    "pad_right",
    "dx",
    "dy",
)


def pixels(path):
    with Image.open(path) as im:
        return np.array(im)


def indexed(path):
    table = pq.read_table(path)
    rows = {r["instance_id"]: r for r in table.to_pylist()}
    if len(rows) != table.num_rows or len(rows) != 7:
        raise ValueError(path)
    return rows


def _dir_size(root: Path) -> int:
    return sum(
        p.stat().st_size
        for p in root.rglob("*")
        if p.is_file() and p.name not in ("passed.json", "regression.json")
    )


def _png_bytes(fg_root: Path, rows: dict) -> int:
    return sum((fg_root / r["final_image_path"]).stat().st_size for r in rows.values() if r.get("final_image_path"))


def _normalize_val(val):
    if isinstance(val, list) and val and isinstance(val[0], tuple) and len(val[0]) == 2:
        return dict(val)
    return val


def _resolve_default_baseline(base: Path, smoke_dir_name: str, *, prefer_v13_c2: bool = False) -> Path:
    candidates = []
    if prefer_v13_c2:
        candidates.append(base / "smoke-v1.3")
    candidates.extend([
        Path("C:/OSR-Training/acquisition/smoke-v1.2"),
        Path("C:/OSR-Training/acquisition/smoke-v1.1"),
        base / "smoke-v1.2",
        base / "smoke-v1.1",
    ])
    for cand in candidates:
        if cand.resolve() != (base / smoke_dir_name).resolve() and (cand / "ImageNet-Instance-Foreground/annotations/metadata.parquet").is_file():
            return cand
    return base / "smoke-v1.2"


def _find_v11_root(base: Path, baseline: Path) -> Path | None:
    for cand in (baseline, Path("C:/OSR-Training/acquisition/smoke-v1.1"), base / "smoke-v1.1"):
        if (cand / "ImageNet-Instance-Foreground/annotations/final_image_manifest.parquet").is_file():
            return cand
    return None


def _baseline_value_for_field(row: dict, key: str, is_v11: bool):
    if not is_v11 or key in row:
        return row.get(key)
    if key == "crop_x0":
        return int(row["crop_bbox_xyxy"][0])
    if key == "crop_y0":
        return int(row["crop_bbox_xyxy"][1])
    if key == "crop_w":
        return int(row["crop_width"])
    if key == "crop_h":
        return int(row["crop_height"])
    if key == "foreground_pixel_count":
        return int(row["expanded_mask_area_px"])
    return None


def _compare_v12(cfg, config: Path, *, baseline: Path | None, read_only: bool):
    check_config_paths(cfg)
    base = build_destination(cfg)
    legacy = baseline if baseline is not None else (base / "smoke-v1.1")
    current = base / str(cfg.get("smoke_dir", "smoke-v1.2"))
    old, new = [p / "ImageNet-Instance-Foreground" for p in (legacy, current)]
    proof = json.loads((current / "passed.json").read_text())
    a = indexed(old / "annotations/metadata.parquet")
    f = indexed(old / "annotations/final_image_manifest.parquet")
    b = indexed(new / "annotations/metadata.parquet")
    if a.keys() != b.keys() or f.keys() != b.keys():
        raise ValueError("Mismatched instance IDs")
    for iid, row in b.items():
        im, mask, _ = load_final_sample(new, iid)
        np.testing.assert_array_equal(im, pixels(old / f[iid]["image"]))
        np.testing.assert_array_equal(mask, pixels(old / f[iid]["mask"]))
        for key in a[iid].keys() & row.keys():
            if _normalize_val(a[iid][key]) != _normalize_val(row[key]):
                raise ValueError((iid, key, a[iid][key], row[key]))
    if any((new / d).exists() for d in ("masks", "foregrounds", "components/embeddings")):
        raise ValueError("Unexpected intermediate directory")
    files = {p.relative_to(new).as_posix() for p in new.rglob("*.png")}
    if files != {r["final_image_path"] for r in b.values()} | {"reports/contact.png"}:
        raise ValueError(files)
    with sqlite3.connect((current / "state.sqlite").resolve().as_uri() + "?mode=ro", uri=True) as db:
        if db.execute("SELECT count(*),count(mask_packed) FROM instances").fetchone() != (7, 0):
            raise ValueError("SQLite not compacted")
    iid = next(k for k, r in a.items() if r["connected_component_count"] > 1)
    with tempfile.TemporaryDirectory(prefix="osr-check-") as tmp:
        subprocess.run(
            [sys.executable, "src/build.py", "--config", str(config), "--smoke", "--diagnose-instance", iid, "--diagnose-out", tmp],
            check=True,
        )
        diag = Path(tmp) / iid
        for name, prefix in (("raw", "raw"), ("component_filtered", "filtered"), ("boundary_expanded", "expanded")):
            for directory, key in (("masks", "mask"), ("foregrounds", "fg")):
                np.testing.assert_array_equal(
                    pixels(diag / directory / (name + ".png")),
                    pixels(old / a[iid][prefix + "_" + key + "_path"]),
                )
        with np.load(diag / "components/embeddings.npz") as x, np.load(old / a[iid]["component_embeddings_path"]) as y:
            if set(x.files) != set(y.files):
                raise ValueError("Diagnostic IDs differ")
            for k in x.files:
                np.testing.assert_array_equal(x[k], y[k])
        np.testing.assert_array_equal(pixels(diag / "final_rgb.png"), pixels(old / f[iid]["image"]))

    before, after = _dir_size(legacy), _dir_size(current)
    result = dict(
        matched=len(b),
        run_id=proof["run_id"],
        commit=proof["git"],
        sources=5,
        shared_fields=len(a[iid].keys() & b[iid].keys()),
        diagnostics_checked=1,
        v11_bytes=before,
        v12_bytes=after,
        saved_bytes=before - after,
        savings_percent=round(100 * (1 - after / before), 2),
    )
    if after >= before:
        raise ValueError("No storage reduction")
    payload = json.dumps(result, indent=2).encode()
    if not read_only:
        write(current / "regression.json", payload)
        write(Path("docs/storage/regression.json"), payload)
    print(result)


def _compare_v13(cfg, config: Path, *, baseline: Path | None, read_only: bool):
    check_config_paths(cfg)
    base = build_destination(cfg)
    smoke_dir_name = str(cfg.get("smoke_dir", "smoke-v1.3"))
    current = base / smoke_dir_name
    base_dir = baseline if baseline is not None else _resolve_default_baseline(base, smoke_dir_name)
    old, new = base_dir / "ImageNet-Instance-Foreground", current / "ImageNet-Instance-Foreground"

    proof = json.loads((current / "passed.json").read_text())
    b = indexed(new / "annotations/metadata.parquet")
    a = indexed(old / "annotations/metadata.parquet")
    v11_manifest_path = old / "annotations/final_image_manifest.parquet"
    is_v11_baseline = v11_manifest_path.is_file()
    f = indexed(v11_manifest_path) if is_v11_baseline else None

    if a.keys() != b.keys():
        raise ValueError("Mismatched instance IDs between baseline and smoke-v1.3")

    tight_rect_pixels = 0
    square_canvas_pixels = 0
    for iid, row in b.items():
        if row.get("schema_version") != "1.3.0":
            raise ValueError(f"Expected schema_version 1.3.0 for {iid}, got {row.get('schema_version')!r}")
        if row.get("storage_layout") != "native_tight_rect_v1":
            raise ValueError(f"Expected storage_layout 'native_tight_rect_v1' for {iid}, got {row.get('storage_layout')!r}")
        ch, cw = int(row["crop_h"]), int(row["crop_w"])
        if row.get("stored_height") != ch or row.get("stored_width") != cw:
            raise ValueError(f"stored_height/stored_width mismatch for {iid}")
        for k in NULL_SQUARE_FIELDS_V13:
            if row.get(k) is not None:
                raise ValueError(f"Expected null square field {k} under 1.3.0 for {iid}, got {row.get(k)!r}")

        im, mask, _ = load_final_sample(new, iid)
        if im.shape != (ch, cw, 3) or mask.shape != (ch, cw):
            raise ValueError(f"Tight rectangular shape mismatch for {iid}: im={im.shape}, mask={mask.shape}, expected=({ch}, {cw})")

        if is_v11_baseline:
            base_im = pixels(old / f[iid]["image"])
            base_mask = pixels(old / f[iid]["mask"]) > 0
            b_ch, b_cw = int(a[iid]["crop_height"]), int(a[iid]["crop_width"])
            s = max(b_ch, b_cw)
            pt, pl = (s - b_ch) // 2, (s - b_cw) // 2
        else:
            base_im, base_mask, _ = load_final_sample(old, iid)
            b_ch, b_cw = int(a[iid]["crop_h"]), int(a[iid]["crop_w"])
            pt, pl = int(a[iid]["pad_top"]), int(a[iid]["pad_left"])

        if (b_ch, b_cw) != (ch, cw):
            raise ValueError(f"Crop dimension mismatch for {iid}: {(ch, cw)} != {(b_ch, b_cw)}")
        stripped_im = base_im[pt : pt + ch, pl : pl + cw]
        stripped_mask = base_mask[pt : pt + ch, pl : pl + cw]
        if int(stripped_mask.sum()) != int(base_mask.sum()):
            raise ValueError(f"Baseline {iid} has foreground pixels in stripped square border")
        np.testing.assert_array_equal(im, stripped_im)
        np.testing.assert_array_equal(mask, stripped_mask)

        for key in INVARIANT_FIELDS_V13:
            expected_val = _normalize_val(_baseline_value_for_field(a[iid], key, is_v11_baseline))
            actual_val = _normalize_val(row.get(key))
            if actual_val != expected_val:
                raise ValueError((iid, key, expected_val, actual_val))

        tight_rect_pixels += ch * cw
        square_canvas_pixels += max(ch, cw) ** 2

    if any((new / d).exists() for d in ("masks", "foregrounds", "components/embeddings")):
        raise ValueError("Unexpected intermediate directory")
    files = {p.relative_to(new).as_posix() for p in new.rglob("*.png")}
    if files != {r["final_image_path"] for r in b.values()} | {"reports/contact.png"}:
        raise ValueError(files)
    with sqlite3.connect((current / "state.sqlite").resolve().as_uri() + "?mode=ro", uri=True) as db:
        if db.execute("SELECT count(*),count(mask_packed) FROM instances").fetchone() != (7, 0):
            raise ValueError("SQLite not compacted")

    iid = next(k for k, r in b.items() if r["connected_component_count"] > 1)
    v11_root = _find_v11_root(base, base_dir)
    with tempfile.TemporaryDirectory(prefix="osr-check-v13-") as tmp:
        subprocess.run(
            [sys.executable, "src/build.py", "--config", str(config), "--smoke", "--diagnose-instance", iid, "--diagnose-out", tmp],
            check=True,
        )
        diag = Path(tmp) / iid
        diag_summary = json.loads((diag / "diagnostic_summary.json").read_text(encoding="utf-8"))
        if diag_summary.get("schema_version") != "1.3.0" or diag_summary.get("storage_layout") != "native_tight_rect_v1":
            raise ValueError(f"Unexpected diagnostic_summary.json metadata: {diag_summary}")
        diag_rgb = pixels(diag / "final_rgb.png")
        np.testing.assert_array_equal(diag_rgb, pixels(new / b[iid]["final_image_path"]))

        ch, cw = int(b[iid]["crop_h"]), int(b[iid]["crop_w"])
        if is_v11_baseline:
            base_diag_im = pixels(old / f[iid]["image"])
            s = max(ch, cw)
            pt, pl = (s - ch) // 2, (s - cw) // 2
        else:
            base_diag_im, _, _ = load_final_sample(old, iid)
            pt, pl = int(a[iid]["pad_top"]), int(a[iid]["pad_left"])
        np.testing.assert_array_equal(diag_rgb, base_diag_im[pt : pt + ch, pl : pl + cw])

        if v11_root is not None:
            v11_fg = v11_root / "ImageNet-Instance-Foreground"
            v11_a = indexed(v11_fg / "annotations/metadata.parquet")
            for name, prefix in (("raw", "raw"), ("component_filtered", "filtered"), ("boundary_expanded", "expanded")):
                for directory, key in (("masks", "mask"), ("foregrounds", "fg")):
                    np.testing.assert_array_equal(
                        pixels(diag / directory / (name + ".png")),
                        pixels(v11_fg / v11_a[iid][prefix + "_" + key + "_path"]),
                    )
            with np.load(diag / "components/embeddings.npz") as x, np.load(v11_fg / v11_a[iid]["component_embeddings_path"]) as y:
                if set(x.files) != set(y.files):
                    raise ValueError("Diagnostic IDs differ")
                for k in x.files:
                    np.testing.assert_array_equal(x[k], y[k])

    v13_bytes = _dir_size(current)
    baseline_bytes = _dir_size(base_dir)
    v13_png = _png_bytes(new, b)
    baseline_png = _png_bytes(old, f if is_v11_baseline else a)

    v12_root = next(
        (p for p in (base_dir, Path("C:/OSR-Training/acquisition/smoke-v1.2"))
         if (p / "ImageNet-Instance-Foreground/annotations/metadata.parquet").is_file()
         and not (p / "ImageNet-Instance-Foreground/annotations/final_image_manifest.parquet").is_file()),
        None,
    )
    v12_bytes = _dir_size(v12_root) if v12_root is not None else None
    v11_bytes = _dir_size(v11_root) if v11_root is not None else None

    result = {
        "schema_version": "1.3.0",
        "storage_layout": "native_tight_rect_v1",
        "baseline_dir": str(base_dir),
        "matched": len(b),
        "run_id": proof["run_id"],
        "commit": proof["git"],
        "sources": 5,
        "invariant_fields_checked": len(INVARIANT_FIELDS_V13),
        "shared_fields": len(a[iid].keys() & b[iid].keys()),
        "diagnostics_checked": 1,
        "v13_bytes": v13_bytes,
        "baseline_bytes": baseline_bytes,
        "saved_vs_baseline_bytes": baseline_bytes - v13_bytes,
        "savings_vs_baseline_percent": round(100 * (1 - v13_bytes / baseline_bytes), 2) if baseline_bytes else 0.0,
        "v13_fg_png_bytes": v13_png,
        "baseline_fg_png_bytes": baseline_png,
        "fg_png_saved_bytes": baseline_png - v13_png,
        "fg_png_savings_percent": round(100 * (1 - v13_png / baseline_png), 2) if baseline_png else 0.0,
        "tight_rect_pixels": tight_rect_pixels,
        "square_canvas_pixels": square_canvas_pixels,
        "square_padding_pixels_saved": square_canvas_pixels - tight_rect_pixels,
        "square_padding_pixel_savings_percent": round(100 * (1 - tight_rect_pixels / square_canvas_pixels), 2),
    }
    if v12_bytes is not None:
        v12_rows = indexed(v12_root / "ImageNet-Instance-Foreground/annotations/metadata.parquet")
        v12_png = _png_bytes(v12_root / "ImageNet-Instance-Foreground", v12_rows)
        result["v12_bytes"] = v12_bytes
        result["saved_vs_v12_bytes"] = v12_bytes - v13_bytes
        result["savings_vs_v12_percent"] = round(100 * (1 - v13_bytes / v12_bytes), 2)
        result["v12_fg_png_bytes"] = v12_png
        result["fg_png_saved_vs_v12_bytes"] = v12_png - v13_png
        result["fg_png_savings_vs_v12_percent"] = round(100 * (1 - v13_png / v12_png), 2) if v12_png else 0.0
    if v11_bytes is not None:
        result["v11_bytes"] = v11_bytes
        result["saved_vs_v11_bytes"] = v11_bytes - v13_bytes
        result["savings_vs_v11_percent"] = round(100 * (1 - v13_bytes / v11_bytes), 2)

    payload = json.dumps(result, indent=2).encode()
    if not read_only:
        write(current / "regression.json", payload)
        write(Path("docs/storage/regression_v13.json"), payload)
    print(result)


def _compare_v13_c0(cfg, config: Path, *, baseline: Path | None, read_only: bool):
    check_config_paths(cfg)
    base = build_destination(cfg)
    smoke_dir_name = str(cfg.get("smoke_dir", "smoke-v1.3-c0"))
    current = base / smoke_dir_name
    new = current / "ImageNet-Instance-Foreground"
    bbox_root = current / "ImageNet-BBox"

    proof = json.loads((current / "passed.json").read_text(encoding="utf-8"))
    expected_meth = build_methodology("1.3.0", "1.3", "C0", "D_adapt")
    expected_meth_sha = methodology_digest(expected_meth)
    expected_sam = expected_hashes("C0")
    if (
        proof.get("smoke") is not True
        or proof.get("schema_version") != "1.3.0"
        or proof.get("preprocessing_version") != "1.3"
        or proof.get("component_filtering_strategy") != "C0"
        or proof.get("boundary_expansion_strategy") != "D_adapt"
        or proof.get("feature_extractor_architecture") != "none"
        or proof.get("feature_extractor_checkpoint") != "none"
        or proof.get("similarity_threshold") is not None
        or proof.get("weights") != expected_sam
        or proof.get("methodology_sha256") != expected_meth_sha
    ):
        raise ValueError(f"Smoke passed.json does not match C0 provenance: {current / 'passed.json'}")

    b = indexed(new / "annotations/metadata.parquet")
    for iid, row in b.items():
        if row.get("schema_version") != "1.3.0":
            raise ValueError(f"Expected schema_version '1.3.0' for {iid}, got {row.get('schema_version')!r}")
        if row.get("preprocessing_version") != "1.3":
            raise ValueError(f"Expected preprocessing_version '1.3' for {iid}, got {row.get('preprocessing_version')!r}")
        if row.get("storage_layout") != "native_tight_rect_v1":
            raise ValueError(f"Expected storage_layout 'native_tight_rect_v1' for {iid}, got {row.get('storage_layout')!r}")
        if row.get("component_filtering_strategy") != "C0":
            raise ValueError(f"Expected component_filtering_strategy 'C0' for {iid}, got {row.get('component_filtering_strategy')!r}")
        if row.get("boundary_expansion_strategy") != "D_adapt":
            raise ValueError(f"Expected boundary_expansion_strategy 'D_adapt' for {iid}, got {row.get('boundary_expansion_strategy')!r}")
        if row.get("feature_extractor_architecture") != "none" or row.get("feature_extractor_checkpoint") != "none":
            raise ValueError(f"Expected feature_extractor_* == 'none' under C0 for {iid}")
        if row.get("similarity_threshold") is not None:
            raise ValueError(f"Expected similarity_threshold is None under C0 for {iid}, got {row.get('similarity_threshold')!r}")
        if _normalize_val(row.get("component_similarity_scores") or {}) != {}:
            raise ValueError(f"Expected empty component_similarity_scores under C0 for {iid}")
        if _normalize_val(row.get("component_rejection_reasons") or {}) != {}:
            raise ValueError(f"Expected empty component_rejection_reasons under C0 for {iid}")
        if list(row.get("rejected_component_ids") or []) != []:
            raise ValueError(f"Expected empty rejected_component_ids under C0 for {iid}")
        if "SIMILARITY_UNCERTAIN" in (row.get("qc_flags") or []):
            raise ValueError(f"C0 forbids SIMILARITY_UNCERTAIN QC flag for {iid}")
        if int(row["raw_mask_area_px"]) != int(row["component_filtered_mask_area_px"]):
            raise ValueError(f"C0 requires raw_mask_area_px == component_filtered_mask_area_px for {iid}")
        ch, cw = int(row["crop_h"]), int(row["crop_w"])
        if row.get("stored_height") != ch or row.get("stored_width") != cw:
            raise ValueError(f"stored_height/stored_width mismatch for {iid}")
        for k in NULL_SQUARE_FIELDS_V13:
            if row.get(k) is not None:
                raise ValueError(f"Expected null square field {k} under 1.3.0 for {iid}, got {row.get(k)!r}")

    if any((new / d).exists() for d in ("masks", "foregrounds", "components/embeddings")):
        raise ValueError("Unexpected intermediate directory")
    files = {p.relative_to(new).as_posix() for p in new.rglob("*.png")}
    if files != {r["final_image_path"] for r in b.values()} | {"reports/contact.png"}:
        raise ValueError(files)
    with sqlite3.connect((current / "state.sqlite").resolve().as_uri() + "?mode=ro", uri=True) as db:
        if db.execute("SELECT count(*),count(mask_packed) FROM instances").fetchone() != (7, 0):
            raise ValueError("SQLite not compacted")
        source_rows_by_id = {
            sid: json.loads(blob)
            for sid, blob in db.execute("SELECT id, data FROM sources ORDER BY id").fetchall()
        }

    base_dir = baseline if baseline is not None else _resolve_default_baseline(base, smoke_dir_name, prefer_v13_c2=True)
    baseline_rows: dict[str, dict] | None = None
    if (base_dir / "ImageNet-Instance-Foreground/annotations/metadata.parquet").is_file():
        baseline_rows = indexed(base_dir / "ImageNet-Instance-Foreground/annotations/metadata.parquet")
        if baseline_rows.keys() != b.keys():
            raise ValueError("Mismatched instance IDs between C2 baseline and C0 smoke")

    weights_dir = Path(cfg["weights"])
    for name, digest in expected_sam.items():
        if sha(weights_dir / name) != digest:
            raise ValueError(f"SAM checkpoint SHA-256 mismatch for {name}")
    initialize()
    repo_dir = Path(cfg["repo"]).resolve()
    models = Models(repo_dir, weights_dir, filtering_strategy="C0")
    if models.net is not None:
        raise AssertionError("DINOv2 model must be None under C0")

    classes = json.loads((bbox_root / "metadata/class_mapping.json").read_text(encoding="utf-8"))
    checked_instances: list[str] = []
    recovered_c2_instances: list[dict] = []
    tight_rect_pixels = 0
    square_canvas_pixels = 0
    sam_determinism_verified = 0

    with tempfile.TemporaryDirectory(prefix="osr-check-v13-c0-") as tmp:
        tmp_dir = Path(tmp)
        for sid in sorted(source_rows_by_id):
            source_row = source_rows_by_id[sid]
            if source_row.get("error"):
                raise ValueError(f"Smoke source {sid} has recorded error: {source_row['error']}")
            if sha(bbox_root / source_row["image"]) != source_row["sha"]:
                raise ValueError(f"Source JPEG SHA-256 mismatch for {sid}")
            if sha(bbox_root / source_row["xml"]) != source_row["xml_sha"]:
                raise ValueError(f"Source XML SHA-256 mismatch for {sid}")
            rgb = decode((bbox_root / source_row["image"]).read_bytes())[0]
            models.encode(rgb)

            for box in source_row["boxes"]:
                iid = box["instance_id"]
                row = b[iid]
                raw_mask, pred_iou, stability = models.predict([int(v) for v in box["xy"]])
                raw_mask = np.asarray(raw_mask, dtype=bool)
                if raw_mask.shape != rgb.shape[:2] or not np.isfinite([pred_iou, stability]).all():
                    raise ValueError(f"Invalid SAM output for {iid}")
                if int(raw_mask.sum()) != int(row["raw_mask_area_px"]):
                    raise ValueError(
                        f"SAM raw_mask_area_px mismatch for {iid}: {int(raw_mask.sum())} != {row['raw_mask_area_px']}"
                    )
                if baseline_rows is not None:
                    base_r = baseline_rows[iid]
                    if int(raw_mask.sum()) != int(base_r["raw_mask_area_px"]):
                        raise ValueError(
                            f"SAM determinism mismatch vs baseline for {iid}: "
                            f"{int(raw_mask.sum())} != {base_r['raw_mask_area_px']}"
                        )
                    sam_determinism_verified += 1
                    base_rej = list(base_r.get("rejected_component_ids") or [])
                    if base_rej:
                        recovered_c2_instances.append(
                            {
                                "instance_id": iid,
                                "c2_rejected_component_ids": base_rej,
                                "c2_raw_mask_area_px": int(base_r["raw_mask_area_px"]),
                                "c2_filtered_mask_area_px": int(base_r["component_filtered_mask_area_px"]),
                                "c0_filtered_mask_area_px": int(row["component_filtered_mask_area_px"]),
                                "c2_expanded_mask_area_px": int(base_r["expanded_mask_area_px"]),
                                "c0_expanded_mask_area_px": int(row["expanded_mask_area_px"]),
                            }
                        )

                expected_expanded, expected_radius = expand(raw_mask, np.zeros_like(raw_mask, dtype=bool))
                expected_expanded = np.asarray(expected_expanded, dtype=bool)
                if int(row["boundary_expansion_radius_px"]) != int(expected_radius):
                    raise ValueError(
                        f"boundary_expansion_radius_px mismatch for {iid}: "
                        f"{row['boundary_expansion_radius_px']} != {expected_radius}"
                    )
                if int(row["expanded_mask_area_px"]) != int(expected_expanded.sum()):
                    raise ValueError(
                        f"expanded_mask_area_px mismatch for {iid}: "
                        f"{row['expanded_mask_area_px']} != {int(expected_expanded.sum())}"
                    )

                ys, xs = np.where(expected_expanded)
                cy0, cy1 = int(ys.min()), int(ys.max()) + 1
                cx0, cx1 = int(xs.min()), int(xs.max()) + 1
                ch, cw = cy1 - cy0, cx1 - cx0
                if list(row["crop_bbox_xyxy"]) != [cx0, cy0, cx1, cy1]:
                    raise ValueError(f"crop_bbox_xyxy mismatch for {iid}: {row['crop_bbox_xyxy']} != {[cx0, cy0, cx1, cy1]}")

                ds_rgb, ds_mask, _ = load_final_sample(new, iid, verify_hashes=True)
                unpacked_direct = unpack_mask(
                    row["mask_packed"],
                    int(row["mask_height"]),
                    int(row["mask_width"]),
                    expected_sha256=row["mask_packed_sha256"],
                    expected_fg_count=int(row["foreground_pixel_count"]),
                    bit_order=row["mask_bit_order"],
                    encoding_version=row["mask_encoding_version"],
                )
                expected_crop_mask = expected_expanded[cy0:cy1, cx0:cx1]
                if not np.array_equal(unpacked_direct, expected_crop_mask) or not np.array_equal(ds_mask, expected_crop_mask):
                    raise ValueError(f"Unpacked mask mismatch vs D_adapt expanded crop for {iid}")
                expected_crop_rgb = np.where(expected_crop_mask[..., None], rgb[cy0:cy1, cx0:cx1], 0).astype(np.uint8)
                if not np.array_equal(ds_rgb, expected_crop_rgb):
                    raise ValueError(f"Dataset PNG RGB mismatch vs decoded source JPEG for {iid}")

                diag = diagnose_instance(
                    models,
                    rgb,
                    source_row,
                    box,
                    classes,
                    tmp_dir,
                    run_id=proof["run_id"],
                    schema_version="1.3.0",
                    preprocessing_version="1.3",
                    filtering_strategy="C0",
                )
                if list(diag.rglob("embeddings.npz")):
                    raise ValueError(f"Unexpected embeddings.npz emitted under C0 for {iid}")
                diag_summary = json.loads((diag / "diagnostic_summary.json").read_text(encoding="utf-8"))
                if (
                    diag_summary.get("schema_version") != "1.3.0"
                    or diag_summary.get("preprocessing_version") != "1.3"
                    or diag_summary.get("component_filtering_strategy") != "C0"
                    or diag_summary.get("zero_dinov2") is not True
                ):
                    raise ValueError(f"Unexpected C0 diagnostic_summary.json for {iid}: {diag_summary}")

                raw_png = pixels(diag / "masks/raw.png") > 0
                filt_png = pixels(diag / "masks/component_filtered.png") > 0
                exp_png = pixels(diag / "masks/boundary_expanded.png") > 0
                if not np.array_equal(raw_png, filt_png):
                    raise ValueError(f"C0 raw.png != component_filtered.png for {iid}")
                if not np.array_equal(raw_png, raw_mask):
                    raise ValueError(f"C0 diagnostic raw.png mismatch vs SAM raw_mask for {iid}")
                if not np.array_equal(exp_png, expected_expanded):
                    raise ValueError(f"C0 diagnostic boundary_expanded.png mismatch for {iid}")
                if not np.array_equal(pixels(diag / "final_rgb.png"), ds_rgb):
                    raise ValueError(f"C0 diagnostic final_rgb.png mismatch vs dataset PNG for {iid}")

                tight_rect_pixels += ch * cw
                square_canvas_pixels += max(ch, cw) ** 2
                checked_instances.append(iid)

    if len(checked_instances) != 7 or set(checked_instances) != set(b.keys()):
        raise ValueError(f"Expected 7 checked C0 instances, got {checked_instances}")

    c0_bytes = _dir_size(current)
    c0_png = _png_bytes(new, b)
    result = {
        "schema_version": "1.3.0",
        "preprocessing_version": "1.3",
        "component_filtering_strategy": "C0",
        "boundary_expansion_strategy": "D_adapt",
        "storage_layout": "native_tight_rect_v1",
        "zero_dinov2": True,
        "matched": len(checked_instances),
        "total": len(b),
        "run_id": proof["run_id"],
        "commit": proof["git"],
        "sources": len(source_rows_by_id),
        "diagnostics_checked": len(checked_instances),
        "sam_determinism_baseline_dir": str(base_dir) if baseline_rows is not None else None,
        "sam_determinism_matched_instances": sam_determinism_verified,
        "c2_rejected_component_instances_recovered": recovered_c2_instances,
        "p1_experimental_provenance": {
            "report_path": "docs/FOREGROUND_FILTERING_REVIEW.md",
            "miou": 0.867695,
            "boundary_f1": 0.892546,
            "foreground_recall": 0.937303,
            "foreground_precision": 0.924336,
            "failure_rate_pct": 3.85,
            "projected_runtime_hours": 64.40,
            "speedup_vs_c2_dinov2": 4.92,
        },
        "v13_c0_bytes": c0_bytes,
        "v13_c0_fg_png_bytes": c0_png,
        "tight_rect_pixels": tight_rect_pixels,
        "square_canvas_pixels": square_canvas_pixels,
        "square_padding_pixels_saved": square_canvas_pixels - tight_rect_pixels,
        "square_padding_pixel_savings_percent": round(100 * (1 - tight_rect_pixels / square_canvas_pixels), 2),
    }

    payload = json.dumps(result, indent=2).encode()
    if not read_only:
        write(current / "regression.json", payload)
        write(Path("docs/storage/regression_v13_c0.json"), payload)
    print(result)


def compare(config, *, baseline=None, read_only=False):
    config = live_path(config)
    if baseline is not None:
        baseline = live_path(baseline)
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    schema_version, preprocessing_version, filtering_strategy, _ = resolve_methodology(cfg)
    if schema_version == "1.3.0" and filtering_strategy == "C0" and preprocessing_version == "1.3":
        _compare_v13_c0(cfg, config, baseline=baseline, read_only=read_only)
    elif schema_version == "1.3.0":
        _compare_v13(cfg, config, baseline=baseline, read_only=read_only)
    else:
        _compare_v12(cfg, config, baseline=baseline, read_only=read_only)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/production.yaml"))
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument("--read-only", action="store_true", help="Preserve the published regression reports")
    args = parser.parse_args()
    compare(args.config, baseline=args.baseline, read_only=args.read_only)
