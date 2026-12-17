"""Compare smoke cohorts across v1.1 / v1.2 (square) and v1.3 (native tight rectangular), including diagnostic replay."""
import argparse
import json
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch  # noqa: F401 — import torch before numpy/pyarrow on Windows
from storage import load_final_sample, np, write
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


def _resolve_default_baseline(base: Path, smoke_dir_name: str) -> Path:
    candidates = [
        Path("D:/OSR-Datasets-v1.2/smoke-v1.2"),
        Path("D:/OSR-Datasets/smoke-v1.2"),
        Path("D:/OSR-Datasets/smoke-v1.1"),
        base / "smoke-v1.2",
        base / "smoke-v1.1",
    ]
    for cand in candidates:
        if cand.resolve() != (base / smoke_dir_name).resolve() and (cand / "ImageNet-Instance-Foreground/annotations/metadata.parquet").is_file():
            return cand
    return base / "smoke-v1.2"


def _find_v11_root(base: Path, baseline: Path) -> Path | None:
    for cand in (baseline, Path("D:/OSR-Datasets/smoke-v1.1"), base / "smoke-v1.1"):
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
    base = Path(cfg["destination"])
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
    base = Path(cfg["destination"])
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
        (p for p in (base_dir, Path("D:/OSR-Datasets-v1.2/smoke-v1.2"), Path("D:/OSR-Datasets/smoke-v1.2"))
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


def compare(config, *, baseline=None, read_only=False):
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    schema_version = str(cfg.get("schema_version", "1.2.0"))
    if schema_version == "1.3.0":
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
