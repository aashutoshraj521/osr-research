"""Read-only v1.2 / v1.3 geometry regression. No model inference or output writes."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch  # noqa: F401 — import torch before numpy/pyarrow on Windows
from storage import decode, load_instance_rgb_and_mask, reconstruct_native_mask
from ablation import matched, exposure, rectangle
import numpy as np
import pyarrow.parquet as pq


def check(root):
    root = Path(root)
    folder = root / "ImageNet-Instance-Foreground"
    rows = pq.read_table(folder / "annotations/metadata.parquet").to_pylist()
    groups = exposure(rows)
    if (len(rows), len(groups)) != (7, 5):
        raise ValueError("Unexpected smoke cohort")
    versions = {str(r.get("schema_version", "1.2.0")) for r in rows}
    if len(versions) != 1 or not versions <= {"1.2.0", "1.3.0"}:
        raise ValueError(f"Unsupported schema versions in metadata: {versions}")
    schema_version = next(iter(versions))
    for r in rows:
        if schema_version == "1.3.0":
            if r.get("storage_layout") != "native_tight_rect_v1":
                raise ValueError(f"Unexpected storage_layout for {r['instance_id']}: {r.get('storage_layout')!r}")
            for null_key in ("canvas_size", "pad_top", "pad_bottom", "pad_left", "pad_right", "dx", "dy"):
                if r.get(null_key) is not None:
                    raise ValueError(f"Expected {null_key} to be None under 1.3.0 for {r['instance_id']}")
        path = (root / "ImageNet-BBox/images" / r["source_split"] / r["wnid"]
                / (r["source_image_id"] + ".JPEG"))
        src = decode(path.read_bytes())[0]
        rgb, m = load_instance_rgb_and_mask(folder, r)
        if schema_version == "1.3.0":
            expected_hw = (int(r["crop_h"]), int(r["crop_w"]))
            if rgb.shape[:2] != expected_hw or m.shape != expected_hw:
                raise ValueError(f"Shape mismatch for 1.3.0 {r['instance_id']}: {rgb.shape[:2]} vs {expected_hw}")
        natural = matched(src, r, rgb, m)
        native = reconstruct_native_mask(
            m,
            *src.shape[:2],
            r["crop_y0"],
            r["crop_x0"],
            r["crop_h"],
            r["crop_w"],
            r.get("pad_top"),
            r.get("pad_left"),
        )
        np.testing.assert_array_equal(src[native], rgb[m])
        np.testing.assert_array_equal(natural[m], rgb[m])
        np.testing.assert_array_equal(rectangle(rgb, r)[rectangle(m, r)], rgb[m])
    print("Verified", len(rows), "instances from", len(groups), "sources", f"(schema {schema_version})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("smoke_dir", type=Path)
    args = parser.parse_args()
    check(args.smoke_dir)
