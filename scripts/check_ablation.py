"""Read-only v1.2 geometry regression. No model inference or output writes."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from storage import decode, load_instance_rgb_and_mask, reconstruct_native_mask
from ablation import matched, exposure, rectangle
import numpy as np
import pyarrow.parquet as pq


def check(root):
    folder = root / "ImageNet-Instance-Foreground"
    rows = pq.read_table(folder / "annotations/metadata.parquet").to_pylist()
    groups = exposure(rows)
    if (len(rows), len(groups)) != (7, 5):
        raise ValueError("Unexpected smoke cohort")
    for r in rows:
        path = (root / "ImageNet-BBox/images" / r["source_split"] / r["wnid"]
                / (r["source_image_id"] + ".JPEG"))
        src = decode(path.read_bytes())[0]
        rgb, m = load_instance_rgb_and_mask(folder, r)
        natural = matched(src, r, rgb, m)
        native = reconstruct_native_mask(m, *src.shape[:2], r["crop_y0"], r["crop_x0"],
                                         r["crop_h"], r["crop_w"], r["pad_top"], r["pad_left"])
        np.testing.assert_array_equal(src[native], rgb[m])
        np.testing.assert_array_equal(natural[m], rgb[m])
        np.testing.assert_array_equal(rectangle(rgb,r)[rectangle(m,r)], rgb[m])
    print("Verified", len(rows), "instances from", len(groups), "sources")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
