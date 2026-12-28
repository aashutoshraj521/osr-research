"""End-to-end Phase 3 real-data geometry, class-wise dispersion, bucketing, and compatibility runner.

Reads verified ImageNet-1K CLS-LOC audit records (``523,115`` train sources / ``592,214``
train XML boxes; ``49,921`` val sources / ``80,364`` val XML boxes) and ``smoke-v1.2``
tight-foreground Parquet strictly READ-ONLY, and writes all CSV, Zstd Parquet, JSON, and
high-resolution PNG outputs ONLY to an external analysis directory
(default ``C:/OSR-Training/analysis/``).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import torch  # Import torch before numpy/pyarrow on Windows.
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from experiments.bucketing import (  # noqa: E402
    assign_buckets,
    evaluate_bucketing,
    explore_buckets,
    verify_prototype_fixture_parity,
)
from experiments.compatibility import (  # noqa: E402
    format_compatibility_markdown,
    inspect_architecture_compatibility,
)
from experiments.geometry import (  # noqa: E402
    _atomic_write_bytes,
    compute_geometry_statistics,
    evaluate_classwise_mean_dimensions,
    load_audit_geometry,
    load_devkit_classes,
    load_foreground_parquet_geometry,
    write_parquet_atomic,
)
from experiments.sampler import BucketBatchSampler  # noqa: E402


def _write_csv_from_dicts(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    import io

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    _atomic_write_bytes(path, buf.getvalue().encode("utf-8"))


def _write_json_atomic(data: Any, path: Path) -> None:
    payload = json.dumps(data, indent=2, allow_nan=False) + "\n"
    _atomic_write_bytes(path, payload.encode("utf-8"))


def _table_arrays(table: pa.Table) -> dict[str, Any]:
    return {
        "heights": table.column("height").to_numpy(zero_copy_only=False).astype(np.int64),
        "widths": table.column("width").to_numpy(zero_copy_only=False).astype(np.int64),
        "wnids": table.column("wnid").to_pylist(),
    }


def _extended_percentiles(arr: np.ndarray) -> dict[str, float]:
    vals = np.asarray(arr, dtype=np.float64)
    p1, p5, p25, p50, p75, p95, p99 = (float(x) for x in np.percentile(vals, (1, 5, 25, 50, 75, 95, 99)))
    return {
        "count": int(vals.size),
        "mean": float(vals.mean()),
        "std": float(vals.std(ddof=0)),
        "min": float(vals.min()),
        "p1": p1,
        "p5": p5,
        "p25": p25,
        "p50": p50,
        "p75": p75,
        "p95": p95,
        "p99": p99,
        "max": float(vals.max()),
    }


def _summarize_foreground_split_details(
    split_name: str,
    tbl: pa.Table,
    stats: dict[str, Any],
    *,
    wnid_to_name: dict[str, str],
) -> dict[str, Any]:
    h = tbl.column("height").to_numpy(zero_copy_only=False).astype(np.float64)
    w = tbl.column("width").to_numpy(zero_copy_only=False).astype(np.float64)
    fg = tbl.column("foreground_area").to_numpy(zero_copy_only=False).astype(np.float64)
    rect_area = h * w
    ar = w / h
    log2_ar = np.log2(ar)
    sq_area = np.maximum(h, w) ** 2
    cf_sq_pad = 1.0 - (rect_area / sq_area)
    occ_rect = fg / rect_area

    n = int(h.size)
    p1_area, p99_area = (float(x) for x in np.percentile(rect_area, (1, 99)))
    extreme_tall = int((log2_ar <= -1.5).sum())
    extreme_wide = int((log2_ar >= 1.5).sum())
    extreme_ar_3x = int(((ar >= 3.0) | (ar <= 1.0 / 3.0)).sum())

    small_fg_25 = int((fg < 25).sum())
    small_fg_1024 = int((fg < 1024).sum())
    small_fg_4096 = int((fg < 4096).sum())
    small_rect_32x32 = int((rect_area < 1024).sum())
    small_side_lt32 = int((np.minimum(h, w) < 32).sum())
    thin_side_le2 = int((np.minimum(h, w) <= 2).sum())

    xml_cmp: dict[str, Any] = {}
    if "xml_box_height" in tbl.column_names and "xml_box_width" in tbl.column_names:
        bh = tbl.column("xml_box_height").to_numpy(zero_copy_only=False).astype(np.float64)
        bw = tbl.column("xml_box_width").to_numpy(zero_copy_only=False).astype(np.float64)
        b_area = bh * bw
        xml_cmp = {
            "rect_h_over_xml_h": _extended_percentiles(h / bh),
            "rect_w_over_xml_w": _extended_percentiles(w / bw),
            "rect_area_over_xml_area": _extended_percentiles(rect_area / b_area),
            "fg_area_over_xml_area": _extended_percentiles(fg / b_area),
            "abs_log2_aspect_shift": _extended_percentiles(np.abs(log2_ar - np.log2(bw / bh))),
            "fraction_rect_larger_than_xml_box": float((rect_area > b_area).mean()),
            "fraction_rect_smaller_than_xml_box": float((rect_area < b_area).mean()),
        }

    src_occ: dict[str, Any] | None = None
    if "source_height" in tbl.column_names and "source_width" in tbl.column_names:
        sh = tbl.column("source_height").to_numpy(zero_copy_only=False).astype(np.float64)
        sw = tbl.column("source_width").to_numpy(zero_copy_only=False).astype(np.float64)
        src_occ = _extended_percentiles(fg / (sh * sw))

    per_cls = stats["per_class"]
    by_occ = sorted(per_cls, key=lambda r: (r["foreground_occupancy_tight_rect_mean"], r["wnid"]))
    by_ar = sorted(per_cls, key=lambda r: (r["aspect_ratio_mean"], r["wnid"]))

    return {
        "split": split_name,
        "count": n,
        "num_classes": stats["num_classes"],
        "overall": stats["overall"],
        "distributions_p1_to_p99": {
            "height": _extended_percentiles(h),
            "width": _extended_percentiles(w),
            "aspect_ratio_w_over_h": _extended_percentiles(ar),
            "log2_aspect_ratio": _extended_percentiles(log2_ar),
            "tight_rect_area": _extended_percentiles(rect_area),
            "foreground_area": _extended_percentiles(fg),
            "occupancy_tight_rect": _extended_percentiles(occ_rect),
            "occupancy_source": src_occ,
            "counterfactual_square_padding_fraction": _extended_percentiles(cf_sq_pad),
        },
        "extreme_shapes": {
            "log2_ar_le_neg1_5_count": extreme_tall,
            "log2_ar_le_neg1_5_fraction": extreme_tall / n,
            "log2_ar_ge_pos1_5_count": extreme_wide,
            "log2_ar_ge_pos1_5_fraction": extreme_wide / n,
            "aspect_ge_3x_or_le_one_third_count": extreme_ar_3x,
            "aspect_ge_3x_or_le_one_third_fraction": extreme_ar_3x / n,
            "area_p1_threshold": p1_area,
            "area_p99_threshold": p99_area,
            "area_le_p1_count": int((rect_area <= p1_area).sum()),
            "area_ge_p99_count": int((rect_area >= p99_area).sum()),
        },
        "small_object_stats": {
            "fg_area_lt_25_count": small_fg_25,
            "fg_area_lt_25_fraction": small_fg_25 / n,
            "fg_area_lt_1024_count": small_fg_1024,
            "fg_area_lt_1024_fraction": small_fg_1024 / n,
            "fg_area_lt_4096_count": small_fg_4096,
            "fg_area_lt_4096_fraction": small_fg_4096 / n,
            "tight_rect_area_lt_1024_32x32_count": small_rect_32x32,
            "tight_rect_area_lt_1024_32x32_fraction": small_rect_32x32 / n,
            "min_side_lt_32_count": small_side_lt32,
            "min_side_lt_32_fraction": small_side_lt32 / n,
            "min_side_le_2_count": thin_side_le2,
            "min_side_le_2_fraction": thin_side_le2 / n,
        },
        "xml_box_vs_foreground_rect": xml_cmp,
        "per_class_extremes": {
            "lowest_occupancy_top10": [
                {"wnid": r["wnid"], "class_name": wnid_to_name.get(r["wnid"], ""), "count": r["count"], "mean_occupancy": r["foreground_occupancy_tight_rect_mean"]}
                for r in by_occ[:10]
            ],
            "highest_occupancy_top10": [
                {"wnid": r["wnid"], "class_name": wnid_to_name.get(r["wnid"], ""), "count": r["count"], "mean_occupancy": r["foreground_occupancy_tight_rect_mean"]}
                for r in reversed(by_occ[-10:])
            ],
            "tallest_aspect_top10": [
                {"wnid": r["wnid"], "class_name": wnid_to_name.get(r["wnid"], ""), "count": r["count"], "mean_aspect_ratio": r["aspect_ratio_mean"]}
                for r in by_ar[:10]
            ],
            "widest_aspect_top10": [
                {"wnid": r["wnid"], "class_name": wnid_to_name.get(r["wnid"], ""), "count": r["count"], "mean_aspect_ratio": r["aspect_ratio_mean"]}
                for r in reversed(by_ar[-10:])
            ],
        },
    }


def _build_bucket_optimization_metadata(
    fg_split_tables: dict[str, pa.Table],
    fg_splits_out: dict[str, Any],
) -> dict[str, Any]:
    from experiments.bucketing import generate_candidate_buckets

    grids = {}
    for align in (16, 32):
        cands = generate_candidate_buckets(
            target_area=50176, alignment=align, min_side=64, max_side=512, area_tolerance=0.05
        )
        grids[f"align_{align}_tol_0.05"] = {
            "feasible_count": len(cands),
            "feasible_shapes": [list(hw) for hw in cands],
        }

    splits_meta: dict[str, Any] = {}
    for sp_name, tbl in fg_split_tables.items():
        h = tbl.column("height").to_numpy(zero_copy_only=False).astype(np.int64)
        w = tbl.column("width").to_numpy(zero_copy_only=False).astype(np.int64)
        packed = (h.astype(np.uint64) << np.uint64(32)) | w.astype(np.uint64)
        uniq_hw = int(np.unique(packed).size)
        splits_meta[sp_name] = {
            "count": int(h.size),
            "unique_hw_pairs": uniq_hw,
            "eligible_for_bucket_fitting": sp_name == "train",
            "min_height": int(h.min()),
            "max_height": int(h.max()),
            "min_width": int(w.min()),
            "max_width": int(w.max()),
            "percentiles": fg_splits_out[sp_name]["distributions_p1_to_p99"],
        }

    return {
        "final_buckets_fitted": False,
        "class_noise_atlases_published": False,
        "approved_routing_signal": "observable_height_width_only",
        "candidate_grids": grids,
        "splits": splits_meta,
    }


def _generate_foreground_figures(figures_dir: Path, fg_split_tables: dict[str, pa.Table]) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []

    def col_f(t: pa.Table, name: str) -> np.ndarray:
        return t.column(name).to_numpy(zero_copy_only=False).astype(np.float64)

    # 6. Real foreground rectangle distributions (train vs validation separated)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    bins_ar = np.linspace(-3.0, 3.0, 101)
    bins_occ = np.linspace(0.0, 1.0, 51)
    bins_sz = np.linspace(0, 1200, 90)
    for sp_name, tbl in fg_split_tables.items():
        h = col_f(tbl, "height")
        w = col_f(tbl, "width")
        fg = col_f(tbl, "foreground_area")
        log2_ar = np.log2(w / h)
        side = np.sqrt(h * w)
        occ = fg / (h * w)
        sq_pad = (1.0 - (h * w) / (np.maximum(h, w) ** 2)) * 100.0
        lbl = f"{sp_name.title()} (n={len(h):,})"
        axes[0, 0].hist(np.clip(log2_ar, -3, 3), bins=bins_ar, density=True, histtype="step", lw=1.6, label=lbl)
        axes[0, 1].hist(np.clip(side, 0, 1200), bins=bins_sz, density=True, histtype="step", lw=1.6, label=lbl)
        axes[1, 0].hist(occ, bins=bins_occ, density=True, histtype="step", lw=1.6, label=lbl)
        xs = np.sort(sq_pad)
        ys = np.linspace(0.0, 1.0, len(xs))
        step = max(1, len(xs) // 2000)
        axes[1, 1].plot(xs[::step], ys[::step], label=lbl)

    axes[0, 0].axvline(0.0, color="black", ls="--", lw=1.0)
    axes[0, 0].set_title("Stored Foreground Rectangle Aspect Ratio log2(W/H)")
    axes[0, 0].set_xlabel("log2(crop_w / crop_h)")
    axes[0, 0].set_ylabel("Density")
    axes[0, 0].legend(fontsize=8)

    axes[0, 1].axvline(224.0, color="crimson", ls="--", lw=1.1, label="224 px")
    axes[0, 1].set_title("Foreground Rectangle Geometric Side sqrt(H*W)")
    axes[0, 1].set_xlabel("Pixels (clipped at 1200)")
    axes[0, 1].set_ylabel("Density")
    axes[0, 1].legend(fontsize=8)

    axes[1, 0].set_title("Foreground Occupancy Inside Tight Rectangle")
    axes[1, 0].set_xlabel("foreground_pixel_count / (crop_h * crop_w)")
    axes[1, 0].set_ylabel("Density")
    axes[1, 0].legend(fontsize=8)

    axes[1, 1].set_title("Counterfactual External Square Padding CDF (%)")
    axes[1, 1].set_xlabel("100 * (1 - H*W / max(H,W)^2)")
    axes[1, 1].set_ylabel("Cumulative Fraction")
    axes[1, 1].legend(fontsize=8)

    fig.suptitle("Stored Foreground Rectangle Distributions (Split-Separated)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p6 = figures_dir / "06_real_foreground_rect_distributions.png"
    fig.savefig(p6, dpi=200)
    plt.close(fig)
    generated.append(str(p6))

    # 7. XML Box vs Foreground Rectangle comparison
    primary_sp = "train" if "train" in fg_split_tables else next(iter(fg_split_tables))
    p_tbl = fg_split_tables[primary_sp]
    if "xml_box_height" in p_tbl.column_names and "xml_box_width" in p_tbl.column_names:
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
        h = col_f(p_tbl, "height")
        w = col_f(p_tbl, "width")
        bh = col_f(p_tbl, "xml_box_height")
        bw = col_f(p_tbl, "xml_box_width")
        area_ratio = np.clip((h * w) / (bh * bw), 0.0, 2.5)
        w_ratio = np.clip(w / bw, 0.0, 2.0)
        h_ratio = np.clip(h / bh, 0.0, 2.0)
        log_xml = np.clip(np.log2(bw / bh), -2.5, 2.5)
        log_rect = np.clip(np.log2(w / h), -2.5, 2.5)

        axes[0].hist(area_ratio, bins=60, color="#1b9e77", alpha=0.8)
        axes[0].axvline(1.0, color="crimson", ls="--", lw=1.0)
        axes[0].set_title(f"Tight-Rect / XML-Box Area ({primary_sp})")
        axes[0].set_xlabel("(crop_h * crop_w) / (xml_h * xml_w)")
        axes[0].set_ylabel("Instance Count")

        axes[1].hist(w_ratio, bins=50, alpha=0.55, label="Width ratio")
        axes[1].hist(h_ratio, bins=50, alpha=0.55, label="Height ratio")
        axes[1].axvline(1.0, color="crimson", ls="--", lw=1.0)
        axes[1].set_title("Dimension Ratios (Tight-Rect / XML-Box)")
        axes[1].set_xlabel("Ratio")
        axes[1].legend(fontsize=8)

        if len(log_xml) >= 200:
            hb = axes[2].hexbin(log_xml, log_rect, gridsize=45, cmap="viridis", mincnt=1, bins="log")
            fig.colorbar(hb, ax=axes[2], label="log10(count)")
        else:
            axes[2].scatter(log_xml, log_rect, s=18, alpha=0.8)
        axes[2].plot([-2.5, 2.5], [-2.5, 2.5], "r--", lw=1.0, label="y = x")
        axes[2].set_title("XML Box vs Foreground Rect log2(W/H)")
        axes[2].set_xlabel("XML Box log2(W/H)")
        axes[2].set_ylabel("Foreground Rect log2(W/H)")
        axes[2].legend(fontsize=8)

        fig.suptitle(f"XML Box vs Stored Foreground Rectangle ({primary_sp}, n={len(h):,})", fontsize=11, fontweight="bold")
        fig.tight_layout()
        p7 = figures_dir / "07_xml_box_vs_foreground_rect.png"
        fig.savefig(p7, dpi=200)
        plt.close(fig)
        generated.append(str(p7))

    # 8. Small-object & extreme shape summary
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    labels_sp = []
    vals_25, vals_1024, vals_4096, vals_ext = [], [], [], []
    for sp_name, tbl in fg_split_tables.items():
        h = col_f(tbl, "height")
        w = col_f(tbl, "width")
        fg = col_f(tbl, "foreground_area")
        ar_l2 = np.log2(w / h)
        labels_sp.append(sp_name.title())
        vals_25.append(float((fg < 25).mean()) * 100.0)
        vals_1024.append(float(((h * w) < 1024).mean()) * 100.0)
        vals_4096.append(float((fg < 4096).mean()) * 100.0)
        vals_ext.append(float((np.abs(ar_l2) >= 1.5).mean()) * 100.0)
    xp = np.arange(len(labels_sp))
    bw_bar = 0.2
    axes[0].bar(xp - 1.5 * bw_bar, vals_25, bw_bar, label="FG < 25 px")
    axes[0].bar(xp - 0.5 * bw_bar, vals_1024, bw_bar, label="Rect < 32x32")
    axes[0].bar(xp + 0.5 * bw_bar, vals_4096, bw_bar, label="FG < 4,096 px")
    axes[0].bar(xp + 1.5 * bw_bar, vals_ext, bw_bar, label="|log2(W/H)| >= 1.5")
    axes[0].set_xticks(xp)
    axes[0].set_xticklabels(labels_sp)
    axes[0].set_ylabel("Share of Instances (%)")
    axes[0].set_title("Small-Object & Extreme-Aspect Fractions")
    axes[0].legend(fontsize=8)

    h_p = col_f(p_tbl, "height")
    w_p = col_f(p_tbl, "width")
    fg_p = col_f(p_tbl, "foreground_area")
    occ_p = fg_p / (h_p * w_p)
    log_area = np.log10(np.maximum(1.0, h_p * w_p))
    if len(log_area) >= 200:
        hb2 = axes[1].hexbin(log_area, occ_p, gridsize=45, cmap="magma", mincnt=1, bins="log")
        fig.colorbar(hb2, ax=axes[1], label="log10(count)")
    else:
        axes[1].scatter(log_area, occ_p, s=20, alpha=0.8)
    axes[1].set_title(f"Tight-Rect Area vs Foreground Occupancy ({primary_sp})")
    axes[1].set_xlabel("log10(crop_h * crop_w)")
    axes[1].set_ylabel("Foreground Occupancy")

    fig.tight_layout()
    p8 = figures_dir / "08_foreground_small_and_extreme_shapes.png"
    fig.savefig(p8, dpi=200)
    plt.close(fig)
    generated.append(str(p8))

    return generated


def _generate_figures(
    figures_dir: Path,
    *,
    tr_src: pa.Table,
    tr_box: pa.Table,
    va_src: pa.Table,
    va_box: pa.Table,
    cls_tr_src: dict[str, Any],
    cls_tr_box: dict[str, Any],
    cw_tr_box: dict[str, Any],
    bucketing_rows: list[dict[str, Any]],
    smoke_tbl: pa.Table,
    smoke_bucketing: dict[str, Any],
) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "figure.dpi": 200,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 9,
        }
    )
    generated: list[str] = []

    def col_f(t: pa.Table, name: str) -> np.ndarray:
        return t.column(name).to_numpy(zero_copy_only=False).astype(np.float64)

    # 1. Dimension and Aspect Ratio Distributions (Train vs Val, Sources vs Boxes)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    tr_s_log2 = np.log2(col_f(tr_src, "width") / col_f(tr_src, "height"))
    va_s_log2 = np.log2(col_f(va_src, "width") / col_f(va_src, "height"))
    tr_b_log2 = np.log2(col_f(tr_box, "width") / col_f(tr_box, "height"))
    va_b_log2 = np.log2(col_f(va_box, "width") / col_f(va_box, "height"))

    bins_ar = np.linspace(-3.0, 3.0, 121)
    axes[0, 0].hist(np.clip(tr_s_log2, -3, 3), bins=bins_ar, density=True, alpha=0.55, label=f"Train Sources (n={len(tr_s_log2):,})")
    axes[0, 0].hist(np.clip(va_s_log2, -3, 3), bins=bins_ar, density=True, histtype="step", lw=1.6, label=f"Val Sources (n={len(va_s_log2):,})")
    axes[0, 0].axvline(0.0, color="black", ls="--", lw=1.0, label="Square 1:1")
    axes[0, 0].set_title("Source Image Aspect Ratio Distribution (log2 W/H)")
    axes[0, 0].set_xlabel("log2(width / height)")
    axes[0, 0].set_ylabel("Density")
    axes[0, 0].legend(fontsize=8)

    axes[0, 1].hist(np.clip(tr_b_log2, -3, 3), bins=bins_ar, density=True, alpha=0.55, color="#d95f02", label=f"Train XML Boxes (n={len(tr_b_log2):,})")
    axes[0, 1].hist(np.clip(va_b_log2, -3, 3), bins=bins_ar, density=True, histtype="step", lw=1.6, color="#7570b3", label=f"Val XML Boxes (n={len(va_b_log2):,})")
    axes[0, 1].axvline(0.0, color="black", ls="--", lw=1.0, label="Square 1:1")
    axes[0, 1].set_title("Corrected XML Box Aspect Ratio Distribution (log2 W/H)")
    axes[0, 1].set_xlabel("log2(width / height)")
    axes[0, 1].set_ylabel("Density")
    axes[0, 1].legend(fontsize=8)

    tr_s_side = np.sqrt(col_f(tr_src, "height") * col_f(tr_src, "width"))
    tr_b_side = np.sqrt(col_f(tr_box, "height") * col_f(tr_box, "width"))
    bins_sz = np.linspace(0, 1200, 100)
    axes[1, 0].hist(np.clip(tr_s_side, 0, 1200), bins=bins_sz, density=True, alpha=0.55, label="Train Sources sqrt(H*W)")
    axes[1, 0].hist(np.clip(tr_b_side, 0, 1200), bins=bins_sz, density=True, alpha=0.55, color="#d95f02", label="Train Boxes sqrt(H*W)")
    axes[1, 0].axvline(224.0, color="crimson", ls="--", lw=1.2, label="224 px reference")
    axes[1, 0].set_title("Geometric Mean Side Length sqrt(H * W)")
    axes[1, 0].set_xlabel("Pixels (clipped at 1200)")
    axes[1, 0].set_ylabel("Density")
    axes[1, 0].legend(fontsize=8)

    # Native square padding fraction CDF
    def pad_cdf(arr_h: np.ndarray, arr_w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        s = np.maximum(arr_h, arr_w)
        pf = 1.0 - (arr_h * arr_w) / (s * s)
        xs = np.sort(pf)
        ys = np.linspace(0.0, 1.0, len(xs))
        step = max(1, len(xs) // 2000)
        return xs[::step], ys[::step]

    x_ts, y_ts = pad_cdf(col_f(tr_src, "height"), col_f(tr_src, "width"))
    x_tb, y_tb = pad_cdf(col_f(tr_box, "height"), col_f(tr_box, "width"))
    x_vb, y_vb = pad_cdf(col_f(va_box, "height"), col_f(va_box, "width"))
    axes[1, 1].plot(x_ts * 100, y_ts, label="Train Sources")
    axes[1, 1].plot(x_tb * 100, y_tb, label="Train XML Boxes")
    axes[1, 1].plot(x_vb * 100, y_vb, ls="--", label="Val XML Boxes")
    axes[1, 1].set_title("CDF of Square-Canvas External Padding (%)")
    axes[1, 1].set_xlabel("External Square Padding (%) = 100 * (1 - H*W / max(H,W)^2)")
    axes[1, 1].set_ylabel("Cumulative Fraction")
    axes[1, 1].legend(fontsize=8)

    fig.suptitle("ImageNet-1K CLS-LOC Real-Data Source & Target-Box Geometry Distributions", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p1 = figures_dir / "01_dimension_and_aspect_distributions.png"
    fig.savefig(p1, dpi=200)
    plt.close(fig)
    generated.append(str(p1))

    # 2. Source vs Target-Box Geometry Shifts
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    bh = col_f(tr_box, "height")
    bw = col_f(tr_box, "width")
    sh = col_f(tr_box, "source_height")
    sw = col_f(tr_box, "source_width")
    area_ratio = (bh * bw) / (sh * sw)
    w_ratio = bw / sw
    h_ratio = bh / sh
    log_ar_src = np.log2(sw / sh)
    log_ar_box = np.log2(bw / bh)

    axes[0].hist(area_ratio, bins=60, range=(0.0, 1.0), color="#1b9e77", alpha=0.8)
    axes[0].axvline(np.median(area_ratio), color="black", ls="--", label=f"Median={np.median(area_ratio):.3f}")
    axes[0].set_title("Box / Source Area Ratio (Train)")
    axes[0].set_xlabel("(box_H * box_W) / (src_H * src_W)")
    axes[0].set_ylabel("Box Count")
    axes[0].legend(fontsize=8)

    axes[1].hist(w_ratio, bins=50, range=(0.0, 1.0), alpha=0.55, label=f"Width ratio (med={np.median(w_ratio):.2f})")
    axes[1].hist(h_ratio, bins=50, range=(0.0, 1.0), alpha=0.55, label=f"Height ratio (med={np.median(h_ratio):.2f})")
    axes[1].set_title("Source-to-Box Dimension Ratios")
    axes[1].set_xlabel("Target Box / Source Image Ratio")
    axes[1].set_ylabel("Box Count")
    axes[1].legend(fontsize=8)

    hb = axes[2].hexbin(np.clip(log_ar_src, -2.5, 2.5), np.clip(log_ar_box, -2.5, 2.5), gridsize=45, cmap="viridis", mincnt=1, bins="log")
    axes[2].plot([-2.5, 2.5], [-2.5, 2.5], "r--", lw=1.0, label="y = x (no aspect shift)")
    axes[2].set_title("Source vs Box log2(W/H) (log10 density)")
    axes[2].set_xlabel("Source log2(W/H)")
    axes[2].set_ylabel("XML Box log2(W/H)")
    axes[2].legend(fontsize=8)
    fig.colorbar(hb, ax=axes[2], label="log10(count)")

    fig.suptitle("Source-Image vs Tight Target-Box Geometry Differences (592,214 Train Boxes)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    p2 = figures_dir / "02_source_vs_box_geometry_shifts.png"
    fig.savefig(p2, dpi=200)
    plt.close(fig)
    generated.append(str(p2))

    # 3. 1,000-Class Mean Aspect & Intra-Class Dispersion (§14)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))
    by_wnid_stats = {r["wnid"]: r for r in cls_tr_box["per_class"]}
    rows_cw = sorted(cw_tr_box["per_class"], key=lambda r: r["mean_log_aspect"])
    xs_c = np.arange(len(rows_cw))
    med_ar = np.array([r["median_aspect_ratio"] for r in rows_cw])
    iqr_lo = np.array([by_wnid_stats[r["wnid"]]["aspect_ratio_p25"] for r in rows_cw])
    iqr_hi = np.array([by_wnid_stats[r["wnid"]]["aspect_ratio_p75"] for r in rows_cw])

    axes[0].fill_between(xs_c, np.log2(iqr_lo), np.log2(iqr_hi), alpha=0.28, color="#386cb0", label="Exact IQR (P25–P75)")
    axes[0].plot(xs_c, np.log2(med_ar), color="#1f4e79", lw=1.2, label="Class Median log2(W/H)")
    axes[0].axhline(0.0, color="black", ls="--", lw=0.9)
    axes[0].set_title("1,000 Classes Sorted by Mean Aspect Ratio (Train Boxes)")
    axes[0].set_xlabel("Class Rank (0 .. 999)")
    axes[0].set_ylabel("log2(width / height)")
    axes[0].legend(fontsize=8)

    cv_ar = np.array([r["cv_aspect_ratio"] for r in rows_cw])
    fail35 = np.array([r["oracle_failure_fraction_gt35pct"] * 100.0 for r in rows_cw])
    red = np.array([r["theoretical_padding_reduction"] * 100.0 for r in rows_cw])
    sc = axes[1].scatter(cv_ar, fail35, c=red, cmap="plasma", s=12, alpha=0.75)
    axes[1].set_title("Intra-Class Aspect Dispersion vs Oracle Class-Mean Failure Rate")
    axes[1].set_xlabel("Intra-Class Aspect Ratio CV (std / mean)")
    axes[1].set_ylabel("% Samples Still Exceeding 35% Padding Under Oracle Class Mean")
    fig.colorbar(sc, ax=axes[1], label="Oracle Padding Reduction (%)")

    fig.suptitle("Class-Wise Mean Dimension Evaluation & Intra-Class Dispersion Across 1,000 Classes", fontsize=11, fontweight="bold")
    fig.tight_layout()
    p3 = figures_dir / "03_per_class_aspect_and_dispersion.png"
    fig.savefig(p3, dpi=200)
    plt.close(fig)
    generated.append(str(p3))

    # 4. Method A vs Method B vs Method C Bucketing Trade-Offs (Train Boxes & Val Boxes, Stride=16 tol=0.05)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    box_rows_16 = [
        r for r in bucketing_rows if r["dataset"] == "train_boxes" and r["alignment"] == 16 and abs(r["area_tolerance"] - 0.05) < 1e-6
    ]
    val_rows_16 = [
        r for r in bucketing_rows if r["dataset"] == "val_boxes_transfer" and r["alignment"] == 16 and abs(r["area_tolerance"] - 0.05) < 1e-6
    ]
    for method_key, label, marker in (
        ("method_a_square", "Method A: Fixed 224x224 Square", "s"),
        ("method_b_kmeans", "Method B: Log-Ratio K-Means", "o"),
        ("method_c_direct_opt", "Method C: Direct Optimization", "^"),
    ):
        pts_tr = sorted([r for r in box_rows_16 if r["method"] == method_key], key=lambda x: x["num_buckets"])
        pts_va = sorted([r for r in val_rows_16 if r["method"] == method_key], key=lambda x: x["num_buckets"])
        if pts_tr:
            axes[0].plot(
                [p["num_buckets"] for p in pts_tr],
                [p["mean_padding_fraction"] * 100 for p in pts_tr],
                marker=marker,
                lw=1.8,
                label=f"{label} (Train)",
            )
            axes[1].plot(
                [p["num_buckets"] for p in pts_tr],
                [p["p95_padding_fraction"] * 100 for p in pts_tr],
                marker=marker,
                lw=1.8,
                label=f"{label} (Train P95)",
            )
        if pts_va and method_key != "method_a_square":
            axes[0].plot(
                [p["num_buckets"] for p in pts_va],
                [p["mean_padding_fraction"] * 100 for p in pts_va],
                marker=marker,
                ls="--",
                lw=1.2,
                alpha=0.8,
                label=f"{label} (Val transfer)",
            )
    axes[0].set_title("Mean External Padding (%) vs Bucket Count K (Stride 16, +/-5% Area)")
    axes[0].set_xlabel("Selected Bucket Count K")
    axes[0].set_ylabel("Mean Padding Fraction (%)")
    axes[0].legend(fontsize=7.5)

    axes[1].set_title("95th-Percentile Padding (%) vs Bucket Count K (Train Boxes)")
    axes[1].set_xlabel("Selected Bucket Count K")
    axes[1].set_ylabel("P95 Padding Fraction (%)")
    axes[1].legend(fontsize=7.5)

    fig.suptitle("Exploratory Bucketing Comparison (592,214 Train Boxes, Val Strictly Held Out)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    p4 = figures_dir / "04_bucketing_method_comparison.png"
    fig.savefig(p4, dpi=200)
    plt.close(fig)
    generated.append(str(p4))

    # 5. Smoke tight-foreground vs counterfactual/native square vs bucketed padding proof
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    ids = smoke_tbl.column("instance_id").to_pylist()
    sh_s = col_f(smoke_tbl, "height")
    sw_s = col_f(smoke_tbl, "width")
    fg_a = col_f(smoke_tbl, "foreground_area")
    sq_a = col_f(smoke_tbl, "square_canvas_area") if "square_canvas_area" in smoke_tbl.column_names else (np.maximum(sh_s, sw_s) ** 2)
    fg_occ = (col_f(smoke_tbl, "foreground_occupancy_square_canvas") if "foreground_occupancy_square_canvas" in smoke_tbl.column_names else (fg_a / sq_a)) * 100.0
    int_bg = (col_f(smoke_tbl, "internal_non_object_bg_px") if "internal_non_object_bg_px" in smoke_tbl.column_names else (sh_s * sw_s - fg_a)) / sq_a * 100.0
    ext_sq = (col_f(smoke_tbl, "external_square_padding_fraction") if "external_square_padding_fraction" in smoke_tbl.column_names else (1.0 - (sh_s * sw_s) / sq_a)) * 100.0
    bucket_ext = np.array(smoke_bucketing["per_sample_bucket_padding_pct"], dtype=np.float64)

    x_pos = np.arange(len(ids))
    width_bar = 0.38
    ax.bar(x_pos - width_bar / 2, fg_occ, width_bar, label="Genuine Foreground (%) on Native Square", color="#2ca02c")
    ax.bar(x_pos - width_bar / 2, int_bg, width_bar, bottom=fg_occ, label="Internal Non-Object BG (%)", color="#ffbb78")
    ax.bar(x_pos - width_bar / 2, ext_sq, width_bar, bottom=fg_occ + int_bg, label="External Square Padding (%)", color="#d62728", alpha=0.8)
    ax.bar(x_pos + width_bar / 2, bucket_ext, width_bar, label="External Padding under Stride-16 Buckets (%)", color="#1f77b4")

    ax.set_xticks(x_pos)
    ax.set_xticklabels([s.replace("ILSVRC2012_val_", "val_") for s in ids], rotation=20, ha="right")
    ax.set_ylabel("Canvas Pixel Share (%)")
    ax.set_title("Smoke-v1.2 Tight-Foreground Decomposition vs Bucketed External Padding (7 Real Instances)")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    p5 = figures_dir / "05_smoke_foreground_decomposition.png"
    fig.savefig(p5, dpi=200)
    plt.close(fig)
    generated.append(str(p5))

    return generated


def run_analysis(args: argparse.Namespace) -> dict[str, Any]:
    t_start = time.perf_counter()
    out_dir = Path(args.output_dir).resolve()

    # Safety boundary: never write inside git repo or read-only input/dataset directories
    forbidden_parents = [
        REPO_ROOT.resolve(),
        Path(args.audit_dir).resolve(),
        Path("C:/OSR-Training/v1.3-c0").resolve(),
        Path("C:/OSR-Training/acquisition").resolve(),
        Path("C:/OSR-Training/acquisition").resolve(),
        Path("C:/OSR-Training/v1.3-c0").resolve(),
        Path("D:/OSR-Datasets/smoke-v1.2").resolve(),
        Path("D:/OSR-Datasets/inventory").resolve(),
        Path("D:/OSR-Datasets-v1.2").resolve(),
        Path("D:/OSR-Datasets-v1.3").resolve(),
        Path("D:/OSR-Datasets-v1.3-c0").resolve(),
    ]
    for fp in forbidden_parents:
        if out_dir == fp or out_dir.is_relative_to(fp):
            raise ValueError(f"Refusing to write analysis outputs inside protected path {fp}: {out_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    _, wnid_to_name, _ = load_devkit_classes(args.devkit_dir)

    cached_paths = {
        "train_sources": out_dir / "train_eligible_sources.parquet",
        "train_boxes": out_dir / "train_eligible_boxes.parquet",
        "val_sources": out_dir / "val_eligible_sources.parquet",
        "val_boxes": out_dir / "val_eligible_boxes.parquet",
    }

    reconciliation: dict[str, Any] = {}
    if args.reuse_cached_parquet and all(p.is_file() for p in cached_paths.values()):
        tr_src = pq.read_table(cached_paths["train_sources"])
        tr_box = pq.read_table(cached_paths["train_boxes"])
        va_src = pq.read_table(cached_paths["val_sources"])
        va_box = pq.read_table(cached_paths["val_boxes"])
        if (tr_src.num_rows, tr_box.num_rows, va_src.num_rows, va_box.num_rows) != (523115, 592214, 49921, 80364):
            raise ValueError("Cached Parquet row counts do not match verified ImageNet-1K audit counts")
        reconciliation = {"source": "cached_parquet", "counts": {"train_sources": 523115, "train_boxes": 592214, "val_sources": 49921, "val_boxes": 80364}}
    else:
        audit_data = load_audit_geometry(
            audit_dir=args.audit_dir,
            devkit_dir=args.devkit_dir,
            train_xml=args.train_xml,
            val_xml=args.val_xml,
            split="both",
            verify_expected_counts=True,
        )
        tr_src = audit_data["splits"]["train"]["sources"]
        tr_box = audit_data["splits"]["train"]["boxes"]
        va_src = audit_data["splits"]["validation"]["sources"]
        va_box = audit_data["splits"]["validation"]["boxes"]
        reconciliation = {
            "source": "fresh_audit_join",
            "train": audit_data["splits"]["train"]["reconciliation"],
            "validation": audit_data["splits"]["validation"]["reconciliation"],
        }
        write_parquet_atomic(tr_src, cached_paths["train_sources"])
        write_parquet_atomic(tr_box, cached_paths["train_boxes"])
        write_parquet_atomic(va_src, cached_paths["val_sources"])
        write_parquet_atomic(va_box, cached_paths["val_boxes"])
        print(f"Loaded and cached audit Parquets in {time.perf_counter() - t_start:.1f}s", flush=True)

    # Compute 1,000-class & overall geometry statistics strictly separately for train and val
    stats_tr_src = compute_geometry_statistics(tr_src, class_names=wnid_to_name)
    stats_tr_box = compute_geometry_statistics(tr_box, class_names=wnid_to_name)
    stats_va_src = compute_geometry_statistics(va_src, class_names=wnid_to_name)
    stats_va_box = compute_geometry_statistics(va_box, class_names=wnid_to_name)
    print(f"Computed 1,000-class geometry stats in {time.perf_counter() - t_start:.1f}s", flush=True)

    for key, st in (
        ("train_sources", stats_tr_src),
        ("train_boxes", stats_tr_box),
        ("val_sources", stats_va_src),
        ("val_boxes", stats_va_box),
    ):
        _write_csv_from_dicts(st["per_class"], out_dir / f"class_summary_{key}.csv")
        write_parquet_atomic(pa.Table.from_pylist(st["per_class"]), out_dir / f"class_summary_{key}.parquet")

    # Smoke-v1.2 tight-foreground vs square-canvas & mask proof
    smoke_tbl, smoke_meta = load_foreground_parquet_geometry(args.smoke_parquet, verify_masks=True)
    smoke_stats = compute_geometry_statistics(smoke_tbl, class_names=wnid_to_name)
    smoke_rows = smoke_tbl.to_pylist()
    _write_csv_from_dicts(smoke_rows, out_dir / "smoke_v1_2_foreground_geometry.csv")
    write_parquet_atomic(smoke_tbl, out_dir / "smoke_v1_2_foreground_geometry.parquet")

    optional_fg_summary: dict[str, Any] | None = None
    fg_split_tables: dict[str, pa.Table] = {}
    if args.foreground_parquet:
        fg_splits_out: dict[str, Any] = {}
        fg_all_meta: dict[str, Any] = {}
        for sp_name in ("train", "validation"):
            sp_tbl, sp_meta = load_foreground_parquet_geometry(
                args.foreground_parquet, split_filter=sp_name, verify_masks=False
            )
            fg_all_meta[sp_name] = sp_meta
            if sp_tbl.num_rows == 0:
                continue
            fg_split_tables[sp_name] = sp_tbl
            sp_stats = compute_geometry_statistics(sp_tbl, class_names=wnid_to_name)
            _write_csv_from_dicts(sp_stats["per_class"], out_dir / f"class_summary_foreground_{sp_name}.csv")
            write_parquet_atomic(
                pa.Table.from_pylist(sp_stats["per_class"]),
                out_dir / f"class_summary_foreground_{sp_name}.parquet",
            )
            fg_splits_out[sp_name] = _summarize_foreground_split_details(
                sp_name, sp_tbl, sp_stats, wnid_to_name=wnid_to_name
            )
            _write_json_atomic(fg_splits_out[sp_name], out_dir / f"foreground_geometry_{sp_name}.json")

        # Compatibility summary file when at least one split exists
        if fg_split_tables:
            combined_fg_tbl = pa.concat_tables(list(fg_split_tables.values()))
            combined_fg_stats = compute_geometry_statistics(combined_fg_tbl, class_names=wnid_to_name)
            _write_csv_from_dicts(combined_fg_stats["per_class"], out_dir / "class_summary_foreground_parquet.csv")
            bucket_opt_meta = _build_bucket_optimization_metadata(fg_split_tables, fg_splits_out)
            _write_json_atomic(bucket_opt_meta, out_dir / "bucket_optimization_metadata.json")
            optional_fg_summary = {
                "parquet_path": str(args.foreground_parquet),
                "load_summary_by_split": fg_all_meta,
                "splits": fg_splits_out,
                "combined_overall": combined_fg_stats["overall"],
                "bucket_optimization_metadata_path": str(out_dir / "bucket_optimization_metadata.json"),
                "final_buckets_fitted": False,
                "class_noise_atlases_published": False,
            }
        else:
            optional_fg_summary = {
                "parquet_path": str(args.foreground_parquet),
                "load_summary_by_split": fg_all_meta,
                "splits": {},
                "final_buckets_fitted": False,
                "class_noise_atlases_published": False,
            }

    # Class-wise mean dimension analysis (§14) on training sources and boxes
    tr_src_arr = _table_arrays(tr_src)
    tr_box_arr = _table_arrays(tr_box)
    va_src_arr = _table_arrays(va_src)
    va_box_arr = _table_arrays(va_box)

    cw_tr_src = evaluate_classwise_mean_dimensions(
        tr_src_arr["heights"], tr_src_arr["widths"], tr_src_arr["wnids"], class_names=wnid_to_name
    )
    cw_tr_box = evaluate_classwise_mean_dimensions(
        tr_box_arr["heights"], tr_box_arr["widths"], tr_box_arr["wnids"], class_names=wnid_to_name
    )
    for key, cw in (("train_sources", cw_tr_src), ("train_boxes", cw_tr_box)):
        _write_csv_from_dicts(cw["per_class"], out_dir / f"classwise_mean_dimension_analysis_{key}.csv")
        write_parquet_atomic(pa.Table.from_pylist(cw["per_class"]), out_dir / f"classwise_mean_dimension_analysis_{key}.parquet")

    # Exploratory Bucketing Benchmark (strictly fitted on train, never on validation!)
    benchmark_rows: list[dict[str, Any]] = []
    benchmark_details: list[dict[str, Any]] = []

    configs_to_run = [
        {"alignment": 16, "min_side": 64, "max_side": 512, "area_tolerance": 0.0, "ks": (2, 3)},
        {"alignment": 16, "min_side": 64, "max_side": 512, "area_tolerance": 0.05, "ks": (2, 4, 8, 12, 16)},
        {"alignment": 32, "min_side": 64, "max_side": 512, "area_tolerance": 0.05, "ks": (2, 4, 8)},
    ]

    sample_datasets = [
        ("train_sources", tr_src_arr, "val_sources_transfer", va_src_arr),
        ("train_boxes", tr_box_arr, "val_boxes_transfer", va_box_arr),
    ]

    sampler_audit_8_boxes: dict[str, Any] = {}

    for tr_name, tr_arr, va_name, va_arr in sample_datasets:
        for cfg in configs_to_run:
            align = cfg["alignment"]
            tol = cfg["area_tolerance"]
            base_kw = dict(
                target_area=50176,
                alignment=align,
                min_side=cfg["min_side"],
                max_side=cfg["max_side"],
                area_tolerance=tol,
                split="train",
                exploratory=True,
            )
            # Method A baseline
            m_a = explore_buckets(tr_arr["heights"], tr_arr["widths"], method="square", k=1, **base_kw)
            eval_a_tr = evaluate_bucketing(
                tr_arr["heights"], tr_arr["widths"], m_a, batch_size=args.batch_size, wnids=tr_arr["wnids"]
            )
            eval_a_va = evaluate_bucketing(
                va_arr["heights"], va_arr["widths"], m_a, batch_size=args.batch_size, wnids=va_arr["wnids"]
            )
            for ds_label, ev, mod in ((tr_name, eval_a_tr, m_a), (va_name, eval_a_va, m_a)):
                row = {
                    "dataset": ds_label,
                    "alignment": align,
                    "area_tolerance": tol,
                    "k_requested": 1,
                    "num_buckets": ev["num_buckets"],
                    "method": ev["method"],
                    "assignment_rule": ev["assignment_rule"],
                    "mean_padding_fraction": ev["mean_padding_fraction"],
                    "aggregate_padding_fraction": ev["aggregate_padding_fraction"],
                    "p50_padding_fraction": ev["padding_fraction_percentiles"]["p50"],
                    "p95_padding_fraction": ev["padding_fraction_percentiles"]["p95"],
                    "mean_tokens_p16": ev["patch_tokens"]["patch_16"]["mean_tokens_per_image"],
                    "batch_utilization": ev["batch_utilization"],
                    "partial_batches": ev["partial_batches"],
                    "fit_runtime_seconds": mod["fit_metadata"]["fit_runtime_seconds"],
                    "buckets_json": json.dumps(ev["buckets"]),
                }
                benchmark_rows.append(row)
                benchmark_details.append({"summary": row, "governance": mod["governance"], "full_eval": ev})

            for k_val in cfg["ks"]:
                for m_name in ("kmeans", "direct"):
                    try:
                        mod = explore_buckets(
                            tr_arr["heights"], tr_arr["widths"], method=m_name, k=k_val, min_population=50, **base_kw
                        )
                    except ValueError:
                        continue
                    ev_tr = evaluate_bucketing(
                        tr_arr["heights"], tr_arr["widths"], mod, batch_size=args.batch_size, wnids=tr_arr["wnids"]
                    )
                    ev_va = evaluate_bucketing(
                        va_arr["heights"], va_arr["widths"], mod, batch_size=args.batch_size, wnids=va_arr["wnids"]
                    )
                    if tr_name == "train_boxes" and align == 16 and tol == 0.05 and k_val == 8 and m_name == "direct":
                        assigned_tr = assign_buckets(tr_arr["heights"], tr_arr["widths"], mod)
                        sampler = BucketBatchSampler(
                            assigned_tr["assigned_buckets"], batch_size=args.batch_size, training=True, epoch=0
                        )
                        sampler_audit_8_boxes = {
                            "utilization": sampler.utilization_report(),
                            "class_mixing": sampler.audit_class_mixing(tr_arr["wnids"]),
                        }
                    for ds_label, ev in ((tr_name, ev_tr), (va_name, ev_va)):
                        row = {
                            "dataset": ds_label,
                            "alignment": align,
                            "area_tolerance": tol,
                            "k_requested": k_val,
                            "num_buckets": ev["num_buckets"],
                            "method": ev["method"],
                            "assignment_rule": ev["assignment_rule"],
                            "mean_padding_fraction": ev["mean_padding_fraction"],
                            "aggregate_padding_fraction": ev["aggregate_padding_fraction"],
                            "p50_padding_fraction": ev["padding_fraction_percentiles"]["p50"],
                            "p95_padding_fraction": ev["padding_fraction_percentiles"]["p95"],
                            "mean_tokens_p16": ev["patch_tokens"]["patch_16"]["mean_tokens_per_image"],
                            "batch_utilization": ev["batch_utilization"],
                            "partial_batches": ev["partial_batches"],
                            "fit_runtime_seconds": mod["fit_metadata"]["fit_runtime_seconds"],
                            "buckets_json": json.dumps(ev["buckets"]),
                        }
                        benchmark_rows.append(row)
                        benchmark_details.append(
                            {
                                "summary": row,
                                "governance": mod["governance"],
                                "fit_metadata": mod["fit_metadata"],
                                "full_eval": ev,
                            }
                        )

    _write_csv_from_dicts(benchmark_rows, out_dir / "bucketing_exploratory_comparison.csv")
    _write_json_atomic({"rows": benchmark_details}, out_dir / "bucketing_exploratory_comparison.json")

    # Smoke tight-foreground bucketing check (using train_boxes K=8 direct model purely via observable dims)
    k8_models = [
        d for d in benchmark_details
        if d["summary"]["dataset"] == "train_boxes"
        and d["summary"]["alignment"] == 16
        and abs(d["summary"]["area_tolerance"] - 0.05) < 1e-6
        and d["summary"]["k_requested"] == 8
        and d["summary"]["method"] == "method_c_direct_opt"
    ]
    smoke_arr = _table_arrays(smoke_tbl)
    smoke_fg_areas = smoke_tbl.column("foreground_area").to_numpy(zero_copy_only=False).astype(np.int64)
    smoke_buckets = json.loads(k8_models[0]["summary"]["buckets_json"]) if k8_models else [[224, 224]]
    smoke_model_stub = {"method": "method_c_direct_opt", "assignment_rule": "min_padding", "buckets": smoke_buckets}
    smoke_assign = assign_buckets(smoke_arr["heights"], smoke_arr["widths"], smoke_model_stub)
    smoke_eval = evaluate_bucketing(
        smoke_arr["heights"],
        smoke_arr["widths"],
        smoke_model_stub,
        batch_size=2,
        wnids=smoke_arr["wnids"],
        foreground_areas=smoke_fg_areas,
    )
    smoke_bucketing = {
        "eval": smoke_eval,
        "per_sample_bucket_padding_pct": (smoke_assign["padding_fractions"] * 100.0).tolist(),
        "assigned_buckets": smoke_assign["assigned_buckets"],
    }

    # Canonical 1,000-WNID E5 noise manifest & full-dataset exposure comparison (§10B, §20, §21)
    from experiments.exposure import EXPOSURE_POLICIES, PENDING_REVIEW_STATUS as EXP_PENDING
    from experiments.noise import ClassNoiseGenerator, load_canonical_wnids
    from experiments.resampling import audit_resampling
    from storage import load_instance_rgb_and_mask

    canonical_wnids = load_canonical_wnids(Path(args.devkit_dir) / "meta.mat", expected_count=1000)
    noise_gen = ClassNoiseGenerator(canonical_wnids)
    noise_manifest = noise_gen.save_manifest(out_dir / "class_noise_manifest_v1.json", reference_shape=(224, 224), strict=True)

    # Full verified train (523,115 sources / 592,214 boxes) & val multi-instance exposure analysis
    def _compute_cohort_exposure(src_tbl: pa.Table, box_tbl: pa.Table) -> dict[str, Any]:
        sids = src_tbl.column("source_image_id").to_pylist()
        swnids = src_tbl.column("wnid").to_pylist()
        nboxes = src_tbl.column("num_boxes").to_numpy(zero_copy_only=False).astype(np.int64)
        hist = {str(int(k)): int(v) for k, v in zip(*np.unique(nboxes, return_counts=True))}

        from collections import Counter

        rep_cls: Counter[str] = Counter()
        rot_cls: Counter[str] = Counter()
        for w, nb in zip(swnids, nboxes):
            rep_cls[w] += int(nb)
            rot_cls[w] += 1

        max_boxes = int(nboxes.max()) if nboxes.size else 0
        total_sources = int(len(sids))
        total_instances = int(nboxes.sum())
        rep_vals = np.array([rep_cls[w] for w in sorted(rep_cls)], dtype=np.float64)
        rot_vals = np.array([rot_cls[w] for w in sorted(rot_cls)], dtype=np.float64)

        per_class_rows = []
        for w in sorted(rep_cls):
            r_cnt = int(rep_cls[w])
            b_cnt = int(rot_cls[w])
            per_class_rows.append(
                {
                    "wnid": w,
                    "class_name": wnid_to_name.get(w, ""),
                    "repeat_per_instance_exposures": r_cnt,
                    "source_balanced_rotation_exposures": b_cnt,
                    "extra_multi_box_exposures": r_cnt - b_cnt,
                    "repeat_to_source_ratio": round(r_cnt / b_cnt, 6) if b_cnt else 0.0,
                }
            )
        return {
            "review_status": EXP_PENDING,
            "selected_policy": None,
            "unique_sources": total_sources,
            "total_eligible_instances": total_instances,
            "multi_instance_sources": int((nboxes > 1).sum()),
            "multi_instance_source_fraction": float((nboxes > 1).mean()) if nboxes.size else 0.0,
            "max_boxes_per_source": max_boxes,
            "boxes_per_source_histogram": hist,
            "policies": {
                EXPOSURE_POLICIES[0]: {
                    "exposures_per_epoch": total_instances,
                    "source_weight_min": 1,
                    "source_weight_max": max_boxes,
                    "source_weight_mean": float(nboxes.mean()) if nboxes.size else 0.0,
                    "epochs_for_full_instance_coverage": 1,
                    "class_exposure_min": int(rep_vals.min()) if rep_vals.size else 0,
                    "class_exposure_max": int(rep_vals.max()) if rep_vals.size else 0,
                    "class_exposure_mean": float(rep_vals.mean()) if rep_vals.size else 0.0,
                    "class_imbalance_ratio": float(rep_vals.max() / rep_vals.min()) if rep_vals.size and rep_vals.min() > 0 else None,
                    "class_exposure_cv": float(rep_vals.std() / rep_vals.mean()) if rep_vals.size else 0.0,
                },
                EXPOSURE_POLICIES[1]: {
                    "exposures_per_epoch": total_sources,
                    "source_weight_min": 1,
                    "source_weight_max": 1,
                    "source_weight_mean": 1.0,
                    "epochs_for_full_instance_coverage": max_boxes,
                    "class_exposure_min": int(rot_vals.min()) if rot_vals.size else 0,
                    "class_exposure_max": int(rot_vals.max()) if rot_vals.size else 0,
                    "class_exposure_mean": float(rot_vals.mean()) if rot_vals.size else 0.0,
                    "class_imbalance_ratio": float(rot_vals.max() / rot_vals.min()) if rot_vals.size and rot_vals.min() > 0 else None,
                    "class_exposure_cv": float(rot_vals.std() / rot_vals.mean()) if rot_vals.size else 0.0,
                },
            },
            "per_class_rows": per_class_rows,
        }

    exp_train = _compute_cohort_exposure(tr_src, tr_box)
    exp_val = _compute_cohort_exposure(va_src, va_box)
    _write_csv_from_dicts(exp_train.pop("per_class_rows"), out_dir / "class_exposure_comparison_train.csv")
    _write_csv_from_dicts(exp_val.pop("per_class_rows"), out_dir / "class_exposure_comparison_val.csv")
    exposure_cohort_summary = {"train": exp_train, "validation": exp_val}
    _write_json_atomic(exposure_cohort_summary, out_dir / "exposure_cohort_comparison.json")

    # Resampling audit across ALL 7 real smoke-v1.2 foreground instances (§21)
    smoke_pq_path = Path(args.smoke_parquet)
    smoke_fg_root = smoke_pq_path.parents[1]
    smoke_raw_tbl = pq.read_table(smoke_pq_path)
    smoke_raw_rows = smoke_raw_tbl.to_pylist()
    smoke_resampling_per_instance: list[dict[str, Any]] = []
    from experiments.resampling import RESAMPLE_MODES, recover_tight_rectangle

    for idx_r, raw_row in enumerate(smoke_raw_rows):
        c_rgb, c_mask = load_instance_rgb_and_mask(smoke_fg_root, raw_row, verify_hashes=True)
        rect_rgb, rect_mask = recover_tight_rectangle(c_rgb, c_mask, raw_row)
        tgt = smoke_assign["assigned_buckets"][idx_r]
        aud = audit_resampling(rect_rgb, rect_mask, tgt)
        smoke_resampling_per_instance.append(
            {
                "instance_id": raw_row["instance_id"],
                "wnid": raw_row["wnid"],
                "tight_rect_hw": list(rect_rgb.shape[:2]),
                "target_hw": list(tgt),
                "variants": aud["variants"],
            }
        )
    resampling_summary_by_mode: dict[str, Any] = {}
    for rmode in RESAMPLE_MODES:
        bleeds = [r["variants"][rmode]["boundary_bg_bleed_mae"] for r in smoke_resampling_per_instance]
        fg_errs = [r["variants"][rmode]["boundary_fg_error_mae"] for r in smoke_resampling_per_instance]
        thins = [r["variants"][rmode]["thin_component_survival"] for r in smoke_resampling_per_instance if r["variants"][rmode]["thin_component_survival"] is not None]
        smalls = [r["variants"][rmode]["small_object_retention"] for r in smoke_resampling_per_instance if r["variants"][rmode]["small_object_retention"] is not None]
        aligned = all(bool(r["variants"][rmode]["mask_image_aligned"]) for r in smoke_resampling_per_instance)
        e4_e5_eq = all(bool(r["variants"][rmode]["e4_e5_foreground_equal"]) for r in smoke_resampling_per_instance)
        resampling_summary_by_mode[rmode] = {
            "mean_boundary_bg_bleed_mae": float(np.mean(bleeds)),
            "max_boundary_bg_bleed_mae": float(np.max(bleeds)),
            "mean_boundary_fg_error_mae": float(np.mean(fg_errs)),
            "mean_thin_component_survival": float(np.mean(thins)) if thins else None,
            "mean_small_object_retention": float(np.mean(smalls)) if smalls else None,
            "all_mask_image_aligned": aligned,
            "all_e4_e5_foreground_equal": e4_e5_eq,
        }
    smoke_resampling_audit = {
        "review_status": EXP_PENDING,
        "instance_count": len(smoke_resampling_per_instance),
        "aggregate_by_mode": resampling_summary_by_mode,
        "per_instance": smoke_resampling_per_instance,
    }
    _write_json_atomic(smoke_resampling_audit, out_dir / "smoke_v1_2_resampling_audit.json")

    # Prototype fixture parity check if available
    fixture_file = REPO_ROOT / "tests" / "fixtures" / "bucket_fixture.json"
    prototype_parity = (
        verify_prototype_fixture_parity(str(fixture_file))
        if fixture_file.is_file()
        else verify_prototype_fixture_parity(None)
    )

    # Compatibility matrix inspection (read-only)
    compat_matrix = inspect_architecture_compatibility(REPO_ROOT, verify_files=True, verify_external_libs=True)
    _write_json_atomic(compat_matrix, out_dir / "architecture_compatibility_matrix.json")
    _atomic_write_bytes(
        out_dir / "architecture_compatibility_matrix.md",
        (format_compatibility_markdown(compat_matrix) + "\n").encode("utf-8"),
    )

    figures: list[str] = []
    if not args.skip_plots:
        figures = _generate_figures(
            out_dir / "figures",
            tr_src=tr_src,
            tr_box=tr_box,
            va_src=va_src,
            va_box=va_box,
            cls_tr_src=stats_tr_src,
            cls_tr_box=stats_tr_box,
            cw_tr_box=cw_tr_box,
            bucketing_rows=benchmark_rows,
            smoke_tbl=smoke_tbl,
            smoke_bucketing=smoke_bucketing,
        )
        if fg_split_tables:
            figures.extend(_generate_foreground_figures(out_dir / "figures", fg_split_tables))

    master_summary = {
        "output_dir": str(out_dir),
        "runtime_seconds": round(time.perf_counter() - t_start, 3),
        "reconciliation": reconciliation,
        "overall_geometry": {
            "train_sources": stats_tr_src["overall"],
            "train_boxes": stats_tr_box["overall"],
            "val_sources": stats_va_src["overall"],
            "val_boxes": stats_va_box["overall"],
            "smoke_v1_2_foreground": {"load_summary": smoke_meta, "overall": smoke_stats["overall"]},
            "optional_foreground_parquet": optional_fg_summary,
        },
        "classwise_mean_dimension_analysis": {
            "train_sources": {k: v for k, v in cw_tr_src.items() if k != "per_class"},
            "train_boxes": {k: v for k, v in cw_tr_box.items() if k != "per_class"},
        },
        "bucketing_comparison_table": benchmark_rows,
        "sampler_k8_train_boxes_audit": sampler_audit_8_boxes,
        "smoke_tight_foreground_bucketing": smoke_bucketing,
        "class_noise_manifest_summary": {
            "canonical_class_count": noise_manifest["canonical_class_count"],
            "seed_collision_count": noise_manifest["seed_collision_count"],
            "pattern_collision_count": noise_manifest["pattern_collision_count"],
            "duplicate_check_passed": noise_manifest["duplicate_check_passed"],
            "manifest_path": str(out_dir / "class_noise_manifest_v1.json"),
        },
        "exposure_cohort_comparison": exposure_cohort_summary,
        "smoke_resampling_audit_summary": {
            "instance_count": smoke_resampling_audit["instance_count"],
            "aggregate_by_mode": resampling_summary_by_mode,
        },
        "prototype_fixture_parity": prototype_parity.get("fixture_comparisons"),
        "compatibility_summary": {
            "all_repo_references_verified": compat_matrix["all_repo_references_verified"],
            "rectangular_ready_as_implemented": compat_matrix["rectangular_ready_as_implemented"],
            "fixed_224_as_implemented": compat_matrix["fixed_224_as_implemented"],
            "bucket_alignment_summary": compat_matrix["bucket_alignment_summary"],
        },
        "generated_figures": figures,
    }
    _write_json_atomic(master_summary, out_dir / "geometry_analysis_summary.json")
    return master_summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("C:/OSR-Training/analysis"))
    parser.add_argument("--audit-dir", type=Path, default=Path("C:/OSR-Training/acquisition/inventory/dataset-audit"))
    parser.add_argument("--devkit-dir", type=Path, default=Path("C:/OSR-Training/acquisition/devkit/data"))
    parser.add_argument(
        "--train-xml",
        type=Path,
        default=Path("C:/OSR-Training/acquisition/downloads/completed/ILSVRC2012_bbox_train_v2.tar.gz"),
    )
    parser.add_argument(
        "--val-xml",
        type=Path,
        default=Path("C:/OSR-Training/acquisition/external/ILSVRC2012_bbox_val_v3.tgz"),
    )
    parser.add_argument(
        "--smoke-parquet",
        type=Path,
        default=Path("C:/OSR-Training/acquisition/smoke-v1.2/ImageNet-Instance-Foreground/annotations/metadata.parquet"),
    )
    parser.add_argument("--foreground-parquet", type=Path, default=None)
    parser.add_argument("--reuse-cached-parquet", action="store_true")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--skip-plots", action="store_true")
    args = parser.parse_args(argv)
    summary = run_analysis(args)
    print(
        json.dumps(
            {
                "output_dir": summary["output_dir"],
                "runtime_seconds": summary["runtime_seconds"],
                "compatibility_refs_verified": summary["compatibility_summary"]["all_repo_references_verified"],
                "figures_count": len(summary["generated_figures"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
