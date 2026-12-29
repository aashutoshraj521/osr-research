"""Verify DynamicDataset (E1-E5 and deterministic evaluation views) on smoke-v1.3 native tight rectangles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import torch  # Import torch before numpy/pyarrow on Windows.
import numpy as np
import pyarrow.parquet as pq
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
_src_norm = str(SRC_DIR.resolve()).casefold()
sys.path[:] = [p for p in sys.path if str(Path(p).resolve()).casefold() != _src_norm]
sys.path.insert(0, str(SRC_DIR))
from workspace import DATASET_ROOT, live_path, check_config_paths

from experiments.atlas import atlas_generator, atlas_geometry  # noqa: E402
from experiments.bucketing import generate_candidate_buckets  # noqa: E402
from experiments.conditions import normalize_uint8_to_chw_float32  # noqa: E402
from experiments.dynamic import Augmentation, render  # noqa: E402
from experiments.noise import load_canonical_wnids  # noqa: E402
from resnet50.buckets import CONSTRAINTS  # noqa: E402
from resnet50.data import DynamicDataset, read_geometry  # noqa: E402
from storage import decode, load_instance_rgb_and_mask  # noqa: E402


def verify_smoke_v13(
    *,
    config_path: Path = Path("configs/production.yaml"),
    smoke_dir: Path | None = None,
    legacy_smoke_dir: Path = Path("C:/OSR-Training/acquisition/smoke-v1.2"),
    devkit_dir: Path | None = None,
    epochs: int = 8,
) -> dict[str, Any]:
    cfg = yaml.safe_load(live_path(config_path).read_text(encoding="utf-8"))
    check_config_paths(cfg)
    if smoke_dir is not None:
        smoke_root = live_path(smoke_dir)
    else:
        pv_cfg = str(cfg.get("preprocessing_version", "1.2"))
        strat_cfg = str(cfg.get("component_filtering_strategy") or ("C0" if pv_cfg == "1.3" else "C2"))
        default_smoke = "smoke-v1.3-c0" if (str(cfg.get("schema_version", "1.3.0")) == "1.3.0" and strat_cfg == "C0") else "smoke-v1.3"
        smoke_root = (live_path(cfg.get("destination") or DATASET_ROOT) / str(cfg.get("smoke_dir", default_smoke))).resolve()
    legacy_smoke_root = live_path(legacy_smoke_dir)

    devkit = Path(devkit_dir) if devkit_dir is not None else Path(cfg["devkit"])
    fg_root = smoke_root / "ImageNet-Instance-Foreground"
    bbox_root = smoke_root / "ImageNet-BBox"
    manifest = fg_root / "annotations" / "metadata.parquet"
    if not manifest.is_file():
        raise FileNotFoundError(f"Missing smoke-v1.3 metadata.parquet: {manifest}")

    legacy_fg_root = legacy_smoke_root / "ImageNet-Instance-Foreground"
    legacy_bbox_root = legacy_smoke_root / "ImageNet-BBox"
    legacy_manifest = legacy_fg_root / "annotations" / "metadata.parquet"
    if not legacy_manifest.is_file():
        raise FileNotFoundError(f"Missing legacy smoke-v1.2 metadata.parquet: {legacy_manifest}")

    rows = pq.read_table(manifest).to_pylist()
    if len(rows) != 7:
        raise ValueError(f"Expected 7 smoke-v1.3 instances, found {len(rows)}")

    legacy_rows = pq.read_table(legacy_manifest).to_pylist()
    if len(legacy_rows) != 7:
        raise ValueError(f"Expected 7 legacy smoke-v1.2 instances, found {len(legacy_rows)}")

    rows_by_id: dict[str, dict[str, Any]] = {}
    for r in rows:
        iid = r["instance_id"]
        if iid in rows_by_id:
            raise ValueError(f"Duplicate smoke-v1.3 instance_id: {iid}")
        rows_by_id[iid] = r

    legacy_by_id: dict[str, dict[str, Any]] = {}
    for lr in legacy_rows:
        if lr.get("schema_version") != "1.2.0":
            raise ValueError(
                f"Expected legacy schema_version '1.2.0', got {lr.get('schema_version')!r}"
            )
        iid = lr["instance_id"]
        if iid in legacy_by_id:
            raise ValueError(f"Duplicate legacy smoke-v1.2 instance_id: {iid}")
        legacy_by_id[iid] = lr

    if set(rows_by_id.keys()) != set(legacy_by_id.keys()):
        raise ValueError(
            f"Instance ID mismatch between smoke-v1.3 and smoke-v1.2: "
            f"v1.3-only={sorted(set(rows_by_id) - set(legacy_by_id))}, "
            f"v1.2-only={sorted(set(legacy_by_id) - set(rows_by_id))}"
        )

    # Detect component filtering strategy from metadata / manifest
    strategies_seen = {str(r.get("component_filtering_strategy") or "C2") for r in rows}
    if len(strategies_seen) != 1 or not (strategies_seen <= {"C0", "C2"}):
        raise ValueError(f"Expected uniform C0 or C2 component_filtering_strategy, found {sorted(strategies_seen)}")
    detected_strategy = next(iter(strategies_seen))
    pvs_seen = {str(r.get("preprocessing_version") or "1.2") for r in rows}
    if len(pvs_seen) != 1:
        raise ValueError(f"Mixed preprocessing_version values in {manifest}: {sorted(pvs_seen)}")
    detected_pv = next(iter(pvs_seen))
    repro_path = fg_root / "reports" / "REPRODUCIBILITY_MANIFEST.json"
    if repro_path.is_file():
        repro = json.loads(repro_path.read_text(encoding="utf-8"))
        repro_strat = repro.get("component_filtering_strategy")
        if repro_strat is not None and repro_strat != detected_strategy:
            raise ValueError(f"Manifest strategy {repro_strat!r} != metadata strategy {detected_strategy!r}")

    # Verify v1.3.0 native tight rectangular invariants, source-relative RGB, and method-aware legacy 1.2.0 parity
    legacy_exact_parity_ids: set[str] = set()
    c2_diff_details: list[dict[str, Any]] = []
    for r in rows:
        iid = r["instance_id"]
        if r.get("schema_version") != "1.3.0":
            raise ValueError(f"Expected schema_version '1.3.0', got {r.get('schema_version')!r}")
        if r.get("storage_layout") != "native_tight_rect_v1":
            raise ValueError(f"Expected storage_layout 'native_tight_rect_v1', got {r.get('storage_layout')!r}")
        if r.get("stored_height") != r.get("crop_h") or r.get("stored_width") != r.get("crop_w"):
            raise ValueError(f"stored_height/width mismatch for {iid}")
        for k in ("canvas_size", "pad_top", "pad_bottom", "pad_left", "pad_right", "dx", "dy"):
            if r.get(k) is not None:
                raise ValueError(f"Expected {k} to be None under 1.3.0 for {iid}")
        if detected_strategy == "C0":
            if (
                r.get("preprocessing_version") != "1.3"
                or r.get("feature_extractor_architecture") != "none"
                or r.get("feature_extractor_checkpoint") != "none"
                or r.get("similarity_threshold") is not None
                or list(r.get("rejected_component_ids") or []) != []
                or int(r["raw_mask_area_px"]) != int(r["component_filtered_mask_area_px"])
            ):
                raise ValueError(f"C0 metadata invariant failure for {iid}")

        rgb_v13, mask_v13 = load_instance_rgb_and_mask(fg_root, r, verify_hashes=True)
        ch_cur, cw_cur = int(r["crop_h"]), int(r["crop_w"])
        cx0_cur, cy0_cur = int(r["crop_x0"]), int(r["crop_y0"])
        if rgb_v13.shape != (ch_cur, cw_cur, 3) or mask_v13.shape != (ch_cur, cw_cur):
            raise ValueError(f"Loaded shape mismatch for {iid}")
        src_orig_rgb = decode((bbox_root / r["bbox_image_path"]).read_bytes())[0]
        src_crop = src_orig_rgb[cy0_cur : cy0_cur + ch_cur, cx0_cur : cx0_cur + cw_cur]
        assert np.array_equal(rgb_v13[mask_v13], src_crop[mask_v13]), f"Source-relative RGB mismatch for {iid}"
        assert not rgb_v13[~mask_v13].any(), f"Non-black exterior RGB pixel for {iid}"

        lr = legacy_by_id[iid]
        cur_rej = list(r.get("rejected_component_ids") or [])
        leg_rej = list(lr.get("rejected_component_ids") or [])
        if set(cur_rej) == set(leg_rej):
            legacy_exact_parity_ids.add(iid)
            for k in ("crop_h", "crop_w", "crop_x0", "crop_y0", "foreground_pixel_count"):
                if int(r[k]) != int(lr[k]):
                    raise ValueError(f"Legacy {k} mismatch for {iid}: v1.3={r[k]!r} != v1.2={lr[k]!r}")
            if lr.get("pad_top") is None or lr.get("pad_left") is None or lr.get("canvas_size") is None:
                raise ValueError(f"Legacy smoke-v1.2 record missing square padding metadata for {iid}")

            rgb_v12_sq, mask_v12_sq = load_instance_rgb_and_mask(legacy_fg_root, lr, verify_hashes=True)
            pt, pl = int(lr["pad_top"]), int(lr["pad_left"])
            ch, cw = int(lr["crop_h"]), int(lr["crop_w"])
            if pt < 0 or pl < 0 or pt + ch > rgb_v12_sq.shape[0] or pl + cw > rgb_v12_sq.shape[1]:
                raise ValueError(f"Invalid legacy padding bounds for {iid}")
            rgb_v12 = rgb_v12_sq[pt : pt + ch, pl : pl + cw]
            mask_v12 = mask_v12_sq[pt : pt + ch, pl : pl + cw]
            if int(mask_v12.sum()) != int(mask_v12_sq.sum()):
                raise ValueError(f"Legacy square padding border contains foreground pixels for {iid}")
            assert np.array_equal(rgb_v13, rgb_v12), f"Unpadded RGB mismatch vs smoke-v1.2 for {iid}"
            assert np.array_equal(mask_v13, mask_v12), f"Unpadded mask mismatch vs smoke-v1.2 for {iid}"
        else:
            if detected_strategy != "C0":
                raise ValueError(f"Unexpected rejected_component_ids divergence under C2 for {iid}: {cur_rej} vs {leg_rej}")
            c0_fg = int(r["foreground_pixel_count"])
            c2_fg = int(lr["foreground_pixel_count"])
            if c0_fg < c2_fg:
                raise ValueError(f"Expected c0_fg >= c2_fg on C2-rejected instance {iid}: {c0_fg} < {c2_fg}")
            if int(r["raw_mask_area_px"]) != int(lr["raw_mask_area_px"]):
                raise ValueError(
                    f"raw_mask_area_px mismatch on {iid}: C0={r['raw_mask_area_px']} != C2={lr['raw_mask_area_px']}"
                )
            c2_diff_details.append(
                {
                    "instance_id": iid,
                    "c2_rejected_component_ids": leg_rej,
                    "c2_foreground_pixel_count": c2_fg,
                    "c0_foreground_pixel_count": c0_fg,
                    "raw_mask_area_px": int(r["raw_mask_area_px"]),
                }
            )

    canonical_wnids = load_canonical_wnids(devkit / "meta.mat", expected_count=1000)
    smoke_wnids = sorted({r["wnid"] for r in rows})
    known_map = {w: idx for idx, w in enumerate(smoke_wnids)}
    feasible_buckets = generate_candidate_buckets(**CONSTRAINTS)
    bank = {
        "buckets": [list(hw) for hw in feasible_buckets],
        "method": "method_c_direct_opt",
        "assignment_rule": "min_padding",
    }
    atlas_hw = atlas_geometry(bank["buckets"])
    generator = atlas_generator(canonical_wnids, atlas_hw, tuple(smoke_wnids), expected_count=1000)

    train_samples = []
    eval_samples = []
    legacy_train_samples = []
    legacy_eval_samples = []
    for r in rows:
        orig_path = bbox_root / r["bbox_image_path"]
        fg_path = fg_root / r["final_image_path"]
        base_kwargs = dict(
            instance_id=r["instance_id"],
            source_id=r["source_image_id"],
            box_idx=int(r["box_idx"]),
            wnid=r["wnid"],
            label=known_map[r["wnid"]],
            original=orig_path,
            foreground=fg_path,
            difficulty="",
        )
        # DynamicDataset training=True enforces source_split == "train" and partition == "known_train"
        train_samples.append(SimpleNamespace(**base_kwargs, source_split="train", partition="known_train"))
        eval_samples.append(SimpleNamespace(**base_kwargs, source_split=r["source_split"], partition="known_validation"))

        lr = legacy_by_id[r["instance_id"]]
        legacy_base_kwargs = dict(
            instance_id=lr["instance_id"],
            source_id=lr["source_image_id"],
            box_idx=int(lr["box_idx"]),
            wnid=lr["wnid"],
            label=known_map[lr["wnid"]],
            original=legacy_bbox_root / lr["bbox_image_path"],
            foreground=legacy_fg_root / lr["final_image_path"],
            difficulty="",
        )
        legacy_train_samples.append(SimpleNamespace(**legacy_base_kwargs, source_split="train", partition="known_train"))
        legacy_eval_samples.append(SimpleNamespace(**legacy_base_kwargs, source_split=lr["source_split"], partition="known_validation"))

    geometry = read_geometry(manifest, train_samples)
    legacy_geometry = read_geometry(legacy_manifest, legacy_train_samples)
    train_datasets: dict[str, DynamicDataset] = {}
    eval_datasets: dict[str, DynamicDataset] = {}
    legacy_e4_ds: DynamicDataset | None = None
    legacy_fg_ds: DynamicDataset | None = None
    try:
        for cond in ("E1", "E2", "E3", "E4", "E5"):
            train_datasets[cond] = DynamicDataset(
                train_samples,
                {"known_train"},
                cond,
                manifest,
                geometry,
                bank,
                training=True,
                seed_run="smoke-v13-parity",
                atlas=generator,
                known=smoke_wnids,
            )
        for view_name in ("original", "foreground"):
            eval_datasets[view_name] = DynamicDataset(
                eval_samples,
                {"known_validation"},
                view_name,
                manifest,
                geometry,
                bank,
                training=False,
                seed_run="smoke-v13-parity",
                atlas=generator,
                known=smoke_wnids,
            )
        legacy_e4_ds = DynamicDataset(
            legacy_train_samples,
            {"known_train"},
            "E4",
            legacy_manifest,
            legacy_geometry,
            bank,
            training=True,
            seed_run="smoke-v13-parity",
            atlas=generator,
            known=smoke_wnids,
        )
        legacy_fg_ds = DynamicDataset(
            legacy_eval_samples,
            {"known_validation"},
            "foreground",
            legacy_manifest,
            legacy_geometry,
            bank,
            training=False,
            seed_run="smoke-v13-parity",
            atlas=generator,
            known=smoke_wnids,
        )

        # Verify E3, E4, E5 share identical bucket assignments (and match legacy 1.2.0 E4 / foreground where rejected_component_ids match)
        assert train_datasets["E3"].shapes == train_datasets["E4"].shapes == train_datasets["E5"].shapes
        for idx, sample in enumerate(train_samples):
            if sample.instance_id in legacy_exact_parity_ids:
                assert train_datasets["E4"].shapes[idx] == legacy_e4_ds.shapes[idx]
                assert eval_datasets["foreground"].shapes[idx] == legacy_fg_ds.shapes[idx]

        matched_cases = 0
        max_fg_occupancy = 0.0
        min_fg_occupancy = 1.0
        per_instance_shapes: dict[str, list[int]] = {}

        for epoch in range(epochs):
            for ds in (*train_datasets.values(), legacy_e4_ds):
                ds.epoch = epoch
            for idx, sample in enumerate(train_samples):
                matched_cases += 1
                items = {cond: ds[idx] for cond, ds in train_datasets.items()}
                legacy_e4_item = legacy_e4_ds[idx]
                views = {cond: train_datasets[cond].render(idx) for cond in ("E1", "E2", "E3", "E4", "E5")}

                # Basic tensor checks across all E1-E5
                for cond, item in items.items():
                    img_t = item["image"]
                    valid_t = item["valid"]
                    assert img_t.dtype == torch.float32 and img_t.ndim == 3 and img_t.shape[0] == 3
                    assert torch.isfinite(img_t).all()
                    assert valid_t.dtype == torch.bool and valid_t.shape == (1, img_t.shape[1], img_t.shape[2])
                    assert item["instance_id"] == sample.instance_id

                # Exact DynamicDataset E4 tensor parity vs legacy 1.2.0 square artifact (where rejected_component_ids match)
                if sample.instance_id in legacy_exact_parity_ids:
                    assert legacy_e4_item["instance_id"] == sample.instance_id
                    assert torch.equal(legacy_e4_item["image"], items["E4"]["image"]), (
                        f"Legacy E4 image tensor mismatch at epoch={epoch} for {sample.instance_id}"
                    )
                    assert torch.equal(legacy_e4_item["valid"], items["E4"]["valid"]), (
                        f"Legacy E4 valid mask tensor mismatch at epoch={epoch} for {sample.instance_id}"
                    )

                e3_v, e4_v, e5_v = views["E3"], views["E4"], views["E5"]
                e3_t, e4_t, e5_t = items["E3"]["image"], items["E4"]["image"], items["E5"]["image"]
                target_hw = train_datasets["E4"].shapes[idx]
                per_instance_shapes[sample.instance_id] = list(target_hw)

                mask_np = e4_v.mask
                assert mask_np is not None and mask_np.any()
                mask_t = torch.from_numpy(mask_np)
                occ = float(mask_np.mean())
                max_fg_occupancy = max(max_fg_occupancy, occ)
                min_fg_occupancy = min(min_fg_occupancy, occ)

                # E3, E4, E5 geometry and mask parity
                for cond_name, v, t_img in (("E3", e3_v, e3_t), ("E5", e5_v, e5_t)):
                    assert v.geometry == e4_v.geometry, f"{cond_name} geometry != E4"
                    assert np.array_equal(v.mask, mask_np), f"{cond_name} mask != E4"
                    assert not v.mask[~v.valid_content_mask].any(), f"{cond_name} mask leaked into external padding"
                    # uint8 foreground parity before normalization
                    np.testing.assert_array_equal(v.rgb_uint8[mask_np], e4_v.rgb_uint8[mask_np])
                    # float32 normalized tensor parity after normalize_uint8_to_chw_float32
                    assert torch.equal(t_img[:, mask_t], e4_t[:, mask_t]), f"{cond_name} normalized foreground != E4"

                # Zero external padding bleed & zero background in E4
                assert not e4_v.mask[~e4_v.valid_content_mask].any()
                assert not e4_v.rgb_uint8[~mask_np].any(), "Non-zero background or padding bleed in E4"
                expected_black_norm = torch.from_numpy(
                    normalize_uint8_to_chw_float32(np.zeros_like(e4_v.rgb_uint8))
                )
                assert torch.equal(e4_t[:, ~mask_t], expected_black_norm[:, ~mask_t])

                # Exact N_c[~mask] in E5 (both uint8 and normalized float32)
                expected_atlas_rgb = generator.sample(sample.wnid, *target_hw, require_active=True)
                np.testing.assert_array_equal(e5_v.rgb_uint8[~mask_np], expected_atlas_rgb[~mask_np])
                expected_atlas_norm = torch.from_numpy(normalize_uint8_to_chw_float32(expected_atlas_rgb))
                assert torch.equal(e5_t[:, ~mask_t], expected_atlas_norm[:, ~mask_t])

        # Verify deterministic evaluation views ("original", "foreground") and legacy 1.2.0 foreground parity
        for idx, sample in enumerate(eval_samples):
            eval_datasets["original"].epoch = 0
            eval_datasets["foreground"].epoch = 0
            legacy_fg_ds.epoch = 0
            orig_0 = eval_datasets["original"][idx]["image"]
            fg_item_0 = eval_datasets["foreground"][idx]
            fg_0 = fg_item_0["image"]
            legacy_fg_item_0 = legacy_fg_ds[idx]
            if sample.instance_id in legacy_exact_parity_ids:
                assert torch.equal(legacy_fg_item_0["image"], fg_0), (
                    f"Legacy foreground image tensor mismatch at epoch=0 for {sample.instance_id}"
                )
                assert torch.equal(legacy_fg_item_0["valid"], fg_item_0["valid"]), (
                    f"Legacy foreground valid mask tensor mismatch at epoch=0 for {sample.instance_id}"
                )
            eval_datasets["original"].epoch = 5
            eval_datasets["foreground"].epoch = 5
            legacy_fg_ds.epoch = 5
            assert torch.equal(orig_0, eval_datasets["original"][idx]["image"])
            assert torch.equal(fg_0, eval_datasets["foreground"][idx]["image"])
            if sample.instance_id in legacy_exact_parity_ids:
                assert torch.equal(fg_0, legacy_fg_ds[idx]["image"])

            # Verify deterministic evaluation views match render(..., draw=Augmentation())
            src_rgb = decode(sample.original.read_bytes())[0]
            r_meta = rows[idx]
            fg_rgb, fg_mask = load_instance_rgb_and_mask(fg_root, r_meta, verify_hashes=True)
            expected_e2 = render(
                "E2",
                eval_datasets["original"].shapes[idx],
                source=src_rgb,
                draw=Augmentation(),
            )
            expected_e4 = render(
                "E4",
                eval_datasets["foreground"].shapes[idx],
                foreground=fg_rgb,
                mask=fg_mask,
                record=r_meta,
                draw=Augmentation(),
            )
            assert torch.equal(orig_0, torch.from_numpy(normalize_uint8_to_chw_float32(expected_e2.rgb_uint8)))
            assert torch.equal(fg_0, torch.from_numpy(normalize_uint8_to_chw_float32(expected_e4.rgb_uint8)))
            assert not expected_e4.rgb_uint8[~expected_e4.mask].any()

        # Verify BucketBatchSampler runs on E1-E5
        batch_counts = {
            cond: len(list(ds.batch_sampler(batch_size=4)))
            for cond, ds in train_datasets.items()
        }
    finally:
        for ds in (*train_datasets.values(), *eval_datasets.values(), legacy_e4_ds, legacy_fg_ds):
            if ds is not None and ds.masks is not None:
                ds.masks.close()

    return {
        "schema_version": "1.3.0",
        "preprocessing_version": detected_pv,
        "component_filtering_strategy": detected_strategy,
        "storage_layout": "native_tight_rect_v1",
        "smoke_root": str(smoke_root),
        "legacy_smoke_root": str(legacy_smoke_root),
        "legacy_schema_version": "1.2.0",
        "legacy_square_parity_passed": True,
        "legacy_exact_parity_instances": sorted(legacy_exact_parity_ids),
        "c2_rejected_component_instances": c2_diff_details,
        "instances": len(rows),
        "epochs_checked": epochs,
        "matched_augmentation_cases": matched_cases,
        "conditions_verified": ["E1", "E2", "E3", "E4", "E5"],
        "eval_views_verified": ["original", "foreground"],
        "atlas_shape": list(atlas_hw),
        "assigned_shapes": per_instance_shapes,
        "min_foreground_occupancy": min_fg_occupancy,
        "max_foreground_occupancy": max_fg_occupancy,
        "batch_sampler_batches_bs4": batch_counts,
        "all_e3_e4_e5_parity_passed": True,
        "passed": True,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/production.yaml"))
    parser.add_argument("--smoke-dir", type=Path, default=None)
    parser.add_argument("--legacy-smoke-dir", type=Path, default=Path("C:/OSR-Training/acquisition/smoke-v1.2"))
    parser.add_argument("--devkit", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)
    for value in vars(args).values():
        if isinstance(value, Path):
            live_path(value)

    summary = verify_smoke_v13(
        config_path=args.config,
        smoke_dir=args.smoke_dir,
        legacy_smoke_dir=args.legacy_smoke_dir,
        devkit_dir=args.devkit,
        epochs=args.epochs,
    )
    payload = json.dumps(summary, indent=2)
    print(payload)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(payload + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
