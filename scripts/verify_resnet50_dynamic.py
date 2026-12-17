"""Read-only real smoke verification and inference-only ResNet-50 input profiling."""

import argparse
import json
from pathlib import Path
import sys
import time

import torch
import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from experiments.atlas import atlas_generator, atlas_geometry
from experiments.bucketing import assign_buckets
from experiments.conditions import normalize_uint8_to_chw_float32, preprocess_e2
from experiments.dynamic import augmentation, render
from experiments.noise import load_canonical_wnids
from experiments.resampling import audit_resampling, recover_tight_rectangle
from models import build_resnet50
from standard_vit.repro import digest, write_json
from storage import decode, load_instance_rgb_and_mask


@torch.inference_mode()
def profile(original, shapes, device, iterations):
    model = build_resnet50(2).eval().to(device)
    results = []
    for height, width in shapes:
        image = normalize_uint8_to_chw_float32(preprocess_e2(original, target_hw=(height, width)).rgb_uint8)
        layer4_hw = list(model.forward_intermediates(torch.from_numpy(image[None]).to(device))["layer4"].shape[-2:])
        for batch_size in (1, 8):
            batch = torch.from_numpy(image).repeat(batch_size, 1, 1, 1).to(device)
            model(batch)
            starts, ends = [], []
            torch.cuda.synchronize(device)
            baseline = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            for _ in range(iterations):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                logits, pooled = model.forward_with_features(batch)
                end.record()
                starts.append(start)
                ends.append(end)
            torch.cuda.synchronize(device)
            assert (logits.shape == (batch_size, 2) and pooled.shape == (batch_size, 2048)
                    and logits.isfinite().all() and pooled.isfinite().all())
            times = [a.elapsed_time(b) for a, b in zip(starts, ends, strict=True)]
            results.append({"hw": [height, width], "layer4_hw": layer4_hw, "batch": batch_size,
                            "median_ms": float(np.median(times)),
                            "p90_ms": float(np.quantile(times, .9)),
                            "incremental_peak_allocated_bytes": torch.cuda.max_memory_allocated(device) - baseline})
    return {"device": torch.cuda.get_device_name(device), "iterations": iterations, "forward_only": results}


def verify(smoke, analysis, prior_resampling, devkit, device=None, iterations=12):
    bank = json.loads(analysis.read_bytes())["historical_selection"]["bank"]
    if bank["governance"].get("exploratory_only") is not True:
        raise ValueError("This smoke verification expects an exploratory geometry report")
    previous = json.loads(prior_resampling.read_bytes())["per_instance"]
    targets = {r["instance_id"]: tuple(r["target_hw"]) for r in previous}
    foreground_root = smoke / "ImageNet-Instance-Foreground"
    bbox_root = smoke / "ImageNet-BBox"
    rows = pq.read_table(foreground_root / "annotations/metadata.parquet").to_pylist()
    wnids = load_canonical_wnids(devkit)
    example_wnid = wnids[0]
    atlas_hw = atlas_geometry(bank["buckets"])
    generator = atlas_generator(wnids, atlas_hw, (example_wnid,))
    checks = []
    original = None
    for row in rows:
        start = time.perf_counter()
        original_path = bbox_root / row["bbox_image_path"]
        assert digest(original_path) == row["source_image_sha256"]
        original = decode(original_path.read_bytes())[0]
        rgb, mask = load_instance_rgb_and_mask(foreground_root, row, verify_hashes=True)
        rect, membership = recover_tight_rectangle(rgb, mask, row, require_black_outside=True)
        assigned = assign_buckets([rect.shape[0]], [rect.shape[1]], bank)["assigned_buckets"][0]
        load_ms = (time.perf_counter() - start) * 1e3
        iid = row["instance_id"]
        historical = audit_resampling(rect, membership, targets[iid])["variants"]["mask_aware_foreground_resampling"]
        selected = audit_resampling(rect, membership, assigned)["variants"]["mask_aware_foreground_resampling"]
        fg_pixels = None
        render_ms = {name: [] for name in ("E1", "E2", "E3", "E4", "E5")}
        for epoch in range(8):
            draw = augmentation(row["source_image_id"], iid, "smoke-rgb-invariants", epoch)
            common = dict(source=original, foreground=rgb, mask=mask, record=row,
                          draw=draw, noise=generator, known_training_wnid=example_wnid)
            views = []
            for condition in render_ms:
                target = (224, 224) if condition == "E1" else assigned
                start = time.perf_counter()
                view = render(condition, target, **common)
                normalize_uint8_to_chw_float32(view.rgb_uint8)
                render_ms[condition].append((time.perf_counter() - start) * 1e3)
                if condition in {"E3", "E4", "E5"}:
                    views.append(view)
            left, black, noise = views
            for view in (left, noise):
                assert view.geometry == black.geometry and np.array_equal(view.mask, black.mask)
                np.testing.assert_array_equal(view.rgb_uint8[black.mask], black.rgb_uint8[black.mask])
                hw = black.mask
                np.testing.assert_array_equal(normalize_uint8_to_chw_float32(view.rgb_uint8)[:, hw],
                                              normalize_uint8_to_chw_float32(black.rgb_uint8)[:, hw])
            assert not black.rgb_uint8[~black.mask].any()
            np.testing.assert_array_equal(noise.rgb_uint8[~black.mask],
                                          generator.sample(example_wnid, *assigned)[~black.mask])
            fg_pixels = black.mask.mean()
        checks.append({"historical": historical, "selected": selected, "fg_occupancy": float(fg_pixels),
                       "raw_load_and_mask_read_ms": load_ms, "render_and_normalize_ms": render_ms})

    manifest = generator.build_manifest()
    repeated = generator.build_manifest()
    assert manifest == repeated and manifest["canonical_class_count"] == 1000
    summary = {}
    for view in ("historical", "selected"):
        summary[view] = {key: float(np.mean([r[view][key] for r in checks]))
                         for key in ("boundary_bg_bleed_mae", "boundary_fg_error_mae")}
        for key in ("thin_component_count", "thin_component_survived", "small_object_count", "small_object_retained"):
            summary[view][key] = sum(r[view][key] for r in checks)
    return {
        "instances": len(rows), "matched_augmentation_cases": len(rows) * 8,
        "mean_foreground_occupancy": float(np.mean([r["fg_occupancy"] for r in checks])),
        "mean_raw_load_and_mask_read_ms": float(np.mean([r["raw_load_and_mask_read_ms"] for r in checks])),
        "median_render_and_normalize_ms": {
            c: float(np.median([ms for r in checks for ms in r["render_and_normalize_ms"][c]]))
            for c in ("E1", "E2", "E3", "E4", "E5")},
        "resampling": summary, "temporary_atlas_shape": atlas_hw,
        "atlas_patterns_checked_twice": 1000, "atlas_seed_collisions": manifest["seed_collision_count"],
        "atlas_pattern_collisions": manifest["pattern_collision_count"],
        "gpu": profile(original, bank["buckets"], device, iterations) if device else None,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("smoke", "analysis", "prior-resampling", "devkit", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", type=torch.device)
    parser.add_argument("--iterations", type=int, default=12)
    args = parser.parse_args(argv)
    if args.output.exists() or args.iterations < 1 or args.device and args.device.type != "cuda":
        parser.error("Use a new output, positive iteration count and a CUDA device for profiling")
    summary = verify(args.smoke, args.analysis, args.prior_resampling, args.devkit, args.device, args.iterations)
    write_json(args.output, summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
