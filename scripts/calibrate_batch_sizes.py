"""CLI entry point for bounded 11-stage real-data GPU batch-size calibration.

Examples:
    # Bounded provisional diagnostic on an explicitly selected local known_train slice (non-approvable):
    python scripts/calibrate_batch_sizes.py --mode provisional \
        --dataset-root C:/OSR-Training/v1.3-c0 \
        --class-manifest docs/cand_700k_100uv_200u.json \
        --output .cache/batch-calibration/provisional_report.json

    # Final fail-closed NVMe calibration (requires verified migration + approved manifest + bucket bank + atlas):
    python scripts/calibrate_batch_sizes.py --mode final \
        --dataset-json C:/OSR-Training/study/dataset.json \
        --dataset-receipt C:/OSR-Training/v1.3-c0/dataset-receipt.json \
        --class-manifest <APPROVED_CLASS_MANIFEST_JSON> \
        --bucket-bank <FROZEN_BUCKET_BANK_JSON> \
        --noise-atlas <E5_NOISE_ATLAS_JSON> \
        --output <CALIBRATION_REPORT_JSON>
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

_SCRIPT_ROOT = Path(__file__).resolve().parents[1]
ROOT = _SCRIPT_ROOT if (_SCRIPT_ROOT / "configs" / "experiment_registry.json").is_file() else Path.cwd()
_SCRIPT_SRC = _SCRIPT_ROOT / "src"
SRC = ROOT / "src"
# Always prioritize src/ ahead of scripts/ so scripts/convnextv2.py or scripts/osr.py cannot shadow src packages.
for _p in (str(_SCRIPT_SRC), str(SRC)):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

import torch  # Import before pyarrow/numpy/PIL on Windows to avoid WinError 1114.

import json
from experiments.calibration import (
    NVME_WORKER_SWEEP,
    STAGE_SPECS,
    STAGE_SPEC_BY_KEY,
    benchmark_dataloader,
    build_report,
    calibrate_stage,
    load_final_nvme_samples,
    load_provisional_d_samples,
    prepare_siglip2_text_cache,
    save_report,
    select_calibration_buckets,
    summarize_koleo_comparison,
    validate_final_gate,
)
from standard_vit.resources import free_gpu_bytes


def _parse_hw_list(spec: str) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for part in spec.split(","):
        part = part.strip().lower()
        if not part:
            continue
        h_s, w_s = part.split("x", 1)
        out.append((int(h_s), int(w_s)))
    if not out:
        raise ValueError("Provide at least one HxW shape")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="11-stage real-data GPU batch-size calibration")
    parser.add_argument("--mode", choices=("provisional", "final"), required=True)
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--class-manifest", type=Path, default=Path("docs/cand_700k_100uv_200u.json"))
    parser.add_argument("--dataset-json", type=Path, default=None)
    parser.add_argument("--dataset-receipt", type=Path, default=None)
    parser.add_argument("--bucket-bank", type=Path, default=None)
    parser.add_argument("--noise-atlas", type=Path, default=None)
    parser.add_argument("--stages", type=str, default="all", help="Comma-separated stage keys or 'all'")
    parser.add_argument("--shapes", type=str, default="224x224", help="Comma-separated HxW shapes")
    parser.add_argument("--rect-probe", type=str, default="", help="Optional illustrative HxW shape for dynamic-shape probe")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--timed", type=int, default=3)
    parser.add_argument("--max-candidate", type=int, default=128)
    parser.add_argument("--num-classes-sample", type=int, default=32)
    parser.add_argument("--samples-per-class", type=int, default=4)
    parser.add_argument("--workers", type=str, default="0,2,4")
    parser.add_argument("--dl-mode", choices=("compact", "full"), default="compact")
    parser.add_argument("--candidates-mode", choices=("full", "brackets"), default="full", help="'brackets' sweeps approved provisional candidates + neighbors for faster multi-bucket calibration.")
    parser.add_argument("--skip-dataloader", action="store_true")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--siglip-cache-dir", type=Path, default=Path(".cache/batch-calibration/siglip2-text-cache"))
    parser.add_argument("--allow-linear-accumulation", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    from workspace import live_path
    for value in vars(args).values():
        if isinstance(value, Path):
            live_path(value)
    if args.mode == "provisional" and args.dataset_root is None:
        parser.error("Provisional diagnostics require an explicit --dataset-root outside the study")
    gate_digests = {}
    bank_data = None
    is_final = args.mode == "final"
    if is_final:
        gate_digests = validate_final_gate(
            dataset_json=args.dataset_json,
            dataset_receipt=args.dataset_receipt,
            class_manifest=args.class_manifest,
            bucket_bank=args.bucket_bank,
            noise_atlas=args.noise_atlas,
        )
        bank_data = json.loads(args.bucket_bank.read_text(encoding="utf-8"))

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        free_b = free_gpu_bytes(device)
        print(f"[cal] device={device} free_vram_mib={free_b / 1024**2:.1f}", flush=True)

    stage_keys = [s["stage_key"] for s in STAGE_SPECS] if args.stages == "all" else [k.strip() for k in args.stages.split(",") if k.strip()]
    for k in stage_keys:
        if k not in STAGE_SPEC_BY_KEY:
            raise ValueError(f"Unknown stage key {k!r}; valid={sorted(STAGE_SPEC_BY_KEY)}")

    hw_list = _parse_hw_list(args.shapes)
    rect_list = _parse_hw_list(args.rect_probe) if args.rect_probe.strip() else []
    if is_final and args.workers == "0,2,4":
        worker_counts = list(NVME_WORKER_SWEEP)
    else:
        worker_counts = [int(w.strip()) for w in args.workers.split(",") if w.strip()]

    t0 = time.perf_counter()
    if is_final:
        print(f"[cal] loading verified NVMe known_train slice via {args.dataset_json}...", flush=True)
        meta = load_final_nvme_samples(
            args.dataset_json,
            args.class_manifest,
            num_classes=args.num_classes_sample,
            samples_per_class=args.samples_per_class,
        )
        ds_spec = json.loads(args.dataset_json.read_text(encoding="utf-8-sig"))
        class_mapping = (args.dataset_json.resolve().parent / ds_spec["foreground_root"] / "annotations" / "class_mapping.json").resolve()
    else:
        print(f"[cal] loading bounded provisional known_train slice from {args.dataset_root}...", flush=True)
        meta = load_provisional_d_samples(
            args.dataset_root,
            args.class_manifest,
            num_classes=args.num_classes_sample,
            samples_per_class=args.samples_per_class,
        )
        class_mapping = args.dataset_root / "ImageNet-Instance-Foreground" / "annotations" / "class_mapping.json"
    if not class_mapping.is_file():
        raise FileNotFoundError(f"Expected class_mapping.json missing: {class_mapping}")
    items = meta["items"]
    print(
        f"[cal] loaded {len(items)} images ({meta['sampled_classes']}x{meta['samples_per_class']}) "
        f"in {time.perf_counter() - t0:.2f}s; head K={meta['known_classes_count']}; mapping={class_mapping}",
        flush=True,
    )

    def _checkpoint_report(stage_results_cur, dl_results_cur, koleo_cur) -> None:
        partial = build_report(
            mode=args.mode,
            device=device,
            dataset_meta=meta,
            stage_results=stage_results_cur,
            dataloader_results=dl_results_cur,
            gate_digests=gate_digests,
        )
        if koleo_cur:
            partial["dinov3_koleo_comparisons"] = koleo_cur
        partial["calibration_complete"] = (len(stage_results_cur) == len(stage_keys)) and (args.skip_dataloader or len(dl_results_cur) > 0)
        save_report(partial, args.output)

    siglip_bundle = None
    if "siglip2:finetune" in stage_keys:
        from siglip2.config import load_config as load_siglip2_config
        s_cfg = load_siglip2_config(ROOT / "configs" / "siglip2.json")
        print("[cal] preparing verified offline SigLIP 2 model + K-class frozen text cache...", flush=True)
        t_s = time.perf_counter()
        siglip_bundle = prepare_siglip2_text_cache(
            s_cfg,
            class_mapping_path=class_mapping,
            known_wnids=meta["known_wnids"],
            cache_dir=args.siglip_cache_dir,
        )
        print(f"[cal] SigLIP 2 offline bundle ready in {time.perf_counter() - t_s:.2f}s (K={siglip_bundle['num_classes']})", flush=True)

    stage_results = {}
    koleo_comparisons = {}
    dl_results = []
    BRACKET_CANDIDATES = {
        "resnet50:train": (16, 32, 64),
        "vit:supcon_stage1": (16, 32),
        "vit:linear_probe": (64, 128),
        "hiera:mae_pretrain": (32, 64, 128),
        "hiera:finetune": (32, 64, 128),
        "dinov3:ssl": (4, 8, 16, 32),
        "dinov3:gram": (4, 8, 16, 32),
        "dinov3:linear_probe": (16,),
        "convnextv2:fcmae_pretrain": (8, 16, 32),
        "convnextv2:finetune": (8, 16, 32),
        "siglip2:finetune": (8, 16, 32),
    }
    for key in stage_keys:
        shapes = list(hw_list)
        if is_final and bank_data is not None and STAGE_SPEC_BY_KEY[key]["dynamic_supported"]:
            for bhw in select_calibration_buckets(bank_data, stage_key=key, max_frequent=1, max_area=1):
                if bhw not in shapes:
                    shapes.append(bhw)
        if rect_list and STAGE_SPEC_BY_KEY[key]["dynamic_supported"]:
            for rhw in rect_list:
                if rhw not in shapes:
                    shapes.append(rhw)
        print(f"[cal] === stage {key} shapes={shapes} ===", flush=True)
        res = calibrate_stage(
            key,
            items,
            num_classes=meta["known_classes_count"],
            device=device,
            hw_list=shapes,
            repo_root=ROOT,
            warmup=args.warmup,
            timed=args.timed,
            max_candidate=args.max_candidate,
            allow_linear_accumulation=args.allow_linear_accumulation,
            siglip_bundle=siglip_bundle,
            provisional=not is_final,
            candidates_override=BRACKET_CANDIDATES[key] if args.candidates_mode == "brackets" else None,
        )
        if key in {"dinov3:ssl", "dinov3:gram"}:
            kc = summarize_koleo_comparison(res)
            if kc is not None:
                res["koleo_comparison"] = kc
                koleo_comparisons[key] = kc
        sel = res["selection"]
        print(
            f"[cal] {key} -> selected b={sel.get('selected_micro_batch_size')} "
            f"a={sel.get('selected_accumulation')} tps={sel.get('selected_images_per_second')} "
            f"base_tps={sel.get('baseline_images_per_second')} band={sel.get('headroom_band')}",
            flush=True,
        )
        stage_results[key] = res
        _checkpoint_report(stage_results, dl_results, koleo_comparisons)

    if not args.skip_dataloader:
        print(f"[cal] benchmarking DataLoader workers={worker_counts} mode={args.dl_mode}...", flush=True)
        dl_results = benchmark_dataloader(
            items, device=device, batch_size=32, worker_counts=worker_counts,
            compact_sweep=(args.dl_mode == "compact"),
        )
        print(f"[cal] DataLoader sweep done ({len(dl_results)} configs)", flush=True)

    _checkpoint_report(stage_results, dl_results, koleo_comparisons)
    print(f"[cal] saved {args.mode} report to {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
