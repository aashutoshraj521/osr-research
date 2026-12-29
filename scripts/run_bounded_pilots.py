"""Guarded bounded optimization pilot executor across all 11 OSR training stages.

Strictly isolated from production runs & approvals:
- Writes exclusively under ``C:/OSR-Training/pilots`` (refuses ``C:/OSR-Training/runs``).
- Hard cumulative GPU wall-clock budget cap (default 24.0 GPU hours), persisted atomically
  in ``budget_ledger.json``. Never auto-approves any production config, receipt, or report.
- Uses a deterministic, source-grouped, class-balanced subset of ``known_train`` and
  ``known_validation`` (NEVER ``known_test`` or ``unknown_test``).
- Reuses the actual architecture model builders, losses, optimizers, samplers, precision
  modes, and Windows-safe DataLoader kwargs (nw=4, persistent_workers, pin_memory, pf=2,
  non_blocking H2D).
- Propagates best parent checkpoints cleanly across multi-stage pipelines
  (ViT S1->S2, Hiera MAE->FT, ConvNeXt V2 FCMAE->FT, DINOv3 SSL->Gram->Linear).
- Compares LR multipliers (0.5x, 1.0x, 2.0x) with matched initial states, seeds,
  source exposures, and paired E1/E4 conditions using successive screening.
- Compares DINOv3 KoLeo stability & representation diagnostics at physical b=4 vs b=16
  at matched effective batch B=32.
- Calibrates loss-scale min_delta for SupCon, MAE, and FCMAE using pilot validation curves.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import nullcontext
import copy
import csv
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
from PIL import Image, ImageOps
import psutil
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode, v2

_SCRIPT_ROOT = Path(__file__).resolve().parents[1]
ROOT = _SCRIPT_ROOT if (_SCRIPT_ROOT / "configs" / "experiment_registry.json").is_file() else Path.cwd()
SRC = ROOT / "src"
if str(SRC) in sys.path:
    sys.path.remove(str(SRC))
sys.path.insert(0, str(SRC))

from convnextv2.config import load_config as load_convnextv2_config
from convnextv2.data import aligned_mask, unpack_record
from convnextv2.fcmae import patch_grid, patchify, random_mask, transfer_encoder, weighted_reconstruction_terms
from convnextv2.trainer import build_model as build_convnextv2_model
from dinov3.config import load_config as load_dinov3_config
from dinov3.data import MultiCrop, make_masks
from dinov3.knn import DINOv3KNNEvaluator, compute_collapse_diagnostics
from dinov3.trainer import (
    apply_schedule,
    reference_lr_scaling_info,
    build_optimizer as build_dinov3_optimizer,
    make_model as make_dinov3_model,
    optimizer_step as dinov3_optimizer_step,
    precision as dinov3_precision,
    schedules as dinov3_schedules,
)
from experiments.budgets import ALL_STAGE_KEYS, calibrate_loss_min_delta
from experiments.dataloader import SharedEpoch, worker_loader_kwargs
from experiments.noise import seed_v1
from hiera_mae.config import validate_recipe as validate_hiera_mae_recipe
from hiera_mae.data import letterbox_with_validity
from hiera_mae.masking import compute_padding_aware_mae_loss, generate_mask_unit_mask
from hiera_mae.model import build_hiera_mae, transfer_encoder_to_classifier
from models import DinoLinearClassifier, build_dinov3, build_resnet50
from models.dinov3 import PATCH_SIZE as DINOV3_PATCH_SIZE
from models.siglip2 import class_aware_loss
from resnet50.config import ADAPTIVE_DEFAULT, load_config as load_resnet50_config
from resnet50.trainer import amp_precision, tail_batchnorm
from siglip2.config import load_config as load_siglip2_config
from siglip2.pretrained import Pretrained, prompt_rows, text_cache
from standard_vit.config import read_json
from standard_vit.data import ClassSplit, Sample, cohort_assignments, manifest_rows, rooted
from standard_vit.engine import optimizer_and_scheduler, precision as vit_precision
from standard_vit.repro import atomic_write, digest, exclusive_writer, initialize_rng, json_digest, seed, write_json
from standard_vit.study import load_cohort, verified_study_metadata
from timm.optim import param_groups_weight_decay
from vit_supcon.config import validate_recipe as validate_vit_supcon_recipe
from vit_supcon.data import ClassBalancedBatchSampler
from vit_supcon.loss import supcon_loss
from vit_supcon.model import build_stage1_model, build_stage2_probe

from ablation import letterbox

# Default bounded pilot schedule (target ~5.5-7 GPU hours total, well inside 24h cap).
DEFAULT_PILOT_SPECS: dict[str, dict[str, Any]] = {
    "resnet50:train": {"train_per_class": 30, "val_per_class": 4, "b": 32, "a": 8, "B": 256, "ref_lr": 0.1, "epochs": 6, "screen_epoch": 3, "lr_mults": [0.5, 1.0, 2.0], "kind": "classification", "adaptive_check": True},
    "vit:supcon_stage1": {"train_per_class": 28, "val_per_class": 4, "b": 32, "a": 4, "B": 128, "ref_lr": 2.5e-4, "epochs": 4, "screen_epoch": 2, "lr_mults": [0.5, 1.0, 2.0], "kind": "contrastive"},
    "vit:linear_probe": {"train_per_class": 28, "val_per_class": 4, "b": 64, "a": 2, "B": 128, "ref_lr": 1.0e-3, "epochs": 5, "screen_epoch": 3, "lr_mults": [0.5, 1.0, 2.0], "kind": "classification", "parent": "vit:supcon_stage1"},
    "hiera:mae_pretrain": {"train_per_class": 28, "val_per_class": 4, "b": 64, "a": 2, "B": 128, "ref_lr": 7.5e-5, "epochs": 6, "screen_epoch": 3, "lr_mults": [0.5, 1.0, 2.0], "kind": "reconstruction"},
    "hiera:finetune": {"train_per_class": 28, "val_per_class": 4, "b": 64, "a": 2, "B": 128, "ref_lr": 2.5e-4, "epochs": 5, "screen_epoch": 3, "lr_mults": [0.5, 1.0, 2.0], "kind": "classification", "parent": "hiera:mae_pretrain"},
    "convnextv2:fcmae_pretrain": {"train_per_class": 10, "val_per_class": 4, "b": 16, "a": 8, "B": 128, "ref_lr": 7.5e-5, "epochs": 5, "screen_epoch": 3, "lr_mults": [0.5, 1.0, 2.0], "kind": "reconstruction"},
    "convnextv2:finetune": {"train_per_class": 10, "val_per_class": 4, "b": 16, "a": 8, "B": 128, "ref_lr": 2.5e-4, "epochs": 5, "screen_epoch": 3, "lr_mults": [0.5, 1.0, 2.0], "kind": "classification", "parent": "convnextv2:fcmae_pretrain"},
    "siglip2:finetune": {"train_per_class": 28, "val_per_class": 4, "b": 16, "a": 2, "B": 32, "ref_lr": 1.0e-5, "epochs": 3, "screen_epoch": 2, "lr_mults": [0.5, 1.0, 2.0], "kind": "classification"},
    "dinov3:ssl": {"train_per_class": 4, "val_per_class": 4, "b": 16, "a": 2, "B": 32, "ref_lr": 1.0e-3 * math.sqrt(32 / 1024), "epochs": 2, "screen_epoch": 1, "lr_mults": [0.5, 1.0, 2.0], "kind": "dinov3_ssl", "koleo_ab": True},
    "dinov3:gram": {"train_per_class": 2, "val_per_class": 4, "b": 16, "a": 2, "B": 32, "ref_lr": 1.0e-3 * math.sqrt(32 / 1024), "epochs": 1, "screen_epoch": 1, "lr_mults": [0.5, 1.0, 2.0], "kind": "dinov3_gram", "parent": "dinov3:ssl", "koleo_ab": True},
    "dinov3:linear_probe": {"train_per_class": 10, "val_per_class": 4, "b": 16, "a": 1, "B": 16, "ref_lr": 1.0e-3, "epochs": 5, "screen_epoch": 3, "lr_mults": [0.5, 1.0, 2.0], "kind": "classification", "parent": "dinov3:gram"},
}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SIGLIP_MEAN = (0.5, 0.5, 0.5)
SIGLIP_STD = (0.5, 0.5, 0.5)
PILOT_ROOT = Path("C:/OSR-Training/pilots")
HISTORICAL_PILOTS = PILOT_ROOT / "q8-bounded-v1"
CORRECTED_PILOTS = PILOT_ROOT / "q8-dinov3-corrected-v1"
DINO_STAGES = ("dinov3:ssl", "dinov3:gram")
DINO_VIEWS = ("original", "foreground")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _guard_output_dir(output_dir: Path) -> Path:
    resolved = output_dir.resolve()
    prod_runs = Path("C:/OSR-Training/runs").resolve()
    if resolved == prod_runs or prod_runs in resolved.parents:
        raise PermissionError(f"Refusing to write pilot artifacts inside production run directory: {resolved}")
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


class BudgetLedger:
    def __init__(self, path: Path, max_hours: float = 24.0) -> None:
        self.path = path
        self.max_seconds = float(max_hours) * 3600.0
        if path.is_file():
            self.data = json.loads(path.read_text(encoding="utf-8"))
        else:
            self.data = {
                "schema": 1,
                "kind": "osr_q8_bounded_pilot_budget_ledger",
                "authorized_max_gpu_hours": float(max_hours),
                "consumed_gpu_seconds": 0.0,
                "entries": [],
                "created_at": _now_iso(),
                "updated_at": _now_iso(),
            }
            self.save()

    @property
    def consumed_seconds(self) -> float:
        return float(self.data["consumed_gpu_seconds"])

    @property
    def remaining_seconds(self) -> float:
        return max(0.0, self.max_seconds - self.consumed_seconds)

    def ensure_budget(self, required_seconds: float, label: str) -> None:
        if self.consumed_seconds + required_seconds > self.max_seconds:
            raise RuntimeError(
                f"Pilot GPU budget guard triggered before {label}: "
                f"consumed={self.consumed_seconds/3600:.2f}h + est={required_seconds/3600:.2f}h "
                f"> cap={self.max_seconds/3600:.2f}h"
            )

    def record(self, label: str, seconds: float, meta: dict[str, Any] | None = None) -> None:
        self.data["consumed_gpu_seconds"] = round(self.consumed_seconds + float(seconds), 3)
        self.data["entries"].append({
            "label": label,
            "seconds": round(float(seconds), 3),
            "cumulative_hours": round(self.consumed_seconds / 3600.0, 4),
            "recorded_at": _now_iso(),
            **(meta or {}),
        })
        self.data["updated_at"] = _now_iso()
        self.save()

    def save(self) -> None:
        write_json(self.path, self.data)


def reconcile_ledger(path: Path) -> dict:
    ledger = read_json(path)
    entries = ledger["entries"]
    seconds = ledger["consumed_gpu_seconds"]
    if (ledger["kind"] != "osr_q8_bounded_pilot_budget_ledger"
            or ledger["authorized_max_gpu_hours"] != 24.0 or ledger.get("active")
            or not all(math.isfinite(e["seconds"]) and e["seconds"] >= 0 for e in entries)
            or not math.isclose(seconds, math.fsum(e["seconds"] for e in entries), abs_tol=0.001)
            or not 0 <= seconds <= 86400):
        raise ValueError(f"Unreconciled pilot ledger: {path}")
    return ledger


def historical_usage(path: Path, identity: dict) -> dict:
    ledger_path = path / "budget_ledger.json"
    ledger = reconcile_ledger(ledger_path)
    summary = read_json(path / "pilot_summary.json")
    seconds = ledger["consumed_gpu_seconds"]
    if (summary.get("dataset_identity_sha256") != json_digest(identity)
            or summary.get("unknown_test_used") is not False or summary.get("production_runs_modified") is not False
            or summary.get("authorized_max_gpu_hours") != 24.0
            or summary["consumed_gpu_hours"] != round(seconds / 3600, 4)
            or set(summary["stages"]) != set(ALL_STAGE_KEYS)):
        raise ValueError("Historical pilot summary does not match the ledger and verified cohort")
    return {"ledger_sha256": digest(ledger_path), "summary_sha256": digest(path / "pilot_summary.json"),
            "entries": len(ledger["entries"]), "seconds": seconds}


class ComparisonLedger(BudgetLedger):
    """Charge the new arms against the original allowance and fail closed on interruption."""

    def __init__(self, path, prior, max_hours):
        if path.exists():
            raise FileExistsError(f"Existing comparison ledger requires reconciliation: {path}")
        super().__init__(path, max_hours=24.0)
        self.max_seconds = max_hours * 3600 - prior["seconds"]
        self.data.update(historical=prior, cumulative_cap_hours=max_hours)
        self.save()
        self.ensure_budget(0, "corrected comparison")

    def begin(self, label):
        self.ensure_budget(60, label)
        self.data["active"] = {"label": label, "started_at": _now_iso()}
        self.save()
        self.started = time.perf_counter()

    def check_time(self):
        self.ensure_budget(time.perf_counter() - self.started + 60, self.data["active"]["label"])

    def finish(self, **metadata):
        label = self.data.pop("active")["label"]
        self.record(label, time.perf_counter() - self.started, metadata)
        self.ensure_budget(0, label)


def select_balanced_source_grouped_subset(
    rows: list[Sample],
    *,
    partition: str,
    per_class: int,
    num_classes: int,
    run_tag: str = "q8-pilot-v1",
) -> list[Sample]:
    """Deterministic, source-grouped, class-balanced subset (never touches unknown_test)."""
    if partition not in {"known_train", "known_validation"}:
        raise ValueError(f"Pilot subset forbidden for partition {partition!r} (only known_train/known_validation allowed)")
    by_class_src: dict[int, dict[str, list[Sample]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r.partition != partition:
            continue
        if r.label < 0 or r.label >= num_classes:
            raise ValueError(f"Invalid known label {r.label} in {partition}")
        by_class_src[r.label][r.source_id].append(r)

    selected: list[Sample] = []
    for lbl in range(num_classes):
        src_map = by_class_src.get(lbl)
        if not src_map:
            raise ValueError(f"Class {lbl} absent from {partition}")
        # Deterministic ordering of distinct source_image_id values.
        ordered_sources = sorted(
            src_map.keys(),
            key=lambda sid: seed_v1("pilot_subset", source=sid, run=run_tag, stream=f"{partition}:{lbl}"),
        )
        chosen: list[Sample] = []
        # Take one distinct source at a time first to maximize source diversity, then fill if needed.
        for sid in ordered_sources:
            if len(chosen) >= per_class:
                break
            insts = sorted(src_map[sid], key=lambda s: s.instance_id)
            chosen.append(insts[0])
        if len(chosen) < per_class:
            for sid in ordered_sources:
                insts = sorted(src_map[sid], key=lambda s: s.instance_id)
                for inst in insts[1:]:
                    if len(chosen) >= per_class:
                        break
                    chosen.append(inst)
                if len(chosen) >= per_class:
                    break
        if len(chosen) < per_class:
            raise ValueError(f"Class {lbl} in {partition} has only {len(chosen)} samples < requested {per_class}")
        selected.extend(chosen[:per_class])
    return selected


def _load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        return np.asarray(ImageOps.exif_transpose(img).convert("RGB"))


def _make_norm(mean, std):
    return v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean=mean, std=std)])


class PilotImageDataset(Dataset):
    """Unified fast NVMe dataset supporting E1 (original) and E4 (foreground) at 224x224."""

    def __init__(
        self,
        rows: list[Sample],
        *,
        condition: str,
        size: int = 224,
        train: bool = True,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
        resample: str = "bicubic",
        with_validity: bool = False,
        two_view: bool = False,
        run_tag: str = "pilot",
    ) -> None:
        self.rows = list(rows)
        self.condition = condition  # "original" | "foreground"
        self.size = int(size)
        self.train = bool(train)
        self.mean = mean
        self.std = std
        self.norm = _make_norm(mean, std)
        self.resample = Image.Resampling.BICUBIC if resample == "bicubic" else Image.Resampling.BILINEAR
        self.interp = InterpolationMode.BICUBIC if resample == "bicubic" else InterpolationMode.BILINEAR
        self.with_validity = bool(with_validity)
        self.two_view = bool(two_view)
        self.run_tag = run_tag
        self.shared_epoch = SharedEpoch(0)
        self.epoch = 0
        self.supcon_aug = v2.Compose([
            v2.RandomResizedCrop(self.size, scale=(0.2, 1.0), interpolation=self.interp, antialias=True),
            v2.RandomHorizontalFlip(0.5),
            v2.RandomApply([v2.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
            v2.RandomGrayscale(p=0.2),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=mean, std=std),
        ])

    def __len__(self) -> int:
        return len(self.rows)

    def _path(self, row: Sample) -> Path:
        return row.original if self.condition == "original" else row.foreground

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        rgb = _load_rgb(self._path(row))
        if self.two_view:
            ep_now = self.shared_epoch.value
            pil = Image.fromarray(rgb)
            sv = seed("pilot_supcon", source=row.source_id, instance=row.instance_id, run=self.run_tag, epoch=ep_now, stream="v1")
            torch.manual_seed(sv)
            v1 = self.supcon_aug(pil)
            sv2 = seed("pilot_supcon", source=row.source_id, instance=row.instance_id, run=self.run_tag, epoch=ep_now, stream="v2")
            torch.manual_seed(sv2)
            v2t = self.supcon_aug(pil)
            return {"view1": v1, "view2": v2t, "label": row.label, "source_id": row.source_id, "instance_id": row.instance_id}
        if self.with_validity:
            ep_now = self.shared_epoch.value
            lb, valid, _ = letterbox_with_validity(rgb, (self.size, self.size), resample=self.resample)
            if self.train and (seed("pilot_flip", source=row.source_id, instance=row.instance_id, run=self.run_tag, epoch=ep_now, stream="hflip") & 1):
                lb = np.ascontiguousarray(lb[:, ::-1])
                valid = np.ascontiguousarray(valid[:, ::-1])
            fg = np.any(lb > 0, axis=2) if self.condition == "foreground" else valid.astype(bool)
            return {
                "image": self.norm(Image.fromarray(lb)),
                "valid": torch.from_numpy(valid.astype(np.bool_)),
                "foreground": torch.from_numpy(fg.astype(np.bool_)),
                "label": row.label,
                "source_id": row.source_id,
                "instance_id": row.instance_id,
            }
        ep_now = self.shared_epoch.value
        lb_arr = letterbox(rgb, (self.size, self.size), resample=self.resample)
        lb = Image.fromarray(lb_arr)
        if self.train and (seed("pilot_flip", source=row.source_id, instance=row.instance_id, run=self.run_tag, epoch=ep_now, stream="hflip") & 1):
            lb = ImageOps.mirror(lb)
        return {"image": self.norm(lb), "label": row.label, "source_id": row.source_id, "instance_id": row.instance_id}


class PilotDinoSSLDataset(Dataset):
    def __init__(self, rows: list[Sample], *, condition: str, crops_cfg: dict[str, Any], anchor_size: int | None = None, run_tag: str = "pilot_dino") -> None:
        self.rows = list(rows)
        self.condition = condition
        self.mc = MultiCrop(crops_cfg, anchor_size=anchor_size)
        self.run_tag = run_tag
        self.shared_epoch = SharedEpoch(0)
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        path = row.original if self.condition == "original" else row.foreground
        rgb = _load_rgb(path)
        s = seed("pilot_dinov3", source=row.source_id, instance=row.instance_id, run=self.run_tag, epoch=self.shared_epoch.value, stream="crop")
        out = self.mc(Image.fromarray(rgb), None, s)
        out["label"] = row.label
        return out


def _dl_kwargs(nw: int = 4, pf: int = 2) -> dict[str, Any]:
    return worker_loader_kwargs(nw, pin_memory=True, device_type="cuda", prefetch_factor=pf, persistent_workers=(nw > 0))


def _balanced_accuracy(preds: list[int], labels: list[int], num_classes: int) -> tuple[float, float]:
    correct = sum(p == y for p, y in zip(preds, labels))
    top1 = correct / max(1, len(labels))
    per_cls = []
    for c in range(num_classes):
        idx = [i for i, y in enumerate(labels) if y == c]
        if idx:
            per_cls.append(sum(preds[i] == c for i in idx) / len(idx))
    bal = sum(per_cls) / max(1, len(per_cls))
    return float(bal), float(top1)


def _gpu_peak_and_rss() -> tuple[int, int]:
    alloc = int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
    info = psutil.Process().memory_info()
    rss = int(getattr(info, "peak_wset", info.rss))
    return alloc, rss


def _save_timed(path: Path, state: dict[str, Any]) -> float:
    t0 = time.perf_counter()
    atomic_write(path, lambda stream: torch.save(state, stream))
    return time.perf_counter() - t0


@torch.inference_mode()
def _eval_classifier(model, loader_, device: torch.device, dtype, num_classes: int, loss_fn=None) -> dict[str, Any]:
    model.eval()
    t0 = time.perf_counter()
    preds, labels = [], []
    loss_sum = 0.0
    n = 0
    for batch in loader_:
        x = batch["image"].to(device, non_blocking=True)
        y = batch["label"].to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=dtype, enabled=dtype is not None):
            logits = model(x)
            loss = loss_fn(logits, y) if loss_fn is not None else F.cross_entropy(logits, y)
        loss_sum += float(loss.detach().item()) * len(y)
        preds.extend(logits.argmax(1).cpu().tolist())
        labels.extend(y.cpu().tolist())
        n += len(y)
    bal, top1 = _balanced_accuracy(preds, labels, num_classes)
    return {
        "val_balanced_acc": bal,
        "val_top1": top1,
        "val_loss": loss_sum / max(1, n),
        "val_seconds": time.perf_counter() - t0,
        "samples": n,
    }


def _cosine_lr(step: int, total: int, warmup: int, peak: float, min_lr: float) -> float:
    if step < warmup:
        return peak * float(step + 1) / float(max(1, warmup))
    if total <= warmup:
        return peak
    prog = min(1.0, float(step - warmup) / float(max(1, total - warmup)))
    return min_lr + 0.5 * (peak - min_lr) * (1.0 + math.cos(math.pi * prog))


def _set_lr(optimizer, lr: float) -> None:
    for pg in optimizer.param_groups:
        mult = pg.get("lr_multiplier", 1.0)
        pg["lr"] = lr * mult


def _reset_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _run_classification_stage(
    stage_key: str,
    spec: dict[str, Any],
    train_rows: list[Sample],
    val_rows: list[Sample],
    num_classes: int,
    out_dir: Path,
    ledger: BudgetLedger,
    device: torch.device,
    *,
    build_fn,
    mean=IMAGENET_MEAN,
    std=IMAGENET_STD,
    resample: str = "bicubic",
    precision_mode: str = "bf16",
    optimizer_kind: str = "adamw",
    weight_decay: float = 0.05,
    loss_fn=None,
    full_val_rows: list[Sample] | None = None,
) -> dict[str, Any]:
    stage_dir = out_dir / stage_key.replace(":", "_")
    stage_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {"stage_key": stage_key, "runs": {}, "spec": spec}

    # Build shared initial weights once for matched comparisons across LRs & E1/E4.
    initialize_rng("pilot:" + stage_key, device)
    init_model = build_fn()
    init_path = stage_dir / "initial.pt"
    init_save_s = _save_timed(init_path, {k: v.detach().cpu() for k, v in init_model.state_dict().items()})
    del init_model
    _reset_gpu()

    val_ds = PilotImageDataset(val_rows, condition="foreground", train=False, mean=mean, std=std, resample=resample)
    val_loader = DataLoader(val_ds, batch_size=spec["b"], shuffle=False, **_dl_kwargs(4, 2))
    dtype = amp_precision(device, precision_mode) if precision_mode != "fp32" else None
    loss_fn = loss_fn or (lambda logits, y: F.cross_entropy(logits, y))

    # Measure 1x full known_validation timing if requested.
    full_val_sec = None
    if full_val_rows:
        m_tmp = build_fn().to(device)
        m_tmp.load_state_dict(torch.load(init_path, map_location="cpu", weights_only=True), strict=True)
        fv_ds = PilotImageDataset(full_val_rows, condition="foreground", train=False, mean=mean, std=std, resample=resample)
        fv_loader = DataLoader(fv_ds, batch_size=spec["b"], shuffle=False, **_dl_kwargs(4, 2))
        fv_res = _eval_classifier(m_tmp, fv_loader, device, dtype, num_classes, loss_fn)
        full_val_sec = fv_res["val_seconds"]
        ledger.record(f"{stage_key}:full_val_timing", full_val_sec, {"samples": len(full_val_rows)})
        del m_tmp, fv_loader, fv_ds
        _reset_gpu()

    best_score = -1.0
    best_ckpt_path: Path | None = None
    best_mult = 1.0
    max_effective_tested = spec["B"]
    peak_alloc_all = 0
    peak_rss_all = 0

    for cond in ("original", "foreground"):
        train_ds = PilotImageDataset(train_rows, condition=cond, train=True, mean=mean, std=std, resample=resample, run_tag=f"pilot:{stage_key}")
        train_loader = DataLoader(train_ds, batch_size=spec["b"], shuffle=True, drop_last=False, **_dl_kwargs(4, 2))
        active_mults = list(spec["lr_mults"])
        screen_scores: dict[float, float] = {}
        cond_runs: dict[str, Any] = {}

        # Run screen_epoch first across all multipliers, then drop worst before finishing remaining epochs.
        for phase in ("screen", "continue"):
            mults_this = active_mults if phase == "screen" else sorted(active_mults, key=lambda m: screen_scores.get(m, -1.0), reverse=True)[:2]
            for mult in mults_this:
                key = f"{cond}:lr_{mult}x"
                if phase == "continue" and key in cond_runs and len(cond_runs[key]["history"]) >= spec["epochs"]:
                    continue
                if phase == "continue" and (cond_runs.get(key, {}).get("diverged")):
                    continue
                if phase == "screen":
                    cond_runs[key] = {"lr_multiplier": mult, "lr": spec["ref_lr"] * mult, "condition": cond, "history": [], "diverged": False}
                run_rec = cond_runs[key]
                start_ep = 1 if phase == "screen" else spec["screen_epoch"] + 1
                end_ep = spec["screen_epoch"] if phase == "screen" else spec["epochs"]
                if start_ep > end_ep:
                    continue
                est_s = (end_ep - start_ep + 1) * (len(train_rows) / 100.0 + 10.0)
                ledger.ensure_budget(0.0, f"{stage_key}:{key}")  # hard check current cap before launching

                initialize_rng(f"pilot:{stage_key}:{cond}:{mult}", device)
                model = build_fn().to(device)
                model.load_state_dict(torch.load(init_path, map_location="cpu", weights_only=True), strict=True)
                if phase == "continue":
                    state_ckpt = torch.load(stage_dir / f"tmp_{cond}_{mult}.pt", map_location="cpu", weights_only=True)
                    model.load_state_dict(state_ckpt["model"], strict=True)
                if optimizer_kind == "sgd":
                    opt = torch.optim.SGD(model.parameters(), lr=run_rec["lr"], momentum=0.9, weight_decay=weight_decay)
                else:
                    opt = torch.optim.AdamW(param_groups_weight_decay(model, weight_decay), lr=run_rec["lr"], foreach=False)
                if phase == "continue":
                    opt.load_state_dict(state_ckpt["opt"])
                scaler = torch.amp.GradScaler("cuda", enabled=(dtype == torch.float16))
                total_steps = spec["epochs"] * max(1, len(train_loader) // spec["a"])
                warmup_steps = max(1, round(0.1 * total_steps))
                gstep = sum(h["steps"] for h in run_rec["history"])

                t_phase = time.perf_counter()
                torch.cuda.reset_peak_memory_stats()
                for ep in range(start_ep, end_ep + 1):
                    # ResNet-50 adaptive effective-batch check across 256 -> 512 -> 1024!
                    accum = spec["a"]
                    if spec.get("adaptive_check"):
                        if ep <= 2:
                            accum = 8
                        elif ep <= 4:
                            accum = 16
                        else:
                            accum = 32
                        eff_b = spec["b"] * accum
                        max_effective_tested = max(max_effective_tested, eff_b)
                    else:
                        eff_b = spec["B"]
                    train_ds.shared_epoch.set(ep)
                    model.train()
                    t_ep = time.perf_counter()
                    loss_sum = 0.0
                    seen = 0
                    steps_ep = 0
                    opt.zero_grad(set_to_none=True)
                    buf_count = 0
                    for bi, batch in enumerate(train_loader):
                        x = batch["image"].to(device, non_blocking=True)
                        y = batch["label"].to(device, non_blocking=True)
                        with tail_batchnorm(model, batch) if stage_key == "resnet50:train" else nullcontext():
                            with torch.autocast("cuda", dtype=dtype, enabled=dtype is not None):
                                logits = model(x)
                                loss = loss_fn(logits, y)
                        if not torch.isfinite(loss):
                            run_rec["diverged"] = True
                            break
                        scaled = loss / accum
                        scaler.scale(scaled).backward()
                        loss_sum += float(loss.detach().item()) * x.shape[0]
                        seen += x.shape[0]
                        buf_count += 1
                        if buf_count == accum or (bi + 1) == len(train_loader):
                            lr_now = _cosine_lr(gstep, total_steps, warmup_steps, run_rec["lr"], run_rec["lr"] * 0.01)
                            _set_lr(opt, lr_now)
                            scaler.unscale_(opt)
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                            scaler.step(opt)
                            scaler.update()
                            opt.zero_grad(set_to_none=True)
                            buf_count = 0
                            gstep += 1
                            steps_ep += 1
                    train_s = time.perf_counter() - t_ep
                    if run_rec["diverged"]:
                        print(f"[pilot] {stage_key} {key} ep={ep} DIVERGED", flush=True)
                        break
                    ev = _eval_classifier(model, val_loader, device, dtype, num_classes, loss_fn)
                    alloc, rss = _gpu_peak_and_rss()
                    peak_alloc_all = max(peak_alloc_all, alloc)
                    peak_rss_all = max(peak_rss_all, rss)
                    rec = {
                        "epoch": ep,
                        "effective_batch_size": eff_b,
                        "train_loss": loss_sum / max(1, seen),
                        "train_seconds": round(train_s, 3),
                        "images_per_second": round(seen / max(1e-6, train_s), 2),
                        "val_balanced_acc": round(ev["val_balanced_acc"], 6),
                        "val_top1": round(ev["val_top1"], 6),
                        "val_loss": round(ev["val_loss"], 6),
                        "val_seconds": round(ev["val_seconds"], 3),
                        "steps": steps_ep,
                        "peak_allocated_bytes": alloc,
                        "host_peak_rss_bytes": rss,
                    }
                    run_rec["history"].append(rec)
                    print(f"[pilot] {stage_key} {key} ep={ep}/{spec['epochs']} B={eff_b} loss={rec['train_loss']:.4f} val_bal={rec['val_balanced_acc']:.4f} ips={rec['images_per_second']} t={train_s:.1f}s+v={ev['val_seconds']:.1f}s", flush=True)
                    if cond == "foreground" and ev["val_balanced_acc"] > best_score:
                        best_score = ev["val_balanced_acc"]
                        best_mult = mult
                        best_ckpt_path = stage_dir / "best.pt"
                        run_rec["checkpoint_save_s"] = round(_save_timed(best_ckpt_path, {"model": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "lr_multiplier": mult, "epoch": ep, "val_balanced_acc": best_score}), 3)

                if phase == "screen" and not run_rec["diverged"] and run_rec["history"]:
                    screen_scores[mult] = run_rec["history"][-1]["val_balanced_acc"]
                    _save_timed(stage_dir / f"tmp_{cond}_{mult}.pt", {"model": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "opt": opt.state_dict()})
                elapsed_phase = time.perf_counter() - t_phase
                ledger.record(f"{stage_key}:{key}:{phase}", elapsed_phase, {"diverged": run_rec["diverged"]})
                del model, opt, scaler
                _reset_gpu()

        for tmp in stage_dir.glob(f"tmp_{cond}_*.pt"):
            tmp.unlink(missing_ok=True)
        results["runs"].update(cond_runs)

    # Select shared LR multiplier maximizing mean (E1, E4) final balanced accuracy without divergence.
    mult_scores = {}
    for mult in spec["lr_mults"]:
        vals = []
        ok = True
        for cond in ("original", "foreground"):
            r = results["runs"].get(f"{cond}:lr_{mult}x")
            if not r or r["diverged"] or not r["history"]:
                ok = False
                break
            vals.append(r["history"][-1]["val_balanced_acc"])
        if ok and vals:
            mult_scores[mult] = sum(vals) / len(vals)
    selected_mult = max(mult_scores, key=mult_scores.get) if mult_scores else 1.0
    results["summary"] = {
        "selected_lr_multiplier": selected_mult,
        "selected_lr": spec["ref_lr"] * selected_mult,
        "lr_selection_scores": {f"{k}x": round(v, 6) for k, v in mult_scores.items()},
        "best_foreground_val_bal_acc": round(best_score, 6),
        "best_checkpoint": str(best_ckpt_path) if best_ckpt_path else None,
        "initial_checkpoint_save_seconds": round(init_save_s, 3),
        "full_known_validation_seconds": round(full_val_sec, 3) if full_val_sec is not None else None,
        "peak_allocated_bytes": peak_alloc_all,
        "host_peak_rss_bytes": peak_rss_all,
        "max_effective_batch_size_tested": max_effective_tested,
        "covers_accumulation_transitions": bool(spec.get("adaptive_check", False) and max_effective_tested >= 1024),
    }
    write_json(stage_dir / "pilot_results.json", results)
    return results


def _run_vit_supcon_stage(spec: dict[str, Any], train_rows: list[Sample], val_rows: list[Sample], out_dir: Path, ledger: BudgetLedger, device: torch.device) -> dict[str, Any]:
    stage_dir = out_dir / "vit_supcon_stage1"
    stage_dir.mkdir(parents=True, exist_ok=True)
    initialize_rng("pilot:vit:supcon_stage1", device)
    init_model = build_stage1_model(projection_hidden_dim=768, projection_dim=128, gradient_checkpointing=True)
    init_path = stage_dir / "initial.pt"
    init_save_s = _save_timed(init_path, {k: v.detach().cpu() for k, v in init_model.state_dict().items()})
    del init_model
    _reset_gpu()

    results: dict[str, Any] = {"stage_key": "vit:supcon_stage1", "runs": {}, "spec": spec}
    best_loss = float("inf")
    best_ckpt: Path | None = None
    peak_alloc_all = peak_rss_all = 0

    for cond in ("original", "foreground"):
        train_ds = PilotImageDataset(train_rows, condition=cond, train=True, two_view=True, run_tag="pilot:vit_supcon")
        val_ds = PilotImageDataset(val_rows, condition="foreground", train=False, two_view=True, run_tag="pilot:vit_supcon_val")
        train_sampler = ClassBalancedBatchSampler(train_rows, classes_per_batch=8, samples_per_class=4, run=f"pilot:vit_s1:{cond}", rare_class_policy="report_and_fail")
        train_sampler.plan_epoch(1)
        val_sampler = ClassBalancedBatchSampler(val_rows, classes_per_batch=8, samples_per_class=4, run="pilot:vit_s1:val", rare_class_policy="report_and_fail")
        val_sampler.plan_epoch(0)
        val_loader = DataLoader(val_ds, batch_sampler=val_sampler, **_dl_kwargs(4, 2))
        screen_losses: dict[float, float] = {}
        cond_runs: dict[str, Any] = {}

        for phase in ("screen", "continue"):
            mults_this = list(spec["lr_mults"]) if phase == "screen" else sorted(spec["lr_mults"], key=lambda m: screen_losses.get(m, float("inf")))[:2]
            for mult in mults_this:
                key = f"{cond}:lr_{mult}x"
                if phase == "continue" and cond_runs.get(key, {}).get("diverged"):
                    continue
                if phase == "screen":
                    cond_runs[key] = {"lr_multiplier": mult, "lr": spec["ref_lr"] * mult, "condition": cond, "history": [], "diverged": False}
                run_rec = cond_runs[key]
                start_ep = 1 if phase == "screen" else spec["screen_epoch"] + 1
                end_ep = spec["screen_epoch"] if phase == "screen" else spec["epochs"]
                if start_ep > end_ep:
                    continue
                initialize_rng(f"pilot:vit:supcon:{cond}:{mult}", device)
                model = build_stage1_model(projection_hidden_dim=768, projection_dim=128, gradient_checkpointing=True).to(device)
                model.load_state_dict(torch.load(init_path, map_location="cpu", weights_only=True), strict=True)
                if phase == "continue":
                    st = torch.load(stage_dir / f"tmp_{cond}_{mult}.pt", map_location="cpu", weights_only=True)
                    model.load_state_dict(st["model"], strict=True)
                opt = torch.optim.AdamW(param_groups_weight_decay(model, 0.05), lr=run_rec["lr"], betas=(0.9, 0.999), foreach=False)
                if phase == "continue":
                    opt.load_state_dict(st["opt"])
                accum = spec["a"]
                # Note: ClassBalancedBatchSampler drops remainder inside plan_epoch when len isn't divisible by 32.
                total_batches_est = max(1, len(train_sampler))
                total_steps = spec["epochs"] * max(1, total_batches_est // accum)
                warmup_steps = max(1, round(0.1 * total_steps))
                gstep = sum(h["steps"] for h in run_rec["history"])
                t_phase = time.perf_counter()
                torch.cuda.reset_peak_memory_stats()

                for ep in range(start_ep, end_ep + 1):
                    train_ds.shared_epoch.set(ep)
                    train_sampler.plan_epoch(ep)
                    train_loader = DataLoader(train_ds, batch_sampler=train_sampler, **_dl_kwargs(4, 2))
                    model.train()
                    t_ep = time.perf_counter()
                    loss_sum = 0.0
                    seen = steps_ep = buf = 0
                    opt.zero_grad(set_to_none=True)
                    for bi, batch in enumerate(train_loader):
                        v1 = batch["view1"].to(device, non_blocking=True)
                        v2 = batch["view2"].to(device, non_blocking=True)
                        y = batch["label"].to(device, non_blocking=True)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            z1 = model(v1)["projection"]
                            z2 = model(v2)["projection"]
                        loss, _ = supcon_loss(z1.float(), z2.float(), y, temperature=0.1)
                        if not torch.isfinite(loss):
                            run_rec["diverged"] = True
                            break
                        (loss / accum).backward()
                        loss_sum += float(loss.detach().item()) * len(y)
                        seen += len(y)
                        buf += 1
                        if buf == accum or (bi + 1) == len(train_loader):
                            _set_lr(opt, _cosine_lr(gstep, total_steps, warmup_steps, run_rec["lr"], run_rec["lr"] * 0.01))
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                            opt.step()
                            opt.zero_grad(set_to_none=True)
                            buf = 0
                            gstep += 1
                            steps_ep += 1
                    train_s = time.perf_counter() - t_ep
                    if run_rec["diverged"]:
                        break
                    # Validation loss on balanced foreground known_validation
                    model.eval()
                    tv = time.perf_counter()
                    vloss = 0.0
                    vn = 0
                    with torch.inference_mode():
                        for batch in val_loader:
                            v1 = batch["view1"].to(device, non_blocking=True)
                            v2 = batch["view2"].to(device, non_blocking=True)
                            y = batch["label"].to(device, non_blocking=True)
                            with torch.autocast("cuda", dtype=torch.bfloat16):
                                z1 = model(v1)["projection"]
                                z2 = model(v2)["projection"]
                            vl, _ = supcon_loss(z1.float(), z2.float(), y, temperature=0.1)
                            vloss += float(vl.item()) * len(y)
                            vn += len(y)
                    val_s = time.perf_counter() - tv
                    val_mean = vloss / max(1, vn)
                    alloc, rss = _gpu_peak_and_rss()
                    peak_alloc_all = max(peak_alloc_all, alloc)
                    peak_rss_all = max(peak_rss_all, rss)
                    rec = {
                        "epoch": ep,
                        "train_loss": round(loss_sum / max(1, seen), 6),
                        "val_loss": round(val_mean, 6),
                        "train_seconds": round(train_s, 3),
                        "val_seconds": round(val_s, 3),
                        "images_per_second": round(seen / max(1e-6, train_s), 2),
                        "steps": steps_ep,
                        "peak_allocated_bytes": alloc,
                        "host_peak_rss_bytes": rss,
                    }
                    run_rec["history"].append(rec)
                    print(f"[pilot] vit:supcon_stage1 {key} ep={ep}/{spec['epochs']} tloss={rec['train_loss']:.4f} vloss={rec['val_loss']:.4f} ips={rec['images_per_second']} t={train_s:.1f}s+v={val_s:.1f}s", flush=True)
                    if cond == "foreground" and val_mean < best_loss:
                        best_loss = val_mean
                        best_ckpt = stage_dir / "best.pt"
                        _save_timed(best_ckpt, {"encoder": model.encoder_state_dict(), "lr_multiplier": mult, "epoch": ep, "val_loss": best_loss})
                if phase == "screen" and not run_rec["diverged"] and run_rec["history"]:
                    screen_losses[mult] = run_rec["history"][-1]["val_loss"]
                    _save_timed(stage_dir / f"tmp_{cond}_{mult}.pt", {"model": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "opt": opt.state_dict()})
                ledger.record(f"vit:supcon_stage1:{key}:{phase}", time.perf_counter() - t_phase, {"diverged": run_rec["diverged"]})
                del model, opt
                _reset_gpu()
        for tmp in stage_dir.glob(f"tmp_{cond}_*.pt"):
            tmp.unlink(missing_ok=True)
        results["runs"].update(cond_runs)

    # Select shared LR multiplier + calibrate loss min_delta from best curve (>=3 points).
    scores = {}
    for mult in spec["lr_mults"]:
        vals = []
        ok = True
        for cond in ("original", "foreground"):
            r = results["runs"].get(f"{cond}:lr_{mult}x")
            if not r or r["diverged"] or not r["history"]:
                ok = False
                break
            vals.append(r["history"][-1]["val_loss"])
        if ok and vals:
            scores[mult] = sum(vals) / len(vals)
    sel_mult = min(scores, key=scores.get) if scores else 1.0
    sel_losses = [h["val_loss"] for h in results["runs"][f"foreground:lr_{sel_mult}x"]["history"]]
    min_delta_cal = calibrate_loss_min_delta(sel_losses) if len(sel_losses) >= 3 else {"calibrated_min_delta": None, "note": "insufficient points"}
    results["summary"] = {
        "selected_lr_multiplier": sel_mult,
        "selected_lr": spec["ref_lr"] * sel_mult,
        "lr_selection_losses": {f"{k}x": round(v, 6) for k, v in scores.items()},
        "best_foreground_val_loss": round(best_loss, 6),
        "best_checkpoint": str(best_ckpt) if best_ckpt else None,
        "min_delta_calibration": min_delta_cal,
        "initial_checkpoint_save_seconds": round(init_save_s, 3),
        "peak_allocated_bytes": peak_alloc_all,
        "host_peak_rss_bytes": peak_rss_all,
    }
    write_json(stage_dir / "pilot_results.json", results)
    return results


def _run_hiera_mae_stage(spec: dict[str, Any], train_rows: list[Sample], val_rows: list[Sample], out_dir: Path, ledger: BudgetLedger, device: torch.device) -> dict[str, Any]:
    stage_dir = out_dir / "hiera_mae_pretrain"
    stage_dir.mkdir(parents=True, exist_ok=True)
    initialize_rng("pilot:hiera:mae_pretrain", device)
    init_model = build_hiera_mae()
    init_path = stage_dir / "initial.pt"
    init_save_s = _save_timed(init_path, {k: v.detach().cpu() for k, v in init_model.state_dict().items()})
    del init_model
    _reset_gpu()

    val_ds = PilotImageDataset(val_rows, condition="foreground", train=False, with_validity=True)
    val_loader = DataLoader(val_ds, batch_size=spec["b"], shuffle=False, **_dl_kwargs(4, 2))
    results: dict[str, Any] = {"stage_key": "hiera:mae_pretrain", "runs": {}, "spec": spec}
    best_loss = float("inf")
    best_ckpt: Path | None = None
    peak_alloc_all = peak_rss_all = 0

    for cond in ("original", "foreground"):
        train_ds = PilotImageDataset(train_rows, condition=cond, train=True, with_validity=True, run_tag="pilot:hiera_mae")
        train_loader = DataLoader(train_ds, batch_size=spec["b"], shuffle=True, **_dl_kwargs(4, 2))
        screen_losses: dict[float, float] = {}
        cond_runs: dict[str, Any] = {}
        for phase in ("screen", "continue"):
            mults_this = list(spec["lr_mults"]) if phase == "screen" else sorted(spec["lr_mults"], key=lambda m: screen_losses.get(m, float("inf")))[:2]
            for mult in mults_this:
                key = f"{cond}:lr_{mult}x"
                if phase == "continue" and cond_runs.get(key, {}).get("diverged"):
                    continue
                if phase == "screen":
                    cond_runs[key] = {"lr_multiplier": mult, "lr": spec["ref_lr"] * mult, "condition": cond, "history": [], "diverged": False}
                run_rec = cond_runs[key]
                start_ep = 1 if phase == "screen" else spec["screen_epoch"] + 1
                end_ep = spec["screen_epoch"] if phase == "screen" else spec["epochs"]
                if start_ep > end_ep:
                    continue
                initialize_rng(f"pilot:hiera:mae:{cond}:{mult}", device)
                model = build_hiera_mae().to(device)
                model.load_state_dict(torch.load(init_path, map_location="cpu", weights_only=True), strict=True)
                if phase == "continue":
                    st = torch.load(stage_dir / f"tmp_{cond}_{mult}.pt", map_location="cpu", weights_only=True)
                    model.load_state_dict(st["model"], strict=True)
                opt = torch.optim.AdamW(param_groups_weight_decay(model, 0.05), lr=run_rec["lr"], betas=(0.9, 0.95), foreach=False)
                if phase == "continue":
                    opt.load_state_dict(st["opt"])
                accum = spec["a"]
                total_steps = spec["epochs"] * max(1, len(train_loader) // accum)
                warmup_steps = max(1, round(0.05 * total_steps))
                gstep = sum(h["steps"] for h in run_rec["history"])
                t_phase = time.perf_counter()
                torch.cuda.reset_peak_memory_stats()

                for ep in range(start_ep, end_ep + 1):
                    train_ds.shared_epoch.set(ep)
                    model.train()
                    t_ep = time.perf_counter()
                    loss_sum = 0.0
                    seen = steps_ep = buf = 0
                    opt.zero_grad(set_to_none=True)
                    for bi, batch in enumerate(train_loader):
                        x = batch["image"].to(device, non_blocking=True)
                        valid = batch["valid"].to(device, non_blocking=True)
                        keep = torch.stack([
                            generate_mask_unit_mask(num_units=49, mask_ratio=0.6, source_id=s, instance_id=i, run="pilot:hiera", epoch=ep)
                            for s, i in zip(batch["source_id"], batch["instance_id"])
                        ]).to(device, non_blocking=True)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            out = model(x, keep)
                        loss, _ = compute_padding_aware_mae_loss(x.float(), out["pred"].float(), out["pred_keep_mask"], valid, pred_stride=32, normalize_targets=True)
                        if not torch.isfinite(loss):
                            run_rec["diverged"] = True
                            break
                        (loss / accum).backward()
                        loss_sum += float(loss.detach().item()) * x.shape[0]
                        seen += x.shape[0]
                        buf += 1
                        if buf == accum or (bi + 1) == len(train_loader):
                            _set_lr(opt, _cosine_lr(gstep, total_steps, warmup_steps, run_rec["lr"], run_rec["lr"] * 0.01))
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                            opt.step()
                            opt.zero_grad(set_to_none=True)
                            buf = 0
                            gstep += 1
                            steps_ep += 1
                    train_s = time.perf_counter() - t_ep
                    if run_rec["diverged"]:
                        break
                    model.eval()
                    tv = time.perf_counter()
                    vloss = 0.0
                    vn = 0
                    with torch.inference_mode():
                        for batch in val_loader:
                            x = batch["image"].to(device, non_blocking=True)
                            valid = batch["valid"].to(device, non_blocking=True)
                            keep = torch.stack([
                                generate_mask_unit_mask(num_units=49, mask_ratio=0.6, source_id=s, instance_id=i, run="pilot:hiera:val", epoch=0)
                                for s, i in zip(batch["source_id"], batch["instance_id"])
                            ]).to(device, non_blocking=True)
                            with torch.autocast("cuda", dtype=torch.bfloat16):
                                out = model(x, keep)
                            vl, _ = compute_padding_aware_mae_loss(x.float(), out["pred"].float(), out["pred_keep_mask"], valid, pred_stride=32, normalize_targets=True)
                            vloss += float(vl.item()) * x.shape[0]
                            vn += x.shape[0]
                    val_s = time.perf_counter() - tv
                    val_mean = vloss / max(1, vn)
                    alloc, rss = _gpu_peak_and_rss()
                    peak_alloc_all = max(peak_alloc_all, alloc)
                    peak_rss_all = max(peak_rss_all, rss)
                    rec = {"epoch": ep, "train_loss": round(loss_sum / max(1, seen), 6), "val_loss": round(val_mean, 6), "train_seconds": round(train_s, 3), "val_seconds": round(val_s, 3), "images_per_second": round(seen / max(1e-6, train_s), 2), "steps": steps_ep, "peak_allocated_bytes": alloc, "host_peak_rss_bytes": rss}
                    run_rec["history"].append(rec)
                    print(f"[pilot] hiera:mae_pretrain {key} ep={ep}/{spec['epochs']} tloss={rec['train_loss']:.4f} vloss={rec['val_loss']:.4f} ips={rec['images_per_second']} t={train_s:.1f}s+v={val_s:.1f}s", flush=True)
                    if cond == "foreground" and val_mean < best_loss:
                        best_loss = val_mean
                        best_ckpt = stage_dir / "best.pt"
                        enc_norm = {f"encoder_norm.{sfx}": getattr(model.encoder_norm, sfx).detach().cpu() for sfx in ("weight", "bias")}
                        _save_timed(best_ckpt, {"encoder": model.encoder_state_dict(), "encoder_norm": enc_norm, "lr_multiplier": mult, "epoch": ep, "val_loss": best_loss})
                if phase == "screen" and not run_rec["diverged"] and run_rec["history"]:
                    screen_losses[mult] = run_rec["history"][-1]["val_loss"]
                    _save_timed(stage_dir / f"tmp_{cond}_{mult}.pt", {"model": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "opt": opt.state_dict()})
                ledger.record(f"hiera:mae_pretrain:{key}:{phase}", time.perf_counter() - t_phase, {"diverged": run_rec["diverged"]})
                del model, opt
                _reset_gpu()
        for tmp in stage_dir.glob(f"tmp_{cond}_*.pt"):
            tmp.unlink(missing_ok=True)
        results["runs"].update(cond_runs)

    scores = {}
    for mult in spec["lr_mults"]:
        vals = []
        ok = True
        for cond in ("original", "foreground"):
            r = results["runs"].get(f"{cond}:lr_{mult}x")
            if not r or r["diverged"] or not r["history"]:
                ok = False
                break
            vals.append(r["history"][-1]["val_loss"])
        if ok and vals:
            scores[mult] = sum(vals) / len(vals)
    sel_mult = min(scores, key=scores.get) if scores else 1.0
    sel_losses = [h["val_loss"] for h in results["runs"][f"foreground:lr_{sel_mult}x"]["history"]]
    min_delta_cal = calibrate_loss_min_delta(sel_losses) if len(sel_losses) >= 3 else {"calibrated_min_delta": None}
    results["summary"] = {
        "selected_lr_multiplier": sel_mult,
        "selected_lr": spec["ref_lr"] * sel_mult,
        "lr_selection_losses": {f"{k}x": round(v, 6) for k, v in scores.items()},
        "best_foreground_val_loss": round(best_loss, 6),
        "best_checkpoint": str(best_ckpt) if best_ckpt else None,
        "min_delta_calibration": min_delta_cal,
        "initial_checkpoint_save_seconds": round(init_save_s, 3),
        "peak_allocated_bytes": peak_alloc_all,
        "host_peak_rss_bytes": peak_rss_all,
    }
    write_json(stage_dir / "pilot_results.json", results)
    return results


def _run_convnextv2_fcmae_stage(spec: dict[str, Any], train_rows: list[Sample], val_rows: list[Sample], num_classes: int, out_dir: Path, ledger: BudgetLedger, device: torch.device) -> dict[str, Any]:
    cfg = load_convnextv2_config(ROOT / "configs" / "recipes" / "convnextv2_pilot.json")
    stage_dir = out_dir / "convnextv2_fcmae_pretrain"
    stage_dir.mkdir(parents=True, exist_ok=True)
    initialize_rng("pilot:convnextv2:fcmae_pretrain", device)
    init_model = build_convnextv2_model(cfg, num_classes, "pretrain")
    init_path = stage_dir / "initial.pt"
    init_save_s = _save_timed(init_path, {k: v.detach().cpu() for k, v in init_model.state_dict().items()})
    del init_model
    _reset_gpu()

    val_ds = PilotImageDataset(val_rows, condition="foreground", train=False, with_validity=True)
    val_loader = DataLoader(val_ds, batch_size=spec["b"], shuffle=False, **_dl_kwargs(4, 2))
    results: dict[str, Any] = {"stage_key": "convnextv2:fcmae_pretrain", "runs": {}, "spec": spec}
    best_loss = float("inf")
    best_ckpt: Path | None = None
    peak_alloc_all = peak_rss_all = 0
    grid = patch_grid(224, 224)

    for cond in ("original", "foreground"):
        train_ds = PilotImageDataset(train_rows, condition=cond, train=True, with_validity=True, run_tag="pilot:cnx_fcmae")
        train_loader = DataLoader(train_ds, batch_size=spec["b"], shuffle=True, **_dl_kwargs(4, 2))
        screen_losses: dict[float, float] = {}
        cond_runs: dict[str, Any] = {}
        for phase in ("screen", "continue"):
            mults_this = list(spec["lr_mults"]) if phase == "screen" else sorted(spec["lr_mults"], key=lambda m: screen_losses.get(m, float("inf")))[:2]
            for mult in mults_this:
                key = f"{cond}:lr_{mult}x"
                if phase == "continue" and cond_runs.get(key, {}).get("diverged"):
                    continue
                if phase == "screen":
                    cond_runs[key] = {"lr_multiplier": mult, "lr": spec["ref_lr"] * mult, "condition": cond, "history": [], "diverged": False}
                run_rec = cond_runs[key]
                start_ep = 1 if phase == "screen" else spec["screen_epoch"] + 1
                end_ep = spec["screen_epoch"] if phase == "screen" else spec["epochs"]
                if start_ep > end_ep:
                    continue
                initialize_rng(f"pilot:cnx:fcmae:{cond}:{mult}", device)
                model = build_convnextv2_model(cfg, num_classes, "pretrain").to(device)
                model.load_state_dict(torch.load(init_path, map_location="cpu", weights_only=True), strict=True)
                if phase == "continue":
                    st = torch.load(stage_dir / f"tmp_{cond}_{mult}.pt", map_location="cpu", weights_only=True)
                    model.load_state_dict(st["model"], strict=True)
                opt = torch.optim.AdamW(param_groups_weight_decay(model, 0.05), lr=run_rec["lr"], betas=(0.9, 0.95), foreach=False)
                if phase == "continue":
                    opt.load_state_dict(st["opt"])
                accum = spec["a"]
                total_steps = spec["epochs"] * max(1, len(train_loader) // accum)
                warmup_steps = max(1, round(0.05 * total_steps))
                gstep = sum(h["steps"] for h in run_rec["history"])
                t_phase = time.perf_counter()
                torch.cuda.reset_peak_memory_stats()

                for ep in range(start_ep, end_ep + 1):
                    train_ds.shared_epoch.set(ep)
                    model.train()
                    t_ep = time.perf_counter()
                    loss_sum = 0.0
                    seen = steps_ep = buf = 0
                    opt.zero_grad(set_to_none=True)
                    for bi, batch in enumerate(train_loader):
                        x = batch["image"].to(device, non_blocking=True)
                        valid = batch["valid"].unsqueeze(1).to(device, non_blocking=True)
                        fg = batch["foreground"].unsqueeze(1).to(device, non_blocking=True)
                        gh, gw = patch_grid(x.shape[-2], x.shape[-1])
                        vp = (patchify(valid.float()).mean(-1) > 0.5).reshape(x.shape[0], gh, gw)
                        fp = (patchify(fg.float()).mean(-1) > 0.5).reshape(x.shape[0], gh, gw)
                        eligible = vp & fp if cond == "foreground" else vp
                        hidden = random_mask(eligible, 0.6)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            pred, hidden_out = model(x, hidden=hidden, valid=valid)
                        num, cnt = weighted_reconstruction_terms(x.float(), pred.float(), hidden_out, valid, fg, True, background_weight=0.0, target_normalization="foreground")
                        loss = num / cnt.clamp_min(1)
                        if not torch.isfinite(loss):
                            run_rec["diverged"] = True
                            break
                        (loss / accum).backward()
                        loss_sum += float(loss.detach().item()) * x.shape[0]
                        seen += x.shape[0]
                        buf += 1
                        if buf == accum or (bi + 1) == len(train_loader):
                            _set_lr(opt, _cosine_lr(gstep, total_steps, warmup_steps, run_rec["lr"], run_rec["lr"] * 0.01))
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                            opt.step()
                            opt.zero_grad(set_to_none=True)
                            buf = 0
                            gstep += 1
                            steps_ep += 1
                    train_s = time.perf_counter() - t_ep
                    if run_rec["diverged"]:
                        break
                    model.eval()
                    tv = time.perf_counter()
                    vloss = 0.0
                    vn = 0
                    with torch.inference_mode():
                        for batch in val_loader:
                            x = batch["image"].to(device, non_blocking=True)
                            valid = batch["valid"].unsqueeze(1).to(device, non_blocking=True)
                            fg = batch["foreground"].unsqueeze(1).to(device, non_blocking=True)
                            gh, gw = patch_grid(x.shape[-2], x.shape[-1])
                            vp = (patchify(valid.float()).mean(-1) > 0.5).reshape(x.shape[0], gh, gw)
                            fp = (patchify(fg.float()).mean(-1) > 0.5).reshape(x.shape[0], gh, gw)
                            gen = torch.Generator(device=x.device).manual_seed(42 + vn)
                            hidden = random_mask(vp & fp, 0.6, generator=gen)
                            with torch.autocast("cuda", dtype=torch.bfloat16):
                                pred, hidden_out = model(x, hidden=hidden, valid=valid)
                            num, cnt = weighted_reconstruction_terms(x.float(), pred.float(), hidden_out, valid, fg, True, background_weight=0.0, target_normalization="foreground")
                            vl = num / cnt.clamp_min(1)
                            vloss += float(vl.item()) * x.shape[0]
                            vn += x.shape[0]
                    val_s = time.perf_counter() - tv
                    val_mean = vloss / max(1, vn)
                    alloc, rss = _gpu_peak_and_rss()
                    peak_alloc_all = max(peak_alloc_all, alloc)
                    peak_rss_all = max(peak_rss_all, rss)
                    rec = {"epoch": ep, "train_loss": round(loss_sum / max(1, seen), 6), "val_loss": round(val_mean, 6), "train_seconds": round(train_s, 3), "val_seconds": round(val_s, 3), "images_per_second": round(seen / max(1e-6, train_s), 2), "steps": steps_ep, "peak_allocated_bytes": alloc, "host_peak_rss_bytes": rss}
                    run_rec["history"].append(rec)
                    print(f"[pilot] convnextv2:fcmae {key} ep={ep}/{spec['epochs']} tloss={rec['train_loss']:.4f} vloss={rec['val_loss']:.4f} ips={rec['images_per_second']} t={train_s:.1f}s+v={val_s:.1f}s", flush=True)
                    if cond == "foreground" and val_mean < best_loss:
                        best_loss = val_mean
                        best_ckpt = stage_dir / "best.pt"
                        _save_timed(best_ckpt, {"model": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "lr_multiplier": mult, "epoch": ep, "val_loss": best_loss})
                if phase == "screen" and not run_rec["diverged"] and run_rec["history"]:
                    screen_losses[mult] = run_rec["history"][-1]["val_loss"]
                    _save_timed(stage_dir / f"tmp_{cond}_{mult}.pt", {"model": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "opt": opt.state_dict()})
                ledger.record(f"convnextv2:fcmae_pretrain:{key}:{phase}", time.perf_counter() - t_phase, {"diverged": run_rec["diverged"]})
                del model, opt
                _reset_gpu()
        for tmp in stage_dir.glob(f"tmp_{cond}_*.pt"):
            tmp.unlink(missing_ok=True)
        results["runs"].update(cond_runs)

    scores = {}
    for mult in spec["lr_mults"]:
        vals = []
        ok = True
        for cond in ("original", "foreground"):
            r = results["runs"].get(f"{cond}:lr_{mult}x")
            if not r or r["diverged"] or not r["history"]:
                ok = False
                break
            vals.append(r["history"][-1]["val_loss"])
        if ok and vals:
            scores[mult] = sum(vals) / len(vals)
    sel_mult = min(scores, key=scores.get) if scores else 1.0
    sel_losses = [h["val_loss"] for h in results["runs"][f"foreground:lr_{sel_mult}x"]["history"]]
    min_delta_cal = calibrate_loss_min_delta(sel_losses) if len(sel_losses) >= 3 else {"calibrated_min_delta": None}
    results["summary"] = {
        "selected_lr_multiplier": sel_mult,
        "selected_lr": spec["ref_lr"] * sel_mult,
        "lr_selection_losses": {f"{k}x": round(v, 6) for k, v in scores.items()},
        "best_foreground_val_loss": round(best_loss, 6),
        "best_checkpoint": str(best_ckpt) if best_ckpt else None,
        "min_delta_calibration": min_delta_cal,
        "initial_checkpoint_save_seconds": round(init_save_s, 3),
        "peak_allocated_bytes": peak_alloc_all,
        "host_peak_rss_bytes": peak_rss_all,
    }
    write_json(stage_dir / "pilot_results.json", results)
    return results


def dino_pilot_config(config, base_lr, physical_batch, accumulation):
    """The optimizer accepts a reference LR. Only the shared schedule scales it."""
    if physical_batch * accumulation != 32 or physical_batch < 2:
        raise ValueError("DINOv3 pilot needs effective batch 32 and KoLeo batch >= 2")
    result = copy.deepcopy(config)
    result["runtime"].update(micro_batch_size=physical_batch, accumulation=accumulation)
    result["optimizer"]["lr"] = base_lr
    return result


def dino_pilot_rates(optimizer, scheduled, step, freeze_steps):
    apply_schedule(optimizer, scheduled, step, freeze_steps)
    return {"update": step, "scheduled_lr": scheduled["lr"],
            "optimizer_group_lrs": [pg["lr"] for pg in optimizer.param_groups]}


def dino_comparison_plan(sample_counts, *, validation_count, seed_value=42):
    config = load_dinov3_config(ROOT / "configs" / "dinov3.json")
    stages = {}
    for key in DINO_STAGES:
        spec = DEFAULT_PILOT_SPECS[key]
        n = sample_counts[key]
        updates = n // 32
        if updates < 1:
            raise ValueError("DINOv3 comparison needs complete accumulation groups")
        arms = []
        for physical, accumulation in ((16, 2), (4, 8)):
            candidate = dino_pilot_config(config, config["optimizer"]["lr"], physical, accumulation)
            lr_info = reference_lr_scaling_info(candidate)
            arms.append({"physical_batch_size": physical, "accumulation": accumulation,
                         "optimizer_updates": updates, "effective_batch_size": 32,
                         "base_lr": lr_info["configured_lr"], "effective_peak_lr": lr_info["actual_scaled_lr"],
                         "warmup_steps": min(candidate["optimizer"]["warmup_steps"], updates - 1)})
        stages[key] = {
            "train_samples": n, "dropped_tail": n % 32, "views": ["original", "foreground"],
            "lr_screen": {"physical_batch_size": spec["b"], "accumulation": spec["a"],
                          "multipliers": spec["lr_mults"], "epochs": spec["epochs"]},
            "arms": arms, "reference_per_class": min(4, spec["train_per_class"]),
            "validation_samples": validation_count, "validation_interval_updates": updates,
            "initialization": ("shared scratch initialization" if key == "dinov3:ssl" else
                               "same corrected SSL parent digest for both arms within each view"),
        }
    return {"dry_run": True, "approved": False, "pilot_authorized": False, "launch_authorized": False,
            "master_seed": seed_value, "validation_condition": "foreground", "partition": "known_validation",
            "validation": {k: config["validation"][k] for k in ("knn_k", "knn_temperature", "batch_size")},
            "pairing": "same source-grouped subset, order, crop seeds and iBOT masks within each view",
            "metrics": ["validation_knn_balanced_accuracy", "collapse_diagnostics", "koleo_loss",
                        "total_loss", "gradient_norms", "peak_allocated_bytes", "peak_reserved_bytes",
                        "images_per_second", "scheduled_lr", "optimizer_group_lrs"],
            "lr_choice": "pending_researcher_review", "koleo_batch_choice": "pending_researcher_review",
            "stages": stages}


def _matched_masks(cfg, stage_key, epoch, first_sample, batch, views, grid):
    """Generate the same masks in four-image blocks before regrouping views for the model."""
    blocks = []
    for offset in range(first_sample, first_sample + batch, 4):
        value = seed("pilot_mask", run=stage_key, epoch=epoch, stream=str(offset // 4))
        block = make_masks(views * 4, (grid, grid), cfg["loss"]["mask_probability"],
                           cfg["loss"]["mask_ratio"], value)
        blocks.append(block.reshape(views, 4, -1))
    return torch.cat(blocks, dim=1).flatten(0, 1)


def _load_ssl_parent(model, path, expected, view):
    if digest(path) != expected:
        raise ValueError("Corrected SSL parent digest mismatch")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (state.get("condition") != view or state.get("stage") != "dinov3:ssl"
            or state.get("lr_scaling") != "sqrt_wrt_1024_once"):
        raise ValueError("Incorrect SSL parent stage, view or scaling")
    missing, unexpected = model.load_state_dict(state["model"], strict=False)
    if unexpected or set(missing) != {"anchor." + k for k in model.anchor.state_dict()}:
        raise ValueError("Incomplete SSL parent parameters")
    model.refresh_anchor()


def _run_dinov3_stage(
    stage_key: str,
    spec: dict[str, Any],
    train_rows: list[Sample],
    val_rows: list[Sample],
    num_classes: int,
    out_dir: Path,
    ledger: BudgetLedger,
    device: torch.device,
    *,
    gram: bool = False,
    parent_ckpt: Path | None = None,
    comparison: dict | None = None,
) -> dict[str, Any]:
    cfg = load_dinov3_config(ROOT / "configs" / "dinov3.json")
    stage_dir = out_dir / stage_key.replace(":", "_")
    stage_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {"stage_key": stage_key, "runs": {}, "koleo_ab": {}, "spec": spec}

    # Build deterministic balanced k-NN evaluator (foreground-only known_validation, NO unknown_test!).
    knn_ref_ds = PilotImageDataset(train_rows, condition="foreground", train=False)
    knn_val_ds = PilotImageDataset(val_rows, condition="foreground", train=False)
    knn_cfg = {**cfg["validation"], "reference_per_class": min(4, spec["train_per_class"]), "batch_size": 16}
    knn_eval = DINOv3KNNEvaluator(
        knn_ref_ds, knn_val_ds,
        num_classes=num_classes,
        runtime={"workers": 4, "pin_memory": True, "prefetch_factor": 2},
        knn_config=knn_cfg,
        selection_condition="foreground",
        device=device,
        seed_run="pilot:dinov3",
    )

    initialize_rng(f"pilot:{stage_key}", device)
    init_model = make_dinov3_model(cfg, gram=gram)
    if gram and comparison is None and parent_ckpt and parent_ckpt.is_file():
        st = torch.load(parent_ckpt, map_location="cpu", weights_only=True)
        init_model.load_state_dict(st["model"], strict=False)
        init_model.refresh_anchor()
    init_path = stage_dir / "initial.pt"
    init_save_s = _save_timed(init_path, {k: v.detach().cpu() for k, v in init_model.state_dict().items()})
    initial_sha = digest(init_path)
    results["initial_sha256"] = initial_sha
    if comparison is not None:
        results.update(validation=knn_eval.metadata, train_subset_sha256=json_digest([r.instance_id for r in train_rows]),
                       dataset_identity_sha256=comparison["dataset_identity_sha256"],
                       lr_scaling="sqrt_wrt_1024_once", master_seed=42, config_sha256=json_digest(cfg))
    del init_model
    _reset_gpu()

    anchor_size = cfg["gram"]["crop_size"] if gram else None
    grid_g = cfg["crops"]["global_size"] // DINOV3_PATCH_SIZE

    def _run_one(label: str, cond: str, phys_b: int, accum: int, lr: float, eq_epochs: int) -> dict[str, Any]:
        if comparison is not None:
            ledger.begin(f"{stage_key}:{label}")
        initialize_rng(f"pilot:{stage_key}:{cond}", device)
        model = make_dinov3_model(cfg, gram=gram)
        if digest(init_path) != initial_sha:
            raise ValueError("DINOv3 pilot initialization changed")
        model.load_state_dict(torch.load(init_path, map_location="cpu", weights_only=True), strict=True)
        parent_sha = None
        if gram and comparison is not None:
            parent = comparison["ssl_parents"][cond]
            parent_sha = parent["sha256"]
            _load_ssl_parent(model, out_dir / "dinov3_ssl" / parent["file"], parent_sha, cond)
        model.to(device)
        cfg_local = dino_pilot_config(cfg, lr, phys_b, accum)
        lr_info = reference_lr_scaling_info(cfg_local)
        opt = build_dinov3_optimizer(model, cfg_local)
        groups = [{"lr_multiplier": pg["lr_multiplier"], "last_layer": pg["last_layer"]} for pg in opt.param_groups]
        ds = PilotDinoSSLDataset(train_rows, condition=cond, crops_cfg=cfg["crops"], anchor_size=anchor_size, run_tag=f"pilot:{stage_key}")
        updates_per_epoch = len(ds) // (phys_b * accum)
        if not updates_per_epoch:
            raise ValueError("DINOv3 pilot needs at least one full update")
        total_steps = eq_epochs * updates_per_epoch
        t_start = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        hist = []
        diverged = False
        gstep = 0
        for ep in range(1, eq_epochs + 1):
            ds.shared_epoch.set(ep)
            generator = torch.Generator().manual_seed(seed("pilot_dinov3_order", run=stage_key, epoch=ep))
            order = torch.randperm(len(ds), generator=generator)[:updates_per_epoch * phys_b * accum].tolist()
            order_sha = json_digest(order)
            dl = DataLoader(ds, batch_size=phys_b, sampler=order, drop_last=True, **_dl_kwargs(4, 2))
            lr_history = []
            model.train()
            t_ep = time.perf_counter()
            dino_s = ibot_s = koleo_s = gram_s = tot_s = 0.0
            n_micro = 0
            gnorms = []
            seen = 0
            opt.zero_grad(set_to_none=True)
            buf = 0
            for batch in dl:
                gviews = batch["global"].transpose(0, 1).contiguous().to(device, non_blocking=True)
                lviews = batch["local"].transpose(0, 1).contiguous().to(device, non_blocking=True)
                aviews = batch["anchor"].transpose(0, 1).contiguous().to(device, non_blocking=True) if gram else None
                n_g, bs_g = gviews.shape[:2]
                masks = _matched_masks(cfg, stage_key, ep, seen, bs_g, n_g, grid_g).to(device)
                sched = dinov3_schedules(cfg_local, gstep, max(1, total_steps))
                out = model(gviews, lviews, masks, sched["temperature"], anchor_views=aviews)
                loss = out["total"]
                if not torch.isfinite(loss):
                    diverged = True
                    break
                (loss / accum).backward()
                scalars = {name: float(value.detach()) for name, value in out.items()}
                dino_s += scalars.get("dino", 0.0)
                ibot_s += scalars.get("ibot", 0.0)
                koleo_s += scalars.get("koleo", 0.0)
                gram_s += scalars.get("gram", 0.0)
                tot_s += scalars["total"]
                n_micro += 1
                seen += bs_g
                buf += 1
                if buf == accum:
                    if comparison is not None:
                        ledger.check_time()
                    rates = dino_pilot_rates(opt, sched, gstep, cfg_local["optimizer"]["freeze_last_steps"])
                    gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["optimizer"]["gradient_clip"]).item())
                    gnorms.append(gn)
                    if not math.isfinite(gn):
                        diverged = True
                        break
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    model.update_teacher(sched["momentum"])
                    lr_history.append(rates)
                    buf = 0
                    gstep += 1
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            train_s = time.perf_counter() - t_ep
            if diverged:
                break
            tv = time.perf_counter()
            if buf or gstep != ep * updates_per_epoch:
                raise ValueError("DINOv3 pilot update count differs from the matched plan")
            knn = knn_eval.evaluate(model.teacher["backbone"], dtype=None)
            val_s = time.perf_counter() - tv
            alloc, rss = _gpu_peak_and_rss()
            rec = {
                "eq_epoch": ep,
                "order_sha256": order_sha,
                "samples": seen,
                "optimizer_updates": len(lr_history),
                "lr_history": lr_history,
                "physical_batch_size": phys_b,
                "accumulation": accum,
                "total_loss": round(tot_s / max(1, n_micro), 5),
                "dino_loss": round(dino_s / max(1, n_micro), 5),
                "ibot_loss": round(ibot_s / max(1, n_micro), 5),
                "koleo_loss": round(koleo_s / max(1, n_micro), 5),
                "gram_loss": round(gram_s / max(1, n_micro), 5),
                "grad_norm_mean": round(sum(gnorms) / max(1, len(gnorms)), 4),
                "grad_norm_max": round(max(gnorms) if gnorms else 0.0, 4),
                "grad_norms": gnorms,
                "clipped_updates": sum(v > cfg["optimizer"]["gradient_clip"] for v in gnorms),
                "val_knn_bal_acc": round(float(knn["validation_knn_balanced_accuracy"]), 6),
                "collapse_ref": knn["collapse_diagnostics"]["reference"],
                "collapse_val": knn["collapse_diagnostics"]["validation"],
                "train_seconds": round(train_s, 3),
                "val_seconds": round(val_s, 3),
                "images_per_second": round(seen / max(1e-6, train_s), 2),
                "peak_allocated_bytes": alloc,
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0,
                "host_peak_rss_bytes": rss,
            }
            hist.append(rec)
            print(f"[pilot] {stage_key} {label} ep={ep}/{eq_epochs} tot={rec['total_loss']:.4f} koleo={rec['koleo_loss']:.4f} knn={rec['val_knn_bal_acc']:.4f} ips={rec['images_per_second']} t={train_s:.1f}s+v={val_s:.1f}s", flush=True)
        elapsed = time.perf_counter() - t_start
        if comparison is None:
            ledger.record(f"{stage_key}:{label}", elapsed, {"diverged": diverged})
        else:
            ledger.finish(diverged=diverged, optimizer_updates=gstep, parent_sha256=parent_sha)
        ckpt_saved = None
        if not diverged and hist:
            ckpt_saved = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        del model, opt
        _reset_gpu()
        return {"label": label, "condition": cond, "physical_batch_size": phys_b, "accumulation": accum,
                "initial_sha256": initial_sha, "parent_sha256": parent_sha, "optimizer_groups": groups,
                "base_lr": lr, "lr": lr_info["actual_scaled_lr"], "effective_peak_lr": lr_info["actual_scaled_lr"],
                "diverged": diverged, "history": hist, "elapsed_seconds": round(elapsed, 3)}, ckpt_saved

    # 1. Explicit KoLeo stability comparison: physical b=4 (a=8) vs b=16 (a=2) at matched B=32!
    for phys_b, accum in ((16, 2), (4, 8)):
        for cond in DINO_VIEWS:
            r, _ = _run_one(f"koleo_b{phys_b}_{cond}", cond, phys_b, accum, cfg["optimizer"]["lr"], 1)
            results["koleo_ab"][f"b{phys_b}_{cond}"] = r

    # 2. LR multiplier screening at b=16 (a=2, B=32) on matched E1+E4.
    best_knn = -1.0
    best_ckpt: Path | None = None
    for cond in DINO_VIEWS:
        for mult in spec["lr_mults"]:
            r, state = _run_one(f"{cond}:lr_{mult}x", cond, spec["b"], spec["a"], cfg["optimizer"]["lr"] * mult, spec["epochs"])
            results["runs"][f"{cond}:lr_{mult}x"] = r
            if comparison is not None and not gram and state is not None:
                checkpoint = stage_dir / f"{cond}_{mult}x.pt"
                _save_timed(checkpoint, {"model": state, "condition": cond, "stage": stage_key,
                                         "lr_scaling": results["lr_scaling"], "lr_multiplier": mult,
                                         "dataset_identity_sha256": comparison["dataset_identity_sha256"]})
                r["checkpoint"] = {"file": checkpoint.name, "sha256": digest(checkpoint)}
            if cond == "foreground" and state is not None and r["history"] and r["history"][-1]["val_knn_bal_acc"] > best_knn:
                best_knn = r["history"][-1]["val_knn_bal_acc"]
                if comparison is None:
                    best_ckpt = stage_dir / "best.pt"
                    _save_timed(best_ckpt, {"model": state, "lr_multiplier": mult, "val_knn_bal_acc": best_knn})

    scores = {}
    for mult in spec["lr_mults"]:
        vals = []
        ok = True
        for cond in ("original", "foreground"):
            r = results["runs"].get(f"{cond}:lr_{mult}x")
            if not r or r["diverged"] or not r["history"]:
                ok = False
                break
            vals.append(r["history"][-1]["val_knn_bal_acc"])
        if ok and vals:
            scores[mult] = sum(vals) / len(vals)
    if comparison is not None and len(scores) != len(spec["lr_mults"]):
        raise RuntimeError(f"Incomplete or divergent corrected screen for {stage_key}")
    sel_mult = max(scores, key=scores.get) if scores else 1.0
    results["summary"] = {
        "selected_lr_multiplier": sel_mult,
        "selected_lr": spec["ref_lr"] * sel_mult,
        "selected_base_lr": cfg["optimizer"]["lr"] * sel_mult,
        "lr_scaling": "sqrt_wrt_1024_once",
        "lr_selection_knn_scores": {f"{k}x": round(v, 6) for k, v in scores.items()},
        "best_foreground_knn_bal_acc": round(best_knn, 6),
        "best_checkpoint": str(best_ckpt) if best_ckpt else None,
        "initial_checkpoint_save_seconds": round(init_save_s, 3),
    }
    if comparison is not None and not gram:
        results["ssl_parents"] = {view: results["runs"][f"{view}:lr_{sel_mult}x"]["checkpoint"]
                                  for view in DINO_VIEWS}
    write_json(stage_dir / "pilot_results.json", results)
    return results


def _known_pilot_samples(data, metadata):
    """Read only eligible rows from the receipt-bound manifest without repeating image verification."""
    spec = read_json(data)
    assignments = cohort_assignments(data.parent / spec["cohort"])
    bbox = (data.parent / spec["bbox_root"]).resolve()
    rows = {"known_train": [], "known_validation": []}
    for item in manifest_rows(metadata.manifest):
        iid = item["instance_id"]
        partition = assignments.get(iid)
        if partition not in rows:
            continue
        wnid = item["wnid"]
        if wnid not in metadata.classes.partitions[partition]:
            raise ValueError(f"Unexpected {partition} class")
        rows[partition].append(Sample(
            iid, item["source_image_id"], item["source_split"], int(item["box_idx"]), wnid,
            metadata.classes.classes[wnid], partition, rooted(bbox, item["bbox_image_path"]),
            rooted(metadata.foreground_root, item["final_image_path"]), rooted(bbox, item["bbox_annotation_path"]),
            "", item["source_image_sha256"], item["final_image_sha256"], item["source_xml_sha256"],
        ))
    return rows


def _run_comparison(data, metadata, receipt, plan, max_hours):
    prior = historical_usage(HISTORICAL_PILOTS, metadata.identity)
    if not torch.cuda.is_available():
        raise RuntimeError("The corrected comparison requires CUDA")
    with exclusive_writer(PILOT_ROOT / "q8-dinov3-corrected.lock"):
        out = CORRECTED_PILOTS
        out.mkdir(exist_ok=False)
        ledger = ComparisonLedger(out / "budget_ledger.json", prior, max_hours)
        rows = _known_pilot_samples(data, metadata)
        classes = len(metadata.classes.classes)
        summary = {
            "schema": 1, "kind": "osr_corrected_dinov3_comparison",
            "dataset_identity_sha256": json_digest(metadata.identity), "receipt_sha256": digest(receipt),
            "master_seed": 42, "unknown_test_used": False, "production_runs_modified": False,
            "launch_authorized": False, "approved": False, "historical": prior, "plan": plan,
            "gpu": torch.cuda.get_device_name(0), "gpu_total_bytes": torch.cuda.get_device_properties(0).total_memory,
            "stages": {}, "complete": False,
        }
        for key in DINO_STAGES:
            spec = DEFAULT_PILOT_SPECS[key]
            tr = select_balanced_source_grouped_subset(rows["known_train"], partition="known_train",
                                                       per_class=spec["train_per_class"], num_classes=classes)
            va = select_balanced_source_grouped_subset(rows["known_validation"], partition="known_validation",
                                                       per_class=spec["val_per_class"], num_classes=classes)
            if {r.source_id for r in tr} & {r.source_id for r in va}:
                raise ValueError("Pilot training/validation source overlap")
            print(f"[pilot] {key} {len(tr)} train, {len(va)} foreground validation, "
                  f"{ledger.remaining_seconds / 3600:.4f} GPU hours remaining", flush=True)
            gram = key == "dinov3:gram"
            result = _run_dinov3_stage(key, spec, tr, va, classes, out, ledger, torch.device("cuda:0"),
                                        gram=gram, comparison=summary)
            if not gram:
                summary["ssl_parents"] = result["ssl_parents"]
            summary["stages"][key] = {"report_sha256": digest(out / key.replace(":", "_") / "pilot_results.json"),
                                      "summary": result["summary"]}
            summary.update(consumed_gpu_seconds=ledger.consumed_seconds,
                           cumulative_gpu_seconds=round(prior["seconds"] + ledger.consumed_seconds, 3),
                           ledger_sha256=digest(ledger.path), complete=gram, updated_at=_now_iso())
            write_json(out / "pilot_summary.json", summary)
    print(f"[pilot] Corrected comparison complete. {ledger.consumed_seconds:.3f} GPU seconds, "
          f"{summary['cumulative_gpu_seconds']:.3f} cumulative.", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("C:/OSR-Training/study/dataset.json"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--max-gpu-hours", type=float, default=24.0)
    parser.add_argument("--stages", nargs="+", default=list(ALL_STAGE_KEYS), choices=ALL_STAGE_KEYS)
    parser.add_argument("--siglip2-cache-dir", type=Path, default=ROOT / ".cache" / "batch-calibration" / "siglip2-text-cache")
    parser.add_argument("--dry-run-plan", action="store_true")
    parser.add_argument("--dino-comparison", action="store_true", help="Plan or execute the paired corrected SSL/Gram pilots.")
    parser.add_argument("--authorize-pilots", action="store_true",
                        help="Confirm explicit researcher approval for the selected stages and GPU budget.")
    args = parser.parse_args(argv)

    if args.dino_comparison:
        if args.dry_run_plan == args.authorize_pilots:
            parser.error("--dino-comparison requires exactly one of --dry-run-plan or --authorize-pilots")
        if args.output_dir is not None and args.output_dir.resolve() != CORRECTED_PILOTS.resolve():
            parser.error("Corrected pilots use a single ledger and a separate fixed output directory")
        if args.stages not in (list(ALL_STAGE_KEYS), list(DINO_STAGES)):
            parser.error("The corrected comparison requires SSL and Gram only")
        args.stages = list(DINO_STAGES)
    if not args.dry_run_plan and not args.authorize_pilots:
        parser.error("Pilot execution requires researcher approval and --authorize-pilots")
    if not 0 < args.max_gpu_hours <= 24:
        parser.error("--max-gpu-hours must be positive and at most 24")

    if args.dino_comparison:
        receipt_path = args.data.parent / "../v1.3-c0/dataset-receipt.json"
        metadata = verified_study_metadata(args.data, receipt_path)
        classes = len(metadata.classes.classes)
        counts = {k: classes * DEFAULT_PILOT_SPECS[k]["train_per_class"] for k in args.stages}
        plan = dino_comparison_plan(counts, validation_count=classes * DEFAULT_PILOT_SPECS["dinov3:ssl"]["val_per_class"])
        if args.dry_run_plan:
            print(json.dumps(plan, indent=2))
            return 0
        return _run_comparison(args.data, metadata, receipt_path, plan, args.max_gpu_hours)

    args.output_dir = args.output_dir or HISTORICAL_PILOTS
    if args.output_dir.resolve() == CORRECTED_PILOTS.resolve():
        parser.error("The corrected directory is reserved for --dino-comparison")
    print(f"[pilot] Loading verified NVMe cohort from {args.data} ...", flush=True)
    cohort = load_cohort(args.data, paired_options=True)
    num_classes = len(cohort.classes.classes)
    all_rows = list(cohort.samples)
    train_all = [r for r in all_rows if r.partition == "known_train"]
    val_all = [r for r in all_rows if r.partition == "known_validation"]
    print(f"[pilot] Loaded known_train={len(train_all)} known_validation={len(val_all)} classes={num_classes}", flush=True)

    if args.dry_run_plan:
        plan = {}
        for sk in args.stages:
            sp = DEFAULT_PILOT_SPECS[sk]
            tr = select_balanced_source_grouped_subset(train_all, partition="known_train", per_class=sp["train_per_class"], num_classes=num_classes)
            va = select_balanced_source_grouped_subset(val_all, partition="known_validation", per_class=sp["val_per_class"], num_classes=num_classes)
            overlap = {r.source_id for r in tr} & {r.source_id for r in va}
            assert not overlap, f"Source overlap in {sk}!"
            plan[sk] = {"train_samples": len(tr), "val_samples": len(va), "train_pct": round(100.0 * len(tr) / len(train_all), 2), "source_overlap": len(overlap), "spec": sp}
        print(json.dumps({"dry_run": True, "max_gpu_hours": args.max_gpu_hours, "stages": plan}, indent=2))
        return 0

    if any(k in args.stages for k in ("dinov3:ssl", "dinov3:gram")) and (
            args.output_dir / "pilot_summary.json").exists():
        previous = read_json(args.output_dir / "pilot_summary.json")
        if any(v.get("lr_scaling") != "sqrt_wrt_1024_once" for k, v in previous["stages"].items()
               if k in ("dinov3:ssl", "dinov3:gram")):
            raise ValueError("Use a fresh output directory for corrected DINOv3 pilots")
    out_dir = _guard_output_dir(args.output_dir)
    ledger = BudgetLedger(out_dir / "budget_ledger.json", max_hours=args.max_gpu_hours)
    device = torch.device("cuda:0")
    summary_path = out_dir / "pilot_summary.json"
    all_results: dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {
        "schema": 1,
        "kind": "osr_q8_bounded_pilot_summary",
        "authorized_max_gpu_hours": float(args.max_gpu_hours),
        "dataset_identity_sha256": json_digest(cohort.identity),
        "production_runs_modified": False,
        "unknown_test_used": False,
        "stages": {},
    }

    for sk in args.stages:
        sp = DEFAULT_PILOT_SPECS[sk]
        print(f"\n========== PILOT STAGE: {sk} (remaining={ledger.remaining_seconds/3600:.2f}h) ==========", flush=True)
        tr = select_balanced_source_grouped_subset(train_all, partition="known_train", per_class=sp["train_per_class"], num_classes=num_classes)
        va = select_balanced_source_grouped_subset(val_all, partition="known_validation", per_class=sp["val_per_class"], num_classes=num_classes)
        assert not ({r.source_id for r in tr} & {r.source_id for r in va}), "Train/val source overlap!"

        if sk == "resnet50:train":
            res = _run_classification_stage(
                sk, sp, tr, va, num_classes, out_dir, ledger, device,
                build_fn=lambda: build_resnet50(num_classes),
                optimizer_kind="sgd", weight_decay=1e-4, precision_mode="auto",
                full_val_rows=val_all,
            )
        elif sk == "vit:supcon_stage1":
            res = _run_vit_supcon_stage(sp, tr, va, out_dir, ledger, device)
        elif sk == "vit:linear_probe":
            p_ckpt = out_dir / "vit_supcon_stage1" / "best.pt"
            def _build_vit_probe():
                s1 = build_stage1_model(projection_hidden_dim=768, projection_dim=128, gradient_checkpointing=False)
                if p_ckpt.is_file():
                    s1.encoder.load_state_dict(torch.load(p_ckpt, map_location="cpu", weights_only=True)["encoder"], strict=True)
                probe = build_stage2_probe(s1.encoder, num_classes)
                for p in probe.encoder.parameters():
                    p.requires_grad_(False)
                return probe
            res = _run_classification_stage(sk, sp, tr, va, num_classes, out_dir, ledger, device, build_fn=_build_vit_probe, weight_decay=0.0, precision_mode="bf16")
        elif sk == "hiera:mae_pretrain":
            res = _run_hiera_mae_stage(sp, tr, va, out_dir, ledger, device)
        elif sk == "hiera:finetune":
            p_ckpt = out_dir / "hiera_mae_pretrain" / "best.pt"
            def _build_hiera_ft():
                if p_ckpt.is_file():
                    st = torch.load(p_ckpt, map_location="cpu", weights_only=True)
                    clf, _ = transfer_encoder_to_classifier(st["encoder"], num_classes, encoder_norm_state=st.get("encoder_norm"), transfer_encoder_norm=True)
                    return clf
                mae = build_hiera_mae()
                clf, _ = transfer_encoder_to_classifier(mae.encoder_state_dict(), num_classes, transfer_encoder_norm=False)
                return clf
            res = _run_classification_stage(sk, sp, tr, va, num_classes, out_dir, ledger, device, build_fn=_build_hiera_ft, weight_decay=0.05, precision_mode="bf16")
        elif sk == "convnextv2:fcmae_pretrain":
            res = _run_convnextv2_fcmae_stage(sp, tr, va, num_classes, out_dir, ledger, device)
        elif sk == "convnextv2:finetune":
            cfg_cnx = load_convnextv2_config(ROOT / "configs" / "recipes" / "convnextv2_pilot.json")
            p_ckpt = out_dir / "convnextv2_fcmae_pretrain" / "best.pt"
            def _build_cnx_ft():
                clf = build_convnextv2_model(cfg_cnx, num_classes, "finetune")
                if p_ckpt.is_file():
                    st = torch.load(p_ckpt, map_location="cpu", weights_only=True)["model"]
                    transfer_encoder(clf, st)
                return clf
            res = _run_classification_stage(sk, sp, tr, va, num_classes, out_dir, ledger, device, build_fn=_build_cnx_ft, weight_decay=0.05, precision_mode="bf16")
        elif sk == "siglip2:finetune":
            cfg_sig = load_siglip2_config(ROOT / "configs" / "siglip2.json")
            assets = Pretrained(cfg_sig, download=False)
            mapping = read_json(cohort.manifest.parent / "class_mapping.json")
            prompts = prompt_rows(cohort.classes.classes, mapping, cfg_sig["prompt_template"])
            meta = assets.cache_metadata(prompts, cohort.identity["class_split"])
            emb, _ = text_cache(args.siglip2_cache_dir, meta, lambda: assets.encode(assets.load(), prompts))
            native_state = {k: v.detach().cpu() for k, v in assets.classifier(emb, assets.load()).state_dict().items()}
            def _build_sig():
                m = assets.classifier(emb)
                m.load_state_dict(native_state, strict=True)
                return m
            res = _run_classification_stage(
                sk, sp, tr, va, num_classes, out_dir, ledger, device,
                build_fn=_build_sig, mean=SIGLIP_MEAN, std=SIGLIP_STD, resample="bilinear",
                precision_mode="auto", weight_decay=0.01,
                loss_fn=lambda logits, y: class_aware_loss(logits, y)[0],
            )
        elif sk == "dinov3:ssl":
            res = _run_dinov3_stage(sk, sp, tr, va, num_classes, out_dir, ledger, device, gram=False)
        elif sk == "dinov3:gram":
            res = _run_dinov3_stage(sk, sp, tr, va, num_classes, out_dir, ledger, device, gram=True, parent_ckpt=out_dir / "dinov3_ssl" / "best.pt")
        elif sk == "dinov3:linear_probe":
            cfg_d = load_dinov3_config(ROOT / "configs" / "dinov3.json")
            p_ckpt = out_dir / "dinov3_gram" / "best.pt"
            def _build_dino_lp():
                bb = build_dinov3(**cfg_d["model"])
                if p_ckpt.is_file():
                    st = torch.load(p_ckpt, map_location="cpu", weights_only=True)["model"]
                    prefix = "teacher.backbone."
                    bb.load_state_dict({k[len(prefix):]: v for k, v in st.items() if k.startswith(prefix)}, strict=True)
                bb.requires_grad_(False).eval()
                return DinoLinearClassifier(bb, num_classes)
            res = _run_classification_stage(sk, sp, tr, va, num_classes, out_dir, ledger, device, build_fn=_build_dino_lp, weight_decay=0.0, precision_mode="fp32")
        else:
            raise ValueError(f"Unsupported stage {sk}")

        all_results["stages"][sk] = res.get("summary")
        all_results["consumed_gpu_hours"] = round(ledger.consumed_seconds / 3600.0, 4)
        all_results["updated_at"] = _now_iso()
        write_json(summary_path, all_results)

    print(f"\n[pilot] ALL REQUESTED STAGES COMPLETE. Consumed={ledger.consumed_seconds/3600:.4f}h / {args.max_gpu_hours:.2f}h", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
