"""Focused CPU unit tests for shared optimization policy, recipes, and pilot guards."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import unittest

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
for path in (str(SRC), str(SCRIPTS)):
    if path not in sys.path:
        sys.path.insert(0, path)

from convnextv2.trainer import learning_rate_multiplier as cnx_lr_multiplier
from dinov3.config import load_config as load_dinov3_config
from dinov3.trainer import reference_lr_scaling_info, schedules as dinov3_schedules
from optimization import (
    ADAMW_PROGRESSIVE_POLICY,
    MALLADI_2022_CAVEAT,
    PILOT_OPTIMIZATION_RECIPES,
    RESNET_PROGRESSIVE_POLICY,
    OptimizationStepTracker,
    ProgressiveAdamWScheduler,
    accumulate_and_step,
    build_exposure_progressive_schedule,
    build_pilot_lr_sweep,
    build_pilot_matrix,
    export_policy_table,
    scale_batch_lr,
    validate_adamw_progressive_schedule,
    validate_pilot_plan,
    validate_pilot_record,
    verify_shared_condition_parity,
    warmup_cosine_lr,
    warmup_cosine_lr_multiplier,
)
from optimization_policy import validate_all_configs


class _MockGradScaler:
    """Deterministic CPU mock mimicking AMP GradScaler overflow vs success."""

    def __init__(self, *, overflow_first: int = 0, init_scale: float = 1024.0):
        self._scale = float(init_scale)
        self._overflow_remaining = overflow_first
        self.step_calls = 0

    def is_enabled(self) -> bool:
        return True

    def get_scale(self) -> float:
        return self._scale

    def unscale_(self, optimizer) -> None:
        return None

    def step(self, optimizer) -> None:
        self.step_calls += 1
        if self._overflow_remaining > 0:
            self._overflow_remaining -= 1
            return
        optimizer.step()

    def update(self, new_scale: float | None = None) -> None:
        if new_scale is not None:
            self._scale = float(new_scale)
        elif self.step_calls > 0 and self._overflow_remaining >= 0:
            pass


class _OverflowThenPassScaler(_MockGradScaler):
    def __init__(self, overflow_on_step: set[int], init_scale: float = 1024.0):
        super().__init__(init_scale=init_scale)
        self._overflow_on_step = set(overflow_on_step)
        self._last_overflow = False

    def step(self, optimizer) -> None:
        self.step_calls += 1
        if self.step_calls in self._overflow_on_step:
            self._last_overflow = True
            return
        self._last_overflow = False
        optimizer.step()

    def update(self, new_scale: float | None = None) -> None:
        if new_scale is not None:
            self._scale = float(new_scale)
            self._last_overflow = False
        elif self._last_overflow:
            self._scale *= 0.5
            self._last_overflow = False


class OptimizationPolicyTests(unittest.TestCase):
    def test_all_twelve_recipes_and_configs_validate(self):
        self.assertEqual(len(PILOT_OPTIMIZATION_RECIPES), 12)
        summary = validate_all_configs()
        self.assertTrue(summary["valid"])
        self.assertEqual(summary["recipe_count"], 12)
        self.assertEqual(summary["resnet50_adaptive_policy"], RESNET_PROGRESSIVE_POLICY)
        self.assertFalse(summary["dinov3_scaling"]["progressive_batch_enabled"])
        self.assertAlmostEqual(
            summary["dinov3_scaling"]["actual_scaled_lr"],
            0.001 * math.sqrt(32.0 / 1024.0),
            places=12,
        )
        # Check JSON matches Python source exactly.
        disk = json.loads((ROOT / "configs/optimization_policies.json").read_text(encoding="utf-8"))
        self.assertEqual(disk, export_policy_table())
        self.assertIn("Malladi et al.", disk["adamw_progressive_experimental_policy"]["caveat"])
        self.assertEqual(disk["adamw_progressive_experimental_policy"]["caveat"], MALLADI_2022_CAVEAT)

    def test_exact_prompt_recipe_values(self):
        expected = {
            "vit_supervised": (128, 2.5e-4, 0.05, "adamw", [0.9, 0.999], 0.05, 0.01),
            "vit_supcon_stage1": (128, 2.5e-4, 0.05, "adamw", [0.9, 0.999], 0.10, 0.01),
            "vit_supcon_linear_probe": (128, 1.0e-3, 0.0, "adamw", [0.9, 0.999], 0.05, 0.01),
            "hiera_supervised": (128, 2.5e-4, 0.05, "adamw", [0.9, 0.999], 0.05, 0.01),
            "hiera_mae": (128, 7.5e-5, 0.05, "adamw", [0.9, 0.95], 0.05, 0.01),
            "hiera_finetune": (128, 2.5e-4, 0.05, "adamw", [0.9, 0.999], 0.05, 0.01),
            "dinov3_linear_probe": (16, 1.0e-3, 0.0, "adamw", [0.9, 0.999], 0.0, 0.0),
            "convnextv2_fcmae": (128, 7.5e-5, 0.05, "adamw", [0.9, 0.95], 0.05, 0.01),
            "convnextv2_finetune": (128, 2.5e-4, 0.05, "adamw", [0.9, 0.999], 0.05, 0.01),
            "siglip2_finetune": (32, 1.0e-5, 0.01, "adamw", [0.9, 0.999], 0.10, 0.10),
            "resnet50": (256, 0.1, 0.0001, "sgd", None, 5.0 / 90.0, 0.0),
        }
        for key, (bs, lr, wd, opt, betas, wfrac, min_ratio) in expected.items():
            rec = PILOT_OPTIMIZATION_RECIPES[key]
            self.assertEqual(rec["reference_batch_size"], bs, key)
            self.assertAlmostEqual(rec["peak_lr"], lr, places=12, msg=key)
            self.assertEqual(rec["weight_decay"], wd, key)
            self.assertEqual(rec["optimizer"], opt, key)
            self.assertEqual(rec["betas"], betas, key)
            self.assertAlmostEqual(rec["warmup_fraction"], wfrac, places=12, msg=key)
            self.assertAlmostEqual(rec["min_lr_ratio"], min_ratio, places=12, msg=key)

        dino = PILOT_OPTIMIZATION_RECIPES["dinov3_ssl_gram"]
        self.assertEqual(dino["reference_batch_size"], 32)
        self.assertEqual(dino["weight_decay"], "scheduled")
        self.assertEqual(dino["progressive_batch_policy"], "disabled_pending_stage_dependencies")
        self.assertEqual(PILOT_OPTIMIZATION_RECIPES["siglip2_finetune"]["progressive_batch_policy"], "fixed_batch_recommended_initial")
        self.assertFalse(PILOT_OPTIMIZATION_RECIPES["vit_supcon_stage1"]["physical_contrastive_batch"]["exposures"] == 128)
        self.assertEqual(PILOT_OPTIMIZATION_RECIPES["vit_supcon_stage1"]["physical_contrastive_batch"]["similarity_matrix"], "64x64")

    def test_legacy_scheduler_endpoint_parity(self):
        # Match ConvNeXt V2 / Standard ViT / SigLIP 2 endpoints exactly.
        opts = {"steps": 100, "warmup_steps": 10, "lr": 2.5e-4, "min_lr": 2.5e-6}
        for step in (0, 4, 9, 10, 50, 99):
            self.assertAlmostEqual(
                cnx_lr_multiplier(step, opts),
                warmup_cosine_lr_multiplier(step, 100, warmup_updates=10, min_lr_ratio=0.01, endpoint_mode="inclusive_minus_one"),
                places=15,
            )
        self.assertAlmostEqual(warmup_cosine_lr(9, 100, peak_lr=2.5e-4, min_lr=2.5e-6, warmup_updates=10), 2.5e-4, places=15)
        self.assertAlmostEqual(warmup_cosine_lr(99, 100, peak_lr=2.5e-4, min_lr=2.5e-6, warmup_updates=10), 2.5e-6, places=15)
        # Single post-warmup update edge case.
        self.assertEqual(warmup_cosine_lr_multiplier(1, 2, warmup_updates=1, min_lr_ratio=0.01), 1.0)

        # Match DINOv3 schedules exactly.
        cfg = load_dinov3_config(ROOT / "configs/dinov3.json")
        scaling = math.sqrt(32.0 / 1024.0)
        for step in (0, 50, 99, 100, 500, 999):
            dino_lr = dinov3_schedules(cfg, step, 1000)["lr"]
            shared_lr = warmup_cosine_lr(
                step,
                1000,
                peak_lr=cfg["optimizer"]["lr"],
                min_lr=cfg["optimizer"]["min_lr"],
                warmup_updates=cfg["optimizer"]["warmup_steps"],
                endpoint_mode="dinov3_step",
            ) * scaling
            self.assertAlmostEqual(dino_lr, shared_lr, places=15)
        info = reference_lr_scaling_info(cfg)
        self.assertFalse(info["progressive_batch_enabled"])
        self.assertIn("ema_teacher_momentum", info["preserved_schedules"])
        self.assertIn("prototype_last_layer_freeze", info["preserved_schedules"])

    def test_scale_batch_lr_and_double_scaling_guard(self):
        self.assertAlmostEqual(scale_batch_lr(2.5e-4, 256, 128, "sqrt"), 2.5e-4 * math.sqrt(2.0), places=15)
        self.assertAlmostEqual(scale_batch_lr(2.5e-4, 512, 128, "sqrt"), 5.0e-4, places=15)
        self.assertAlmostEqual(scale_batch_lr(2.5e-4, 512, 128, "sqrt", lr_cap=3.5e-4), 3.5e-4, places=15)
        with self.assertRaises(ValueError):
            scale_batch_lr(2.5e-4, 256, 128, "sqrt", already_scaled=True)
        with self.assertRaises(ValueError):
            scale_batch_lr(2.5e-4, 32, 1024, "sqrt_wrt_1024", already_scaled=True)

    def test_progressive_adamw_schedule_transitions_state_and_bounds(self):
        schedule = build_exposure_progressive_schedule(
            12800,
            reference_effective_batch=128,
            physical_micro_batch=32,
            lr_scaling_rule="sqrt",
            max_lr_cap=3.5e-4,
            max_transition_lr_ratio=1.2,
            transition_ramp_updates=2,
        )
        validate_adamw_progressive_schedule(schedule)
        self.assertEqual(schedule["policy"], ADAMW_PROGRESSIVE_POLICY)
        self.assertEqual([p["effective_batch_size"] for p in schedule["phases"]], [128, 256, 512])
        self.assertEqual([p["accumulation"] for p in schedule["phases"]], [4, 8, 16])
        self.assertEqual([p["planned_exposures"] for p in schedule["phases"]], [7680, 2560, 2560])
        self.assertFalse(schedule["mutates_adamw_betas_or_eps"])

        model = nn.Linear(4, 2)
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-4, betas=(0.9, 0.999), eps=1e-8)
        with self.assertRaises(ValueError):
            ProgressiveAdamWScheduler(opt, schedule, peak_lr=2.5e-4, min_lr=2.5e-6, warmup_exposures=640, pre_scaled_lr=True)

        sched = ProgressiveAdamWScheduler(opt, schedule, peak_lr=2.5e-4, min_lr=2.5e-6, warmup_exposures=640)
        # Seed AdamW state moments before transition and verify preservation across transition.
        x = torch.randn(3, 4)
        loss = model(x).sum()
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        param_key = next(iter(opt.state.keys()))
        exp_avg_before = opt.state[param_key]["exp_avg"].clone()
        betas_before = opt.param_groups[0]["betas"]
        eps_before = opt.param_groups[0]["eps"]

        # Advance cleanly through phase 1 into phase 2 transition.
        prev_lr = None
        seen_phases = set()
        while sched.exposures_consumed < schedule["total_exposures"]:
            phase = sched.current_phase()
            info = sched.apply_current_lr()
            if prev_lr is not None and phase["phase_index"] != 1:
                self.assertLessEqual(info["applied_lr"], prev_lr * 1.2 + 1e-12)
            self.assertLessEqual(info["applied_lr"], 3.5e-4 + 1e-12)
            out = sched.step(min(phase["effective_batch_size"], schedule["total_exposures"] - sched.exposures_consumed), succeeded=True)
            self.assertTrue(out["advanced"])
            seen_phases.add(out["phase_index"])
            prev_lr = info["applied_lr"]

        self.assertEqual(seen_phases, {1, 2, 3})
        self.assertEqual(opt.param_groups[0]["betas"], betas_before)
        self.assertEqual(opt.param_groups[0]["eps"], eps_before)
        self.assertTrue(torch.equal(opt.state[param_key]["exp_avg"], exp_avg_before))

        # Check state_dict / load_state_dict roundtrip.
        snap = sched.state_dict()
        sched2 = ProgressiveAdamWScheduler(opt, schedule, peak_lr=2.5e-4, min_lr=2.5e-6, warmup_exposures=640)
        sched2.load_state_dict(snap)
        self.assertEqual(sched2.state_dict(), snap)

        # Verify failed update does NOT advance schedule state.
        before_skip = sched2.state_dict()
        skip_out = sched2.step(128, succeeded=False)
        self.assertFalse(skip_out["advanced"])
        self.assertEqual(sched2.successful_updates, before_skip["successful_updates"])
        self.assertEqual(sched2.exposures_consumed, before_skip["exposures_consumed"])
        self.assertEqual(sched2.skipped_updates, before_skip["skipped_updates"] + 1)

        # Verify mutating betas/eps fails closed.
        opt.param_groups[0]["eps"] = 1e-7
        with self.assertRaises(RuntimeError):
            sched2.apply_current_lr()

    def test_accumulate_and_step_gates_scheduler_on_success(self):
        model = nn.Linear(4, 2)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        scaler = _OverflowThenPassScaler(overflow_on_step={1})
        events = []

        # Attempt 1: AMP overflow skips optimizer and scheduler step.
        loss1 = model(torch.randn(2, 4)).sum()
        loss1.backward()
        r1 = accumulate_and_step(model.parameters(), opt, denominator=2.0, gradient_clip=1.0, scaler=scaler, on_success=lambda: events.append("step"))
        self.assertFalse(r1["did_step"])
        self.assertEqual(events, [])
        self.assertEqual(scaler.get_scale(), 512.0)

        # Attempt 2: succeeds and invokes on_success exactly once.
        loss2 = model(torch.randn(2, 4)).sum()
        loss2.backward()
        r2 = accumulate_and_step(model.parameters(), opt, denominator=2.0, gradient_clip=1.0, scaler=scaler, on_success=lambda: events.append("step"))
        self.assertTrue(r2["did_step"])
        self.assertEqual(events, ["step"])

    def test_pilot_guards_sweep_and_telemetry(self):
        sweep = build_pilot_lr_sweep("hiera_mae")
        self.assertEqual([c["multiplier"] for c in sweep], [0.5, 1.0, 2.0])
        self.assertAlmostEqual(sweep[0]["peak_lr"], 3.75e-5, places=12)
        self.assertAlmostEqual(sweep[1]["peak_lr"], 7.5e-5, places=12)
        self.assertAlmostEqual(sweep[2]["peak_lr"], 1.5e-4, places=12)
        self.assertAlmostEqual(sweep[1]["min_lr"], 7.5e-7, places=12)

        # Shared condition parity fails closed on divergence.
        verify_shared_condition_parity(sweep[1], dict(sweep[1]))
        bad = dict(sweep[1], peak_lr=9.9e-5)
        with self.assertRaises(ValueError):
            verify_shared_condition_parity(sweep[1], bad)

        # DINOv3 SSL/Gram and SigLIP 2 refuse progressive comparison.
        with self.assertRaises(ValueError):
            build_pilot_matrix("dinov3_ssl_gram", compare_progressive=True)
        with self.assertRaises(ValueError):
            build_pilot_matrix("siglip2_finetune", compare_progressive=True)

        plan = build_pilot_matrix("vit_supervised", sample_exposure_budget=12800)
        # Blocked until dataset extraction & verification complete.
        with self.assertRaises(PermissionError):
            validate_pilot_plan(plan, dataset_extraction_verified=False)
        res = validate_pilot_plan(plan, dataset_extraction_verified=True)
        self.assertTrue(res["plan_valid"])
        self.assertEqual(res["paired_configurations"], 6)
        self.assertEqual(res["total_runs"], 12)

        # Reject unknown_test in selection partition.
        bad_plan = json.loads(json.dumps(plan))
        bad_plan["runs"][0]["selection_partition"] = "unknown_test"
        with self.assertRaises(ValueError):
            validate_pilot_plan(bad_plan, dataset_extraction_verified=True)

        # Reject loss-only selection for pretraining / contrastive stages.
        tracker = OptimizationStepTracker(validation_target=0.5, higher_is_better=True)
        tracker.record_update(exposures=128, lr=2.5e-4, succeeded=True, grad_norm=0.8, train_loss=1.2)
        tracker.record_validation(val_metric=0.55, val_loss=1.0, elapsed_seconds=4.2)
        summary = tracker.summary()
        self.assertEqual(summary["successful_optimizer_updates"], 1)
        self.assertEqual(summary["time_to_target_seconds"], 4.2)

        bad_rec = {
            "stage_key": "hiera_mae",
            "selection_partition": "known_validation",
            "wall_clock_seconds": 10.0,
            "samples_per_second": 100.0,
            "successful_optimizer_updates": 5,
            "train_loss": 0.4,
            "val_loss": 0.5,
            "gradient_norms": [0.5],
            "lr_trajectory": [7.5e-5],
            "gpu_vram_bytes": None,
            "host_ram_bytes": 1024,
            "quality_metric": 0.5,
            "quality_metric_name": "mae_loss",
            "time_to_target_seconds": 8.0,
        }
        with self.assertRaises(ValueError):
            validate_pilot_record(bad_rec)
        good_rec = dict(bad_rec, quality_metric_name="linear_probe_known_val_top1")
        self.assertTrue(validate_pilot_record(good_rec)["record_valid"])


if __name__ == "__main__":
    unittest.main()
