"""Focused verification for adaptive progressive batch-size scheduling in ResNet-50."""

import copy
import io
import json
import math
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from convnextv2.trainer import learning_rate_multiplier, optimizer_update
from experiments.atlas import Atlas, build_atlases
from experiments.sampler import BucketBatchSampler
from resnet50.buckets import (
    fit_candidates, load_bank, select_candidate, update_groups, validate_bank_training_budget,
)
from resnet50.cli import main as resnet_main
from resnet50.config import ADAPTIVE_DEFAULT, DEFAULT, DYNAMIC_PROFILES, load_config
from resnet50.data import fit_rows
from resnet50.schedule import (
    LR_SCALING_POLICY, SCHEDULE_POLICY, SCHEDULE_VERSION,
    adaptive_lr_values, advance_scheduler_state, build_adaptive_plan,
    initial_scheduler_state, phase_for_epoch, transition_epochs, validate_batch_schedule,
)
from resnet50.trainer import (
    ADAPTIVE_CHECKPOINT_FORMAT, CHECKPOINT_FORMAT, checkpoint_format_for, fit, load_best, tail_batchnorm,
)
from standard_vit.repro import digest, json_digest, write_json


KNOWN = ("n00000001", "n00000002")
CLASSES = (*KNOWN, "n00000003")


def _tiny_schedule(phys=2, *, epochs=4):
    return {
        "policy": SCHEDULE_POLICY,
        "version": SCHEDULE_VERSION,
        "reference_batch_size": phys,
        "max_effective_batch_size": phys * 4,
        "lr_scaling_policy": LR_SCALING_POLICY,
        "phases": [
            {"start_epoch": 1, "end_epoch": 1, "physical_batch_size": phys,
             "accumulation": 1, "effective_batch_size": phys},
            {"start_epoch": 2, "end_epoch": 2, "physical_batch_size": phys,
             "accumulation": 1, "effective_batch_size": phys},
            {"start_epoch": 3, "end_epoch": 3, "physical_batch_size": phys,
             "accumulation": 2, "effective_batch_size": phys * 2},
            {"start_epoch": 4, "end_epoch": epochs, "physical_batch_size": phys,
             "accumulation": 4, "effective_batch_size": phys * 4},
        ],
    }


def _tiny_adaptive_config(*, phys=2, epochs=4, warmup_epochs=1, dynamic=True):
    cfg = load_config(DEFAULT)
    cfg["runtime"].update(micro_batch_size=phys, accumulation=1, precision="fp32")
    cfg["training"].update(
        epochs=epochs, warmup_epochs=warmup_epochs, reference_lr=0.1,
        reference_batch_size=phys, scale_lr=False, momentum=0.9, weight_decay=0.0001,
    )
    cfg["batch_schedule"] = _tiny_schedule(phys=phys, epochs=epochs)
    if dynamic:
        cfg["dynamic"] = {"version": 2, "bucket_bank_sha256": "1" * 64, "noise_atlas_sha256": "2" * 64}
    return cfg


class _Inputs:
    def __init__(self, partition, shapes, seed_run="resnet50-dynamic-v2:adaptive-fixture"):
        self.rows = [SimpleNamespace(partition=partition, label=i % 2) for i in range(len(shapes))]
        self.shapes = shapes
        self.partition = partition
        self.seed_run = seed_run
        self.epoch = 0

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        # Distinct deterministic tensors per sample so ordering, batching, and scaling matter.
        value = torch.arange(1, 3, dtype=torch.float32).view(2, 1, 1) * (index + 1) / len(self.rows)
        return {"image": value.expand(2, *self.shapes[index]).clone(), "label": row.label}

    def batch_sampler(self, size):
        return BucketBatchSampler(
            self.shapes, size, epoch=self.epoch, run_id=self.seed_run,
            training=self.partition == "known_train",
        )


def _tiny_init(*_):
    torch.manual_seed(42)
    model = torch.nn.Sequential(
        torch.nn.BatchNorm2d(2),
        torch.nn.AdaptiveAvgPool2d(1),
        torch.nn.Flatten(),
        torch.nn.Linear(2, 2),
    )
    return model, "tiny-adaptive-init"


def _load_latest(root):
    pointer = json.loads((root / "latest.json").read_text(encoding="utf-8"))
    return torch.load(root / f"state-{pointer['slot']}.pt", map_location="cpu", weights_only=True)


class ResNet50AdaptiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_approved_adaptive_config_and_schedule_validation(self):
        fixed = load_config(DEFAULT)
        adaptive = load_config(ADAPTIVE_DEFAULT)
        self.assertNotIn("batch_schedule", fixed)
        self.assertTrue(fixed["training"]["scale_lr"])
        self.assertEqual(checkpoint_format_for(fixed), CHECKPOINT_FORMAT)
        self.assertEqual(checkpoint_format_for(adaptive), ADAPTIVE_CHECKPOINT_FORMAT)
        self.assertNotEqual(json_digest(fixed), json_digest(adaptive))
        self.assertFalse(adaptive["training"]["scale_lr"])
        self.assertEqual(list(DYNAMIC_PROFILES), [f"RESNET-E{n}-v2" for n in range(1, 6)])

        sched = adaptive["batch_schedule"]
        self.assertEqual(sched["policy"], "adaptive_progressive_cosine_v1")
        self.assertEqual(sched["max_effective_batch_size"], 1024)
        self.assertEqual(sched["reference_batch_size"], 256)
        self.assertEqual(transition_epochs(sched), [49, 63])
        self.assertEqual(
            [(phase_for_epoch(sched, e)[1]["effective_batch_size"],
              phase_for_epoch(sched, e)[1]["accumulation"],
              phase_for_epoch(sched, e)[1]["physical_batch_size"])
             for e in (0, 4, 5, 47, 48, 61, 62, 89)],
            [(256, 8, 32), (256, 8, 32), (256, 8, 32), (256, 8, 32),
             (512, 16, 32), (512, 16, 32), (1024, 32, 32), (1024, 32, 32)],
        )

        # Reject double-scaling and malformed schedules cleanly.
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"

            def expect_error(mutator, pattern):
                bad = copy.deepcopy(adaptive)
                mutator(bad)
                path.write_text(json.dumps(bad), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, pattern):
                    load_config(path)

            expect_error(lambda c: c["training"].update(scale_lr=True), "double scaling")
            expect_error(lambda c: c["batch_schedule"]["phases"][2].update(start_epoch=50), "start at epoch 49")
            expect_error(lambda c: c["batch_schedule"]["phases"][2].update(effective_batch_size=500), "!=")
            expect_error(lambda c: c["batch_schedule"]["phases"][2].update(physical_batch_size=64), "micro_batch_size")
            expect_error(lambda c: c["batch_schedule"]["phases"][3].update(accumulation=8, effective_batch_size=256),
                         "non-decreasing")
            expect_error(lambda c: c["batch_schedule"].update(max_effective_batch_size=512), "exceeds")
            expect_error(lambda c: c["batch_schedule"].update(reference_batch_size=128), "reference_batch_size")
            expect_error(lambda c: c["runtime"].update(accumulation=4), "runtime.accumulation")
            expect_error(lambda c: c["batch_schedule"]["phases"][3].update(end_epoch=89), "1..90")

    def test_optimizer_budget_and_cosine_lr_compensation_and_endpoints(self):
        adaptive = load_config(ADAPTIVE_DEFAULT)
        sched = adaptive["batch_schedule"]
        n = 592_214
        plan = build_adaptive_plan(
            n, sched, epochs=90, warmup_epochs=5, reference_lr=0.1, dynamic=True
        )
        self.assertEqual(plan["reference_updates_per_epoch"], 2314)
        self.assertEqual(plan["reference_total_updates"], 90 * 2314)
        self.assertEqual(plan["planned_total_updates"], 48 * 2314 + 14 * 1157 + 28 * 579)
        self.assertEqual(plan["planned_total_updates"], 143_482)
        self.assertEqual(plan["planned_sample_exposures"], 90 * n)
        self.assertEqual(plan["transition_epochs"], [49, 63])
        self.assertAlmostEqual(plan["theoretical_update_reduction"], 64_778 / 208_260, places=12)
        self.assertEqual(plan["epochs"][47]["last_group_size"], 86)
        self.assertEqual(plan["epochs"][48]["last_group_size"], 342)
        self.assertEqual(plan["epochs"][62]["last_group_size"], 342)

        ref_sched = {
            "epochs": 90, "warmup_epochs": 5, "updates_per_epoch": 2314,
            "steps": 90 * 2314, "warmup_steps": 5 * 2314,
            "min_lr": 0.0, "lr": 0.1, "reference_batch_size": 256,
        }
        # First warmup update, end of warmup, first decay update, epoch 48->49, 62->63, final update.
        s0, ref0, act0 = adaptive_lr_values(plan["epochs"][0], ref_sched, 0, learning_rate_multiplier)
        self.assertEqual(s0, 0.0)
        self.assertAlmostEqual(ref0, 0.1 / (5 * 2314), places=15)
        self.assertAlmostEqual(act0, ref0, places=15)

        sw, refw, actw = adaptive_lr_values(plan["epochs"][4], ref_sched, 2313 * 256, learning_rate_multiplier)
        self.assertEqual(sw, 5 * 2314 - 1)
        self.assertAlmostEqual(refw, 0.1, places=15)
        self.assertAlmostEqual(actw, 0.1, places=15)

        sd, refd, actd = adaptive_lr_values(plan["epochs"][5], ref_sched, 0, learning_rate_multiplier)
        self.assertEqual(sd, 5 * 2314)
        self.assertAlmostEqual(refd, 0.1, places=15)
        self.assertAlmostEqual(actd, 0.1, places=15)

        s48, ref48, act48 = adaptive_lr_values(plan["epochs"][47], ref_sched, 2313 * 256, learning_rate_multiplier)
        s49, ref49, act49 = adaptive_lr_values(plan["epochs"][48], ref_sched, 0, learning_rate_multiplier)
        self.assertEqual((s48, s49), (48 * 2314 - 1, 48 * 2314))
        self.assertAlmostEqual(act48 / 256, ref48 / 256, places=15)
        self.assertAlmostEqual(act49, 2.0 * ref49, places=15)
        self.assertAlmostEqual(act49 / 512, ref49 / 256, places=15)
        self.assertLess(act49, 0.1)

        s63, ref63, act63 = adaptive_lr_values(plan["epochs"][62], ref_sched, 0, learning_rate_multiplier)
        self.assertEqual(s63, 62 * 2314)
        self.assertAlmostEqual(act63, 4.0 * ref63, places=15)
        self.assertAlmostEqual(act63 / 1024, ref63 / 256, places=15)

        # Cosine decay continues strictly monotonically at B=1024 down to exact zero.
        prev_lr = act63
        for epoch_idx in (62, 65, 75, 88, 89):
            spec = plan["epochs"][epoch_idx]
            exp_before = (spec["planned_updates"] - 1) * spec["effective_batch_size"]
            _, ref_end, act_end = adaptive_lr_values(spec, ref_sched, exp_before, learning_rate_multiplier)
            self.assertLess(act_end, prev_lr)
            self.assertAlmostEqual(act_end / 1024, ref_end / 256, places=15)
            prev_lr = act_end
        self.assertEqual(prev_lr, 0.0)

        # Constant B_e == B_0 matches original fixed-batch LambdaLR bit-for-bit at every step of selected epochs.
        const_sched = copy.deepcopy(sched)
        for p in const_sched["phases"]:
            p.update(accumulation=8, effective_batch_size=256)
        const_sched["max_effective_batch_size"] = 256
        const_plan = build_adaptive_plan(n, const_sched, epochs=90, warmup_epochs=5, reference_lr=0.1, dynamic=True)
        for epoch_idx in (0, 4, 5, 48, 89):
            spec = const_plan["epochs"][epoch_idx]
            for k in (0, 1, spec["planned_updates"] // 2, spec["planned_updates"] - 1):
                s_ref, ref_lr, act_lr = adaptive_lr_values(spec, ref_sched, k * 256, learning_rate_multiplier)
                fixed_step = epoch_idx * 2314 + k
                self.assertEqual(s_ref, float(fixed_step))
                self.assertEqual(ref_lr, 0.1 * learning_rate_multiplier(fixed_step, ref_sched))
                self.assertEqual(act_lr, ref_lr)

        # Verify exact next-epoch LR state across 48->49 and 62->63 transitions in the 90-epoch schedule.
        state = initial_scheduler_state(sched, plan, ref_sched, learning_rate_multiplier)
        for idx in (47, 61):
            spec = plan["epochs"][idx]
            r_step, r_lr, a_lr = adaptive_lr_values(
                spec, ref_sched, spec["planned_exposures"] - spec["last_group_size"], learning_rate_multiplier
            )
            advanced = advance_scheduler_state(
                state, spec, plan, ref_sched, learning_rate_multiplier,
                last_ref_step=r_step, last_ref_lr=r_lr, last_actual_lr=a_lr,
                cumulative_updates=spec["cumulative_updates_end"], epoch_completed=True,
            )
            nxt = plan["epochs"][idx + 1]
            self.assertEqual(advanced["next_epoch"], nxt["epoch"])
            self.assertEqual(advanced["next_effective_batch_size"], nxt["effective_batch_size"])
            self.assertAlmostEqual(
                advanced["next_actual_lr"],
                advanced["next_ref_lr"] * (nxt["effective_batch_size"] / 256),
                places=15,
            )

        # Single-update epoch edge case reaches warmup peak and cosine zero cleanly.
        tiny_sched = {
            "policy": SCHEDULE_POLICY, "version": SCHEDULE_VERSION,
            "reference_batch_size": 2, "max_effective_batch_size": 4,
            "lr_scaling_policy": LR_SCALING_POLICY,
            "phases": [
                {"start_epoch": 1, "end_epoch": 1, "physical_batch_size": 2,
                 "accumulation": 2, "effective_batch_size": 4},
                {"start_epoch": 2, "end_epoch": 3, "physical_batch_size": 2,
                 "accumulation": 2, "effective_batch_size": 4},
            ],
        }
        tiny_plan = build_adaptive_plan(4, tiny_sched, epochs=3, warmup_epochs=1, reference_lr=0.1, dynamic=True)
        tiny_ref = {"epochs": 3, "warmup_epochs": 1, "updates_per_epoch": 2,
                    "steps": 6, "warmup_steps": 2, "min_lr": 0.0, "lr": 0.1, "reference_batch_size": 2}
        self.assertAlmostEqual(adaptive_lr_values(tiny_plan["epochs"][0], tiny_ref, 0, learning_rate_multiplier)[1], 0.1)
        self.assertAlmostEqual(adaptive_lr_values(tiny_plan["epochs"][1], tiny_ref, 0, learning_rate_multiplier)[1], 0.1)
        self.assertEqual(adaptive_lr_values(tiny_plan["epochs"][2], tiny_ref, 0, learning_rate_multiplier)[1], 0.0)

    def test_gradient_scaling_unequal_microbatches_partial_tail_and_overflow_retry(self):
        class LinearNet(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.bn = torch.nn.BatchNorm2d(2)
                self.head = torch.nn.Linear(2, 2)

            def forward(self, x):
                return self.head(self.bn(x).mean((2, 3)))

        torch.manual_seed(7)
        x_full = torch.randn(6, 2, 4, 4)
        y_full = torch.tensor([0, 1, 0, 1, 1, 0])
        # Freeze BN stats during this gradient-accumulation equivalence check so batch-dependent BN doesn't confound.
        torch.manual_seed(11)
        ref = LinearNet().eval()
        torch.manual_seed(11)
        act = LinearNet().eval()
        ref_loss = torch.nn.CrossEntropyLoss(reduction="sum")(ref(x_full), y_full) / 6.0
        ref_loss.backward()
        ref_grads = {name: p.grad.clone() for name, p in ref.named_parameters()}

        batches = [
            {"image": x_full[0:3], "label": y_full[0:3]},
            {"image": x_full[3:4], "label": y_full[3:4]},
            {"image": x_full[4:6], "label": y_full[4:6]},
        ]
        optimizer = torch.optim.SGD(act.parameters(), lr=0.05, momentum=0.9)
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        captured = {}

        def save_grad_and_step():
            captured["grads"] = {name: p.grad.clone() for name, p in act.named_parameters()}
            return original_step()

        original_step = optimizer.step
        stats = {}
        with patch.object(optimizer, "step", side_effect=save_grad_and_step):
            mean_loss, count = optimizer_update(
                act, batches, optimizer, scaler, torch.device("cpu"), "finetune", None, 0, 0,
                restore_buffers_on_overflow=True, batch_context=tail_batchnorm,
                loss_denominator=6, stats_out=stats,
            )
        self.assertEqual(count, 6)
        self.assertAlmostEqual(mean_loss, ref_loss.item(), places=6)
        for name, expected_grad in ref_grads.items():
            torch.testing.assert_close(captured["grads"][name], expected_grad, atol=1e-6, rtol=1e-5)
        self.assertTrue(all(p.grad is None for p in act.parameters()))
        expected_norm = math.sqrt(sum(float((g ** 2).sum()) for g in ref_grads.values()))
        self.assertAlmostEqual(stats["grad_norm"], expected_norm, places=5)
        self.assertEqual(stats["overflow_retries"], 0)

        # Partial dynamic tail of 2 samples with configured denominator 6 divides gradient by 6, reports mean over 2.
        torch.manual_seed(11)
        ref_tail = LinearNet().eval()
        torch.manual_seed(11)
        act_tail = LinearNet().eval()
        tail_x, tail_y = x_full[:2], y_full[:2]
        (torch.nn.CrossEntropyLoss(reduction="sum")(ref_tail(tail_x), tail_y) / 6.0).backward()
        expected_tail_mean = float(torch.nn.CrossEntropyLoss(reduction="mean")(ref_tail(tail_x), tail_y).detach())
        opt_tail = torch.optim.SGD(act_tail.parameters(), lr=0.05)
        tail_grads = {}
        orig_tail_step = opt_tail.step
        with patch.object(opt_tail, "step", side_effect=lambda: (
                tail_grads.update({n: p.grad.clone() for n, p in act_tail.named_parameters()}), orig_tail_step())[1]):
            tail_mean, tail_count = optimizer_update(
                act_tail, [{"image": tail_x, "label": tail_y}], opt_tail, scaler,
                torch.device("cpu"), "finetune", None, 0, 0, loss_denominator=6, stats_out={},
            )
        self.assertEqual(tail_count, 2)
        self.assertAlmostEqual(tail_mean, expected_tail_mean, places=6)
        for name, param in ref_tail.named_parameters():
            torch.testing.assert_close(tail_grads[name], param.grad, atol=1e-6, rtol=1e-5)

        # Simulated AMP overflow retry restores BN buffers and retries before succeeding.
        torch.manual_seed(11)
        ov_model = LinearNet().train()
        ov_opt = torch.optim.SGD(ov_model.parameters(), lr=0.05)
        initial_running_mean = ov_model.bn.running_mean.clone()
        initial_tracked = int(ov_model.bn.num_batches_tracked)
        state = {"scale": 1024.0, "step_calls": 0}

        class FakeScaler:
            def is_enabled(self):
                return True

            def get_scale(self):
                return state["scale"]

            def scale(self, value):
                return value * state["scale"]

            def step(self, opt):
                state["step_calls"] += 1
                if state["step_calls"] == 1:
                    # Simulate overflow: skip optimizer step and halve scale on update().
                    return
                opt.step()

            def update(self):
                if state["step_calls"] == 1:
                    state["scale"] *= 0.5

        ov_stats = {}
        optimizer_update(
            ov_model, [{"image": x_full[:2], "label": y_full[:2]}], ov_opt, FakeScaler(),
            torch.device("cpu"), "finetune", None, 0, 0, restore_buffers_on_overflow=True,
            stats_out=ov_stats,
        )
        self.assertEqual(state["step_calls"], 2)
        self.assertEqual(ov_stats["overflow_retries"], 1)
        self.assertEqual(ov_stats["attempts"], 2)
        self.assertIsNotNone(ov_stats["grad_norm"])
        # Because buffers were restored after the overflow attempt, num_batches_tracked incremented exactly once.
        self.assertEqual(int(ov_model.bn.num_batches_tracked), initial_tracked + 1)
        self.assertFalse(torch.equal(ov_model.bn.running_mean, initial_running_mean))

    def test_fit_adaptive_transitions_momentum_telemetry_resume_and_cross_format_guard(self):
        cfg = _tiny_adaptive_config(phys=2, epochs=4, warmup_epochs=1, dynamic=True)
        base = {"recipe": cfg, "seed_run": "resnet50-dynamic-v2:adaptive-fixture",
                "class_to_index": dict(zip(KNOWN, (0, 1)))}
        train = _Inputs("known_train", [(1, 1)] * 3 + [(2, 2)] * 5 + [(3, 2)] * 1)  # N=9, singleton tail!
        validation = _Inputs("known_validation", [(2, 2)] * 2)
        device = torch.device("cpu")

        # Expected dynamic updates: e1 B=2 -> ceil(9/2)=5, e2 B=2 -> 5, e3 B=4 -> 3, e4 B=8 -> 2 => total 15!
        expected_updates = [5, 5, 3, 2]
        expected_cum = [5, 10, 13, 15]
        expected_final_group = [1, 1, 1, 1]

        def interrupt_at(target_epoch):
            def _hook(payload):
                if payload.get("epoch") == target_epoch:
                    raise InterruptedError(f"stop after epoch {target_epoch}")
            return _hook

        with TemporaryDirectory() as tmp, patch("resnet50.trainer.initialize_model", side_effect=_tiny_init):
            root = Path(tmp)
            control = root / "control" / "run"
            resumed_48 = root / "resumed_transition1" / "run"
            resumed_62 = root / "resumed_transition2" / "run"

            logs = []
            fit(train, validation, control, base, device, report=logs.append)
            epoch_logs = [entry for entry in logs if "epoch" in entry]
            self.assertEqual([e["effective_batch_size"] for e in epoch_logs], [2, 2, 4, 8])
            self.assertEqual([e["is_batch_size_transition"] for e in epoch_logs], [False, False, True, True])
            self.assertEqual([e["planned_optimizer_updates"] for e in epoch_logs], expected_updates)
            self.assertEqual([e["actual_optimizer_updates"] for e in epoch_logs], expected_updates)
            self.assertEqual([e["cumulative_optimizer_updates"] for e in epoch_logs], expected_cum)
            self.assertEqual([e["global_step"] for e in epoch_logs], expected_cum)
            self.assertEqual([e["actual_epoch_exposures"] for e in epoch_logs], [9, 9, 9, 9])
            self.assertEqual([e["sample_exposures"] for e in epoch_logs], [9, 18, 27, 36])
            self.assertEqual([e["final_group_size"] for e in epoch_logs], expected_final_group)
            for entry in epoch_logs:
                self.assertEqual(entry["train_loss_weighting"], "sample_weighted")
                self.assertTrue(entry["optimizer_state_preserved"])
                self.assertGreater(entry["momentum_buffer_count"], 0)
                self.assertIn("reference_lr_start", entry)
                self.assertIn("actual_lr_start", entry)
                self.assertIn("reference_lr_end", entry)
                self.assertIn("actual_lr_end", entry)
                self.assertIn("amp_overflow_retries", entry)
                self.assertIsNotNone(entry["grad_norm_stats"])
                self.assertGreater(entry["images_per_second"], 0.0)
                self.assertGreater(entry["max_retained_group_bytes"], 0)
                self.assertEqual(entry["singleton_running_statistics_batches"], 3)
                # Verify exact LR scaling ratio with zero double-scaling.
                scale = entry["effective_batch_size"] / 2.0
                self.assertAlmostEqual(entry["actual_lr_start"], entry["reference_lr_start"] * scale, places=15)
                self.assertAlmostEqual(entry["actual_lr_end"], entry["reference_lr_end"] * scale, places=15)

            # Check BatchNorm tracked batches: each epoch has 3 buckets with sizes [3,5,1] at b=2 =>
            # physical batches [2,1,2,2,1,1] => 3 non-singleton batches per epoch => 12 total across 4 epochs!
            control_state = _load_latest(control)
            self.assertEqual(int(control_state["model"]["0.num_batches_tracked"]), 12)
            # Check required checkpoint metadata fields.
            for field in (
                "schedule_identity", "accumulation_phase", "next_accumulation_phase",
                "target_effective_batch_size", "cumulative_optimizer_updates",
                "reference_step", "reference_lr", "current_lr", "sample_exposures_total",
                "optimizer", "scheduler", "scaler", "rng", "budget", "provenance",
            ):
                self.assertIn(field, control_state)
            self.assertEqual(control_state["format"], ADAPTIVE_CHECKPOINT_FORMAT)
            self.assertIsNone(control_state["next_accumulation_phase"])
            self.assertEqual(control_state["sample_exposures_total"], 36)
            self.assertEqual(control_state["global_step"], 15)
            # Confirm SGD momentum buffers exist and are non-zero.
            mom_bufs = [v["momentum_buffer"] for v in control_state["optimizer"]["state"].values()]
            self.assertTrue(mom_bufs and all(b.abs().sum().item() > 0 for b in mom_bufs))

            # Resume across BOTH accumulation transitions (2->3 and 3->4).
            for target_dir, stop_epoch, next_bs in ((resumed_48, 2, 4), (resumed_62, 3, 8)):
                with self.assertRaises(InterruptedError):
                    fit(train, validation, target_dir, base, device, report=interrupt_at(stop_epoch))
                mid = _load_latest(target_dir)
                self.assertEqual(mid["next_accumulation_phase"]["effective_batch_size"], next_bs)
                self.assertEqual(mid["scheduler"]["next_effective_batch_size"], next_bs)
                fit(train, validation, target_dir, base, device, resume=True, report=lambda _: None)
                got = _load_latest(target_dir)
                self.assertEqual(got["scheduler"], control_state["scheduler"])
                self.assertEqual(got["global_step"], control_state["global_step"])
                self.assertEqual(got["sample_exposures_total"], control_state["sample_exposures_total"])
                for k, v in control_state["model"].items():
                    self.assertTrue(torch.equal(got["model"][k], v), f"weight mismatch at {k}")
                for pid, st in control_state["optimizer"]["state"].items():
                    torch.testing.assert_close(
                        got["optimizer"]["state"][pid]["momentum_buffer"], st["momentum_buffer"], atol=0, rtol=0
                    )

            # Fail closed when scale_lr=True is passed directly to fit() bypassing load_config().
            bad_cfg = copy.deepcopy(cfg)
            bad_cfg["training"]["scale_lr"] = True
            with self.assertRaisesRegex(ValueError, "double scaling"):
                fit(train, validation, root / "bad_scale" / "run", {**base, "recipe": bad_cfg}, device)

            # Prevent fixed-batch checkpoint from being resumed under adaptive recipe (and vice versa).
            fixed_cfg = load_config(DEFAULT)
            fixed_cfg["dynamic"] = {"version": 2, "bucket_bank_sha256": "1" * 64, "noise_atlas_sha256": "2" * 64}
            fixed_cfg["runtime"].update(micro_batch_size=2, accumulation=1, precision="fp32")
            fixed_cfg["training"].update(epochs=2, warmup_epochs=1)
            fixed_dir = root / "fixed_ckpt" / "run"
            fit(train, validation, fixed_dir, {**base, "recipe": fixed_cfg}, device, report=lambda _: None)
            with self.assertRaises(ValueError):
                fit(train, validation, fixed_dir, base, device, resume=True, report=lambda _: None)
            with self.assertRaises(ValueError):
                fit(train, validation, control, {**base, "recipe": fixed_cfg}, device, resume=True,
                    report=lambda _: None)

            # load_best reads matching adaptive checkpoints and rejects fixed-format loads.
            with patch("resnet50.trainer.build_resnet50", side_effect=lambda _: _tiny_init()[0]):
                loaded_model, meta = load_best(control, base, device)
                self.assertFalse(loaded_model.training)
                self.assertEqual(meta["provenance"]["checkpoint_format"], ADAPTIVE_CHECKPOINT_FORMAT)
                with self.assertRaises(ValueError):
                    load_best(control, {**base, "recipe": fixed_cfg}, device)

    def test_bucket_bank_atlas_approval_and_cli_identity_binding(self):
        samples = [
            SimpleNamespace(instance_id=f"box{i}", source_id=f"source{i}", source_split="train",
                            wnid=KNOWN[i % 2], partition="known_train")
            for i in range(6)
        ]
        geo = {
            s.instance_id: dict(orig_height=400, orig_width=i * 10 + 100, crop_h=32,
                                crop_w=10 + i * 39, foreground_pixel_count=90)
            for i, s in enumerate(samples)
        }
        classes = SimpleNamespace(
            classes={w: i for i, w in enumerate(KNOWN)},
            partitions={"unknown_validation": set(), "unknown_test": {CLASSES[-1]}},
        )
        cohort = SimpleNamespace(samples=samples, classes=classes, identity={"fixture": 1})
        sources, objects = fit_rows(samples, geo)
        sched = _tiny_schedule(phys=2, epochs=4)

        fixed_res = fit_candidates(sources, objects, batch_size=2, accumulation=1,
                                   cohort=cohort, partition_approved=True)
        adapt_res = fit_candidates(sources, objects, batch_size=2, accumulation=1, batch_schedule=sched,
                                   cohort=cohort, partition_approved=True)
        fixed_bank = select_candidate(fixed_res, min_utilization=0, minimum_gain=.0025)["bank"]
        adapt_bank = select_candidate(adapt_res, min_utilization=0, minimum_gain=.0025)["bank"]
        self.assertEqual(fixed_bank["buckets"], adapt_bank["buckets"])
        self.assertEqual(set(adapt_res["candidates"][0]["views"]["E3-E5"]["adaptive_optimizer_plans"]), {"2", "4", "8"})
        self.assertIn("theoretical_update_reduction", adapt_res["adaptive_plan_summary"])

        fixed_bank_full = {**fixed_bank, "selection": {"batch_size": 2, "accumulation": 1}}
        adapt_bank_full = {
            **adapt_bank,
            "selection": {"batch_size": 2, "accumulation": 1, "batch_schedule": sched},
            "training_budget_version": sched["policy"],
            "batch_schedule_sha256": json_digest(sched),
        }
        adapt_cfg = _tiny_adaptive_config(phys=2, epochs=4, warmup_epochs=1, dynamic=True)
        fixed_cfg = load_config(DEFAULT)
        fixed_cfg["runtime"].update(micro_batch_size=2, accumulation=1)

        validate_bank_training_budget(adapt_bank_full, adapt_cfg)
        validate_bank_training_budget(fixed_bank_full, fixed_cfg)
        with self.assertRaisesRegex(ValueError, "batch_schedule"):
            validate_bank_training_budget(fixed_bank_full, adapt_cfg)
        with self.assertRaisesRegex(ValueError, "Fixed-batch"):
            validate_bank_training_budget(adapt_bank_full, fixed_cfg)

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixed_path = root / "fixed_bank.json"
            adapt_path = root / "adapt_bank.json"
            write_json(fixed_path, fixed_bank_full)
            write_json(adapt_path, adapt_bank_full)
            self.assertNotEqual(digest(fixed_path), digest(adapt_path))
            loaded = load_bank(adapt_path, digest(adapt_path), cohort.identity)
            self.assertEqual(loaded["batch_schedule_sha256"], json_digest(sched))

            # Tampered schedule digest fails closed in load_bank.
            tampered = copy.deepcopy(adapt_bank_full)
            tampered["batch_schedule_sha256"] = "0" * 64
            tampered_path = root / "tampered.json"
            write_json(tampered_path, tampered)
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                load_bank(tampered_path, digest(tampered_path), cohort.identity)

            # Noise atlas binds to the exact bank SHA-256 and rejects a different bank.
            atlas_manifest = build_atlases(root / "atlas_v2", adapt_path, loaded, CLASSES, KNOWN, expected_count=3)
            Atlas(atlas_manifest, adapt_path, loaded, KNOWN, CLASSES, expected_count=3).verify_all()
            with self.assertRaisesRegex(ValueError, "disagrees"):
                Atlas(atlas_manifest, fixed_path, fixed_bank_full, KNOWN, CLASSES, expected_count=3)

            # CLI validate-config reports adaptive metadata and distinct recipe digests.
            buf_fixed, buf_adapt = io.StringIO(), io.StringIO()
            with redirect_stdout(buf_fixed):
                resnet_main(["validate-config", "--config", str(DEFAULT)])
            with redirect_stdout(buf_adapt):
                resnet_main(["validate-config", "--config", str(ADAPTIVE_DEFAULT)])
            out_fixed = json.loads(buf_fixed.getvalue())
            out_adapt = json.loads(buf_adapt.getvalue())
            self.assertNotIn("batch_schedule_policy", out_fixed)
            self.assertEqual(out_adapt["recipe_kind"], "adaptive")
            self.assertEqual(out_adapt["checkpoint_format"], ADAPTIVE_CHECKPOINT_FORMAT)
            self.assertEqual(out_adapt["transition_epochs"], [49, 63])
            self.assertNotEqual(out_fixed["config_sha256"], out_adapt["config_sha256"])

            # Verify scripts/analyze_resnet50_buckets.py freeze accepts adaptive approval JSON and binds schedule.
            import importlib.util
            mod_path = Path(__file__).resolve().parents[1] / "scripts" / "analyze_resnet50_buckets.py"
            spec = importlib.util.spec_from_file_location("_analyze_resnet50_buckets", mod_path)
            assert spec is not None and spec.loader is not None
            analyzer = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(analyzer)

            approval_path = root / "freeze_approval.json"
            write_json(approval_path, {
                "schema": 1,
                "operation": "resnet50_dynamic_bucket_fit",
                "dataset": cohort.identity,
                "partition_approved": True,
                "selection": {
                    "batch_size": 2,
                    "minimum_gain": 0.0025,
                    "minimum_utilization": 0.0,
                    "batch_schedule": sched,
                },
            })
            out_bank = root / "frozen_adapt.json"
            out_meas = root / "meas_adapt.json"
            fake_cohort = SimpleNamespace(samples=samples, classes=classes, identity=cohort.identity,
                                          manifest=root / "m.parquet")
            with (patch.object(analyzer, "load_cohort", return_value=fake_cohort),
                  patch.object(analyzer, "check_receipt"),
                  patch.object(analyzer, "read_geometry", return_value=geo)):
                analyzer.main([
                    "freeze", "--data", str(root / "data.json"), "--receipt", str(root / "r.json"),
                    "--approval", str(approval_path), "--approval-sha256", digest(approval_path),
                    "--measurements", str(out_meas), "--output", str(out_bank),
                ])
            frozen = load_bank(out_bank, digest(out_bank), cohort.identity)
            self.assertEqual(frozen["training_budget_version"], SCHEDULE_POLICY)
            self.assertEqual(frozen["batch_schedule_sha256"], json_digest(sched))
            self.assertEqual(frozen["buckets"], fixed_bank["buckets"])
            meas = json.loads(out_meas.read_text(encoding="utf-8"))
            self.assertIn("adaptive_plan_summary", meas)
