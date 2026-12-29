"""Focused Q8 verification suite: 11-stage policy, DINOv3 k-NN, Gram/linear lineage, budgets, calibration, queue."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

_STAGED = Path(__file__).resolve().parents[1]
if str(_STAGED / "src") not in sys.path:
    sys.path.insert(0, str(_STAGED / "src"))

from dinov3.config import DEFAULT as DINOV3_DEFAULT, load_config as load_dinov3_config
from dinov3.data import MultiCrop, SSLDataset
from dinov3.knn import (
    DINOv3KNNEvaluator,
    compute_collapse_diagnostics,
    select_balanced_reference_indices,
    validate_knn_validation_rows,
    weighted_knn_rankings,
)
from dinov3.linear import fit_linear
from dinov3.ssl import DinoSSL
from dinov3.trainer import base_identity, completed_ssl, fit_ssl
from experiments.budgets import ALL_STAGE_KEYS, build_q8_budget_proposal, calibrate_loss_min_delta
from experiments.calibration import select_calibration_buckets, summarize_koleo_comparison
from experiments.checkpointing import CheckpointManager, load_stage_policy
from models.dinov3 import DinoVisionTransformer
from standard_vit.data import ClassSplit, Sample
from standard_vit.repro import digest, write_json


def _small_dinov3_cfg():
    cfg = load_dinov3_config(_STAGED / "configs" / "dinov3.json")
    for name in ("dino_head", "ibot_head"):
        cfg[name].update(hidden=32, bottleneck=8, prototypes=13)
    cfg["crops"].update(global_size=32, local_size=16, local_count=1)
    cfg["optimizer"].update(steps=4, warmup_steps=0, temperature_warmup_steps=0, freeze_last_steps=0)
    cfg["runtime"].update(micro_batch_size=2, accumulation=2, checkpoint_every=1, workers=0, precision="fp32")
    cfg["gram"].update(steps=3, crop_size=48, refresh_from_step=2, refresh_every=2, max_refreshes=1)
    cfg["validation"].update(knn_k=2, knn_temperature=0.07, reference_per_class=2, interval_steps=1, refresh_grace_intervals=1, batch_size=2)
    cfg["linear"].update(epochs=1, batch_size=2)
    return cfg


def _small_backbone():
    return DinoVisionTransformer(64, 2, 1, activation_checkpointing=True)


def _tiny_dino_fixture(root: Path):
    """Build synthetic image files & PairedSample rows with known_train, known_validation, known_test, unknown_test."""
    from PIL import Image
    import numpy as np

    wnids = ["n00000001", "n00000002", "n00000003"]
    classes = ClassSplit(
        classes={"n00000001": 0, "n00000002": 1},
        partitions={
            "known_train": {"n00000001", "n00000002"},
            "known_validation": {"n00000001", "n00000002"},
            "known_test": {"n00000001", "n00000002"},
            "unknown_validation": set(),
            "unknown_test": {"n00000003"},
        },
        difficulty={"n00000003": "hard"},
    )
    rows = []
    idx = 0
    for partition, pairs in (
        ("known_train", [(w, 0 if w == "n00000001" else 1) for w in wnids[:2]] * 4),
        ("known_validation", [("n00000001", 0), ("n00000002", 1)]),
        ("known_test", [("n00000001", 0), ("n00000002", 1)]),
        ("unknown_test", [("n00000003", -1)]),
    ):
        for wnid, lbl in pairs:
            src = f"s{idx:03d}"
            arr = np.random.default_rng(idx).integers(0, 256, (36, 36, 3), dtype=np.uint8)
            orig = root / f"{src}.jpg"
            fg = root / f"{src}.png"
            Image.fromarray(arr).save(orig)
            Image.fromarray(arr).save(fg)
            xml = root / f"{src}.xml"
            xml.write_text(f"<annotation><object><name>{wnid}</name></object></annotation>", encoding="utf-8")
            rows.append(Sample(
                instance_id=f"{src}__box_00",
                source_id=src,
                source_split="train" if partition == "known_train" else "validation",
                box_idx=0,
                wnid=wnid,
                label=lbl,
                partition=partition,
                original=orig,
                foreground=fg,
                annotation=xml,
                difficulty="hard" if partition == "unknown_test" else "",
                source_digest=digest(orig),
                foreground_digest=digest(fg),
                annotation_digest=digest(xml),
            ))
            idx += 1
    return rows, classes


class _FakeEvalDataset:
    def __init__(self, rows):
        self.rows = list(rows)
        self.operation = "E1"
        self.run_seed = "42"
        self.epoch = 0

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        # Deterministic class-correlated image vector so k-NN tests cleanly.
        val = 1.0 if r.label == 0 else -1.0
        return {"image": torch.full((3, 32, 32), val, dtype=torch.float32), "label": r.label, "partition": r.partition, "instance_id": r.instance_id, "source_id": r.source_id}


class Q8ReadinessTests(unittest.TestCase):
    def test_all_eleven_stage_policies_match_q8_spec(self):
        self.assertEqual(len(ALL_STAGE_KEYS), 11)
        expected = {
            "resnet50:train": ("max", "validation_balanced_accuracy", 15, 0.001),
            "vit:supcon_stage1": ("min", "validation_loss", 15, 0.00743),
            "vit:linear_probe": ("max", "validation_balanced_accuracy", 15, 0.001),
            "hiera:mae_pretrain": ("min", "validation_loss", 20, 0.00152),
            "hiera:finetune": ("max", "validation_balanced_accuracy", 15, 0.001),
            "dinov3:ssl": ("max", "validation_knn_balanced_accuracy", 15, 0.001),
            "dinov3:gram": ("max", "validation_knn_balanced_accuracy", 15, 0.001),
            "dinov3:linear_probe": ("max", "validation_balanced_accuracy", 15, 0.001),
            "convnextv2:fcmae_pretrain": ("min", "validation_loss", 20, 0.00158),
            "convnextv2:finetune": ("max", "validation_balanced_accuracy", 15, 0.001),
            "siglip2:finetune": ("max", "validation_balanced_accuracy", 15, 0.001),
        }
        for key, (mode, metric, patience, min_delta) in expected.items():
            pol = load_stage_policy(key)
            self.assertEqual((pol["mode"], pol["primary_metric"], pol["patience"], pol["min_delta"]), (mode, metric, patience, min_delta), key)

    def test_checkpoint_manager_transition_windows_and_policy_guard(self):
        mgr = CheckpointManager(stage_key="dinov3:gram", patience=2, warmup=1, transition_windows=((3, 4),))
        self.assertTrue(mgr.observe(1, {"validation_knn_balanced_accuracy": 0.50, "validation_loss": 2.0}))
        self.assertEqual(mgr.state["patience_counter"], 0)  # warmup
        self.assertFalse(mgr.observe(2, {"validation_knn_balanced_accuracy": 0.49, "validation_loss": 2.1}))
        self.assertEqual(mgr.state["patience_counter"], 1)  # eligible
        # Gram refresh grace window suspends and resets patience
        self.assertFalse(mgr.observe(3, {"validation_knn_balanced_accuracy": 0.48, "validation_loss": 2.2}))
        self.assertEqual(mgr.state["patience_counter"], 0)
        self.assertFalse(mgr.observe(4, {"validation_knn_balanced_accuracy": 0.48, "validation_loss": 2.2}))
        self.assertEqual(mgr.state["patience_counter"], 0)
        self.assertFalse(mgr.observe(5, {"validation_knn_balanced_accuracy": 0.48, "validation_loss": 2.2}))
        self.assertEqual(mgr.state["patience_counter"], 1)
        self.assertFalse(mgr.observe(6, {"validation_knn_balanced_accuracy": 0.48, "validation_loss": 2.2}))
        self.assertTrue(mgr.stopped)
        self.assertEqual(mgr.state["stopping_reason"], "early_stopping")
        self.assertEqual(mgr.state["best_epoch"], 1)
        # Resume with mismatched transition window fails closed
        other = CheckpointManager(stage_key="dinov3:gram", patience=2, warmup=1, transition_windows=((2, 3),))
        with self.assertRaisesRegex(ValueError, "policy changed"):
            other.load_state(copy.deepcopy(mgr.state))

    def test_dinov3_knn_guards_balance_and_collapse_diagnostics(self):
        with tempfile.TemporaryDirectory() as td:
            rows, _ = _tiny_dino_fixture(Path(td))
            train_rows = [r for r in rows if r.partition == "known_train"]
            val_rows = [r for r in rows if r.partition == "known_validation"]
            ref1 = select_balanced_reference_indices(train_rows, per_class=2, seed_run="42", num_classes=2)
            ref2 = select_balanced_reference_indices(train_rows, per_class=2, seed_run="42", num_classes=2)
            self.assertEqual(ref1["indices"], ref2["indices"])
            self.assertEqual(ref1["effective_per_class"], 2)
            self.assertEqual(ref1["total_reference_samples"], 4)
            with self.assertRaisesRegex(ValueError, "exclusively known_train"):
                select_balanced_reference_indices(val_rows, per_class=1, seed_run="42")
            with self.assertRaisesRegex(ValueError, "unknown_test"):
                validate_knn_validation_rows([r for r in rows if r.partition == "unknown_test"])
            validate_knn_validation_rows(val_rows)
            with self.assertRaisesRegex(ValueError, "selection_condition='foreground'"):
                DINOv3KNNEvaluator(
                    _FakeEvalDataset(train_rows), _FakeEvalDataset(val_rows),
                    num_classes=2, runtime={"workers": 0, "pin_memory": False},
                    knn_config={"knn_k": 2, "knn_temperature": 0.07, "reference_per_class": 2, "batch_size": 2, "resampling": "bicubic"},
                    selection_condition="original", device=torch.device("cpu"), seed_run="42",
                )
            # Collapse diagnostic detects collapsed constant vectors cleanly
            collapsed = compute_collapse_diagnostics(torch.ones((8, 16), dtype=torch.float32))
            self.assertTrue(collapsed["collapse_warning"])
            healthy = compute_collapse_diagnostics(torch.eye(16, dtype=torch.float32))
            self.assertFalse(healthy["collapse_warning"])
            # Weighted k-NN exact classification
            ref_u = torch.tensor([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]])
            ref_l = torch.tensor([0, 0, 1, 1])
            val_u = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
            self.assertEqual([r[0] for r in weighted_knn_rankings(ref_u, ref_l, val_u, num_classes=2, k=2)], [0, 1])

    def test_dinov3_ssl_early_stop_resume_gram_and_linear_best_lineage(self):
        cfg = _small_dinov3_cfg()
        device = torch.device("cpu")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rows, classes = _tiny_dino_fixture(root)
            train_rows = [r for r in rows if r.partition == "known_train"]
            val_rows = [r for r in rows if r.partition == "known_validation"]
            identity = {"selection_condition": "foreground", "fixture": "q8"}
            base = base_identity(cfg, identity, "DINOV3-E1", "original")
            train_ds = SSLDataset(train_rows, "original", MultiCrop(cfg["crops"]), run_seed=cfg["seed"])
            knn_eval = DINOv3KNNEvaluator(
                _FakeEvalDataset(train_rows), _FakeEvalDataset(val_rows),
                num_classes=2, runtime=cfg["runtime"], knn_config=cfg["validation"],
                selection_condition="foreground", device=device, seed_run=str(cfg["seed"]),
            )
            # Controlled k-NN score sequence: best at interval 1 (0.90), then drops & plateaus -> early stop at interval 3!
            scores_iter = iter([0.90, 0.70, 0.65, 0.60])
            def _fake_eval(backbone, dtype=None):
                acc = next(scores_iter)
                return {
                    "validation_knn_balanced_accuracy": acc,
                    "validation_knn_top1": acc,
                    "validation_knn_top5": 1.0,
                    "validation_knn_macro_precision": acc,
                    "validation_knn_macro_f1": acc,
                    "knn_config_sha256": knn_eval.config_sha256,
                    "reference_samples": 4,
                    "validation_samples": 2,
                    "collapse_diagnostics": {"reference": {"collapse_warning": False}, "validation": {"collapse_warning": False}},
                }

            clean = root / "clean"
            restart = root / "restart"
            with patch("dinov3.trainer.git_commit", return_value="1" * 40), \
                 patch("dinov3.trainer.make_model", side_effect=lambda c, gram=False: DinoSSL(_small_backbone(), c["dino_head"], c["ibot_head"], c["loss"], c["gram"] if gram else None)):
                with patch("experiments.checkpointing.load_stage_policy", side_effect=lambda k: {**load_stage_policy(k), "patience": 2}):
                    # Also patch _load_policy_file inside CheckpointManager so patience=2 takes effect directly
                    with patch("experiments.checkpointing._load_policy_file") as mock_pol:
                        base_pol = json.loads((_STAGED / "configs" / "checkpoint_policy.json").read_text(encoding="utf-8"))
                        base_pol["stages"]["dinov3:ssl"]["patience"] = 2
                        base_pol["stages"]["dinov3:gram"]["patience"] = 2
                        mock_pol.return_value = base_pol

                        with patch.object(knn_eval, "evaluate", side_effect=_fake_eval):
                            fit_ssl(train_ds, clean, base, device, report=lambda _: None, knn_evaluator=knn_eval)
                        ssl_best_path, ssl_best_state = completed_ssl(clean, base, "ssl")
                        self.assertEqual(ssl_best_path.name, "best.pt")
                        self.assertEqual(ssl_best_state["best_marker_interval"], 1)
                        self.assertEqual(ssl_best_state["selection"]["stopping_reason"], None)
                        ssl_latest = torch.load(clean / "ssl" / "latest.pt", map_location="cpu", weights_only=True)
                        self.assertEqual(ssl_latest["selection"]["stopping_reason"], "early_stopping")
                        self.assertEqual(ssl_latest["best_interval"], 1)
                        self.assertEqual(ssl_latest["progress"]["step"], 3)  # stopped before step 4!

                        # Verify Gram binds parent_sha256 strictly to ssl/best.pt (NOT latest.pt)!
                        gram_ds = SSLDataset(train_rows, "original", MultiCrop(cfg["crops"], anchor_size=48), run_seed=cfg["seed"])
                        gram_scores = iter([0.85, 0.80, 0.78])
                        with patch.object(knn_eval, "evaluate", side_effect=lambda b, dtype=None: {
                            "validation_knn_balanced_accuracy": next(gram_scores),
                            "validation_knn_top1": 0.8, "validation_knn_top5": 1.0,
                            "validation_knn_macro_precision": 0.8, "validation_knn_macro_f1": 0.8,
                            "knn_config_sha256": knn_eval.config_sha256,
                            "reference_samples": 4, "validation_samples": 2,
                            "collapse_diagnostics": {"reference": {"collapse_warning": False}, "validation": {"collapse_warning": False}},
                        }):
                            fit_ssl(gram_ds, clean, base, device, gram=True, report=lambda _: None, knn_evaluator=knn_eval)
                        gram_best_path, gram_best_state = completed_ssl(clean, base, "gram")
                        self.assertEqual(gram_best_state["identity"]["parent_sha256"], digest(clean / "ssl" / "best.pt"))
                        self.assertNotEqual(gram_best_state["identity"]["parent_sha256"], digest(clean / "ssl" / "latest.pt"))
                        # Verify Gram refresh at step 2 protected interval 2 & 3 from early stopping -> ran full 3 steps!
                        gram_latest = torch.load(clean / "gram" / "latest.pt", map_location="cpu", weights_only=True)
                        self.assertEqual(gram_latest["progress"]["step"], 3)
                        self.assertEqual(gram_latest["progress"]["anchor_refreshes"], 1)
                        self.assertEqual(gram_latest["selection"]["stopping_reason"], "maximum_budget")

                        # Interrupted SSL resume reproduces exact weights
                        scores_a = iter([0.70, 0.80, 0.75, 0.72])
                        def _interrupt(row):
                            if row.get("step") == 2:
                                raise InterruptedError
                        with patch.object(knn_eval, "evaluate", side_effect=lambda b, dtype=None: {
                            "validation_knn_balanced_accuracy": next(scores_a),
                            "validation_knn_top1": 0.75, "validation_knn_top5": 1.0,
                            "validation_knn_macro_precision": 0.75, "validation_knn_macro_f1": 0.75,
                            "knn_config_sha256": knn_eval.config_sha256,
                            "reference_samples": 4, "validation_samples": 2,
                            "collapse_diagnostics": {"reference": {"collapse_warning": False}, "validation": {"collapse_warning": False}},
                        }):
                            with self.assertRaises(InterruptedError):
                                fit_ssl(train_ds, restart, base, device, report=_interrupt, knn_evaluator=knn_eval)
                        scores_b = iter([0.80, 0.75, 0.72])  # step 2 interrupted in report() before save()
                        with patch.object(knn_eval, "evaluate", side_effect=lambda b, dtype=None: {
                            "validation_knn_balanced_accuracy": next(scores_b),
                            "validation_knn_top1": 0.75, "validation_knn_top5": 1.0,
                            "validation_knn_macro_precision": 0.75, "validation_knn_macro_f1": 0.75,
                            "knn_config_sha256": knn_eval.config_sha256,
                            "reference_samples": 4, "validation_samples": 2,
                            "collapse_diagnostics": {"reference": {"collapse_warning": False}, "validation": {"collapse_warning": False}},
                        }):
                            fit_ssl(train_ds, restart, base, device, resume=True, report=lambda _: None, knn_evaluator=knn_eval)
                        r_best_path, r_best_state = completed_ssl(restart, base, "ssl")
                        self.assertEqual(r_best_state["best_marker_interval"], 2)

                        # Linear probe consumes gram best.pt cleanly
                        with patch("dinov3.linear.build_dinov3", side_effect=lambda **kw: _small_backbone()), \
                             patch("dinov3.linear.make_dataset", side_effect=lambda rows_, parts, *a, **kw: _FakeEvalDataset([r for r in rows_ if r.partition in parts])):
                            fit_linear(rows, 2, clean, base, "gram", device, report=lambda _: None)
                            self.assertTrue((clean / "linear" / "gram" / "best.pt").is_file())

                        # Tamper ssl/best.pt -> BOTH completed_ssl("ssl") AND completed_ssl("gram") fail closed
                        (clean / "ssl" / "best.pt").write_bytes(b"corrupt")
                        with self.assertRaisesRegex(ValueError, "Missing or corrupt"):
                            completed_ssl(clean, base, "ssl")
                        with self.assertRaisesRegex(ValueError, "different condition"):
                            completed_ssl(clean, base, "gram")

    def test_dinov3_gram_bicubic_cuda_determinism(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        from models.pos_embed import deterministic_bicubic_interpolate_2d
        torch.use_deterministic_algorithms(True)
        x = torch.randn(2, 16, 3, 3, device="cuda", requires_grad=True)
        y = deterministic_bicubic_interpolate_2d(x, (2, 2), align_corners=False, antialias=False)
        y.sum().backward()
        self.assertTrue(x.grad.isfinite().all())

    def test_budgets_and_loss_min_delta_calibration(self):
        res = calibrate_loss_min_delta([2.0, 1.5, 1.1, 0.90, 0.88, 0.89, 0.87, 0.88])
        self.assertFalse(res["classification_threshold_reused"])
        self.assertGreater(res["calibrated_min_delta"], 0.0)
        prov_path = Path(".cache/pending-patches/batch-calibration/provisional_batch_calibration_report.json")
        if prov_path.is_file():
            rep = json.loads(prov_path.read_text(encoding="utf-8"))
            prop = build_q8_budget_proposal(rep, known_train_count=412_580)
            self.assertFalse(prop["approved"])
            self.assertFalse(prop["is_final_nvme_evidence"])
            self.assertEqual(len(prop["stages"]), 11)
            self.assertGreater(prop["total_bounded_pilot_hours_all_11_stages"], 0.0)

    def test_final_calibration_bucket_selection_and_koleo_summary(self):
        bank = {"buckets": [{"height": 224, "width": 224, "count": 500}, {"height": 250, "width": 380, "count": 100}]}
        shapes = select_calibration_buckets(bank, stage_key="hiera:mae_pretrain", max_frequent=1, max_area=1)
        self.assertEqual(shapes[0], (224, 224))
        self.assertEqual(shapes[1][0] % 32, 0)
        self.assertEqual(shapes[1][1] % 32, 0)
        kc = summarize_koleo_comparison({
            "stage_key": "dinov3:ssl",
            "primary_shape": "224x224",
            "shapes": {"224x224": {"measurements": [
                {"micro_batch_size": 4, "status": "ok", "images_per_second": 10.0, "peak_reserved_bytes": 1000, "headroom_fraction_total": 0.8},
                {"micro_batch_size": 16, "status": "ok", "images_per_second": 20.0, "peak_reserved_bytes": 3000, "headroom_fraction_total": 0.7},
            ]}},
        })
        self.assertAlmostEqual(kc["speedup_b16_vs_b4_pct"], 100.0, places=5)

    def test_restartable_train_queue_skips_completed_and_gates_launch(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("q8_train_queue", _STAGED / "scripts" / "train_queue.py")
        tq = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tq)
        q = tq.build_queue(repeat=1)
        self.assertEqual(q["total_primary_runs"], 30)
        self.assertEqual(q["approved_architecture_order"], ["siglip2", "resnet50", "vit", "hiera", "convnextv2", "dinov3"])
        self.assertEqual(q["selection_condition"], "foreground")
        with self.assertRaises(PermissionError):
            tq.main(["--launch"])

        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "runs"
            state_path = Path(td) / "queue_state.json"
            calls = []

            def _fake_runner_fail_on_3(cmd):
                eid = cmd[cmd.index("--experiment") + 1]
                calls.append(eid)
                if len(calls) == 3:
                    return 2
                reg = run_dir / eid / "final-model-registry.json"
                write_json(reg, {"completed_verified": True, "final_checkpoint_sha256": "a" * 64})
                return 0

            def _cmd_builder(item):
                return ["python", "--experiment", item["experiment_id"]]

            r1 = tq.execute_queue(q, state_path=state_path, run_dir=run_dir, command_builder=_cmd_builder, runner=_fake_runner_fail_on_3)
            self.assertEqual(r1["status"], "failed")
            self.assertEqual(r1["executed"], ["SIGLIP2-E1", "SIGLIP2-E2"])
            self.assertEqual(r1["failed_experiment"], "SIGLIP2-E3")

            calls2 = []
            def _fake_runner_succeed_rest(cmd):
                eid = cmd[cmd.index("--experiment") + 1]
                calls2.append(eid)
                reg = run_dir / eid / "final-model-registry.json"
                write_json(reg, {"completed_verified": True, "final_checkpoint_sha256": "a" * 64})
                return 0

            r2 = tq.execute_queue(q, state_path=state_path, run_dir=run_dir, command_builder=_cmd_builder, runner=_fake_runner_succeed_rest)
            self.assertEqual(r2["status"], "complete")
            self.assertEqual(r2["skipped"], ["SIGLIP2-E1", "SIGLIP2-E2"])
            self.assertEqual(len(calls2), 28)
            self.assertEqual(calls2[0], "SIGLIP2-E3")
            self.assertEqual(calls2[-1], "DINOV3-E5")


if __name__ == "__main__":
    unittest.main()
