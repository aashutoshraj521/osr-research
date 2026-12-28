"""Focused tests for researcher-approved Q1-Q7 & Q9-Q13 staged implementations."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch
from torch.utils.data import DataLoader, Dataset

STAGED_SRC = Path(__file__).resolve().parents[1] / "src"
STAGED_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load_staged(modname: str, rel: str):
    path = STAGED_SRC / rel
    spec = importlib.util.spec_from_file_location(modname, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod
    spec.loader.exec_module(mod)
    return mod


class _EpochDataset(Dataset):
    def __init__(self, epoch_counter):
        self.epoch_counter = epoch_counter

    def __len__(self):
        return 4

    def __getitem__(self, idx):
        return int(self.epoch_counter.value) * 100 + int(idx)


class ApprovedDecisionsTests(unittest.TestCase):
    def test_bug025_separable_bicubic_matches_f_interpolate_and_determinism(self):
        pos_mod = _load_staged("staged_pos_embed", "models/pos_embed.py")
        torch.use_deterministic_algorithms(True)
        for src_hw, dst_hw, aa, ac in (
            ((14, 14), (16, 24), True, None),
            ((14, 14), (16, 24), False, False),
            ((56, 56), (64, 96), False, False),
            ((14, 14), (8, 12), True, False),
        ):
            x = torch.randn(1, 32, *src_hw, dtype=torch.float32, requires_grad=True)
            ref = torch.nn.functional.interpolate(x, size=dst_hw, mode="bicubic", align_corners=ac, antialias=aa)
            if torch.cuda.is_available():
                xg = x.detach().cuda().requires_grad_(True)
                out = pos_mod.deterministic_bicubic_interpolate_2d(xg, dst_hw, antialias=aa, align_corners=ac)
                gy = torch.randn_like(ref)
                ref.backward(gy)
                out.backward(gy.cuda())
                self.assertLess((out.detach().cpu() - ref.detach()).abs().max().item(), 5e-5)
                self.assertLess((xg.grad.detach().cpu() - x.grad.detach()).abs().max().item(), 5e-5)
            else:
                out = pos_mod.deterministic_bicubic_interpolate_2d(x, dst_hw, antialias=aa, align_corners=ac)
                self.assertTrue(torch.allclose(out, ref, atol=1e-6))

    def test_bug026_worker_loader_kwargs_and_shared_epoch_spawn(self):
        import os
        import shutil
        import subprocess
        with tempfile.TemporaryDirectory() as td:
            pkg = Path(td) / "experiments"
            pkg.mkdir()
            (pkg / "__init__.py").write_text("", encoding="utf-8")
            shutil.copy2(STAGED_SRC / "experiments" / "dataloader.py", pkg / "dataloader.py")
            script = (
                "from torch.utils.data import DataLoader, Dataset\n"
                "from experiments.dataloader import SharedEpoch, worker_loader_kwargs\n"
                "class DS(Dataset):\n"
                "    def __init__(self, ep): self.ep = ep\n"
                "    def __len__(self): return 4\n"
                "    def __getitem__(self, i): return int(self.ep.value) * 100 + int(i)\n"
                "if __name__ == '__main__':\n"
                "    kw0 = worker_loader_kwargs(0, pin_memory=True, device_type='cuda')\n"
                "    assert kw0['num_workers'] == 0 and 'prefetch_factor' not in kw0 and 'persistent_workers' not in kw0\n"
                "    kw4 = worker_loader_kwargs(4, pin_memory=True, device_type='cuda')\n"
                "    assert kw4['persistent_workers'] is True and kw4['prefetch_factor'] == 4 and kw4['pin_memory'] is True and kw4['multiprocessing_context'] == 'spawn'\n"
                "    ep = SharedEpoch(1)\n"
                "    loader = DataLoader(DS(ep), batch_size=2, shuffle=False, **worker_loader_kwargs(2, pin_memory=False, device_type='cpu', prefetch_factor=2))\n"
                "    b1 = sorted(int(v) for batch in loader for v in batch)\n"
                "    ep.set(2)\n"
                "    b2 = sorted(int(v) for batch in loader for v in batch)\n"
                "    assert b1 == [100, 101, 102, 103], b1\n"
                "    assert b2 == [200, 201, 202, 203], b2\n"
                "    del loader\n"
                "    print('SPAWN_SHARED_EPOCH_OK')\n"
            )
            runner = Path(td) / "run_spawn.py"
            runner.write_text(script, encoding="utf-8")
            env = dict(os.environ)
            env["PYTHONPATH"] = str(td) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
            proc = subprocess.run([sys.executable, str(runner)], env=env, capture_output=True, text=True, timeout=60)
            self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
            self.assertIn("SPAWN_SHARED_EPOCH_OK", proc.stdout)

    def test_option_b_selection_condition_foreground(self):
        staged_root = STAGED_SRC.parent
        for rel in ("configs/recipes/vit_supcon_pilot.json", "configs/recipes/hiera_mae_pilot.json"):
            data = json.loads((staged_root / rel).read_text(encoding="utf-8"))
            self.assertEqual(data["selection_condition"], "foreground", rel)
        import optimization
        if str(STAGED_SRC / "optimization") not in optimization.__path__:
            optimization.__path__.insert(0, str(STAGED_SRC / "optimization"))
        spec = importlib.util.spec_from_file_location("optimization.pilot_staged", STAGED_SRC / "optimization" / "pilot.py")
        pilot_mod = importlib.util.module_from_spec(spec)
        pilot_mod.__package__ = "optimization"
        sys.modules["optimization.pilot_staged"] = pilot_mod
        spec.loader.exec_module(pilot_mod)
        plan = pilot_mod.build_pilot_matrix("vit_supcon_stage1")
        self.assertEqual(plan["selection_condition"], "foreground")
        self.assertFalse(plan["unknown_test_samples_allowed_for_selection"])
        self.assertEqual(sorted({r["lr_multiplier"] for r in plan["runs"]}), [0.5, 1.0, 2.0])

    def test_sensitivity_report_deltas(self):
        sens_mod = _load_staged("staged_sensitivity", "experiments/sensitivity.py")
        rows = [
            {"instance_id": "a", "score": 1.0},
            {"instance_id": "b", "score": 0.8},
            {"instance_id": "c", "score": 0.2},
        ]
        rep = sens_mod.sensitivity_report(
            rows,
            flagged_instance_ids=["c"],
            metric_fn=lambda rs: {"mean_score": sum(r["score"] for r in rs) / len(rs)},
        )
        self.assertEqual(rep["counts"]["flagged"], 1)
        self.assertAlmostEqual(rep["primary"]["mean_score"], 2.0 / 3.0, places=6)
        self.assertAlmostEqual(rep["unflagged_only"]["mean_score"], 0.9, places=6)
        self.assertAlmostEqual(rep["delta_unflagged_minus_primary"]["mean_score"], 0.9 - 2.0 / 3.0, places=6)

    def test_sequential_train_queue_order_and_q8_block(self):
        spec = importlib.util.spec_from_file_location("staged_train_queue", STAGED_SCRIPTS / "train_queue.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        q = mod.build_queue(repeat=1)
        self.assertEqual(q["total_primary_runs"], 30)
        self.assertEqual(q["approved_architecture_order"], ["resnet50", "vit", "hiera", "convnextv2", "siglip2", "dinov3"])
        self.assertEqual(q["selection_condition"], "foreground")
        self.assertFalse(q["q8_production_budget_finalized"])
        self.assertFalse(q["launch_authorized"])
        self.assertEqual([r["architecture"] for r in q["runs"][0:5]], ["resnet50"] * 5)
        self.assertEqual([r["architecture"] for r in q["runs"][25:30]], ["dinov3"] * 5)
        with self.assertRaises(PermissionError):
            mod.main(["--launch"])

    def test_confirmed_near_dup_manifest_integrity(self):
        p = Path(".cache/pending-patches/bug024/confirmed_near_duplicate_exclusions_v1.json")
        if not p.is_file():
            self.skipTest("local near-dup manifest absent")
        import hashlib
        spec = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(spec["confirmed_pairs_count"]["total"], 14)
        self.assertEqual(spec["excluded_sources_count"], 28)
        self.assertEqual(spec["excluded_instances_count"], 28)
        digest = hashlib.sha256(
            json.dumps(
                {"excluded_source_ids": spec["excluded_source_ids"], "excluded_instance_ids": spec["excluded_instance_ids"]},
                sort_keys=True, separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        self.assertEqual(digest, spec["payload_sha256"])


if __name__ == "__main__":
    unittest.main()
