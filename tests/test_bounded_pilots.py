"""Unit tests for scripts/run_bounded_pilots.py guardrails and subset integrity."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from standard_vit.data import Sample


def _load_pilots():
    spec = importlib.util.spec_from_file_location("run_bounded_pilots_test", SCRIPTS / "run_bounded_pilots.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_rows():
    rows = []
    for lbl in range(3):
        for i in range(6):
            src = f"cls{lbl}_src{i}"
            rows.append(
                Sample(
                    instance_id=f"{src}__box_00",
                    source_id=src,
                    source_split="train",
                    box_idx=0,
                    wnid=f"n0000000{lbl}",
                    label=lbl,
                    partition="known_train",
                    original=Path(f"{src}.jpg"),
                    foreground=Path(f"{src}.png"),
                    annotation=Path(f"{src}.xml"),
                    difficulty="",
                    source_digest="a" * 64,
                    foreground_digest="b" * 64,
                    annotation_digest="c" * 64,
                )
            )
    rows.append(
        Sample(
            instance_id="unk__box_00",
            source_id="unk",
            source_split="validation",
            box_idx=0,
            wnid="n99999999",
            label=-1,
            partition="unknown_test",
            original=Path("u.jpg"),
            foreground=Path("u.png"),
            annotation=Path("u.xml"),
            difficulty="distant",
            source_digest="a" * 64,
            foreground_digest="b" * 64,
            annotation_digest="c" * 64,
        )
    )
    return rows


class BoundedPilotsGuardrailTests(unittest.TestCase):
    def test_corrected_budget_counts_prior_usage_and_detects_interruption(self):
        mod = _load_pilots()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "ledger.json"
            ledger = mod.ComparisonLedger(path, {"seconds": 27937.23}, 24.0)
            self.assertAlmostEqual(ledger.remaining_seconds, 58462.77)
            with self.assertRaises(RuntimeError):
                ledger.ensure_budget(58463, "overrun")
            ledger.begin("dinov3:ssl:original")
            with self.assertRaisesRegex(ValueError, "Unreconciled"):
                mod.reconcile_ledger(path)
            ledger.finish(diverged=False)
            self.assertEqual(len(mod.reconcile_ledger(path)["entries"]), 1)
            with self.assertRaises(FileExistsError):
                mod.ComparisonLedger(path, {"seconds": 27937.23}, 24.0)

    def test_paired_masks_and_ssl_parent_integrity(self):
        mod = _load_pilots()
        config = mod.load_dinov3_config(ROOT / "configs/dinov3.json")
        large = mod._matched_masks(config, "dinov3:ssl", 1, 0, 16, 2, 14).reshape(2, 16, -1)
        small = [mod._matched_masks(config, "dinov3:ssl", 1, offset, 4, 2, 14).reshape(2, 4, -1)
                 for offset in range(0, 16, 4)]
        self.assertTrue(torch.equal(large, torch.cat(small, dim=1)))
        self.assertEqual(int(large.any(dim=2).sum()), 16)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "ssl.pt"
            model = torch.nn.Module()
            model.teacher = torch.nn.Linear(2, 2)
            model.anchor = torch.nn.Linear(2, 2)
            model.refresh_anchor = lambda: model.anchor.load_state_dict(model.teacher.state_dict())
            state = {k: v for k, v in model.state_dict().items() if not k.startswith("anchor.")}
            mod._save_timed(path, {"model": state, "condition": "original", "stage": "dinov3:ssl",
                                   "lr_scaling": "sqrt_wrt_1024_once"})
            sha = mod.digest(path)
            mod._load_ssl_parent(model, path, sha, "original")
            self.assertTrue(torch.equal(model.teacher.weight, model.anchor.weight))
            with self.assertRaisesRegex(ValueError, "view"):
                mod._load_ssl_parent(model, path, sha, "foreground")
            with self.assertRaisesRegex(ValueError, "digest"):
                mod._load_ssl_parent(model, path, "0" * 64, "original")

    def test_unauthorized_execution_fails_before_creating_output(self):
        mod = _load_pilots()
        with tempfile.TemporaryDirectory() as td:
            output = Path(td) / "pilot"
            with self.assertRaises(SystemExit) as error:
                mod.main(["--output-dir", str(output)])
            self.assertEqual(error.exception.code, 2)
            self.assertFalse(output.exists())

    def test_refuses_production_runs_directory(self):
        mod = _load_pilots()
        with self.assertRaises(PermissionError):
            mod._guard_output_dir(Path("C:/OSR-Training/runs"))
        with self.assertRaises(PermissionError):
            mod._guard_output_dir(Path("C:/OSR-Training/runs/resnet50/pilot"))

    def test_budget_ledger_enforces_24h_cap(self):
        mod = _load_pilots()
        with tempfile.TemporaryDirectory() as td:
            ledger = mod.BudgetLedger(Path(td) / "ledger.json", max_hours=1.0)
            ledger.record("step1", 3000.0)
            self.assertAlmostEqual(ledger.remaining_seconds, 600.0, places=3)
            with self.assertRaises(RuntimeError):
                ledger.ensure_budget(601.0, "step2")

    def test_subset_is_deterministic_balanced_and_forbids_unknown_test(self):
        mod = _load_pilots()
        rows = _make_rows()
        with self.assertRaisesRegex(ValueError, "forbidden"):
            mod.select_balanced_source_grouped_subset(rows, partition="unknown_test", per_class=1, num_classes=3)
        s1 = mod.select_balanced_source_grouped_subset(rows, partition="known_train", per_class=4, num_classes=3)
        s2 = mod.select_balanced_source_grouped_subset(rows, partition="known_train", per_class=4, num_classes=3)
        self.assertEqual([r.instance_id for r in s1], [r.instance_id for r in s2])
        self.assertEqual(len(s1), 12)
        for lbl in range(3):
            self.assertEqual(sum(1 for r in s1 if r.label == lbl), 4)
        self.assertEqual(len({r.source_id for r in s1}), 12)


if __name__ == "__main__":
    unittest.main()
