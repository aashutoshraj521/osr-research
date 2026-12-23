"""Focused checkpoint policy checks without dataset or training execution."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from experiments.checkpointing import CheckpointManager, classification_validation, publish_checkpoint, restore_best
from standard_vit.repro import atomic_write, digest


class CheckpointPolicyTests(unittest.TestCase):
    def test_selection_ties_and_resume(self):
        manager = CheckpointManager(patience=2)
        def record(epoch, accuracy, loss, monitor):
            return monitor.observe(epoch, {"validation_balanced_accuracy": accuracy,
                "validation_loss": loss, "validation_auroc": 1.0 / epoch})
        self.assertTrue(record(1, .6, .4, manager))
        self.assertTrue(record(2, .6001, .4, manager))
        manager = CheckpointManager(patience=2, state=copy.deepcopy(manager.state))
        self.assertTrue(record(3, .6001, .3, manager))
        self.assertEqual(manager.state["best_epoch"], 3)
        self.assertTrue(manager.stopped)
        self.assertFalse(record(4, .6001, .3, manager))
        self.assertEqual(manager.state["best_epoch"], 3)

    def test_minimization_and_warmup(self):
        manager = CheckpointManager(classification=False, patience=2, min_delta=.1, warmup=3)
        for epoch, loss in enumerate([1., .99, .98, .97, .96], 1):
            self.assertTrue(manager.observe(epoch, {"validation_loss": loss}))
            self.assertEqual(manager.stopped, epoch == 5)
        self.assertEqual(manager.state["best_epoch"], 5)

    def test_atomic_snapshot_and_best_integrity(self):
        model = torch.nn.BatchNorm1d(2)
        with tempfile.TemporaryDirectory() as directory:
            source, best = [Path(directory) / name for name in ("slot.pt", "best.pt")]
            atomic_write(source, lambda stream: torch.save({"model": model.state_dict()}, stream))
            publish_checkpoint(source, best)
            sha = digest(best)
            with torch.no_grad():
                model.weight.fill_(7)
                model.running_mean.fill_(8)
            atomic_write(source, lambda stream: torch.save({"model": model.state_dict()}, stream))
            restore_best(model, best, sha)
            self.assertTrue(torch.equal(model.weight, torch.ones(2)))
            self.assertTrue(torch.equal(model.running_mean, torch.zeros(2)))
            best.unlink()
            with self.assertRaisesRegex(ValueError, "Missing or corrupt"):
                restore_best(model, best, sha)

    def test_unknown_test_rejected_before_forward(self):
        model = torch.nn.Identity()
        with self.assertRaisesRegex(ValueError, "approved validation partitions"):
            classification_validation(model, [{"label": torch.tensor([-1]), "partition": ["unknown_test"]}], torch.device("cpu"))

    def test_dataset_level_monitoring(self):
        batches = [
            {"image": torch.tensor([[9., 0.], [8., 0.], [0., 6.]]), "label": torch.tensor([0, 0, 0]),
             "partition": ["known_validation"] * 3},
            {"image": torch.tensor([[0., 7.], [.1, .2]]), "label": torch.tensor([1, -1]),
             "partition": ["known_validation", "unknown_validation"]},
        ]
        metrics = classification_validation(torch.nn.Identity(), batches, torch.device("cpu"))
        self.assertAlmostEqual(metrics["validation_balanced_accuracy"], 5 / 6)
        self.assertEqual(metrics["validation_auroc"], 1.)
        self.assertAlmostEqual(metrics["validation_oscr"], .75)
        self.assertEqual(metrics["validation_pr_auc"], 1.)
        self.assertIsNone(classification_validation(torch.nn.Identity(), batches[:1], torch.device("cpu"))["validation_auroc"])


if __name__ == "__main__":
    unittest.main()
