"""CPU fixtures with frozen class identities and synthetic scores only."""

from collections import Counter
from copy import deepcopy
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from experiments.study_registry import ARCHITECTURES
from osr.artifacts import MODEL_FEATURES
from osr.config import METHODS, load_config
from osr.evaluation import calibrate, evaluate, metrics
from osr.reporting import export_semantic
from osr.semantic import approved_manifest, group_indices
from osr.summary import summarize_e1_e5_comparisons
from standard_vit.repro import json_digest


def fixture_rows(manifest):
    rows = []
    for label, wnid in enumerate(manifest["known_test"] + manifest["unknown_test"]):
        known = label < 700
        rows.append({
            "instance_id": wnid, "source_image_id": "source-" + wnid, "wnid": wnid,
            "label": label if known else -1, "prediction": label if known else 0,
            "partition": "known_test" if known else "unknown_test", "condition": "original",
            "difficulty": manifest["unknown_difficulty"].get(wnid, ""),
            "score": .75 if known else (.25 if manifest["unknown_difficulty"][wnid] == "semantically_distant" else .75),
        })
    return rows


def report(rows, experiment="SIGLIP2-E3", view="original", model="siglip2_base_patch16_224", method="mls"):
    identity = {"class_to_index": {r["wnid"]: r["label"] for r in rows if r["label"] >= 0},
                "model_id": model, "training_condition": experiment[-2:], "experiment": experiment,
                "checkpoint_sha256": json_digest(experiment), "seed_identity": 42, "dataset_sha256": "a" * 64}
    config = load_config()
    detector_hash = json_digest([experiment, method])

    def batches(artifact, predictions=True):
        scored = artifact.rows
        scores = np.asarray([r["score"] for r in scored])
        yield SimpleNamespace(rows=scored, knownness=scores, detector_class=np.zeros(len(scored), dtype=int),
                              sensitivity_scores={"5": scores} if method == "knn" else {})

    detector = SimpleNamespace(config=config, identity=identity, method=method,
                               training={"sha256": ["b" * 64]}, score=batches)
    features = SimpleNamespace(classes=identity["class_to_index"], count=20, view="foreground",
                               reference_view="foreground", partitions={"known_validation"},
                               fingerprints=["c" * 64], parameter_sha="d" * 64, verify_unchanged=lambda: None,
                               rows=[{"partition": "known_validation", "score": .5, "label": 0} for _ in range(20)])
    auth = SimpleNamespace(detector=detector, features=features, detector_sha256=detector_hash,
                           dataset_sha256=identity["dataset_sha256"], approval_sha256="e" * 64)
    cal = calibrate(auth)
    features.count = len(rows)
    features.view = view
    features.partitions = {"known_test", "unknown_test"}
    features.rows = [{**r, "condition": view} for r in rows]
    verification = {"kind": "real_feature_verification", "status": "passed", "detector_sha256": detector_hash,
                    "classifier_parameters_sha256": features.parameter_sha}
    return evaluate(auth, cal, verification)


class SemanticDifficultyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = approved_manifest()
        cls.rows = fixture_rows(cls.manifest)

    def test_frozen_tiers_and_identical_known_instances(self):
        self.assertEqual(Counter(self.manifest["unknown_difficulty"].values()),
                         {"semantically_distant": 100, "semantically_adjacent": 100})
        self.assertEqual(len(self.manifest["unknown_validation"]), 100)
        groups = group_indices(self.rows, 700, manifest=self.manifest, view="original")
        for group, size in (("overall", 900), ("easy", 800), ("hard", 800)):
            indices = groups[group]
            self.assertEqual(len(indices), size)
            self.assertEqual([i for i in indices if i < 700], list(range(700)))
        result = metrics(self.rows, 700, .5)
        self.assertEqual(result["unknown_classes"], 200)
        self.assertEqual(result["easy_minus_hard"], {"auroc": .5, "auoscr": .5, "unknown_rejection": 1.})
        self.assertEqual(result["difficulty"]["hard"]["most_confused_known_classes"][0]["count"], 100)
        self.assertGreater(result["proximity_analysis"]["spearman_wu_palmer_vs_false_acceptance"], 0)
        self.assertIsNone(result["difficulty"]["easy"]["proximity_analysis"]["spearman_wu_palmer_vs_false_acceptance"])

    def test_tied_scores_operational_vs_sweep_and_class_balance(self):
        rows = [
            ("a", 0, 0, .8, ""), ("b", 1, 0, .4, ""), ("x", -1, 1, .8, "easy"),
            ("y", -1, 0, .2, "easy"), ("y", -1, 1, .2, "easy"), ("z", -1, 0, .4, "hard"),
        ]
        samples = [{"instance_id": str(i), "source_image_id": wnid, "wnid": wnid, "label": label,
                    "prediction": pred, "score": score, "difficulty": difficulty,
                    "partition": "known_test" if label >= 0 else "unknown_test"}
                   for i, (wnid, label, pred, score, difficulty) in enumerate(rows)]
        result = metrics(samples, 2, .8)
        hard = result["difficulty"]["hard"]
        self.assertEqual(hard["auroc"], .75)
        self.assertEqual(hard["auoscr"], .5)
        self.assertAlmostEqual(hard["pr_auc"], .5 + .25 * (1 + 2 / 3))
        self.assertEqual(hard["tnr_at_95_tpr"], 0)
        self.assertEqual(hard["unknown_rejection"], 1)
        self.assertEqual(hard["known_correct_and_accepted_count"], 1)
        self.assertEqual(hard["balanced_accuracy"], .5)
        self.assertAlmostEqual(hard["macro_f1"], 1 / 3)
        self.assertEqual(result["difficulty"]["easy"]["class_balanced_unknown_rejection"], .5)
        self.assertAlmostEqual(result["difficulty"]["easy"]["unknown_rejection"], 2 / 3)
        self.assertEqual(result["unknown_sources"], 3)

    def test_invalid_rows_and_frozen_manifest(self):
        for change in ({"difficulty": ""}, {"difficulty": "hard"}, {"partition": "unknown_validation"},
                       {"source_image_id": self.rows[0]["source_image_id"]}, {"instance_id": self.rows[0]["instance_id"]}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                metrics([*self.rows[:-1], {**self.rows[-1], **change}], 700, .5)
        with self.assertRaises(ValueError):
            metrics(self.rows[:-1], 700, .5)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            spec = deepcopy(self.manifest)
            spec["semantic_metrics"][self.rows[-1]["wnid"]]["wu_palmer"] = .123456789
            path.write_text(json.dumps(spec), encoding="utf-8")
            with self.assertRaises(ValueError):
                approved_manifest(path)

    def test_all_architectures_and_detectors_share_protocol(self):
        self.assertEqual({v["model_id"] for v in ARCHITECTURES.values()}, set(MODEL_FEATURES))
        for i, method in enumerate(METHODS):
            arch = list(ARCHITECTURES.values())[i % 6]
            exp = arch["prefix"] + "-E5"
            with self.subTest(method=method):
                reports = [report(self.rows, exp, view, arch["model_id"], method)
                           for view in ("original", "foreground")]
                for item in reports:
                    for group in (item["metrics"], *item["metrics"]["difficulty"].values()):
                        self.assertEqual(group["threshold"], .5)
                        self.assertEqual(group["detector_sha256"], item["detector_sha256"])
                        self.assertEqual(group["calibration_sha256"], item["calibration_sha256"])
                    self.assertEqual(item["metrics"]["auoscr"], .75)
                self.assertEqual(reports[0]["calibration"], reports[1]["calibration"])
                summarize_e1_e5_comparisons(reports)
        self.assertFalse(torch.cuda.is_initialized())

    def test_paired_bootstrap_and_provenance(self):
        left = report(self.rows)
        changed = [{**row, "score": .25} if row["difficulty"] == "semantically_adjacent" else row
                   for row in self.rows]
        right = report(changed, "SIGLIP2-E4")
        summary = summarize_e1_e5_comparisons([left, right], bootstrap=10)
        pair = next(p for p in summary["comparisons"] if p["comparison"] == "E3_vs_E4")
        hard = pair["semantic_effects"]["hard"]
        self.assertEqual(hard["right_minus_left"]["auoscr"], .5)
        self.assertEqual(hard["source_bootstrap_ci95"]["unknown_rejection"], [1., 1.])
        gap = pair["semantic_effects"]["easy_minus_hard"]
        self.assertEqual(gap["source_bootstrap_ci95"]["auroc"], [-.5, -.5])
        self.assertEqual(summary, summarize_e1_e5_comparisons([right, left], bootstrap=10))
        for key in ("threshold", "dataset_sha256", "calibration_sha256", "detector_sha256"):
            bad = report(self.rows, view="foreground")
            bad[key] = .1 if key == "threshold" else "0" * 64
            with self.subTest(key=key), self.assertRaises(ValueError):
                summarize_e1_e5_comparisons([left, bad])
        with self.assertRaises(ValueError):
            summarize_e1_e5_comparisons([left, left])

    def test_csv_plots_and_resume(self):
        left, right = report(self.rows), report(self.rows, "SIGLIP2-E4")
        summary = summarize_e1_e5_comparisons([left, right], bootstrap=3)
        sources = [(r, json_digest(r)) for r in (left, right)]
        with TemporaryDirectory() as tmp:
            bundle = export_semantic(tmp, sources, summary)
            index = json.loads(Path(bundle["path"]).read_text(encoding="utf-8"))
            self.assertEqual(len(index["cells"]), 2)
            root = Path(bundle["path"]).parent
            with (root / "metrics.csv").open(encoding="utf-8") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 6)
            self.assertTrue((root / "paired.csv").is_file())
            self.assertTrue((root / "classes.csv").is_file())
            self.assertEqual(len(list(root.glob("*.png"))), 2)
            self.assertEqual(bundle, export_semantic(tmp, sources, summary))
            (root / "metrics.csv").write_text("changed", encoding="utf-8")
            with self.assertRaises(ValueError):
                export_semantic(tmp, sources, summary)


if __name__ == "__main__":
    unittest.main()
