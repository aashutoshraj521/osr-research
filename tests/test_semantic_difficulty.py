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
from evaluate_study import _compare_reports, _publish_primary_scores, build_common_evaluation_plan
from osr.semantic import MANIFEST
from convnextv2.evaluate import FeatureArtifact
from osr.artifacts import Features, MODEL_FEATURES
from osr.detector import Detector
from siglip2.evaluate import CONCEPT_SCORES, concept_scores
from osr.config import METHODS, load_config
from osr.evaluation import calibrate, evaluate, metrics
from osr.reporting import export_semantic
from osr.semantic import approved_manifest, group_indices
from osr.summary import summarize_e1_e5_comparisons
from standard_vit.repro import digest, json_digest, write_json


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
                "reference_condition": "foreground",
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

    def test_parquet_exports_and_real_mls_for_all_six(self):
        with TemporaryDirectory() as tmp:
            for arch in ARCHITECTURES.values():
                model = arch["model_id"]
                width, norm = MODEL_FEATURES[model]
                classes = {"n0": 0, "n1": 1}
                identity = {"selection_condition": "foreground"}
                contract = {
                    "schema": 1, "experiment": arch["prefix"] + "-E5", "model_id": model, "seed_identity": 42,
                    "checkpoint_sha256": "a" * 64, "recipe_sha256": "b" * 64, "feature_transform_sha256": "c" * 64,
                    "dataset_sha256": json_digest(identity), "class_to_index": classes, "raw_logits_available": True,
                    "clean_checkout": True, "code_revision": "d" * 40, "software": {}, "normalization": norm,
                    "reference_condition": "foreground", "training_condition": "E5",
                }
                if model == "resnet50":
                    contract["training_condition"] = contract["experiment"]
                if model == "dinov3_vitb16":
                    contract["teacher_sha256"] = "e" * 64
                if model == "siglip2_base_patch16_224":
                    contract.update(text_cache_sha256="f" * 64, concept_scores=list(CONCEPT_SCORES), mcm_temperature=1.)
                metadata = {"osr": json.dumps({"feature_contract": contract})}

                def artifact(partitions, view):
                    test = "unknown_test" in partitions
                    labels = [0, 1, -1, -1] if test else [0, 1]
                    n = len(labels)
                    ids = [f"{sorted(partitions)[0]}-{i}" for i in range(n)]
                    batch = {"instance_id": ids, "source_image_id": ids, "source_split": ["val"] * n,
                             "wnid": [f"n{i}" for i in range(n)], "condition": [view] * n,
                             "partition": [("known_test" if i < 2 else "unknown_test") if test
                                           else next(iter(partitions)) for i in range(n)],
                             "difficulty": ["", "", "semantically_adjacent", "semantically_distant"][:n],
                             "label": torch.tensor(labels), "box_idx": torch.zeros(n, dtype=torch.int64)}
                    logits = torch.tensor([[.8, .1], [.1, .9], [.8, .4], [.3, .2]])[:n]
                    extras = concept_scores(logits, logits, 1.) if "concept_scores" in contract else None
                    path = Path(tmp) / f"{model}-{view}-{ids[0]}.parquet"
                    with path.open("wb") as stream, FeatureArtifact(stream, metadata) as sink:
                        sink(batch, torch.ones(n, width), logits, supplemental=extras)
                    samples = [SimpleNamespace(instance_id=ids[i], source_id=ids[i], source_split="val",
                                              wnid=f"n{i}", partition=batch["partition"][i],
                                              difficulty=batch["difficulty"][i], box_idx=0, label=labels[i])
                               for i in range(n)]
                    cohort = SimpleNamespace(identity=identity, classes=SimpleNamespace(classes=classes), samples=samples)
                    return Features([path], {str(path.resolve()): digest(path)}, cohort, partitions, view, 8)

                with self.subTest(model=model):
                    training = artifact({"known_train"}, "foreground")
                    detector = Detector.fit("mls", {**load_config(), "production_enabled": True}, training)
                    auth = SimpleNamespace(detector=detector, features=artifact({"known_validation"}, "foreground"),
                                           detector_sha256="b" * 64, approval_sha256="a" * 64,
                                           dataset_sha256=json_digest(identity))
                    cal = calibrate(auth)
                    for view in ("original", "foreground"):
                        auth.features = artifact({"known_test", "unknown_test"}, view)
                        scored = evaluate(auth, cal)
                        self.assertEqual(scored["metrics"]["difficulty"]["hard"]["unknown_rejection"], 0.)
                        self.assertEqual(scored["metrics"]["difficulty"]["easy"]["unknown_rejection"], 1.)
                        if model == "siglip2_base_patch16_224":
                            self.assertEqual(set(scored["metrics"]["native_concept_scores"]), set(CONCEPT_SCORES))
                            self.assertEqual(set(cal["native_concept_calibrations"]), set(CONCEPT_SCORES))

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

    def test_separate_pretrained_and_historical_reports(self):
        reference = report(self.rows, experiment="SIGLIP2-PRETRAINED")
        reference["identity"]["training_condition"] = None
        reference["calibration_payload_sha256"] = json_digest(reference["calibration"])
        summary = summarize_e1_e5_comparisons([reference])
        self.assertFalse(summary["comparisons"])
        self.assertTrue(summary["pretrained_reference"][0]["external_pretraining_unknown_class_exposure_possible"])
        historical = report(self.rows)
        historical["metrics"].pop("semantic_protocol")
        self.assertEqual(len(summarize_e1_e5_comparisons([historical])["comparisons"]), 6)
        with self.assertRaises(ValueError):
            summarize_e1_e5_comparisons([historical, reference])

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
        self.assertEqual(hard["source_bootstrap_ci95"]["class_balanced_unknown_rejection"], [1., 1.])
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

    def test_study_plan_and_full_score_reuse(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / "dataset.json"
            write_json(dataset, {"selection_condition": "foreground", "class_split": str(MANIFEST)})
            plan = build_common_evaluation_plan(data_path=dataset, output_dir=root)
            self.assertEqual(plan["primary_combinations"], 60)
            self.assertEqual(plan["semantic_group_count"], 1980)
            self.assertEqual(plan["full_osr_primary_source"], "verified_detector_scores")
            for item in plan["osr_detector_pipeline"]:
                self.assertIn(item["calibration_view"], {"original", "foreground"})
                self.assertEqual(item["calibration_partition"], "known_validation")
                self.assertEqual(item["fit_partition"], "known_train")
                self.assertEqual(set(item["evaluations"]), {"original", "foreground"})
            plan = build_common_evaluation_plan(data_path=dataset, output_dir=root, experiment="SIGLIP2-E3")
            plan["osr_detector_pipeline"] = [item for item in plan["osr_detector_pipeline"]
                                             if item["method"] in {"mls", "msp", "energy"}]
            for item in plan["osr_detector_pipeline"]:
                detector = Path(item["detector_path"])
                detector.parent.mkdir(parents=True, exist_ok=True)
                detector.write_bytes(item["method"].encode())
                for view, entry in item["evaluations"].items():
                    result = report(self.rows, view=view, method=item["method"])
                    result["detector_sha256"] = result["calibration"]["detector_sha256"] = digest(detector)
                    result["calibration_payload_sha256"] = json_digest(result["calibration"])
                    write_json(item["calibration_path"], result["calibration"])
                    result["calibration_sha256"] = digest(item["calibration_path"])
                    for group in (result["metrics"], *result["metrics"]["difficulty"].values()):
                        group.update(detector_sha256=result["detector_sha256"],
                                     calibration_sha256=result["calibration_sha256"])
                    plan["checkpoints"][0]["checkpoint_sha256"] = result["identity"]["checkpoint_sha256"]
                    write_json(entry["output_json"], result)
            summary, exports = _compare_reports(plan, root, 2, {})
            self.assertEqual(len(exports), 3)
            self.assertEqual(len(summary["comparisons"]), 36)
            self.assertEqual((summary, exports), _compare_reports(plan, root, 2, {}))
            logs = []
            _publish_primary_scores(plan, logs)
            _publish_primary_scores(plan, logs)
            self.assertEqual([e["status"] for e in logs[-2:]], ["reused_verified"] * 2)
            for cell in plan["primary_evaluations"]:
                result = json.loads(Path(cell["output_json"]).read_text(encoding="utf-8"))
                self.assertEqual(set(result["scores"]), {"mls", "msp", "energy"})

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
