"""Evaluate the two shared logit scorers in a single pass over each partition."""

import numpy as np

from convnextv2.evaluate import FeatureArtifact, batches_for
from standard_vit.metrics import calibration_threshold, evaluate_test_rows, predict_rows
from standard_vit.repro import atomic_write


def quantiles(rows):
    return dict(zip(("min", "p05", "median", "p95", "max"),
                    np.quantile([row["score"] for row in rows], [0, .05, .5, .95, 1]).tolist()))


def score_results(calibration, test, classes):
    threshold = calibration_threshold(calibration)
    known = [row for row in test if row["partition"] == "known_test"]
    unknown = [row for row in test if row["partition"] == "unknown_test"]
    groups = sorted({row["difficulty"] for row in unknown if row["difficulty"]})
    return {
        **evaluate_test_rows(test, classes, threshold),
        "greater_is_known": True, "threshold": threshold, "calibration_size": len(calibration),
        "score_quantiles": {name: quantiles(rows) for name, rows in (
            ("known_validation", calibration), ("known_test", known), ("unknown_test", unknown)) if rows},
        "by_difficulty": {
            group: evaluate_test_rows(known + [row for row in unknown if row["difficulty"] == group],
                                      classes, threshold)["unknown_detection"] for group in groups
        },
        "unknown_test_without_difficulty": sum(not row["difficulty"] for row in unknown),
    }


def energy_rows(rows):
    return [{**row, "score": row["additional_scores"]["energy"]} for row in rows]


def evaluate(model, validation, test, base, device, output, metadata, temperature):
    settings = dict(score="mls", additional_scores=("energy",), temperature=temperature, include_logits=False)
    calibration = predict_rows(model, batches_for(validation, base, device), device, **settings)
    # Validate calibration before writing test artifacts.
    calibration_energy = energy_rows(calibration)
    calibration_threshold(calibration)
    calibration_threshold(calibration_energy)
    count = len(base["class_to_index"])
    result = {}

    def write(stream):
        with FeatureArtifact(stream, metadata) as sink:
            test_rows = predict_rows(model, batches_for(test, base, device), device, feature_sink=sink, **settings)
        result.update(
            mls=score_results(calibration, test_rows, count),
            energy={**score_results(calibration_energy, energy_rows(test_rows), count),
                    "temperature": temperature, "knownness_convention": "negative_energy"},
            test_size=len(test_rows), feature_artifact=str(output.resolve()),
        )

    atomic_write(output, write)
    return result
