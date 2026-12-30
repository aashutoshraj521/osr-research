"""Evaluate the two shared logit scorers in a single pass over each partition."""

import numpy as np
import torch

from convnextv2.evaluate import FeatureArtifact, batches_for
from standard_vit.metrics import calibration_threshold, evaluate_test_rows, predict_rows
from standard_vit.repro import atomic_write
from standard_vit.config import read_json
from experiments.conditions import normalize_uint8_to_chw_float32


@torch.inference_mode()
def dynamic_probes(model, dataset, spec_path, device):
    spec = read_json(spec_path)
    if not isinstance(spec, list) or not spec:
        raise ValueError("Supply a list of dynamic probe requests")
    options = {"allow_oracle", "occlusion_target", "occlusion_fraction", "occlusion_fill",
               "silhouette_variant", "donor_wnid", "bg_only_fill"}
    indices = {row.instance_id: i for i, row in enumerate(dataset.rows)}
    records = []
    for entry in spec:
        overrides = entry.get("options", {})
        if (set(entry) - {"mode", "instance_ids", "options"} or set(overrides) - options
                or not entry["instance_ids"] or len(set(entry["instance_ids"])) != len(entry["instance_ids"])):
            raise ValueError("Invalid dynamic probe options or instance identities")
        for iid in entry["instance_ids"]:
            sample = dataset.diagnostic(indices[iid], entry["mode"], **overrides)
            image = torch.from_numpy(normalize_uint8_to_chw_float32(sample.image))
            score, prediction = model(image[None].to(device)).float().max(dim=1)
            records.append({**sample.metadata, "primary_metric_allowed": False, "instance_id": iid,
                            "prediction": int(prediction), "mls": float(score)})
    return {"diagnostic_only": True, "results": records}


def quantiles(rows):
    return dict(zip(("min", "p05", "median", "p95", "max"),
                    np.quantile([row["score"] for row in rows], [0, .05, .5, .95, 1]).tolist()))


def score_results(calibration, test, classes, *, method="mls", identity=None):
    from osr.evaluation import secondary_scores

    threshold = calibration_threshold(calibration)
    known = [row for row in test if row["partition"] == "known_test"]
    unknown = [row for row in test if row["partition"] == "unknown_test"]
    groups = sorted({row["difficulty"] for row in unknown if row["difficulty"]})
    return {
        **evaluate_test_rows(test, classes, threshold),
        **secondary_scores(calibration, test, classes, threshold, method=method, identity=identity),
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
            mls=score_results(calibration, test_rows, count, identity=base),
            energy={**score_results(calibration_energy, energy_rows(test_rows), count, method="energy", identity=base),
                    "temperature": temperature, "knownness_convention": "negative_energy"},
            test_size=len(test_rows), feature_artifact=str(output.resolve()),
        )

    atomic_write(output, write)
    return result
