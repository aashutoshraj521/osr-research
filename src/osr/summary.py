"""Matched-checkpoint effects and an optional paired source-cluster bootstrap."""

from collections import defaultdict

import numpy as np

from standard_vit.repro import seed
from .evaluation import metrics


ENDPOINTS = ("closed_set_top1", "auroc", "auoscr", "fpr_at_95_tpr", "tnr_at_95_tpr",
             "known_acceptance", "unknown_rejection", "unknown_false_acceptance", "known_correct_and_accepted")


def match_rows(original, foreground, *, same_view=True):
    def row_index(report):
        indexed = {row["instance_id"]: row for row in report["rows"]}
        if len(indexed) != len(report["rows"]):
            raise ValueError("Duplicate instance in evaluation report")
        return indexed

    left, right = row_index(original), row_index(foreground)
    if left.keys() != right.keys():
        raise ValueError("Paired evaluations require the same held-out instance identities")
    fields = ("source_image_id", "label", "wnid", "partition", "difficulty")
    if same_view:
        fields += ("condition",)
    matched = []
    for instance in sorted(left):
        a, b = left[instance], right[instance]
        if any(a[field] != b[field] for field in fields):
            raise ValueError(f"Paired evaluation row metadata differs: {instance}")
        matched.append((a, b))
    return matched


def bootstrap_pair(matched, original, foreground, iterations, run):
    groups = defaultdict(lambda: defaultdict(list))
    for a, b in matched:
        groups[a["partition"]][a["source_image_id"]].append((a, b))
    known_sources = set(groups["known_test"])
    if not known_sources or not groups["unknown_test"] or known_sources & groups["unknown_test"].keys():
        raise ValueError("Grouped bootstrap requires independent known and unknown test source clusters")
    strata = [[source_rows for _, source_rows in sorted(sources.items())] for sources in groups.values()]
    rng = np.random.default_rng(seed("osr_bootstrap", run=run, stream="paired_source"))
    classes = len(original["identity"]["class_to_index"])
    deltas = []
    for _ in range(iterations):
        draw = [pair for stratum in strata for selected in rng.integers(0, len(stratum), size=len(stratum))
                for pair in stratum[selected]]
        a, b = zip(*draw, strict=True)
        left = metrics(a, classes, original["threshold"], curves=False)
        right = metrics(b, classes, foreground["threshold"], curves=False)
        deltas.append([right[key] - left[key] for key in ENDPOINTS])
    return {key: np.quantile(np.asarray(deltas)[:, i], [.025, .975]).tolist()
            for i, key in enumerate(ENDPOINTS)}


def rejection_consistency(reports):
    keys = ("detector_sha256", "dataset_sha256", "method", "score_protocol_sha256")
    checks = defaultdict(dict)
    for report in reports:
        key = tuple(report[field] for field in keys)
        if report["view"] in checks[key]:
            raise ValueError("Duplicate test view for one detector checksum")
        checks[key][report["view"]] = report
    result = []
    for key, views in sorted(checks.items()):
        if views.keys() != {"original", "foreground"}:
            continue
        a, b = views["original"], views["foreground"]
        if a["calibration"] != b["calibration"] or a["threshold"] != b["threshold"]:
            raise ValueError("Paired view evaluations used different calibration evidence or thresholds")
        per_partition = defaultdict(lambda: [0, 0, 0, 0])
        for left, right in match_rows(a, b, same_view=False):
            a_reject, b_reject = left["score"] < a["threshold"], right["score"] < b["threshold"]
            counts = per_partition[left["partition"]]
            counts[2 * int(a_reject) + int(b_reject)] += 1
        result.append({**dict(zip(keys, key, strict=True)),
                       "order": ["accept_both", "foreground_only_rejected", "original_only_rejected", "reject_both"],
                       "counts": dict(per_partition)})
    return result


def summarize(reports, bootstrap=0):
    if bootstrap < 0:
        raise ValueError("Bootstrap iteration count must be nonnegative")
    experiments = defaultdict(dict)
    reference = []
    dynamic = []
    for report in reports:
        if report.get("kind") != "osr_evaluation" or report.get("schema") != 1:
            raise ValueError("Expected completed OSR evaluation reports")
        identity = report["identity"]
        condition = identity["training_condition"]
        if (identity["model_id"] == "resnet50" and condition in
                {f"RESNET-E{index}-v2" for index in range(1, 6)}):
            dynamic.append({"profile": condition, "view": report["view"], "method": report["method"],
                            "seed": identity["seed_identity"], "metrics": report["metrics"]})
            continue
        if condition is None:
            reference.append({"model": identity["model_id"], "view": report["view"], "method": report["method"],
                              "seed": identity["seed_identity"], "metrics": report["metrics"]})
            continue
        key = (identity["model_id"], report["method"], report["view"], report["dataset_sha256"],
               identity["recipe_sha256"], report["score_protocol_sha256"], identity["stage"])
        repeat = identity["seed_identity"]
        cells = experiments[key].setdefault(repeat, {})
        if condition not in {"original", "foreground"} or condition in cells:
            raise ValueError(f"Invalid or duplicate paired evaluation cell: {key}, {repeat}, {condition}")
        cells[condition] = report
    effects = []
    for key, repeats in sorted(experiments.items()):
        pairs, incomplete = [], []
        for repeat, conditions in sorted(repeats.items(), key=lambda item: str(item[0])):
            if conditions.keys() != {"original", "foreground"}:
                incomplete.append({"seed": repeat, "available_conditions": sorted(conditions)})
                continue
            original, foreground = conditions["original"], conditions["foreground"]
            matched = match_rows(original, foreground)
            values = {name: foreground["metrics"][name] - original["metrics"][name] for name in ENDPOINTS}
            pairs.append({"seed": repeat, "original_checkpoint": original["identity"]["checkpoint_sha256"],
                          "foreground_checkpoint": foreground["identity"]["checkpoint_sha256"],
                          "original_metrics": {name: original["metrics"][name] for name in ENDPOINTS},
                          "foreground_metrics": {name: foreground["metrics"][name] for name in ENDPOINTS},
                          "foreground_minus_original": values, "source_bootstrap_ci95": (
                              bootstrap_pair(matched, original, foreground, bootstrap, str((key, repeat)))
                              if bootstrap else None)})
        estimates = {}
        if pairs:
            for name in ENDPOINTS:
                values = [pair["foreground_minus_original"][name] for pair in pairs]
                estimates[name] = {"mean": float(np.mean(values)),
                                   "sample_sd": float(np.std(values, ddof=1)) if len(values) > 1 else None}
        effects.append({"model": key[0], "method": key[1], "test_view": key[2], "dataset_sha256": key[3],
                        "recipe_sha256": key[4], "score_protocol_sha256": key[5], "stage": key[6], "individual_seeds": pairs,
                        "incomplete_pairs": incomplete, "across_seed_summary": estimates})
    return {"schema": 1, "primary_endpoint": "auoscr", "bootstrap_iterations": bootstrap,
            "paired_effects": effects, "pretrained_reference": reference,
            **({"dynamic_resnet50_results": dynamic} if dynamic else {}),
            "cross_view_rejection": rejection_consistency(reports)}
