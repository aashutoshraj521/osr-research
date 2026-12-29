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


SIX_COMPARISONS = (
    ("E1", "E2"),
    ("E2", "E3"),
    ("E3", "E4"),  # Primary geometry-matched background-removal comparison.
    ("E4", "E5"),
    ("E1", "E4"),
    ("E1", "E5"),
)


def _extract_condition(identity: dict) -> str | None:
    """Normalize training condition/experiment to canonical E1-E5 when possible."""
    tc = str(identity.get("training_condition") or "")
    exp = str(identity.get("experiment") or "")
    for candidate in (tc, exp):
        for cond in ("E1", "E2", "E3", "E4", "E5"):
            if candidate == cond or candidate.endswith(f"-{cond}") or f"-{cond}-" in candidate:
                return cond
    return None


def summarize_e1_e5_comparisons(
    reports: list[dict],
    *,
    bootstrap: int = 0,
    scalar_representation_metrics: dict[tuple[str, str, str, str], dict[str, float | None]] | None = None,
) -> dict:
    """Compare all six approved E1-E5 pairs (prioritizing geometry-matched E3 vs E4).

    Strictly matches architecture, seed, test view, and exact instance identities.
    Compares scalar metrics only — never embedding coordinates or cross-model cosines.
    """
    if bootstrap < 0:
        raise ValueError("Bootstrap iteration count must be nonnegative")
    grouped: dict[tuple[str, str, str, str, str], dict[str, dict]] = defaultdict(dict)
    for report in reports:
        if report.get("kind") != "osr_evaluation" or report.get("schema") != 1:
            raise ValueError("Expected completed OSR evaluation reports")
        identity = report["identity"]
        cond = _extract_condition(identity)
        if cond is None:
            continue
        key = (
            identity["model_id"],
            report["method"],
            report["view"],
            str(identity["seed_identity"]),
            report["score_protocol_sha256"],
        )
        if cond in grouped[key]:
            raise ValueError(f"Duplicate condition {cond} for comparison group {key}")
        grouped[key][cond] = report

    rep_map = scalar_representation_metrics or {}
    comparisons = []
    for key, by_cond in sorted(grouped.items()):
        model_id, method, view, seed_id, proto_sha = key
        for left_cond, right_cond in SIX_COMPARISONS:
            if left_cond not in by_cond or right_cond not in by_cond:
                comparisons.append({
                    "comparison": f"{left_cond}_vs_{right_cond}",
                    "priority": "primary_geometry_matched" if (left_cond, right_cond) == ("E3", "E4") else "approved_secondary",
                    "model_id": model_id,
                    "method": method,
                    "test_view": view,
                    "seed": seed_id,
                    "score_protocol_sha256": proto_sha,
                    "status": "incomplete",
                    "missing_conditions": [c for c in (left_cond, right_cond) if c not in by_cond],
                })
                continue
            left_rep, right_rep = by_cond[left_cond], by_cond[right_cond]
            matched = match_rows(left_rep, right_rep, same_view=True)
            known_classes_present = sorted({a["label"] for a, _ in matched if a["label"] >= 0})
            total_classes = len(left_rep["identity"]["class_to_index"])
            deltas = {name: right_rep["metrics"][name] - left_rep["metrics"][name] for name in ENDPOINTS}
            ci95 = (
                bootstrap_pair(matched, left_rep, right_rep, bootstrap, f"{key}:{left_cond}:{right_cond}")
                if bootstrap else None
            )

            # Scalar representation quality delta (NEVER coordinates or cross-model cosine).
            rep_left = rep_map.get((model_id, left_cond, view, seed_id))
            rep_right = rep_map.get((model_id, right_cond, view, seed_id))
            scalar_rep_deltas = None
            if rep_left is not None and rep_right is not None:
                scalar_rep_deltas = {
                    k: (
                        (rep_right[k] - rep_left[k])
                        if (isinstance(rep_left.get(k), (int, float)) and isinstance(rep_right.get(k), (int, float)))
                        else None
                    )
                    for k in sorted(set(rep_left) | set(rep_right))
                }

            comparisons.append({
                "comparison": f"{left_cond}_vs_{right_cond}",
                "priority": "primary_geometry_matched" if (left_cond, right_cond) == ("E3", "E4") else "approved_secondary",
                "model_id": model_id,
                "method": method,
                "test_view": view,
                "seed": seed_id,
                "score_protocol_sha256": proto_sha,
                "status": "complete",
                "matched_instances": len(matched),
                "class_coverage": {
                    "known_classes_present": len(known_classes_present),
                    "total_known_classes": total_classes,
                    "coverage_fraction": (len(known_classes_present) / total_classes) if total_classes else 0.0,
                },
                "left_metrics": {name: left_rep["metrics"][name] for name in ENDPOINTS},
                "right_metrics": {name: right_rep["metrics"][name] for name in ENDPOINTS},
                "right_minus_left": deltas,
                "source_bootstrap_ci95": ci95,
                "scalar_representation_deltas": scalar_rep_deltas,
                "coordinate_comparison_prohibited": True,
                "analysis_stage": "preliminary_single_seed",
            })

    return {
        "schema": 1,
        "primary_endpoint": "auoscr",
        "primary_comparison": "E3_vs_E4",
        "approved_comparisons": [f"{a}_vs_{b}" for a, b in SIX_COMPARISONS],
        "bootstrap_iterations": int(bootstrap),
        "coordinate_comparison_note": (
            "Separately trained checkpoints occupy unaligned latent spaces; only scalar "
            "metrics and scalar representation-quality indicators are compared across conditions."
        ),
        "analysis_stage": "preliminary_single_seed",
        "comparisons": comparisons,
    }
