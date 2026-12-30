"""Matched-checkpoint effects and an optional paired source-cluster bootstrap."""

from collections import defaultdict

import numpy as np

from standard_vit.metrics import DetectionSweep
from standard_vit.repro import json_digest, seed
from .evaluation import sweep_metrics
from .semantic import (CLASS_LISTS_SHA256, MANIFEST_SHA256, PROTOCOL, approved_manifest,
                       cohort_fingerprint, gaps, group_indices, tier)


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
    fields += ("source_split", "box_idx")
    matched = []
    for instance in sorted(left):
        a, b = left[instance], right[instance]
        if any(a.get(field) != b.get(field) for field in fields):
            raise ValueError(f"Paired evaluation row metadata differs: {instance}")
        matched.append((a, b))
    return matched


SEMANTIC_ENDPOINTS = (*ENDPOINTS, "pr_auc", "balanced_accuracy", "macro_f1",
                      "class_balanced_unknown_rejection")


def _prepared_sweeps(rows, selections, classes, threshold):
    scores, labels, predictions = (np.asarray([r[k] for r in rows]) for k in ("score", "label", "prediction"))
    return {name: DetectionSweep(scores[ids], labels[ids], predictions[ids], classes, threshold)
            for name, ids in selections.items()}


def _class_rates(rows, sweeps, selections):
    """Precompute class indices for weighted macro metrics on represented classes."""
    known = sweeps["overall"].known
    labels = np.asarray([r["label"] for r in rows])[known]
    predictions = np.asarray([r["prediction"] for r in rows])[known]
    count = max(labels.max(), predictions.max()) + 1
    unknown_ids = {name: ids[~sweeps[name].known] for name, ids in selections.items()}
    class_map = {wnid: i for i, wnid in enumerate(sorted({r["wnid"] for r in rows if r["label"] < 0}))}
    codes = {name: np.asarray([class_map[rows[i]["wnid"]] for i in ids]) for name, ids in unknown_ids.items()}

    def rates(weights):
        sizes = np.bincount(labels, weights[known], minlength=count)
        hits = np.bincount(labels, weights[known] * (labels == predictions), minlength=count)
        predicted = np.bincount(predictions, weights[known], minlength=count)
        present = sizes > 0
        denominator = sizes + predicted
        included = denominator > 0
        classification = {
            "balanced_accuracy": float(np.mean(hits[present] / sizes[present])),
            "macro_f1": float(np.mean(2 * hits[included] / denominator[included])),
        }
        result = {}
        for group, ids in unknown_ids.items():
            sweep = sweeps[group]
            counts = np.bincount(codes[group], weights[ids])
            rejected = np.bincount(codes[group], weights[ids] * ~sweep.accepted[~sweep.known])
            represented = counts > 0
            result[group] = {**classification,
                             "class_balanced_unknown_rejection": float(np.mean(rejected[represented] / counts[represented]))}
        return result

    return rates


def _bootstrap(matched, original, foreground, iterations, run):
    """Draw matched sources within known/Easy/Hard. Recompute both gaps on each draw."""
    left, right = zip(*matched, strict=True)
    classes = len(original["identity"]["class_to_index"])
    selections = group_indices(left, classes)
    a = _prepared_sweeps(left, selections, classes, original["threshold"])
    b = _prepared_sweeps(right, selections, classes, foreground["threshold"])
    semantic = "semantic_protocol" in original["metrics"]
    if semantic:
        left_rates, right_rates = _class_rates(left, a, selections), _class_rates(right, b, selections)
    strata = defaultdict(lambda: defaultdict(list))
    for i, row in enumerate(left):
        group = "known" if row["label"] >= 0 else tier(row["difficulty"])
        strata[group][row["source_image_id"]].append(i)
    source_groups = []
    for name in sorted(strata):
        clusters = [ids for _, ids in sorted(strata[name].items())]
        indices = np.concatenate(clusters)
        cluster_index = np.repeat(np.arange(len(clusters)), list(map(len, clusters)))
        source_groups.append((indices, cluster_index, len(clusters)))
    rng = np.random.default_rng(seed("osr_bootstrap", run=run, stream="paired_source"))
    deltas = defaultdict(list)
    weights = np.empty(len(left), dtype=np.int64)
    for _ in range(iterations):
        for ids, codes, count in source_groups:
            draws = rng.integers(0, count, size=count)
            weights[ids] = np.bincount(draws, minlength=count)[codes]
        effects = {}
        for group, ids in selections.items():
            l = sweep_metrics(a[group], weights[ids])
            r = sweep_metrics(b[group], weights[ids])
            effects[group] = {key: r[key] - l[key] for key in (*ENDPOINTS, "pr_auc")}
        if semantic:
            left_classes, right_classes = left_rates(weights), right_rates(weights)
            for group in selections:
                effects[group].update({k: right_classes[group][k] - value for k, value in left_classes[group].items()})
        if {"easy", "hard"} <= effects.keys():
            effects["easy_minus_hard"] = gaps(effects)
        for group, values in effects.items():
            deltas[group].append(values)
    return {group: {key: np.quantile([d[key] for d in values], [.025, .975]).tolist()
                    for key in values[0]} for group, values in deltas.items()}


def bootstrap_pair(matched, original, foreground, iterations, run):
    """Historical pooled interval API."""
    intervals = _bootstrap(matched, original, foreground, iterations, run)
    return {key: intervals["overall"][key] for key in ENDPOINTS}


def validate_semantic_report(report):
    """Reject altered or incompatible bindings before joining a new report."""
    metrics = report["metrics"]
    protocol = metrics["semantic_protocol"]
    identity = report["identity"]
    calibration = report["calibration"]
    rows = report["rows"]
    reference = identity.get("training_condition")
    if reference not in {"original", "foreground"}:
        reference = identity.get("reference_condition")
    if (reference not in {"original", "foreground"} or calibration.get("view") != reference
            or report["view"] not in {"original", "foreground"}
            or protocol.get("name") != PROTOCOL or protocol.get("manifest_sha256") != MANIFEST_SHA256
            or protocol.get("class_lists_sha256") != CLASS_LISTS_SHA256 or protocol.get("master_seed") != 42
            or protocol.get("cohort_sha256") != cohort_fingerprint(rows)
            or report["dataset_sha256"] != identity["dataset_sha256"]
            or calibration.get("identity") != identity or calibration.get("method") != report["method"]
            or calibration.get("config_sha256") != report["score_protocol_sha256"]
            or calibration.get("detector_sha256") != report["detector_sha256"]
            or calibration.get("threshold") != report["threshold"]
            or calibration.get("partition") != "known_validation" or calibration.get("target") != .95
            or calibration.get("achieved", 0) < .95
            or json_digest(calibration) != report["calibration_payload_sha256"]):
        raise ValueError("Incompatible semantic evaluation provenance or calibration")
    manifest = approved_manifest()
    if identity["class_to_index"] != {w: i for i, w in enumerate(manifest["known_train"])}:
        raise ValueError("Incompatible semantic class mapping")
    selections = group_indices(rows, 700, manifest=manifest, view=report["view"])
    for name, selection in selections.items():
        group = metrics if name == "overall" else metrics["difficulty"][name]
        unknown = [rows[i] for i in selection if rows[i]["label"] < 0]
        if (group["unknown_instances"] != len(unknown)
                or group["unknown_sources"] != len({r["source_image_id"] for r in unknown})
                or group["known_instances"] != len(selection) - len(unknown)
                or group["unknown_classes"] != len({r["wnid"] for r in unknown})
                or set(group["per_unknown_class"]) != {r["wnid"] for r in unknown}):
            raise ValueError("Semantic group coverage differs from the cohort")
        if any(group.get(k) != report[k] for k in ("threshold", "calibration_sha256", "detector_sha256")):
            raise ValueError("Semantic group used a different detector or threshold")
        if any(group.get(k) != metrics[k] for k in ("known_instances", "known_classes", "known_sources",
                                                      "closed_set_top1", "known_acceptance",
                                                      "known_correct_and_accepted", "macro_f1", "balanced_accuracy")):
            raise ValueError("Semantic groups have different known results")
    if metrics["easy_minus_hard"] != gaps(metrics["difficulty"]):
        raise ValueError("Inconsistent semantic gaps")


def semantic_effects(left, right, intervals):
    def extract(report):
        m = report["metrics"]
        return {"overall": m, "easy": m["difficulty"]["easy"], "hard": m["difficulty"]["hard"],
                "easy_minus_hard": m["easy_minus_hard"]}

    a, b = extract(left), extract(right)
    effects = {}
    for group in a:
        keys = a[group].keys() if group == "easy_minus_hard" else SEMANTIC_ENDPOINTS
        x, y = ({k: collection[group][k] for k in keys} for collection in (a, b))
        effects[group] = {
            "left_metrics": x, "right_metrics": y, "right_minus_left": {k: y[k] - x[k] for k in x},
            "source_bootstrap_ci95": intervals[group] if intervals else None,
            "primary_metric": "auoscr" if group == "overall" else None,
        }
    return {"semantic_effects": effects,
            "left_threshold": left["threshold"], "right_threshold": right["threshold"],
            "left_checkpoint": left["identity"]["checkpoint_sha256"],
            "right_checkpoint": right["identity"]["checkpoint_sha256"],
            "left_detector_sha256": left["detector_sha256"], "right_detector_sha256": right["detector_sha256"],
            "left_calibration_sha256": left["calibration_sha256"],
            "right_calibration_sha256": right["calibration_sha256"]}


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
    reports = list(reports)
    if any("semantic_protocol" in r.get("metrics", {}) for r in reports):
        return summarize_e1_e5_comparisons(reports, bootstrap=bootstrap)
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
    Compares scalar metrics only â€” never embedding coordinates or cross-model cosines.
    """
    if bootstrap < 0:
        raise ValueError("Bootstrap iteration count must be nonnegative")
    reports = list(reports)
    grouped: dict[tuple[str, str, str, str, str], dict[str, dict]] = defaultdict(dict)
    bindings, datasets = {}, set()
    families, checkpoints, cells = {}, {}, set()
    references = []
    for report in reports:
        if report.get("kind") != "osr_evaluation" or report.get("schema") != 1:
            raise ValueError("Expected completed OSR evaluation reports")
        identity = report["identity"]
        cond = _extract_condition(identity)
        if "semantic_protocol" in report["metrics"]:
            validate_semantic_report(report)
            datasets.add((report["dataset_sha256"], report["metrics"]["semantic_protocol"]["cohort_sha256"]))
            binding_key = (identity["model_id"], identity["experiment"], str(identity["seed_identity"]), report["method"])
            cell = (*binding_key, report["view"])
            if cell in cells:
                raise ValueError("Duplicate evaluation cell")
            cells.add(cell)
            if checkpoints.setdefault(binding_key[:3], identity) != identity:
                raise ValueError("Methods disagree on classifier provenance")
            family = (identity["model_id"], report["method"])
            if families.setdefault(family, report["score_protocol_sha256"]) != report["score_protocol_sha256"]:
                raise ValueError("Incompatible scoring protocols")
            value = (identity, report["detector_sha256"], report["calibration_sha256"],
                     report["threshold"], report["score_protocol_sha256"])
            if bindings.setdefault(binding_key, value) != value:
                raise ValueError("Test views disagree on detector, checkpoint or frozen calibration")
        if identity.get("training_condition") is None and identity.get("model_id") == "siglip2_base_patch16_224":
            references.append({"identity": identity, "view": report["view"], "method": report["method"],
                               "metrics": report["metrics"], "external_pretraining_unknown_class_exposure_possible": True})
            continue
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

    if len(datasets) > 1:
        raise ValueError("Incompatible study or held-out cohort provenance")
    if datasets and any("semantic_protocol" not in r["metrics"] for r in reports):
        raise ValueError("Cannot mix historical and semantic evaluation protocols")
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
            semantic = "semantic_protocol" in left_rep["metrics"]
            if (semantic != ("semantic_protocol" in right_rep["metrics"])
                    or left_rep.get("dataset_sha256") != right_rep.get("dataset_sha256")
                    or left_rep["identity"]["class_to_index"] != right_rep["identity"]["class_to_index"]):
                raise ValueError("Incompatible paired report provenance")
            if semantic and left_rep["identity"]["checkpoint_sha256"] == right_rep["identity"]["checkpoint_sha256"]:
                raise ValueError("Distinct training conditions require distinct checkpoints")
            if semantic and any(left_rep["identity"].get(k) != right_rep["identity"].get(k)
                                for k in ("stage", "normalization", "code_revision", "software", "text_cache_sha256")):
                raise ValueError("Incompatible paired feature provenance")
            run = str((key[0], key[3], left_cond, right_cond))
            intervals = _bootstrap(matched, left_rep, right_rep, bootstrap, run) if bootstrap else None
            ci95 = {name: intervals["overall"][name] for name in ENDPOINTS} if intervals else None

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
                **(semantic_effects(left_rep, right_rep, intervals) if semantic else {}),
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
        "pretrained_reference": references,
        "bootstrap_unit": "paired_source_image_within_known_easy_hard",
        "bootstrap_master_seed": 42, "bootstrap_percentiles": [2.5, 97.5],
        "effect_direction": "right_minus_left",
    }
