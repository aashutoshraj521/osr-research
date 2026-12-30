"""Frozen-threshold calibration and shared, tie-aware OSR evaluation."""

import numpy as np

from standard_vit.metrics import (DetectionSweep, calibration_threshold, classification_from_rankings,
                                  confusion_matrix, macro_f1)
from standard_vit.repro import json_digest
from .estimators import require_memory
from .semantic import (CLASS_LISTS_SHA256, MANIFEST_SHA256, PROTOCOL, approved_manifest, class_diagnostics,
                       cohort_fingerprint, gaps, group_indices)


def quantiles(values):
    values = np.asarray(values)
    return dict(zip(("min", "p05", "p25", "median", "p75", "p95", "max"),
                    np.quantile(values, [0, .05, .25, .5, .75, .95, 1]).tolist(), strict=True))


def rows_with_scores(detector, artifact, *, include_sensitivity=False):
    require_memory(detector.config, 4096 * artifact.count, "Evaluation/calibration row and metric storage")
    result = []
    sensitivity_buffers: dict[str, list[np.ndarray]] = {}
    for batch in detector.score(artifact, predictions=True):
        if include_sensitivity and batch.sensitivity_scores:
            for k_str, arr in batch.sensitivity_scores.items():
                sensitivity_buffers.setdefault(k_str, []).append(np.asarray(arr, dtype=np.float64))
        for index, (row, score) in enumerate(zip(batch.rows, batch.knownness, strict=True)):
            result.append({**row, "score": float(score), **(
                {"detector_class": int(batch.detector_class[index])} if batch.detector_class is not None else {}
            )})
    artifact.verify_unchanged()
    return result, {key: np.concatenate(values) for key, values in sensitivity_buffers.items()}


def calibrate(authorized):
    detector = authorized.detector
    artifact = authorized.features
    if artifact.partitions != {"known_validation"} or artifact.view != artifact.reference_view:
        raise ValueError("Calibrate on independent known validation in the checkpoint reference view")
    rows, sens_scores = rows_with_scores(detector, artifact, include_sensitivity=(detector.method == "knn"))
    target = detector.config["calibration"]["known_acceptance_target"]
    threshold = calibration_threshold(rows, target)
    values = np.asarray([row["score"] for row in rows])
    boundary = len(values) - int(np.ceil(target * len(values)))
    independent = float(np.partition(values, boundary)[boundary])
    if independent != threshold or np.count_nonzero(values >= threshold) < len(values) - boundary:
        raise ValueError("Calibration failed the inclusive known-validation order-statistic check")
    cal_payload = {
        "schema": 1, "kind": "osr_calibration", "method": detector.method, "identity": detector.identity,
        "detector_sha256": authorized.detector_sha256, "config_sha256": json_digest(detector.config),
        "approval_sha256": authorized.approval_sha256, "partition": "known_validation", "view": artifact.view,
        "feature_sha256": artifact.fingerprints, "target": target, "achieved": float(np.mean(values >= threshold)),
        "rows": len(values), "threshold": threshold, "threshold_ties": int(np.count_nonzero(values == threshold)),
        "distribution": quantiles(values),
    }
    if detector.method == "mls" and detector.identity.get("concept_scores"):
        cal_payload["native_concept_calibrations"] = {}
        for name in detector.identity["concept_scores"]:
            native = [{**row, "score": row[name]} for row in rows]
            native_threshold = calibration_threshold(native, target)
            cal_payload["native_concept_calibrations"][name] = {
                "threshold": native_threshold, "target": target, "partition": "known_validation",
                "achieved": sum(row["score"] >= native_threshold for row in native) / len(native),
            }
    if detector.method == "knn" and sens_scores:
        sens_cals = {}
        for k_str, k_vals in sorted(sens_scores.items(), key=lambda kv: int(kv[0])):
            k_rows = [{**row, "score": float(sc)} for row, sc in zip(rows, k_vals, strict=True)]
            k_thr = calibration_threshold(k_rows, target)
            sens_cals[k_str] = {
                "k": int(k_str),
                "target": target,
                "achieved": float(np.mean(k_vals >= k_thr)),
                "threshold": k_thr,
                "threshold_ties": int(np.count_nonzero(k_vals == k_thr)),
                "distribution": quantiles(k_vals),
            }
        cal_payload["sensitivity_calibrations"] = sens_cals
        cal_payload["primary_k"] = int(detector.config["methods"]["knn"]["k"])
    return cal_payload


def sweep_metrics(sweep, weights=None, *, curves=False):
    detection = sweep.measure(weights, curves=curves)
    result = {
        "closed_set_top1": detection["closed_set_top1"],
        "pr_auc": detection["pr_auc"], "auroc": detection["auroc"], "auoscr": detection["oscr"],
        "fpr_at_95_tpr": detection["fpr_at_95_tpr"], "tnr_at_95_tpr": detection["tnr_at_95_tpr"],
        "actual_test_tpr_at_95_tpr": detection["actual_tpr_at_95_tpr"],
        "known_acceptance": detection["calibrated_known_tpr"],
        "unknown_rejection": detection["calibrated_unknown_tnr"],
        "unknown_false_acceptance": detection["calibrated_unknown_fpr"],
        "known_correct_and_accepted": detection["known_correct_and_accepted"],
    }
    if curves:
        curve = detection["curve"]
        result["oscr_curve"] = curve
        result["auroc_curve"] = {key: curve[key] for key in ("false_positive_rate", "true_positive_rate")}
    return result


def metrics(rows, classes, threshold, *, curves=True, manifest=None, view=None):
    """Keep pooled fields at their historical locations. Difficulty groups reuse the same scores."""
    if classes == 700 and manifest is None:
        manifest = approved_manifest()
    indices = group_indices(rows, classes, manifest=manifest, view=view if manifest is not None else None)
    labels = np.asarray([row["label"] for row in rows])
    predictions = np.asarray([row["prediction"] for row in rows])
    values = np.asarray([row["score"] for row in rows])
    known = labels >= 0
    matrix = confusion_matrix(labels[known], predictions[known], classes)
    totals = matrix.sum(1)
    present = totals > 0
    classification = {
        "balanced_accuracy": float(np.mean(matrix.diagonal()[present] / totals[present])),
        "macro_f1": macro_f1(matrix),
    }
    groups = {}
    for name, selection in indices.items():
        sweep = DetectionSweep(values[selection], labels[selection], predictions[selection], classes, threshold)
        group = sweep_metrics(sweep, curves=curves)
        group.update(classification, threshold=float(threshold),
                     known_correct_and_accepted_count=int((sweep.correct & sweep.accepted).sum()))
        group.update(class_diagnostics([rows[i] for i in selection], sweep.accepted, manifest))
        groups[name] = group
    result = groups.pop("overall")
    known_rows = [row for row in rows if row["label"] >= 0]
    if all("top_classes" in row for row in known_rows):
        result["known_classification"] = classification_from_rankings(
            [row["top_classes"] for row in known_rows], labels[known], classes)
    if curves:
        result["distributions"] = {"known": quantiles(values[known]), "unknown": quantiles(values[~known])}
    if {"easy", "hard"} <= groups.keys():
        result["easy_minus_hard"] = gaps(groups)
    for name in ("easy", "hard"):
        groups.setdefault(name, {"unavailable": f"No {name} unknown examples"})
    result["difficulty"] = groups
    if manifest is not None:
        result["semantic_protocol"] = {
            "name": PROTOCOL, "master_seed": 42, "manifest_sha256": MANIFEST_SHA256,
            "class_lists_sha256": CLASS_LISTS_SHA256, "cohort_sha256": cohort_fingerprint(rows),
            "pr_positive": "known", "threshold_policy": "inclusive_known_validation_95",
            "test_sweep": "first_tpr_at_least_0.95", "primary_endpoint": "overall_auoscr",
        }
    return result


def bind_scores(result, detector_sha, calibration_sha):
    """Bind all group summaries to the same scoring and calibration artifacts."""
    for group in (result, *result["difficulty"].values()):
        if "unavailable" not in group:
            group.update(detector_sha256=detector_sha, calibration_sha256=calibration_sha)


def secondary_scores(calibration, test, classes, threshold, *, method, identity):
    """Use the architecture's existing scores and original predictions without another forward pass."""
    if classes != 700 and not all("instance_id" in row for row in test):
        return {}
    if not any(row["label"] < 0 for row in test):
        return {}
    if threshold != calibration_threshold(calibration, .95):
        raise ValueError("Secondary thresholds require the frozen known-validation 95% cutoff")
    if {row["source_image_id"] for row in calibration} & {row["source_image_id"] for row in test}:
        raise ValueError("Calibration and test sources overlap")
    detector_sha = json_digest({"method": method, "classifier": identity})
    evidence = {"detector_sha256": detector_sha, "target": .95, "threshold": threshold,
                "partition": "known_validation",
                "scores": sorted((r["instance_id"], r["score"]) for r in calibration)}
    result = metrics(test, classes, threshold)
    bind_scores(result, detector_sha, json_digest(evidence))
    return {"semantic_scores": result}


def evaluate(authorized, calibration, verification=None, *, calibration_sha256=None):
    detector, artifact = authorized.detector, authorized.features
    if artifact.partitions != {"known_test", "unknown_test"}:
        raise ValueError("Evaluation requires both approved final test partitions")
    expected = {"kind": "osr_calibration", "schema": 1, "method": detector.method,
                "identity": detector.identity, "detector_sha256": authorized.detector_sha256,
                "config_sha256": json_digest(detector.config), "partition": "known_validation",
                "view": artifact.reference_view, "target": detector.config["calibration"]["known_acceptance_target"]}
    if any(calibration.get(key) != value for key, value in expected.items()):
        raise ValueError("Frozen calibration artifact is incompatible with this detector or validation view")
    if detector.method == "costarr":
        if (not verification or verification.get("kind") != "real_feature_verification"
                or verification.get("detector_sha256") != authorized.detector_sha256
                or verification.get("status") != "passed"
                or verification.get("classifier_parameters_sha256") != artifact.parameter_sha):
            raise PermissionError("COSTARR evaluation requires a passing real-feature reconstruction report")
    rows, sens_scores = rows_with_scores(detector, artifact, include_sensitivity=(detector.method == "knn"))
    threshold = calibration["threshold"]
    manifest = getattr(artifact, "manifest", None)
    if len(artifact.classes) == 700 and (calibration["target"] != .95 or calibration.get("achieved", 0) < .95):
        raise ValueError("Expected the inclusive 95% known-validation calibration")
    calibration_sha256 = calibration_sha256 or json_digest(calibration)
    eval_metrics = metrics(rows, len(artifact.classes), threshold, manifest=manifest, view=artifact.view)
    bind_scores(eval_metrics, authorized.detector_sha256, calibration_sha256)
    if detector.method == "mls" and detector.identity.get("concept_scores"):
        native = calibration.get("native_concept_calibrations", {})
        if set(native) != set(detector.identity["concept_scores"]):
            raise ValueError("Missing frozen SigLIP 2 concept calibrations")
        eval_metrics["native_concept_scores"] = {}
        for name, evidence in native.items():
            if (evidence["partition"] != "known_validation" or evidence["target"] != .95
                    or evidence["achieved"] < .95):
                raise ValueError("Invalid native concept calibration")
            scored = [{**row, "score": row[name]} for row in rows]
            result = metrics(scored, len(artifact.classes), evidence["threshold"], manifest=manifest, view=artifact.view)
            bind_scores(result, authorized.detector_sha256, calibration_sha256)
            eval_metrics["native_concept_scores"][name] = result
    if detector.method == "knn" and sens_scores:
        sens_cals = calibration.get("sensitivity_calibrations") or {}
        sens_reports = {}
        for k_str, k_vals in sorted(sens_scores.items(), key=lambda kv: int(kv[0])):
            if k_str not in sens_cals:
                continue
            k_thr = float(sens_cals[k_str]["threshold"])
            k_rows = [{**row, "score": float(sc)} for row, sc in zip(rows, k_vals, strict=True)]
            k_m = metrics(k_rows, len(artifact.classes), k_thr, curves=True, manifest=manifest, view=artifact.view)
            bind_scores(k_m, authorized.detector_sha256, calibration_sha256)
            sens_reports[k_str] = {
                "k": int(k_str),
                "calibration_threshold": k_thr,
                "calibration_achieved": sens_cals[k_str]["achieved"],
                "role": "non_selected_sensitivity_diagnostic",
                "metrics": k_m,
            }
        eval_metrics["knn_sensitivity"] = {
            "primary_k": int(detector.config["methods"]["knn"]["k"]),
            "selection_policy": "reference_k_fixed_never_selected_on_unknown_test",
            "settings": sens_reports,
        }
    if detector.method == "openmax":
        known_rows = [r for r in rows if r["label"] >= 0]
        unknown_rows = [r for r in rows if r["label"] < 0]
        eval_metrics["native_openmax_diagnostics"] = {
            "note": "Primary OSR metrics above use original classifier predictions; native OpenMax argmax decisions are reported separately here.",
            "known_native_predicted_unknown_rate": float(np.mean([r["detector_class"] == -1 for r in known_rows])) if known_rows else None,
            "unknown_native_predicted_unknown_rate": float(np.mean([r["detector_class"] == -1 for r in unknown_rows])) if unknown_rows else None,
            "known_native_top1": float(np.mean([r["detector_class"] == r["label"] for r in known_rows])) if known_rows else None,
        }
    return {
        "schema": 1, "kind": "osr_evaluation", "method": detector.method, "identity": detector.identity,
        "view": artifact.view, "dataset_sha256": authorized.dataset_sha256,
        "detector_sha256": authorized.detector_sha256, "approval_sha256": authorized.approval_sha256,
        "fit_features": detector.training["sha256"], "test_features": artifact.fingerprints,
        "score_protocol_sha256": json_digest(detector.config), "threshold": threshold,
        "calibration": calibration, "calibration_sha256": calibration_sha256,
        "calibration_payload_sha256": json_digest(calibration),
        "metrics": eval_metrics, "rows": rows,
    }
