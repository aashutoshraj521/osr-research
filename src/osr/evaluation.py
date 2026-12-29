"""Frozen-threshold calibration and shared, tie-aware OSR evaluation."""

import numpy as np

from standard_vit.metrics import calibration_threshold, classification_from_rankings, unknown_detection
from standard_vit.repro import json_digest
from .estimators import require_memory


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
    if include_sensitivity:
        concat_sens = {k: np.concatenate(v, axis=0) for k, v in sensitivity_buffers.items()}
        return result, concat_sens
    return result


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


def metrics(rows, classes, threshold, *, curves=True):
    labels = np.asarray([row["label"] for row in rows])
    predictions = np.asarray([row["prediction"] for row in rows])
    values = np.asarray([row["score"] for row in rows])
    known = labels >= 0
    accepted = values >= threshold
    correct = (labels == predictions) & known
    detection = unknown_detection(values, labels, predictions, classes, threshold=threshold)
    result = {
        "closed_set_top1": float(correct[known].mean()),
        "pr_auc": detection["pr_auc"], "auroc": detection["auroc"], "auoscr": detection["oscr"],
        "fpr_at_95_tpr": detection["fpr_at_95_tpr"], "tnr_at_95_tpr": detection["tnr_at_95_tpr"],
        "actual_test_tpr_at_95_tpr": detection["actual_tpr_at_95_tpr"],
        "known_acceptance": detection["calibrated_known_tpr"],
        "unknown_rejection": detection["calibrated_unknown_tnr"],
        "unknown_false_acceptance": detection["calibrated_unknown_fpr"],
        "known_correct_and_accepted": float((correct & accepted)[known].mean()),
    }
    known_rows = [row for row in rows if row["label"] >= 0]
    if all("top_classes" in row for row in known_rows):
        result["known_classification"] = classification_from_rankings([row["top_classes"] for row in known_rows], labels[known], classes)
    if curves:
        result.update(oscr_curve=detection["curve"],
                      distributions={"known": quantiles(values[known]), "unknown": quantiles(values[~known])})
    difficulties = np.asarray([row["difficulty"] for row in rows])
    names = {"hard", "easy"} | {value for value in difficulties[~known] if isinstance(value, str) and value}
    groups = {}
    for difficulty in sorted(names):
        subset = difficulties == difficulty
        if not np.any(~known & subset):
            groups[difficulty] = {"unavailable": f"No {difficulty} unknown examples"}
            continue
        selected = known | subset
        stratified = unknown_detection(values[selected], labels[selected], predictions[selected],
                                       classes, threshold=threshold)
        groups[difficulty] = {"auroc": stratified["auroc"], "auoscr": stratified["oscr"]}
        if curves:
            groups[difficulty]["oscr_curve"] = stratified["curve"]
    result["difficulty"] = groups
    return result


def evaluate(authorized, calibration, verification=None):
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
    eval_metrics = metrics(rows, len(artifact.classes), threshold)
    if detector.method == "knn" and sens_scores:
        sens_cals = calibration.get("sensitivity_calibrations") or {}
        sens_reports = {}
        for k_str, k_vals in sorted(sens_scores.items(), key=lambda kv: int(kv[0])):
            if k_str not in sens_cals:
                continue
            k_thr = float(sens_cals[k_str]["threshold"])
            k_rows = [{**row, "score": float(sc)} for row, sc in zip(rows, k_vals, strict=True)]
            k_m = metrics(k_rows, len(artifact.classes), k_thr, curves=False)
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
        "calibration": calibration, "metrics": eval_metrics, "rows": rows,
    }
