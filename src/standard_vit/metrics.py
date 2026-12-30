"""OSR knownness scoring, validation calibration and tie-aware metrics."""

import math

import torch
import numpy as np


def knownness(logits, mode="mls", temperature=1.0):
    """Larger scores always favor known classes. Energy uses negative energy."""
    values = logits.float()
    if values.ndim != 2 or not len(values) or not values.shape[1] or not torch.isfinite(values).all():
        raise ValueError("Knownness requires nonempty finite [B, K] logits")
    if mode == "mls":
        return values.amax(-1)
    if mode == "msp":
        return values.softmax(dim=-1).amax(-1)
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be positive and finite")
    if mode == "energy":
        maximum = values.amax(-1, keepdim=True)
        if not torch.finfo(values.dtype).tiny <= temperature <= torch.finfo(values.dtype).max:
            values, maximum = values.double(), maximum.double()
        scores = maximum.squeeze(-1) + temperature * torch.logsumexp((values - maximum) / temperature, dim=-1)
        if not torch.isfinite(scores).all():
            raise ValueError("Energy knownness exceeds the numeric range")
        return scores
    raise ValueError(f"Unknown OSR scoring rule: {mode}")


def calibration_threshold(rows, target=0.95):
    """Return the highest inclusive threshold meeting the known acceptance target."""
    if not rows or any(r["partition"] != "known_validation" or type(r["label"]) is not int or r["label"] < 0
                       for r in rows):
        raise ValueError("Threshold calibration requires known validation records only")
    scores = np.asarray([r["score"] for r in rows], dtype=np.float64)
    if not (0 < target <= 1) or not np.isfinite(scores).all():
        raise ValueError("Invalid calibration target or scores")
    accepted = math.ceil(target * len(scores))
    return float(np.sort(scores)[-accepted])


def confusion_matrix(labels, predictions, size):
    labels = np.asarray(labels)
    predictions = np.asarray(predictions)
    if (labels.ndim != 1 or labels.shape != predictions.shape or
            labels.dtype.kind not in "iu" or predictions.dtype.kind not in "iu" or
            np.any((labels < 0) | (labels >= size)) or
            np.any((predictions < 0) | (predictions >= size))):
        raise ValueError("Labels and predictions must be aligned integers within the class range")
    return np.bincount(size * labels + predictions, minlength=size * size).reshape(size, size)


def macro_f1(matrix):
    denominators = matrix.sum(0) + matrix.sum(1)
    present = denominators > 0
    if not present.any():
        raise ValueError("Macro F1 requires labeled samples")
    return float((2 * matrix.diagonal()[present] / denominators[present]).mean())


def known_classification(logits, labels):
    logits = np.asarray(logits)
    labels = np.asarray(labels)
    if logits.ndim != 2 or not len(logits) or logits.shape[1] < 2 or not np.isfinite(logits).all():
        raise ValueError("Expected finite known classification logits")
    count = logits.shape[1]
    ranked = np.argsort(-logits, axis=1, kind="stable")[:, :5]
    return classification_from_rankings(ranked, labels, count)


def classification_from_rankings(ranked, labels, count):
    ranked = np.asarray(ranked)
    labels = np.asarray(labels)
    if (ranked.ndim != 2 or not len(ranked) or ranked.shape[1] != min(5, count)
            or ranked.dtype.kind not in "iu" or (ranked < 0).any() or (ranked >= count).any()):
        raise ValueError("Invalid ranked class IDs or empty classification cohort")
    matrix = confusion_matrix(labels, ranked[:, 0], count)
    totals = matrix.sum(1)
    recall = np.divide(matrix.diagonal(), totals, out=np.zeros(count, dtype=float), where=totals > 0)
    predicted = matrix.sum(0)
    precision = np.divide(matrix.diagonal(), predicted, out=np.zeros(count, dtype=float), where=predicted > 0)
    present = totals > 0
    return {
        "balanced_accuracy": float(recall[present].mean()),
        "macro_recall": float(recall[present].mean()),
        "macro_precision": float(precision[(totals + predicted) > 0].mean()),
        "top1": float(matrix.trace() / len(labels)),
        "top5": float((ranked[:, :5] == labels[:, None]).any(axis=1).mean()) if count > 5 else None,
        "macro_f1": macro_f1(matrix), "confusion_matrix": matrix.tolist(),
        "per_class_accuracy": [
            float(hit / total) if total else None
            for hit, total in zip(matrix.diagonal(), totals, strict=True)
        ],
    }


def tie_order(scores):
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    endpoints = np.r_[np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]), len(order) - 1]
    return order, endpoints


def cumulative_ties(scores, mask):
    order, endpoints = tie_order(scores)
    return np.r_[0, np.cumsum(mask[order])[endpoints]]


def area(x, y):
    return float(np.sum(np.diff(x) * (y[1:] + y[:-1]) * .5))


def pr_area(scores, positive):
    tp = cumulative_ties(scores, positive)
    fp = cumulative_ties(scores, ~positive)
    return area(tp / positive.sum(), np.r_[1., tp[1:] / (tp[1:] + fp[1:])])


class DetectionSweep:
    """Sort once per score vector. Bootstrap source multiplicities preserve tied score blocks."""

    def __init__(self, scores, labels, predictions, num_classes, threshold):
        scores = np.asarray(scores, dtype=np.float64)
        labels = np.asarray(labels)
        predictions = np.asarray(predictions)
        if (scores.ndim != 1 or labels.shape != scores.shape or predictions.shape != scores.shape
                or not np.isfinite(scores).all() or not math.isfinite(threshold)
                or labels.dtype.kind not in "iu" or predictions.dtype.kind not in "iu"
                or (labels < -1).any() or (labels >= num_classes).any()
                or (predictions < 0).any() or (predictions >= num_classes).any()):
            raise ValueError("Expected aligned finite scores, known class IDs and unknown labels (-1)")
        known = labels >= 0
        if not known.any() or known.all():
            raise ValueError("Unknown detection needs both known and unknown examples")
        self.order, self.endpoints = tie_order(scores)
        self.known = known
        self.correct = known & (labels == predictions)
        self.accepted = scores >= threshold

    def measure(self, weights=None, *, curves=True):
        known = self.known
        accepted = self.accepted
        if weights is None:
            weights = np.ones(len(known), dtype=np.int64)

        def cumulative(mask):
            return np.r_[0, np.cumsum((weights * mask)[self.order])[self.endpoints]]

        tp = cumulative(known)
        fp = cumulative(~known)
        tpr, fpr = tp / tp[-1], fp / fp[-1]
        ccr = cumulative(self.correct) / tp[-1]
        index = int(np.searchsorted(tpr, .95))
        precision = np.divide(tp, tp + fp, out=np.ones(len(tp)), where=tp + fp > 0)
        result = {
            "auroc": area(fpr, tpr), "oscr": area(fpr, ccr),
            "fpr_at_95_tpr": float(fpr[index]), "tnr_at_95_tpr": float(1 - fpr[index]),
            "actual_tpr_at_95_tpr": float(tpr[index]),
            "pr_auc": area(tpr, precision),
            "calibrated_known_tpr": float(weights[known & accepted].sum() / tp[-1]),
            "calibrated_unknown_tnr": float(weights[~known & ~accepted].sum() / fp[-1]),
            "calibrated_unknown_fpr": float(weights[~known & accepted].sum() / fp[-1]),
            "known_correct_and_accepted": float(weights[self.correct & accepted].sum() / tp[-1]),
            "closed_set_top1": float(weights[self.correct].sum() / tp[-1]),
        }
        if curves:
            result["curve"] = {"false_positive_rate": fpr.tolist(), "true_positive_rate": tpr.tolist(),
                               "correct_classification_rate": ccr.tolist()}
        return result


def unknown_detection(scores, labels, predictions, num_classes, *, threshold):
    sweep = DetectionSweep(scores, labels, predictions, num_classes, threshold)
    result = sweep.measure()
    known, accepted = sweep.known, sweep.accepted
    labels = np.asarray(labels)
    tpr = np.asarray(result["curve"]["true_positive_rate"])
    fpr = np.asarray(result["curve"]["false_positive_rate"])
    truth = np.where(known, labels, num_classes)
    predicted = np.where(accepted, predictions, num_classes)
    matrix = confusion_matrix(truth, predicted, num_classes + 1)
    result.pop("closed_set_top1")
    result.pop("known_correct_and_accepted")
    result.update({
        "auin": result["pr_auc"], "auout": pr_area(-np.asarray(scores, dtype=np.float64), ~known),
        "balanced_detection_accuracy_test_optimum": float((.5 * (tpr + 1 - fpr)).max()),
        "balanced_detection_accuracy_calibrated": float(
            .5 * (accepted[known].mean() + (~accepted[~known]).mean())
        ),
        "open_macro_f1": macro_f1(matrix), "open_confusion_matrix": matrix.tolist(),
        "calibrated_threshold": float(threshold),
    })
    return result


@torch.inference_mode()
def predict_rows(model, batches, device, *, score, temperature, feature_sink=None, include_logits=True,
                 additional_scores=()):
    model.eval()
    rows = []
    for batch in batches:
        images = batch["image"].to(device)
        if feature_sink is None:
            logits = model(images).float()
        else:
            from models.classification import forward_with_features

            logits, features = forward_with_features(model, images)
            logits = logits.float()
        scores = knownness(logits, score, temperature).tolist()
        if logits.shape[0] != images.shape[0]:
            raise ValueError("The classifier changed the input batch size")
        if feature_sink is not None:
            if features.ndim != 2 or len(features) != len(logits) or not torch.isfinite(features).all():
                raise ValueError("Expected finite pooled features aligned with the input batch")
            feature_sink(batch, features, logits)
        extra = {name: knownness(logits, name, temperature).tolist() for name in additional_scores}
        rankings = logits.argsort(dim=-1, descending=True, stable=True)[:, :5].tolist()
        columns = ("instance_id", "source_image_id", "source_split", "wnid",
                   "box_idx", "partition", "condition", "difficulty")
        logits_list = logits.tolist() if include_logits else None
        for i, ranking in enumerate(rankings):
            rows.append({
                **{key: int(batch[key][i]) if key == "box_idx" else batch[key][i] for key in columns},
                "label": int(batch["label"][i]), "prediction": ranking[0],
                "score": scores[i], "top_classes": ranking,
                **({"additional_scores": {name: values[i] for name, values in extra.items()}} if extra else {}),
                **({"logits": logits_list[i]} if include_logits else {}),
            })
    return rows


def evaluate_test_rows(rows, num_classes, threshold):
    if any(r["partition"] not in {"known_test", "unknown_test"} for r in rows):
        raise ValueError("Evaluation metrics require final test records")
    if not math.isfinite(threshold) or any(not math.isfinite(r["score"]) or type(r["label"]) is not int
                                           or not -1 <= r["label"] < num_classes for r in rows):
        raise ValueError("Expected finite scores, valid known labels and -1 for unknowns")
    known = [r for r in rows if r["label"] >= 0]
    if any((r["partition"] == "known_test") != (r["label"] >= 0) for r in rows):
        raise ValueError("Final test partitions and known labels disagree")
    classification = (classification_from_rankings([r["top_classes"] for r in known],
                                                     [r["label"] for r in known], num_classes)
                      if known else {"unavailable": "No known test examples"})
    if known and num_classes <= 5:
        classification["top5_unavailable"] = "Top-5 is uninformative with five or fewer known classes"
    detection = (unknown_detection([r["score"] for r in rows], [r["label"] for r in rows],
                                   [r["prediction"] for r in rows], num_classes, threshold=threshold)
                 if known and len(known) < len(rows) else
                 {"unavailable": "Unknown detection needs known and unknown test examples"})
    return {"known_classification": classification, "unknown_detection": detection}
