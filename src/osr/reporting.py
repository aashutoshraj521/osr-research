"""Deterministic semantic score tables and plots. Only approved scored rows enter this path."""

import csv
import io
from pathlib import Path

from standard_vit.config import read_json
from standard_vit.repro import atomic_write, digest, exclusive_writer, json_digest, write_json
from .semantic import GROUPS, PROTOCOL
from .summary import SEMANTIC_ENDPOINTS


def _plot(stream, keys, scores):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(13, 4.5), dpi=120, layout="constrained")
    FigureCanvasAgg(fig)
    roc, oscr, classes = fig.subplots(1, 3)
    fig.suptitle(f"{keys['experiment']} | {keys['method']} | {keys['view']} | seed {keys['seed']}")
    for name, color in zip(GROUPS, ("#26384a", "#087e87", "#b33c24"), strict=True):
        group = scores[name]
        curve = group["oscr_curve"]
        x = curve["false_positive_rate"]
        roc.plot(x, curve["true_positive_rate"], color=color, label=f"{name.title()} {group['auroc']:.3f}")
        oscr.plot(x, curve["correct_classification_rate"], color=color, label=f"{name.title()} {group['auoscr']:.3f}")
        if name != "overall":
            entries = group["per_unknown_class"].values()
            classes.scatter([item["wu_palmer"] for item in entries], [item["rejection"] for item in entries],
                            color=color, s=14, alpha=.65, label=name.title())
    for ax, title, ylabel in ((roc, "ROC", "Known acceptance"), (oscr, "OSCR", "Correct known acceptance"),
                              (classes, "Per unknown class", "Rejection at frozen threshold")):
        ax.set(title=title, xlabel="Wu–Palmer similarity" if ax is classes else "Unknown false acceptance",
               ylabel=ylabel, ylim=(-.02, 1.02))
        ax.grid(alpha=.18)
        ax.legend(loc="best", fontsize=8)
    fig.savefig(stream, format="png", metadata={"Software": PROTOCOL})
    fig.clear()


def _csv(path, rows):
    if not rows:
        return None
    fields = list(dict.fromkeys(key for row in rows for key in row))
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic_write(path, lambda stream: stream.write(text.getvalue().encode("utf-8")))
    return {"path": str(path), "sha256": digest(path)}


def _paired_rows(comparisons):
    for pair in comparisons:
        if "semantic_effects" not in pair:
            continue
        keys = {key: pair[key] for key in ("model_id", "method", "test_view", "seed", "comparison", "priority",
                                           "left_threshold", "right_threshold", "left_checkpoint",
                                           "right_checkpoint", "left_detector_sha256",
                                           "right_detector_sha256", "left_calibration_sha256",
                                           "right_calibration_sha256", "score_protocol_sha256")}
        for group, effect in pair["semantic_effects"].items():
            for metric, delta in effect["right_minus_left"].items():
                limits = (effect["source_bootstrap_ci95"] or {}).get(metric, (None, None))
                yield {**keys, "group": group, "metric": metric,
                       "endpoint_role": "primary" if metric == "auoscr" and group == "overall" else "secondary",
                       "left": effect["left_metrics"][metric], "right": effect["right_metrics"][metric],
                       "right_minus_left": delta, "ci95_low": limits[0], "ci95_high": limits[1]}


def _score_rows(report, inputs, directory, tables):
    identity = report["identity"]
    metrics = report["metrics"]
    keys = {
        "model_id": identity["model_id"], "seed": identity["seed_identity"], "master_seed": 42,
        "training_condition": identity["training_condition"],
        "experiment": identity["experiment"], "view": report["view"], "method": report["method"],
        "role": report.get("role", "primary_detector"),
        "checkpoint_sha256": identity["checkpoint_sha256"], "detector_sha256": report["detector_sha256"],
        "calibration_sha256": report["calibration_sha256"], "threshold": report["threshold"],
        "dataset_sha256": report["dataset_sha256"], "score_protocol_sha256": report["score_protocol_sha256"],
        "manifest_sha256": metrics["semantic_protocol"]["manifest_sha256"],
        "cohort_sha256": metrics["semantic_protocol"]["cohort_sha256"], "input_sha256": inputs,
    }
    groups = {"overall": metrics, **metrics["difficulty"]}
    artifact = {}
    if "oscr_curve" in metrics:
        suffix = "" if keys["role"] == "primary_detector" else "-" + json_digest(keys["method"])[:12]
        plot = directory / f"{inputs}{suffix}.png"
        atomic_write(plot, lambda stream: _plot(stream, keys, groups))
        artifact = {"plot": str(plot), "plot_sha256": digest(plot)}
    scalar_fields = (*SEMANTIC_ENDPOINTS, "actual_test_tpr_at_95_tpr", "known_correct_and_accepted_count",
                     "known_classes", "known_sources", "known_instances", "unknown_classes", "unknown_sources",
                     "unknown_instances")
    for name, group in groups.items():
        tables["metrics"].append({
            **keys, "group": name, **{k: group[k] for k in scalar_fields}, **group["proximity_analysis"],
            **{f"easy_minus_hard_{k}": v for k, v in metrics["easy_minus_hard"].items()}, **artifact,
        })
        for wnid, entry in group["per_unknown_class"].items():
            tables["classes"].append({**keys, "group": name, "wnid": wnid,
                                      **{k: v for k, v in entry.items() if k != "most_confused_known_classes"}})
    return {**keys, **artifact}


def _secondary_scores(report):
    metrics = report["metrics"]
    for method, group in metrics.get("native_concept_scores", {}).items():
        yield method, group
    for k, entry in metrics.get("knn_sensitivity", {}).get("settings", {}).items():
        yield f"knn_k{k}", entry["metrics"]


def export_semantic(directory, reports, summary):
    """Publish an immutable, hash-indexed bundle. Verify every artifact on resume."""
    directory = Path(directory)
    sources = [(report, sha) for report, sha in reports if "semantic_protocol" in report["metrics"]]
    if not sources:
        return None
    binding = {"protocol": PROTOCOL, "inputs": sorted(sha for _, sha in sources),
               "comparisons_sha256": json_digest(summary)}
    root = directory / "semantic-difficulty" / json_digest(binding)
    root.mkdir(parents=True, exist_ok=True)
    index = root / "index.json"
    with exclusive_writer(root / "writer.lock"):
        if index.exists():
            saved = read_json(index)
            if saved["binding"] != binding:
                raise ValueError("Incompatible semantic report inputs")
            for artifact in saved["artifacts"]:
                if digest(artifact["path"]) != artifact["sha256"]:
                    raise ValueError("Semantic report artifact bytes changed")
        else:
            tables = {"metrics": [], "classes": [], "paired": list(_paired_rows(summary["comparisons"]))}
            cells = []
            for report, sha in sorted(sources, key=lambda item: item[1]):
                cells.append(_score_rows(report, sha, root, tables))
                for method, metrics in _secondary_scores(report):
                    secondary = {**report, "method": method, "metrics": metrics, "role": "secondary",
                                 "threshold": metrics["threshold"]}
                    cells.append(_score_rows(secondary, sha, root, tables))
            artifacts = [{"path": cell["plot"], "sha256": cell["plot_sha256"]} for cell in cells if "plot" in cell]
            for name, rows in tables.items():
                if rows:
                    artifacts.append(_csv(root / f"{name}.csv", rows))
            write_json(index, {"binding": binding, "artifacts": artifacts, "cells": cells,
                               "primary_endpoint": "overall_auoscr", "secondary": "semantic_difficulty"})
    return {"path": str(index), "sha256": digest(index)}
