"""Aggregate observed outcomes from the two primary conditions by trial."""

from pathlib import Path
from statistics import mean, stdev

from .config import read_json
from .repro import atomic_write, digest, write_json


PROFILES = ("VIT-E01", "VIT-E02")
METRICS = ("known_top1", "auroc", "oscr", "tnr_at_95_tpr", "calibrated_unknown_tnr")


def describe(values):
    return {"mean": mean(values) if values else None,
            "sample_sd": stdev(values) if len(values) > 1 else None, "count": len(values)}


def measured_cell(root, run_root, trial, condition, profile):
    from .study import prediction_identity

    registry = None
    if run_root is not None:
        path = Path(run_root) / "scratch" / f"trial-{trial:03}" / profile / "registry.json"
        if path.is_file():
            registry = read_json(path)
    path = root / profile / f"trial-{trial:03}" / condition / "evaluation.json"
    if not path.is_file():
        return {"status": "pending", "experiment_status": registry["status"] if registry else "waiting_for_datasets",
                **dict.fromkeys(METRICS)}, None, None
    result = read_json(path)
    run = result["run"]
    expected = "original" if profile == "VIT-E01" else "foreground"
    if (run["trial"] != trial or run["profile"] != profile or run["condition"] != expected
            or result["test_condition"] != condition or result["training_condition"] != expected
            or run["initialization"]["strategy"] != "scratch"
            or result["test_identity_sha256"] != prediction_identity(result["test"])):
        raise ValueError(f"Unexpected evaluation identity in {path}")
    if run_root is not None:
        recorded = registry["evaluations"].get(condition, {}) if registry else {}
        if (not registry or registry["run"] != run or recorded.get("sha256") != digest(path)
                or recorded.get("checkpoint_sha256") != result["checkpoint_sha256"]):
            raise ValueError(f"Evaluation differs from the experiment registry: {path}")
    score = result["measured"]["mls"]
    calibration = score["calibration"]
    if (calibration["source_condition"] != expected or calibration["evaluation_condition"] != condition
            or calibration["policy"] != "training_matched_threshold_transfer"
            or calibration["checkpoint_sha256"] != result["checkpoint_sha256"]):
        raise ValueError(f"Unexpected calibration provenance in {path}")
    metrics = {"known_top1": score["known_classification"].get("top1"),
               **{key: score["unknown_detection"].get(key) for key in METRICS[1:]}}
    shared = {key: value for key, value in run.items() if key not in {"profile", "condition"}}
    return {"status": "evaluated", "experiment_status": registry["status"] if registry else None,
            "checkpoint_sha256": result["checkpoint_sha256"], **metrics}, shared, result["test_identity_sha256"]


def summarize(root, trials, output, *, run_root=None):
    root, output = Path(root), Path(output)
    if not trials or len(set(trials)) != len(trials) or any(trial < 0 for trial in trials):
        raise ValueError("Trial identifiers must be unique and nonnegative")
    if output.suffix.lower() != ".json":
        raise ValueError("Summary output must end in .json")
    report = {"score": "mls", "requested_trials": trials, "test_conditions": {}}
    cohort_identity, study_inputs = None, None
    checkpoints = {}
    for condition in ("original", "foreground"):
        rows = []
        for trial in trials:
            pair, provenance = {}, []
            for profile in PROFILES:
                cell, shared, identity = measured_cell(root, run_root, trial, condition, profile)
                pair[profile] = cell
                if shared is not None:
                    provenance.append(shared)
                    sha = cell["checkpoint_sha256"]
                    current = (shared["dataset"], shared["recipe_sha256"])
                    if study_inputs is None:
                        cohort_identity, study_inputs = identity, current
                    if current != study_inputs or identity != cohort_identity:
                        raise ValueError("Aggregated results must share dataset, test cohort and recipe identity")
                    if checkpoints.setdefault((trial, profile), sha) != sha:
                        raise ValueError(f"Trial {trial} results disagree on checkpoint identity")
            if len(provenance) == 2 and provenance[0] != provenance[1]:
                raise ValueError(f"Trial {trial} results do not share matched training provenance")
            gain = {key: pair["VIT-E02"][key] - pair["VIT-E01"][key]
                    if all(value[key] is not None for value in pair.values()) else None for key in METRICS}
            rows.append({"trial": trial, "results": pair, "foreground_minus_original": gain})
        cohorts = {
            profile: {key: describe([row["results"][profile][key] for row in rows
                                     if row["results"][profile][key] is not None]) for key in METRICS}
            for profile in PROFILES
        }
        paired = {key: describe([row["foreground_minus_original"][key] for row in rows
                                 if row["foreground_minus_original"][key] is not None]) for key in METRICS}
        report["test_conditions"][condition] = {"trials": rows, "by_training_profile": cohorts, "paired": paired}
    write_json(output, report)
    write_markdown(output.with_suffix(".md"), report)
    return report


def write_markdown(output, report):
    def number(value):
        return f"{value:.4f}" if value is not None else "—"

    lines = ["# Standard ViT results", "", "Primary knownness score is MLS.", ""]
    for condition, values in report["test_conditions"].items():
        lines.extend([f"## {condition.capitalize()} test inputs", "",
                      "| Trial | Training profile | Status | Known top-1 | AUROC | OSCR | Calibrated unknown TNR |",
                      "| --- | --- | --- | ---: | ---: | ---: | ---: |"])
        for trial in values["trials"]:
            for profile, row in trial["results"].items():
                status = row["experiment_status"] or row["status"]
                metrics = [number(row[key]) for key in ("known_top1", "auroc", "oscr", "calibrated_unknown_tnr")]
                lines.append("| " + " | ".join([str(trial["trial"]), profile, status.replace("_", " "), *metrics]) + " |")
        delta = values["paired"]["auroc"]
        lines.extend(["", f"Mean paired AUROC difference (foreground-trained minus original-trained) "
                          f"{number(delta['mean'])} across {delta['count']} observed pairs.", ""])
    atomic_write(output, lambda stream: stream.write("\n".join(lines).encode("utf-8")))
