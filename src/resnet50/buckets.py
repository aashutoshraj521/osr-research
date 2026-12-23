"""ResNet-50's shared observable geometry bank and exposure-preserving batch plan."""

from collections import Counter, defaultdict
import json

import numpy as np

from experiments.bucketing import assign_buckets, freeze_buckets, generate_candidate_buckets, explore_buckets
from experiments.sampler import BucketBatchSampler
from standard_vit.repro import digest, json_digest
from .schedule import build_adaptive_plan, validate_batch_schedule


CONSTRAINTS = {"target_area": 224 ** 2, "alignment": 32, "min_side": 64,
               "max_side": 512, "area_tolerance": .05}
COUNTS = (4, 8, 16, 32, 64)
WEIGHTING = "equal_geometry_families_classes_and_sources_v1"


def geometry_weights(sources, objects):
    """Give each family, each WNID within it and each source within a WNID equal mass."""
    weights = []
    for rows in (sources, objects):
        counts = Counter((row["wnid"], row["source_image_id"]) for row in rows)
        class_sources = Counter(wnid for wnid, _ in counts)
        weights.extend(.5 / (len(class_sources) * class_sources[wnid] * counts[wnid, source])
                       for wnid, source in ((row["wnid"], row["source_image_id"]) for row in rows))
    return np.asarray(weights, dtype=np.float64)


def fit_candidates(sources, objects, *, batch_size, accumulation=8, batch_schedule=None,
                   cohort=None, partition_approved=False):
    """Explore historical boxes or fit a candidate sweep on the reviewed known-training cohort."""
    if not sources or not objects:
        raise ValueError("Both original and object geometry are required")
    if batch_schedule is not None:
        validate_batch_schedule(
            batch_schedule,
            epochs=batch_schedule["phases"][-1]["end_epoch"],
            micro_batch_size=batch_size,
            accumulation=accumulation,
        )
        phase_budgets = []
        seen_effective = set()
        for phase in batch_schedule["phases"]:
            eff = phase["effective_batch_size"]
            if eff not in seen_effective:
                seen_effective.add(eff)
                phase_budgets.append((eff, phase["accumulation"]))
    else:
        phase_budgets = None
    rows = [*sources, *objects]
    h, w = ([r[key] for r in rows] for key in ("height", "width"))
    weights = geometry_weights(sources, objects)
    feasible = generate_candidate_buckets(**CONSTRAINTS)
    measured = []
    tested = sorted({min(k, len(feasible)) for k in COUNTS})
    supervision = None
    if cohort is not None:
        selected = {s.instance_id: s for s in cohort.samples if s.partition == "known_train"}
        expected_sources = {(s.source_id, s.wnid) for s in selected.values()}
        if ({r["instance_id"] for r in objects} != selected.keys() or len(objects) != len(selected)
                or {(r["source_image_id"], r["wnid"]) for r in sources} != expected_sources
                or len(sources) != len(expected_sources)
                or any((r["source_image_id"], r["wnid"]) !=
                       (selected[r["instance_id"]].source_id, selected[r["instance_id"]].wnid) for r in objects)):
            raise ValueError("Bucket fitting requires exactly the approved known-training source and instance rows")
        classes = cohort.classes
        known = set(classes.classes)
        unknown = set().union(classes.partitions["unknown_validation"], classes.partitions["unknown_test"])
        supervision = {"split": "train", "known_wnids": known, "unknown_wnids": unknown,
                       "sample_splits": [r["split"] for r in rows], "sample_partitions": [r["partition"] for r in rows],
                       "partition_approved": partition_approved}
    elif any(r["split"] != "train" for r in rows):
        raise ValueError("Historical bucket exploration requires training geometry")
    for k in tested:
        if supervision is None:
            bank = explore_buckets(h, w, method="direct", k=k, sample_weights=weights, **CONSTRAINTS)
        else:
            bank = freeze_buckets(h, w, [r["wnid"] for r in rows], method="direct", k=k,
                                  sample_weights=weights, **supervision, **CONSTRAINTS)
            bank["governance"]["dataset_sha256"] = json_digest(cohort.identity)
        bank["weighting"] = WEIGHTING
        assigned = assign_buckets(h, w, bank)
        split = len(sources)
        metrics = {
            "E1": {"input_area": 224 ** 2, "padding_mean": 0.0},
            "E2": assignment_metrics(sources, assigned, slice(0, split), batch_size),
            "E3-E5": assignment_metrics(objects, assigned, slice(split, None), batch_size),
        }
        # E2 repeats each source once per accepted instance in the matched study.
        by_id = {row["source_image_id"]: shape for row, shape in
                 zip(sources, assigned["assigned_buckets"][:split], strict=True)}
        labels = [r["wnid"] for r in objects]
        for label, shapes in (("E1", [(224, 224)] * len(objects)),
                              ("E2", [by_id[r["source_image_id"]] for r in objects]),
                              ("E3-E5", assigned["assigned_buckets"][split:])):
            sampler = BucketBatchSampler(shapes, batch_size, epoch=0)
            if label != "E3-E5":
                metrics[label]["matched_exposure_batches"] = sampler.utilization_report()
                metrics[label]["matched_exposure_class_mixing"] = sampler.audit_class_mixing(labels)
            if phase_budgets is None:
                physical = Counter()
                exposures = Counter()
                for group in update_groups(sampler, batch_size * accumulation):
                    physical.update(map(len, group))
                    exposures[sum(map(len, group))] += 1
                metrics[label]["optimizer_plan"] = {"physical_batch_sizes": dict(physical),
                                                    "update_exposure_counts": dict(exposures)}
            else:
                by_effective = {}
                for eff, accum in phase_budgets:
                    physical = Counter()
                    exposures = Counter()
                    for group in update_groups(sampler, eff):
                        physical.update(map(len, group))
                        exposures[sum(map(len, group))] += 1
                    by_effective[str(eff)] = {
                        "effective_batch_size": eff,
                        "accumulation": accum,
                        "physical_batch_sizes": dict(physical),
                        "update_exposure_counts": dict(exposures),
                    }
                first_eff = str(batch_schedule["phases"][0]["effective_batch_size"])
                metrics[label]["optimizer_plan"] = by_effective[first_eff]
                metrics[label]["adaptive_optimizer_plans"] = by_effective
        measured.append({"bank": bank, "weighted_mean_padding": float(np.average(
            assigned["padding_fractions"], weights=weights)), "views": metrics})
    result = {"requested_counts": list(COUNTS), "effective_count_by_request": {k: min(k, len(feasible)) for k in COUNTS},
              "feasible_count": len(feasible),
              "feasible_shapes": feasible, "exploratory_only": cohort is None, "candidates": measured}
    if batch_schedule is not None:
        epochs = batch_schedule["phases"][-1]["end_epoch"]
        ref_lr = 0.1
        summary = build_adaptive_plan(
            len(objects), batch_schedule, epochs=epochs, warmup_epochs=min(5, epochs - 1),
            reference_lr=ref_lr, dynamic=True,
        )
        result["adaptive_plan_summary"] = {
            "policy": batch_schedule["policy"],
            "version": batch_schedule["version"],
            "batch_schedule_sha256": json_digest(batch_schedule),
            "reference_total_updates": summary["reference_total_updates"],
            "planned_total_updates": summary["planned_total_updates"],
            "planned_sample_exposures": summary["planned_sample_exposures"],
            "theoretical_update_reduction": summary["theoretical_update_reduction"],
            "transition_epochs": summary["transition_epochs"],
        }
    return result


def assignment_metrics(rows, assigned, section, batch_size):
    shapes = assigned["assigned_buckets"][section]
    pads = assigned["padding_fractions"][section]
    area = np.array([h * w for h, w in shapes], dtype=np.int64)
    ratios = np.array([r["width"] / r["height"] for r in rows])
    sampler = BucketBatchSampler(shapes, batch_size, epoch=0)
    labels = [r["wnid"] for r in rows]
    classes_by_bucket = defaultdict(set)
    for (h, w), label in zip(shapes, labels, strict=True):
        classes_by_bucket[f"{h}x{w}"].add(label)
    result = {"samples": len(rows), "padding_mean": float(pads.mean()),
              "padding_aggregate": float(assigned["padding_pixels"][section].sum(dtype=np.int64) / area.sum()),
              "padding_quantiles": dict(zip(("median", "p90", "p95", "p99"),
                                            np.quantile(pads, [.50, .90, .95, .99]).tolist())),
              "content_occupancy": float(1 - pads.mean()),
              "input_area": {str(a): n for a, n in sorted(Counter(area.tolist()).items())},
              "aspect_min": float(ratios.min()), "aspect_max": float(ratios.max()),
              "padding_at_aspect_extremes": [float(pads[ratios.argmin()]), float(pads[ratios.argmax()])],
              "area_compute_proxy": float(area.mean() / 224 ** 2),
              "uniform_fit": True,
              "aspect_ratio_distortion_max": 1.0,
              "classes_per_bucket": {key: len(labels) for key, labels in classes_by_bucket.items()},
              "batches": sampler.utilization_report(), "class_mixing": sampler.audit_class_mixing(labels)}
    if "foreground_area" in rows[0]:
        scale = assigned["scales"][section]
        fg = np.array([r["foreground_area"] for r in rows])
        result["estimated_foreground_occupancy"] = float(np.mean(fg * scale ** 2 / area))
    return result


def select_candidate(measured, *, min_utilization, minimum_gain):
    """Pick the smallest bank within the chosen gain of the best admissible padding."""
    candidates = [entry for entry in measured["candidates"] if min(
        entry["views"]["E2"]["matched_exposure_batches"]["batch_utilization"],
        entry["views"]["E3-E5"]["batches"]["batch_utilization"],
    ) >= min_utilization]
    if not candidates:
        raise ValueError("No bucket bank met the selected utilization floor")
    best = min(e["weighted_mean_padding"] for e in candidates)
    return min((e for e in candidates if e["weighted_mean_padding"] <= best + minimum_gain),
               key=lambda e: (len(e["bank"]["buckets"]), e["weighted_mean_padding"]))


def load_bank(path, approved_sha256, dataset):
    if digest(path) != approved_sha256:
        raise ValueError("Bucket bank does not match the approved recipe digest")
    bank = json.loads(path.read_bytes())
    governance = bank["governance"]
    shapes = [tuple(v) for v in bank["buckets"]]
    if (governance.get("frozen") is not True or governance.get("exploratory_only") is not False
            or governance.get("partition_approved") is not True or governance.get("fit_split") != "train"
            or governance.get("dataset_sha256") != json_digest(dataset)
            or bank.get("method") != "method_c_direct_opt" or bank.get("weighting") != WEIGHTING
            or bank.get("assignment_rule") != "min_padding" or bank.get("tie_order") != "hw"
            or not shapes or len(shapes) != len(set(shapes))
            or set(shapes) - set(generate_candidate_buckets(**CONSTRAINTS))
            or [tuple(v) for v in bank.get("bucket_tuples", shapes)] != shapes):
        raise ValueError("Require a compatible frozen known-training ResNet-50 bucket bank")
    selection = bank.get("selection")
    has_schedule = isinstance(selection, dict) and "batch_schedule" in selection
    if ("batch_schedule_sha256" in bank or "training_budget_version" in bank) and not has_schedule:
        raise ValueError("Bucket bank carries adaptive metadata without selection.batch_schedule")
    if has_schedule:
        schedule = selection["batch_schedule"]
        if (not isinstance(schedule, dict) or not isinstance(schedule.get("phases"), list)
                or not schedule["phases"] or not isinstance(schedule["phases"][-1], dict)
                or "end_epoch" not in schedule["phases"][-1]):
            raise ValueError("Bucket bank carries an invalid adaptive batch_schedule")
        batch_size = selection.get("batch_size")
        accumulation = selection["accumulation"] if "accumulation" in selection else None
        if "accumulation" in selection and (type(accumulation) is not int or accumulation < 1):
            raise ValueError("Bucket bank selection.accumulation must be a positive integer")
        validate_batch_schedule(
            schedule,
            epochs=schedule["phases"][-1]["end_epoch"],
            micro_batch_size=batch_size,
            accumulation=accumulation,
        )
        expected_digest = json_digest(schedule)
        if "batch_schedule_sha256" in bank and bank["batch_schedule_sha256"] != expected_digest:
            raise ValueError("Bucket bank batch_schedule digest mismatch")
        if "training_budget_version" in bank and bank["training_budget_version"] != schedule["policy"]:
            raise ValueError("Bucket bank training_budget_version disagrees with batch_schedule.policy")
    return bank


def validate_bank_training_budget(bank, config):
    """Ensure the resolved training budget matches the frozen bucket-bank selection."""
    runtime = config["runtime"]
    selection = bank.get("selection", {})
    if "batch_schedule" in config:
        if "batch_schedule" not in selection:
            raise ValueError(
                "Adaptive recipe requires a frozen bucket bank approved with the matching batch_schedule"
            )
        schedule = config["batch_schedule"]
        expected_digest = json_digest(schedule)
        if (selection.get("batch_size") != runtime["micro_batch_size"]
                or selection.get("batch_schedule") != schedule
                or ("accumulation" in selection and selection["accumulation"] != runtime["accumulation"])
                or ("batch_schedule_sha256" in bank and bank["batch_schedule_sha256"] != expected_digest)):
            raise ValueError("Adaptive training budget differs from the frozen bucket selection")
        return
    if "batch_schedule" in selection:
        raise ValueError(
            "Fixed-batch recipe cannot use a bucket bank bound to an adaptive batch_schedule"
        )
    if (selection.get("batch_size") != runtime["micro_batch_size"]
            or selection.get("accumulation") != runtime["accumulation"]):
        raise ValueError("Training budget differs from the frozen bucket selection")


def update_groups(sampler, effective):
    """Keep full physical batches intact and distribute bucket tails at the end."""
    if effective < 1:
        raise ValueError("Optimizer exposure budget must be positive")
    group, remaining = [], effective
    batches = sorted(sampler, key=lambda batch: len(batch) < sampler.batch_size)
    for batch in batches:
        while batch:
            piece, batch = batch[:remaining], batch[remaining:]
            group.append(piece)
            remaining -= len(piece)
            if remaining == 0:
                yield group
                group, remaining = [], effective
    if group:
        yield group
