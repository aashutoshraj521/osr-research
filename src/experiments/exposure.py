"""Matched cohort grouping, split-leakage safety, and exposure policy comparison.

NOTE: Final selection between ``repeat_per_instance`` and ``source_balanced_rotation``
remains explicitly marked ``PENDING_RESEARCH_REVIEW`` per ``docs/EXPERIMENT_PLAN.md``.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .noise import seed_v1

PENDING_REVIEW_STATUS = "PENDING_RESEARCH_REVIEW"
EXPOSURE_POLICIES = ("repeat_per_instance", "source_balanced_rotation")
DISALLOWED_DISPOSITIONS = frozenset({"duplicate", "quarantine", "REJECTED"})


@dataclass(frozen=True)
class SourceGroup:
    source_split: str
    source_id: str
    wnid: str
    source_sha256: str | None
    instance_ids: tuple[str, ...]
    records: tuple[dict[str, Any], ...]


def _extract_source_id(rec: Mapping[str, Any]) -> str:
    sid = rec.get("source_image_id") or rec.get("source_id")
    if not isinstance(sid, str) or not sid:
        raise ValueError(f"Record missing source_image_id/source_id: {rec!r}")
    return sid


def _extract_split(rec: Mapping[str, Any]) -> str:
    split = rec.get("source_split") or rec.get("split")
    if not isinstance(split, str) or not split:
        raise ValueError(f"Record missing source_split/split: {rec!r}")
    return split


def group_by_source(
    records: Iterable[Mapping[str, Any]],
    *,
    require_active: bool = True,
    allow_mixed_class_source: bool = False,
    quarantined_source_ids: Iterable[str] | None = None,
) -> list[SourceGroup]:
    """Group eligible instance records by ``source_id`` and enforce zero split/duplicate leakage."""
    quarantined = set(quarantined_source_ids or ())
    seen_instances: set[str] = set()
    by_source_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    source_splits: dict[str, set[str]] = defaultdict(set)
    source_partitions: dict[str, set[str]] = defaultdict(set)
    sha_splits: dict[str, set[str]] = defaultdict(set)
    sha_partitions: dict[str, set[str]] = defaultdict(set)

    for raw in records:
        rec = dict(raw)
        iid = rec.get("instance_id")
        if not isinstance(iid, str) or not iid:
            raise ValueError(f"Record missing instance_id: {rec!r}")
        if iid in seen_instances:
            raise ValueError(f"Duplicate instance_id detected: {iid!r}")
        seen_instances.add(iid)

        sid = _extract_source_id(rec)
        if sid in quarantined:
            if require_active:
                continue
            raise ValueError(f"Quarantined cross-split source_id included: {sid!r}")

        if require_active:
            disp = rec.get("disposition")
            active = rec.get("active_membership")
            if disp is not None and disp in DISALLOWED_DISPOSITIONS:
                continue
            if active is not None and str(active).lower() != "true":
                continue

        split = _extract_split(rec)
        wnid = rec.get("wnid")
        if not isinstance(wnid, str) or not wnid:
            raise ValueError(f"Record {iid!r} missing wnid")

        partition = rec.get("partition")
        src_sha = rec.get("source_image_sha256")

        source_splits[sid].add(split)
        if len(source_splits[sid]) > 1:
            raise ValueError(f"Split leakage: source_id {sid!r} appears in splits {sorted(source_splits[sid])}")

        if partition is not None:
            source_partitions[sid].add(str(partition))
            if len(source_partitions[sid]) > 1:
                raise ValueError(
                    f"Partition leakage: source_id {sid!r} crosses partitions {sorted(source_partitions[sid])}"
                )

        if isinstance(src_sha, str) and src_sha:
            sha_splits[src_sha].add(split)
            if len(sha_splits[src_sha]) > 1:
                raise ValueError(
                    f"Cross-split duplicate leakage: SHA-256 {src_sha!r} appears in splits {sorted(sha_splits[src_sha])}"
                )
            if partition is not None:
                sha_partitions[src_sha].add(str(partition))
                if len(sha_partitions[src_sha]) > 1:
                    raise ValueError(
                        f"Cross-partition duplicate leakage: SHA-256 {src_sha!r} crosses {sorted(sha_partitions[src_sha])}"
                    )

        by_source_id[sid].append(rec)

    groups: list[SourceGroup] = []
    for sid in sorted(by_source_id):
        rows = sorted(by_source_id[sid], key=lambda r: str(r["instance_id"]))
        splits = {_extract_split(r) for r in rows}
        wnids = {str(r["wnid"]) for r in rows}
        if not allow_mixed_class_source and len(wnids) > 1:
            raise ValueError(f"Source {sid!r} has conflicting target WNIDs: {sorted(wnids)}")
        shas = {r.get("source_image_sha256") for r in rows if r.get("source_image_sha256")}
        if len(shas) > 1:
            raise ValueError(f"Source {sid!r} has conflicting source_image_sha256 values")
        groups.append(
            SourceGroup(
                source_split=next(iter(splits)),
                source_id=sid,
                wnid=rows[0]["wnid"],
                source_sha256=next(iter(shas)) if shas else None,
                instance_ids=tuple(str(r["instance_id"]) for r in rows),
                records=tuple(rows),
            )
        )
    return groups


def select_epoch_exposures(
    groups: Sequence[SourceGroup],
    *,
    policy: str,
    epoch: int = 0,
    run_id: str = "e1_e5",
    master_seed: int = 42,
    rotation_mode: str = "seeded_cyclic",
) -> list[dict[str, Any]]:
    """Produce deterministic epoch exposure list under ``repeat_per_instance`` or ``source_balanced_rotation``."""
    if policy not in EXPOSURE_POLICIES:
        raise ValueError(f"Unsupported exposure policy {policy!r}; expected one of {EXPOSURE_POLICIES}")
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
        raise ValueError(f"epoch must be a non-negative integer, got {epoch!r}")
    if rotation_mode not in ("seeded_cyclic", "cyclic"):
        raise ValueError(f"Unsupported rotation_mode: {rotation_mode!r}")

    selected: list[dict[str, Any]] = []
    if policy == "repeat_per_instance":
        for g in groups:
            for rec in g.records:
                selected.append(dict(rec))
    else:
        for g in groups:
            m = len(g.records)
            if m == 1:
                idx = 0
            elif rotation_mode == "cyclic":
                idx = epoch % m
            else:
                offset = seed_v1(
                    "exposure_rotation",
                    source=g.source_id,
                    run=run_id,
                    epoch=None,
                    stream="offset",
                    master_seed=master_seed,
                )
                idx = (offset + epoch) % m
            selected.append(dict(g.records[idx]))
    return selected


def verify_matched_cohort_exposures(
    exposures_by_condition: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    expected_conditions: Sequence[str] = ("E1", "E2", "E3", "E4", "E5"),
) -> dict[str, Any]:
    """Verify exact (source_id, instance_id, wnid) exposure parity across E1-E5."""
    missing = [c for c in expected_conditions if c not in exposures_by_condition]
    if missing:
        raise ValueError(f"Missing conditions for cohort parity check: {missing}")

    ref_cond = expected_conditions[0]
    ref_sig = [
        (_extract_split(r), _extract_source_id(r), str(r["instance_id"]), str(r["wnid"]))
        for r in exposures_by_condition[ref_cond]
    ]
    for cond in expected_conditions[1:]:
        sig = [
            (_extract_split(r), _extract_source_id(r), str(r["instance_id"]), str(r["wnid"]))
            for r in exposures_by_condition[cond]
        ]
        if sig != ref_sig:
            raise ValueError(f"Exposure mismatch between {ref_cond} and {cond}")
    return {
        "matched": True,
        "conditions": list(expected_conditions),
        "exposure_count": len(ref_sig),
        "unique_sources": len({x[1] for x in ref_sig}),
        "unique_instances": len({x[2] for x in ref_sig}),
    }


def _balance_stats(counts: Mapping[str, int]) -> dict[str, Any]:
    if not counts:
        return {"num_classes": 0, "min": 0, "max": 0, "mean": 0.0, "imbalance_ratio": None, "cv": None}
    vals = np.array(list(counts.values()), dtype=np.float64)
    mean = float(vals.mean())
    min_v = int(vals.min())
    max_v = int(vals.max())
    return {
        "num_classes": len(counts),
        "min": min_v,
        "max": max_v,
        "mean": mean,
        "imbalance_ratio": (max_v / min_v) if min_v > 0 else float("inf"),
        "cv": float(vals.std() / mean) if mean > 0 else 0.0,
    }


def analyze_exposure_policy(
    records: Iterable[Mapping[str, Any]],
    *,
    policy: str,
    epochs: int = 10,
    run_id: str = "e1_e5",
    master_seed: int = 42,
    require_active: bool = True,
    rotation_mode: str = "seeded_cyclic",
) -> dict[str, Any]:
    """Compute source weighting, class balance, and effective exposure metrics for one policy."""
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs!r}")
    groups = group_by_source(records, require_active=require_active)

    per_epoch_counts: list[int] = []
    cumulative_wnid: Counter[str] = Counter()
    cumulative_source: Counter[str] = Counter()
    seen_instances: set[str] = set()
    first_epoch_wnid: Counter[str] = Counter()

    for ep in range(epochs):
        ep_rows = select_epoch_exposures(
            groups,
            policy=policy,
            epoch=ep,
            run_id=run_id,
            master_seed=master_seed,
            rotation_mode=rotation_mode,
        )
        per_epoch_counts.append(len(ep_rows))
        for r in ep_rows:
            sid = _extract_source_id(r)
            wnid = str(r["wnid"])
            iid = str(r["instance_id"])
            cumulative_wnid[wnid] += 1
            cumulative_source[sid] += 1
            seen_instances.add(iid)
            if ep == 0:
                first_epoch_wnid[wnid] += 1

    per_epoch_source_weights = (
        [len(g.records) for g in groups] if policy == "repeat_per_instance" else [1 for _ in groups]
    )
    sw_arr = np.array(per_epoch_source_weights, dtype=np.float64) if per_epoch_source_weights else np.array([0.0])
    total_instances = sum(len(g.records) for g in groups)

    return {
        "policy": policy,
        "review_status": PENDING_REVIEW_STATUS,
        "epochs": epochs,
        "unique_sources": len(groups),
        "total_eligible_instances": total_instances,
        "multi_instance_sources": sum(1 for g in groups if len(g.records) > 1),
        "exposures_per_epoch": per_epoch_counts[0] if per_epoch_counts else 0,
        "cumulative_exposures": sum(per_epoch_counts),
        "unique_instances_visited": len(seen_instances),
        "instance_coverage_fraction": (len(seen_instances) / total_instances) if total_instances else 0.0,
        "source_weight_per_epoch": {
            "min": float(sw_arr.min()),
            "max": float(sw_arr.max()),
            "mean": float(sw_arr.mean()),
            "std": float(sw_arr.std()),
        },
        "first_epoch_class_counts": dict(sorted(first_epoch_wnid.items())),
        "cumulative_class_counts": dict(sorted(cumulative_wnid.items())),
        "first_epoch_class_balance": _balance_stats(first_epoch_wnid),
        "cumulative_class_balance": _balance_stats(cumulative_wnid),
    }


def compare_exposure_policies(
    records: Iterable[Mapping[str, Any]],
    *,
    epochs: int = 10,
    run_id: str = "e1_e5",
    master_seed: int = 42,
    require_active: bool = True,
    rotation_mode: str = "seeded_cyclic",
) -> dict[str, Any]:
    """Compare ``repeat_per_instance`` vs. ``source_balanced_rotation`` across E1-E5 without selecting a winner."""
    materialized = [dict(r) for r in records]
    groups = group_by_source(materialized, require_active=require_active)
    analyses: dict[str, Any] = {}
    parity: dict[str, Any] = {}

    for policy in EXPOSURE_POLICIES:
        analyses[policy] = analyze_exposure_policy(
            materialized,
            policy=policy,
            epochs=epochs,
            run_id=run_id,
            master_seed=master_seed,
            require_active=require_active,
            rotation_mode=rotation_mode,
        )
        ep0 = select_epoch_exposures(
            groups, policy=policy, epoch=0, run_id=run_id, master_seed=master_seed, rotation_mode=rotation_mode
        )
        parity[policy] = verify_matched_cohort_exposures(
            {cond: ep0 for cond in ("E1", "E2", "E3", "E4", "E5")}
        )

    return {
        "selected_policy": None,
        "review_status": PENDING_REVIEW_STATUS,
        "conditions_checked": ["E1", "E2", "E3", "E4", "E5"],
        "policies": analyses,
        "matched_cohort_parity": parity,
    }
