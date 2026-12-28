"""Evaluation sensitivity reporting: primary vs unflagged-only vs flagged-only subsets.

Supports transparent comparison of evaluation metrics across ``FLAGGED_FOR_REVIEW``
and ``SOURCE_DUPLICATE_CANDIDATE`` samples without silently excluding valid flagged data.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable, Mapping, Sequence


def split_flagged_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    flagged_instance_ids: Iterable[str],
) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    flagged_set = set(flagged_instance_ids)
    unflagged = [r for r in rows if str(r.get("instance_id", "")) not in flagged_set]
    flagged = [r for r in rows if str(r.get("instance_id", "")) in flagged_set]
    return unflagged, flagged


def sensitivity_report(
    rows: Sequence[Mapping[str, Any]],
    *,
    flagged_instance_ids: Iterable[str],
    metric_fn: Callable[[Sequence[Mapping[str, Any]]], Mapping[str, Any]],
    label: str = "FLAGGED_FOR_REVIEW",
) -> dict[str, Any]:
    """Compute primary, unflagged-only, and flagged-only metrics plus delta summary."""
    unflagged, flagged = split_flagged_rows(rows, flagged_instance_ids=flagged_instance_ids)
    primary_metrics = dict(metric_fn(rows))
    unflagged_metrics = dict(metric_fn(unflagged)) if unflagged else None
    flagged_metrics = dict(metric_fn(flagged)) if flagged else None
    deltas: dict[str, float] = {}
    if unflagged_metrics is not None:
        for k, v in primary_metrics.items():
            uv = unflagged_metrics.get(k)
            if isinstance(v, (int, float)) and isinstance(uv, (int, float)):
                deltas[k] = float(uv) - float(v)
    return {
        "schema": 1,
        "flag_label": label,
        "counts": {
            "primary": len(rows),
            "unflagged": len(unflagged),
            "flagged": len(flagged),
            "flagged_fraction": (len(flagged) / len(rows)) if rows else 0.0,
        },
        "primary": primary_metrics,
        "unflagged_only": unflagged_metrics,
        "flagged_only": flagged_metrics,
        "delta_unflagged_minus_primary": deltas,
    }
