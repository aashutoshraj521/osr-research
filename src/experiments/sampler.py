"""Reusable observable-geometry BucketBatchSampler and matched E3/E4/E5 alignment checks.

Groups sample indices strictly by assigned target ``(height, width)`` bucket — NEVER by
ground-truth class label — mixes classes naturally within each bucket batch, preserves all
minority classes and extreme aspect ratios (``drop_last=False``), and derives per-epoch
shuffle seeds deterministically via SHA-256 seed derivation v1.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
import random
from typing import Any, Iterator, Mapping, Sequence

from torch.utils.data import Sampler

from .bucketing import validate_hw_pair


def derive_sampler_seed(
    *,
    master_seed: int = 42,
    operation: str = "bucket_batch_sampler",
    run_id: str = "",
    epoch: int | None = None,
    stream: str = "sampler",
) -> int:
    """Canonical SHA-256 seed derivation v1 matching ``IMPLEMENTATION_RECORD.md`` §06B."""
    if isinstance(master_seed, bool) or not isinstance(master_seed, int):
        raise ValueError(f"master_seed must be an integer, got {master_seed!r}")
    if epoch is not None and (isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0):
        raise ValueError(f"epoch must be a non-negative integer or None, got {epoch!r}")
    payload = [master_seed, operation, "", "", str(run_id), epoch, stream]
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return int.from_bytes(hashlib.sha256(encoded).digest()[:4], "big")


class BucketBatchSampler(Sampler[list[int]]):
    """Batch sampler grouping indices exclusively by assigned ``(H_b, W_b)`` target shape."""

    def __init__(
        self,
        bucket_assignments: Sequence[tuple[int, int]],
        batch_size: int,
        *,
        training: bool = True,
        epoch: int = 0,
        master_seed: int = 42,
        run_id: str = "",
        drop_last: bool = False,
        allow_drop_last: bool = False,
    ) -> None:
        super().__init__()
        if not bucket_assignments:
            raise ValueError("bucket_assignments cannot be empty")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
        if drop_last and not allow_drop_last:
            raise ValueError(
                "drop_last=True is disallowed by default because it silently drops minority classes "
                "and extreme aspect ratios; pass drop_last=False or set allow_drop_last=True explicitly"
            )
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise ValueError(f"epoch must be a non-negative int, got {epoch!r}")

        self.bucket_assignments: tuple[tuple[int, int], ...] = tuple(
            validate_hw_pair(pair[0], pair[1]) for pair in bucket_assignments
        )
        self.batch_size: int = int(batch_size)
        self.training: bool = bool(training)
        self.epoch: int = int(epoch)
        self.master_seed: int = int(master_seed)
        self.run_id: str = str(run_id)
        self.drop_last: bool = bool(drop_last)

        groups: dict[tuple[int, int], list[int]] = defaultdict(list)
        for idx, hw in enumerate(self.bucket_assignments):
            groups[hw].append(idx)
        self.groups: dict[tuple[int, int], tuple[int, ...]] = {
            hw: tuple(groups[hw])
            for hw in sorted(groups, key=lambda pair: (math.log(pair[1] / pair[0]), pair[0], pair[1]))
        }

    def set_epoch(self, epoch: int) -> None:
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise ValueError(f"epoch must be a non-negative int, got {epoch!r}")
        self.epoch = int(epoch)

    def _build_plan(self) -> list[tuple[tuple[int, int], list[int]]]:
        batches: list[tuple[tuple[int, int], list[int]]] = []
        if self.training:
            rng = random.Random(
                derive_sampler_seed(
                    master_seed=self.master_seed,
                    run_id=self.run_id,
                    epoch=self.epoch,
                )
            )
            for hw, base_ids in self.groups.items():
                ids = list(base_ids)
                rng.shuffle(ids)
                limit = len(ids) - (len(ids) % self.batch_size) if self.drop_last else len(ids)
                for start in range(0, limit, self.batch_size):
                    chunk = ids[start : start + self.batch_size]
                    if chunk:
                        batches.append((hw, chunk))
            rng.shuffle(batches)
        else:
            for hw, base_ids in self.groups.items():
                ids = list(base_ids)
                limit = len(ids) - (len(ids) % self.batch_size) if self.drop_last else len(ids)
                for start in range(0, limit, self.batch_size):
                    chunk = ids[start : start + self.batch_size]
                    if chunk:
                        batches.append((hw, chunk))
        return batches

    def iter_batches_with_buckets(self) -> Iterator[tuple[tuple[int, int], list[int]]]:
        """Yield ``((H_b, W_b), batch_indices)`` pairs for the configured mode and epoch."""
        yield from self._build_plan()

    def __iter__(self) -> Iterator[list[int]]:
        for _, batch in self._build_plan():
            yield batch

    def __len__(self) -> int:
        if self.drop_last:
            return sum(len(ids) // self.batch_size for ids in self.groups.values())
        return sum(math.ceil(len(ids) / self.batch_size) for ids in self.groups.values())

    def utilization_report(self) -> dict[str, Any]:
        """Report batch utilization, partial-batch counts, and per-bucket populations."""
        plan = self._build_plan()
        emitted_samples = sum(len(b) for _, b in plan)
        total_slots = len(plan) * self.batch_size
        full_batches = sum(1 for _, b in plan if len(b) == self.batch_size)
        partial_batches = sum(1 for _, b in plan if len(b) < self.batch_size)
        per_bucket: dict[str, dict[str, int | float]] = {}
        for hw, ids in self.groups.items():
            key = f"{hw[0]}x{hw[1]}"
            b_cnt = (len(ids) // self.batch_size) if self.drop_last else math.ceil(len(ids) / self.batch_size)
            rem = len(ids) % self.batch_size
            per_bucket[key] = {
                "samples": len(ids),
                "batches": b_cnt,
                "partial_batches": 0 if (self.drop_last or rem == 0) else 1,
                "trailing_partial_size": 0 if (self.drop_last or rem == 0) else rem,
            }
        return {
            "total_input_samples": len(self.bucket_assignments),
            "emitted_samples": emitted_samples,
            "dropped_samples": len(self.bucket_assignments) - emitted_samples,
            "num_buckets": len(self.groups),
            "batch_size": self.batch_size,
            "total_batches": len(plan),
            "full_batches": full_batches,
            "partial_batches": partial_batches,
            "batch_utilization": (emitted_samples / total_slots) if total_slots else 0.0,
            "training": self.training,
            "epoch": self.epoch if self.training else None,
            "drop_last": self.drop_last,
            "per_bucket": per_bucket,
        }

    def audit_class_mixing(self, wnids: Sequence[str]) -> dict[str, Any]:
        """Post-hoc audit proving batches mix classes rather than grouping by ground-truth class."""
        if len(wnids) != len(self.bucket_assignments):
            raise ValueError(f"wnids length {len(wnids)} != sample count {len(self.bucket_assignments)}")
        plan = self._build_plan()
        multi_sample_batches = 0
        mixed_class_batches = 0
        distinct_per_batch: list[int] = []
        for _, batch in plan:
            cls_cnt = len({wnids[idx] for idx in batch})
            distinct_per_batch.append(cls_cnt)
            if len(batch) > 1:
                multi_sample_batches += 1
                if cls_cnt > 1:
                    mixed_class_batches += 1
        return {
            "total_batches": len(plan),
            "multi_sample_batches": multi_sample_batches,
            "mixed_class_batches": mixed_class_batches,
            "mixed_class_batch_fraction": (mixed_class_batches / multi_sample_batches) if multi_sample_batches else None,
            "min_classes_in_batch": min(distinct_per_batch) if distinct_per_batch else 0,
            "mean_classes_per_batch": (sum(distinct_per_batch) / len(distinct_per_batch)) if distinct_per_batch else 0.0,
            "max_classes_in_batch": max(distinct_per_batch) if distinct_per_batch else 0,
        }


def verify_matched_bucket_assignments(
    assignments_by_condition: Mapping[str, Sequence[tuple[int, int]]],
    instance_ids_by_condition: Mapping[str, Sequence[str]] | None = None,
    *,
    required_conditions: Sequence[str] = ("E3", "E4", "E5"),
) -> dict[str, Any]:
    """Enforce identical bucket assignments across matched ``E3``/``E4``/``E5`` instances."""
    missing = [c for c in required_conditions if c not in assignments_by_condition]
    if missing:
        raise ValueError(f"Missing required matched condition(s): {missing}")

    ref_cond = required_conditions[0]
    ref_assign = [validate_hw_pair(p[0], p[1]) for p in assignments_by_condition[ref_cond]]
    if not ref_assign:
        raise ValueError(f"Condition {ref_cond} has empty bucket assignments")

    if instance_ids_by_condition is not None:
        if any(c not in instance_ids_by_condition for c in required_conditions):
            raise ValueError("instance_ids_by_condition missing one or more required conditions")
        ref_ids = list(instance_ids_by_condition[ref_cond])
        if len(ref_ids) != len(ref_assign) or len(set(ref_ids)) != len(ref_ids):
            raise ValueError(f"Duplicate or mismatched instance_ids in {ref_cond}")
        ref_map = dict(zip(ref_ids, ref_assign, strict=True))
        for cond in required_conditions[1:]:
            cond_ids = list(instance_ids_by_condition[cond])
            cond_assign = [validate_hw_pair(p[0], p[1]) for p in assignments_by_condition[cond]]
            if len(cond_ids) != len(cond_assign) or set(cond_ids) != set(ref_ids):
                raise ValueError(f"Instance cohort mismatch between {ref_cond} and {cond}")
            for iid, hw in zip(cond_ids, cond_assign, strict=True):
                if ref_map[iid] != hw:
                    raise ValueError(
                        f"Matched geometry bucket mismatch for {iid}: "
                        f"{ref_cond}={ref_map[iid]} vs {cond}={hw}"
                    )
    else:
        for cond in required_conditions[1:]:
            cond_assign = [validate_hw_pair(p[0], p[1]) for p in assignments_by_condition[cond]]
            if len(cond_assign) != len(ref_assign):
                raise ValueError(
                    f"Length mismatch between {ref_cond} ({len(ref_assign)}) and {cond} ({len(cond_assign)})"
                )
            for idx, (a, b) in enumerate(zip(ref_assign, cond_assign, strict=True)):
                if a != b:
                    raise ValueError(f"Matched bucket mismatch at index {idx}: {ref_cond}={a} vs {cond}={b}")

    return {
        "matched": True,
        "conditions": list(required_conditions),
        "num_instances": len(ref_assign),
        "bucket_counts": {f"{k[0]}x{k[1]}": v for k, v in sorted(Counter(ref_assign).items())},
    }
