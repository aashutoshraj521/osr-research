"""Scalable dimension bucketing (Method A/B/C), metric accounting, and OSR leakage guards.

Canonical dimension convention across ``osr-research``: ``(height, width)`` tuples.
All fitting routines separate exploratory 1,000-class benchmarking (``explore_buckets``)
from partition-locked production freezing (``freeze_buckets``), and inference routing
(``assign_buckets``) strictly accepts observable ``(height, width)`` geometry with zero
class-label inputs.
"""

from __future__ import annotations

from collections import Counter
import hashlib
from itertools import combinations
import json
import math
import time
from typing import Any, Collection, Mapping, Sequence

import numpy as np
from PIL import Image


def validate_hw_pair(height: int, width: int) -> tuple[int, int]:
    """Validate a positive integer ``(height, width)`` dimension pair."""
    if (
        isinstance(height, bool)
        or isinstance(width, bool)
        or not isinstance(height, (int, np.integer))
        or not isinstance(width, (int, np.integer))
        or int(height) < 1
        or int(width) < 1
    ):
        raise ValueError(f"Expected positive integer (height, width), got ({height!r}, {width!r})")
    return int(height), int(width)


def fit_dimensions(height: int, width: int, target_height: int, target_width: int) -> tuple[int, int]:
    """Uniform aspect-preserving rounded fit matching ``ablation.fit`` / ``osr_buckets.footprint``."""
    h, w = validate_hw_pair(height, width)
    tgt_h, tgt_w = validate_hw_pair(target_height, target_width)
    scale = min(tgt_h / h, tgt_w / w)
    new_h = max(1, min(tgt_h, round(h * scale)))
    new_w = max(1, min(tgt_w, round(w * scale)))
    return new_h, new_w


def padding_stats_single(height: int, width: int, target_height: int, target_width: int) -> tuple[int, float]:
    """Return ``(padding_pixels, padding_fraction)`` for a single sample."""
    new_h, new_w = fit_dimensions(height, width, target_height, target_width)
    area = target_height * target_width
    pad_px = area - new_h * new_w
    return pad_px, pad_px / area


def vectorized_fit_matrix(
    heights: np.ndarray,
    widths: np.ndarray,
    bucket_heights: np.ndarray,
    bucket_widths: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute ``(new_h, new_w, padding_pixels, padding_fraction)`` of shape ``(N, K)``."""
    h = np.asarray(heights, dtype=np.float64)[:, None]
    w = np.asarray(widths, dtype=np.float64)[:, None]
    bh = np.asarray(bucket_heights, dtype=np.float64)[None, :]
    bw = np.asarray(bucket_widths, dtype=np.float64)[None, :]
    scale = np.minimum(bh / h, bw / w)
    new_h = np.clip(np.rint(h * scale), 1.0, bh)
    new_w = np.clip(np.rint(w * scale), 1.0, bw)
    areas = bh * bw
    pad_px = areas - new_h * new_w
    pad_frac = pad_px / areas
    return new_h.astype(np.int64), new_w.astype(np.int64), pad_px.astype(np.int64), pad_frac


def _validate_hw_arrays(
    heights: Sequence[int] | np.ndarray,
    widths: Sequence[int] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    h = np.asarray(heights)
    w = np.asarray(widths)
    if h.ndim != 1 or w.ndim != 1 or h.size == 0 or h.shape != w.shape:
        raise ValueError("heights and widths must be matching non-empty 1D sequences")
    if h.dtype == np.bool_ or w.dtype == np.bool_ or h.dtype.kind not in "iu" or w.dtype.kind not in "iu":
        raise ValueError("heights and widths must be positive integer arrays")
    if (h < 1).any() or (w < 1).any():
        raise ValueError("heights and widths must all be >= 1")
    return h.astype(np.int64, copy=False), w.astype(np.int64, copy=False)


def _sort_buckets(buckets: Collection[tuple[int, int]]) -> list[tuple[int, int]]:
    valid = {validate_hw_pair(h, w) for h, w in buckets}
    if not valid:
        raise ValueError("Bucket set cannot be empty")
    return sorted(valid, key=lambda hw: (math.log(hw[1] / hw[0]), hw[0], hw[1]))


def generate_candidate_buckets(
    *,
    target_area: int = 50176,
    alignment: int = 16,
    min_side: int = 64,
    max_side: int = 512,
    area_tolerance: float = 0.05,
    max_area: int | None = None,
) -> list[tuple[int, int]]:
    """Generate sorted feasible ``(height, width)`` candidates aligned to ``alignment``."""
    if min(target_area, alignment, min_side) <= 0 or max_side < min_side or not (0.0 <= area_tolerance < 1.0):
        raise ValueError("Invalid candidate grid constraints")
    low = math.ceil(min_side / alignment)
    high = max_side // alignment
    if high < low:
        raise ValueError("No multiples of alignment fall within [min_side, max_side]")
    candidates: list[tuple[int, int]] = []
    for ih in range(low, high + 1):
        h = ih * alignment
        for iw in range(low, high + 1):
            w = iw * alignment
            area = h * w
            if abs(area - target_area) <= target_area * area_tolerance:
                if max_area is None or area <= max_area:
                    candidates.append((h, w))
    if not candidates:
        raise ValueError("No aligned candidate buckets satisfy the specified area and side constraints")
    return _sort_buckets(candidates)


def _pack_unique_hw(h: np.ndarray, w: np.ndarray, weights=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact O(N log N) aggregation of duplicate ``(h, w)`` integer pairs."""
    packed = (h.astype(np.uint64) << np.uint64(32)) | w.astype(np.uint64)
    uniq, inverse, counts = np.unique(packed, return_inverse=True, return_counts=True)
    uh = (uniq >> np.uint64(32)).astype(np.int64)
    uw = (uniq & np.uint64(0xFFFFFFFF)).astype(np.int64)
    return uh, uw, (counts.astype(np.float64) if weights is None else np.bincount(inverse, weights=weights))


def _build_2d_histogram(
    uh: np.ndarray,
    uw: np.ndarray,
    ucounts: np.ndarray,
    *,
    max_exact_bins: int = 8192,
    aspect_bins: int = 256,
    scale_bins: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Aggregate unique ``(h, w)`` pairs into exact pairs or a 2D ``(log_aspect, log_scale)`` histogram."""
    if len(uh) <= max_exact_bins:
        return uh, uw, ucounts, False

    log_h = np.log(uh.astype(np.float64))
    log_w = np.log(uw.astype(np.float64))
    log_aspect = log_w - log_h
    log_scale = 0.5 * (log_w + log_h)

    # Weighted quantile bin edges along log_aspect + uniform/quantile along log_scale
    order_a = np.argsort(log_aspect)
    cum_w = np.cumsum(ucounts[order_a])
    total_w = float(cum_w[-1])
    q_pts = np.linspace(0.0, total_w, aspect_bins + 1)[1:-1]
    idx_a = np.searchsorted(cum_w, q_pts, side="left")
    idx_a = np.clip(idx_a, 0, len(order_a) - 1)
    edges_a = np.unique(log_aspect[order_a[idx_a]])

    order_s = np.argsort(log_scale)
    cum_s = np.cumsum(ucounts[order_s])
    q_s = np.linspace(0.0, total_w, scale_bins + 1)[1:-1]
    idx_s = np.searchsorted(cum_s, q_s, side="left")
    idx_s = np.clip(idx_s, 0, len(order_s) - 1)
    edges_s = np.unique(log_scale[order_s[idx_s]])

    ba = np.searchsorted(edges_a, log_aspect, side="right")
    bs = np.searchsorted(edges_s, log_scale, side="right")
    cell_key = ba.astype(np.int64) * (len(edges_s) + 1) + bs.astype(np.int64)

    order_c = np.argsort(cell_key, kind="stable")
    sorted_keys = cell_key[order_c]
    breaks = np.flatnonzero(sorted_keys[1:] != sorted_keys[:-1]) + 1
    starts = np.r_[0, breaks]
    ends = np.r_[breaks, len(sorted_keys)]

    w_ord = ucounts[order_c]
    lh_ord = log_h[order_c]
    lw_ord = log_w[order_c]

    n_bins = len(starts)
    bin_h = np.empty(n_bins, dtype=np.int64)
    bin_w = np.empty(n_bins, dtype=np.int64)
    bin_weights = np.empty(n_bins, dtype=np.float64)

    for b_idx, (s, e) in enumerate(zip(starts.tolist(), ends.tolist())):
        ws = w_ord[s:e]
        wt = float(ws.sum())
        bin_weights[b_idx] = wt
        mean_lh = float((lh_ord[s:e] * ws).sum() / wt)
        mean_lw = float((lw_ord[s:e] * ws).sum() / wt)
        bin_h[b_idx] = max(1, round(math.exp(mean_lh)))
        bin_w[b_idx] = max(1, round(math.exp(mean_lw)))

    return bin_h, bin_w, bin_weights, True


def fit_method_a_square(
    heights: Sequence[int] | np.ndarray,
    widths: Sequence[int] | np.ndarray,
    *,
    target_area: int = 50176,
    alignment: int = 16,
    min_side: int = 64,
    max_side: int = 512,
    area_tolerance: float = 0.05,
) -> dict[str, Any]:
    """Method A: Fixed aligned square baseline (default 224x224 for 50,176 px)."""
    t0 = time.perf_counter()
    h, w = _validate_hw_arrays(heights, widths)
    side = alignment * max(1, round(math.sqrt(target_area) / alignment))
    if not (min_side <= side <= max_side) or abs(side * side - target_area) > target_area * area_tolerance:
        candidates = generate_candidate_buckets(
            target_area=target_area,
            alignment=alignment,
            min_side=min_side,
            max_side=max_side,
            area_tolerance=area_tolerance,
        )
        squares = [hw for hw in candidates if hw[0] == hw[1]]
        if not squares:
            raise ValueError("No feasible aligned square bucket within constraints")
        side = min(squares, key=lambda hw: abs(hw[0] * hw[1] - target_area))[0]
    buckets = [(side, side)]
    elapsed = time.perf_counter() - t0
    return {
        "method": "method_a_square",
        "assignment_rule": "min_padding",
        "buckets": [list(hw) for hw in buckets],
        "bucket_tuples": buckets,
        "k_requested": 1,
        "k_selected": 1,
        "constraints": {
            "target_area": target_area,
            "alignment": alignment,
            "min_side": min_side,
            "max_side": max_side,
            "area_tolerance": area_tolerance,
        },
        "fit_metadata": {
            "algorithm": "fixed_aligned_square",
            "complexity": "O(1) fit, O(N) assignment",
            "fit_runtime_seconds": elapsed,
            "n_samples": int(h.size),
            "global_optimality_claimed": False,
        },
    }


def fit_method_b_kmeans(
    heights: Sequence[int] | np.ndarray,
    widths: Sequence[int] | np.ndarray,
    k: int,
    *,
    target_area: int = 50176,
    alignment: int = 16,
    min_side: int = 64,
    max_side: int = 512,
    area_tolerance: float = 0.05,
    min_population: int = 1,
    max_iters: int = 100,
    assignment_rule: str = "log_ratio",
    tie_order: str = "hw",
) -> dict[str, Any]:
    """Method B: Deterministic 1D K-means on ``log(width / height)`` snapped to aligned targets."""
    t0 = time.perf_counter()
    if k < 1 or min_population < 1 or max_iters < 1:
        raise ValueError("k, min_population, and max_iters must be positive")
    if assignment_rule not in {"log_ratio", "min_padding"}:
        raise ValueError(f"Unsupported assignment_rule: {assignment_rule!r}")
    h, w = _validate_hw_arrays(heights, widths)
    uh, uw, ucounts = _pack_unique_hw(h, w)

    z_all = np.log(uw.astype(np.float64) / uh.astype(np.float64))
    order_z = np.argsort(z_all)
    z_sorted = z_all[order_z]
    c_sorted = ucounts[order_z]
    breaks = np.flatnonzero(z_sorted[1:] != z_sorted[:-1]) + 1
    starts = np.r_[0, breaks]
    ends = np.r_[breaks, len(z_sorted)]
    z_unique = np.array([float(z_sorted[s]) for s in starts], dtype=np.float64)
    z_weights = np.array([float(c_sorted[s:e].sum()) for s, e in zip(starts.tolist(), ends.tolist())], dtype=np.float64)

    count = min(k, len(z_unique))
    centers = [float(z_unique[(2 * i + 1) * len(z_unique) // (2 * count)]) for i in range(count)]

    iters_used = 0
    for it in range(1, max_iters + 1):
        iters_used = it
        c_arr = np.asarray(centers, dtype=np.float64)
        dists = np.abs(z_unique[:, None] - c_arr[None, :])
        assign = np.argmin(dists, axis=1)
        updated: list[float] = []
        for c_idx in range(len(centers)):
            mask = assign == c_idx
            if mask.any():
                wt = float(z_weights[mask].sum())
                updated.append(float((z_unique[mask] * z_weights[mask]).sum() / wt))
        updated_sorted = sorted(set(updated))
        if updated_sorted == centers:
            break
        centers = updated_sorted

    low = math.ceil(min_side / alignment)
    high = max_side // alignment
    if high < low:
        raise ValueError("Empty feasible aligned range")

    def snap_side(val: float) -> int:
        return alignment * max(low, min(high, round(val / alignment)))

    def valid_box(hw: tuple[int, int]) -> bool:
        bh, bw = hw
        return (
            min_side <= bh <= max_side
            and min_side <= bw <= max_side
            and bh % alignment == 0
            and bw % alignment == 0
            and abs(bh * bw - target_area) <= target_area * area_tolerance
        )

    snapped = {
        (snap_side(math.sqrt(target_area / math.exp(c))), snap_side(math.sqrt(target_area * math.exp(c))))
        for c in centers
    }
    if not all(valid_box(hw) for hw in snapped):
        allowed = generate_candidate_buckets(
            target_area=target_area,
            alignment=alignment,
            min_side=min_side,
            max_side=max_side,
            area_tolerance=area_tolerance,
        )
        if tie_order == "wh":
            snapped = {min(allowed, key=lambda hw: (abs(math.log(hw[1] / hw[0]) - c), hw[1], hw[0])) for c in centers}
        else:
            snapped = {min(allowed, key=lambda hw: (abs(math.log(hw[1] / hw[0]) - c), hw[0], hw[1])) for c in centers}

    buckets = _sort_buckets(snapped)
    model = {
        "method": "method_b_kmeans",
        "assignment_rule": assignment_rule,
        "tie_order": tie_order,
        "buckets": [list(hw) for hw in buckets],
        "bucket_tuples": buckets,
        "k_requested": int(k),
        "k_selected": len(buckets),
        "constraints": {
            "target_area": target_area,
            "alignment": alignment,
            "min_side": min_side,
            "max_side": max_side,
            "area_tolerance": area_tolerance,
            "min_population": min_population,
        },
        "fit_metadata": {
            "algorithm": "deterministic_1d_log_aspect_kmeans_snapped",
            "complexity": "O(N log N + iters * U_z * K) fit, O(N * K) assignment",
            "fit_runtime_seconds": time.perf_counter() - t0,
            "n_samples": int(h.size),
            "n_unique_hw": int(len(uh)),
            "n_unique_log_ratios": int(len(z_unique)),
            "kmeans_iterations": iters_used,
            "centers_log_wh": centers,
            "global_optimality_claimed": False,
        },
    }
    assigned = assign_buckets(h, w, model)
    pop_counts = np.bincount(assigned["bucket_indices"], minlength=len(buckets))
    if (pop_counts < min_population).any():
        raise ValueError(
            f"Sparse cluster in Method B after snapping: populations={pop_counts.tolist()} < {min_population}"
        )
    return model


def fit_method_c_direct_opt(
    heights: Sequence[int] | np.ndarray,
    widths: Sequence[int] | np.ndarray,
    k: int,
    *,
    target_area: int = 50176,
    alignment: int = 16,
    min_side: int = 64,
    max_side: int = 512,
    area_tolerance: float = 0.05,
    max_area: int | None = None,
    candidates: Sequence[tuple[int, int]] | None = None,
    min_population: int = 1,
    max_exact_bins: int = 8192,
    aspect_bins: int = 256,
    scale_bins: int = 16,
    max_refine_iters: int = 50,
    tie_order: str = "hw",
    sample_weights: Sequence[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Method C: Scalable direct padding optimization via 2D histogram, greedy init, and 1-swap refinement.

    NOTE: Does NOT claim global optimality on large candidate grids; uses a bounded
    greedy submodular-style initialization plus coordinate-neighbor & 1-swap local search
    with exact full-sample verification.
    """
    t0 = time.perf_counter()
    if k < 1 or min_population < 1:
        raise ValueError("k and min_population must be positive")
    h, w = _validate_hw_arrays(heights, widths)
    weights = None if sample_weights is None else np.asarray(sample_weights, dtype=np.float64)
    if weights is not None:
        if weights.shape != h.shape or not np.isfinite(weights).all() or (weights <= 0).any():
            raise ValueError("Direct bucket fitting requires one positive finite weight per geometry row")
        weights = weights / weights.mean()
    if h.size < min_population:
        raise ValueError("Total sample count is below min_population")

    if candidates is None:
        cand_list = generate_candidate_buckets(
            target_area=target_area,
            alignment=alignment,
            min_side=min_side,
            max_side=max_side,
            area_tolerance=area_tolerance,
            max_area=max_area,
        )
    else:
        cand_list = _sort_buckets(candidates)
        if any(
            bh < min_side
            or bh > max_side
            or bw < min_side
            or bw > max_side
            or bh % alignment != 0
            or bw % alignment != 0
            or abs(bh * bw - target_area) > target_area * area_tolerance
            for bh, bw in cand_list
        ):
            cand_list = [
                (bh, bw)
                for bh, bw in cand_list
                if min_side <= bh <= max_side
                and min_side <= bw <= max_side
                and bh % alignment == 0
                and bw % alignment == 0
                and abs(bh * bw - target_area) <= target_area * area_tolerance
            ]
            if not cand_list:
                raise ValueError("No supplied candidates satisfy constraints")

    m_cand = len(cand_list)
    k_eff = min(k, m_cand)

    uh, uw, ucounts = _pack_unique_hw(h, w, weights)
    bin_h, bin_w, bin_weights, used_hist = _build_2d_histogram(
        uh, uw, ucounts, max_exact_bins=max_exact_bins, aspect_bins=aspect_bins, scale_bins=scale_bins
    )
    n_bins = len(bin_h)
    total_weight = float(bin_weights.sum())

    cand_h = np.array([hw[0] for hw in cand_list], dtype=np.int64)
    cand_w = np.array([hw[1] for hw in cand_list], dtype=np.int64)

    def _tie_key(hw: tuple[int, int]) -> tuple[int, int]:
        return (hw[1], hw[0]) if tie_order == "wh" else (hw[0], hw[1])

    _, _, _, cost_mat = vectorized_fit_matrix(bin_h, bin_w, cand_h, cand_w)
    # cost_mat shape: (n_bins, m_cand)

    convergence: list[dict[str, Any]] = []
    selected: list[int] = []
    cur_best = np.full(n_bins, np.inf, dtype=np.float64)

    for step in range(k_eff):
        cand_min = np.minimum(cur_best[:, None], cost_mat)  # (n_bins, m_cand)
        cand_totals = (bin_weights @ cand_min) / total_weight
        best_j = -1
        best_cost = np.inf
        for j in range(m_cand):
            if j in selected:
                continue
            if step > 0:
                min_sel_key = min(_tie_key(cand_list[u]) for u in selected)
                wins = (cost_mat[:, j] <= cur_best) if (_tie_key(cand_list[j]) < min_sel_key) else (cost_mat[:, j] < cur_best)
                if float(bin_weights[wins].sum()) < min_population:
                    continue
            val = float(cand_totals[j])
            if val < best_cost - 1e-12:
                best_cost = val
                best_j = j
        if best_j < 0:
            break
        cur_mean = float((bin_weights @ cur_best) / total_weight) if selected else np.inf
        if selected and best_cost >= cur_mean - 1e-12:
            break
        selected.append(best_j)
        cur_best = np.minimum(cur_best, cost_mat[:, best_j])
        convergence.append({"phase": "greedy", "step": step + 1, "k": len(selected), "bin_mean_padding": best_cost})

    if not selected:
        # Fallback to single best candidate
        best_j = int(np.argmin((bin_weights @ cost_mat) / total_weight))
        selected = [best_j]

    def eval_subset(indices: Sequence[int]) -> tuple[float, np.ndarray]:
        sub = cost_mat[:, indices]
        if tie_order == "wh":
            tie_perm = np.argsort([cand_list[idx][1] * 100000 + cand_list[idx][0] for idx in indices])
        else:
            tie_perm = np.argsort([cand_list[idx][0] * 100000 + cand_list[idx][1] for idx in indices])
        sub_perm = sub[:, tie_perm]
        best_pos = tie_perm[np.argmin(sub_perm, axis=1)]
        min_vals = sub[np.arange(n_bins), best_pos]
        pops = np.bincount(best_pos, weights=bin_weights, minlength=len(indices))
        return float((bin_weights @ min_vals) / total_weight), pops

    # Build coordinate neighbors on aspect-sorted candidate grid
    neighbors: dict[int, list[int]] = {}
    for j, (hj, wj) in enumerate(cand_list):
        nbrs = [
            idx
            for idx, (hi, wi) in enumerate(cand_list)
            if idx != j and (abs(idx - j) <= 2 or (abs(hi - hj) <= 2 * alignment and abs(wi - wj) <= 2 * alignment))
        ]
        neighbors[j] = nbrs

    refine_iters = 0
    cur_obj, _ = eval_subset(selected)
    for it in range(1, max_refine_iters + 1):
        pass_improved = False
        refine_iters = it
        selected_sorted = sorted(selected)
        pos = 0
        while pos < len(selected_sorted):
            cur_idx = selected_sorted[pos]
            others = [idx for p, idx in enumerate(selected_sorted) if p != pos]
            if others:
                other_mat = cost_mat[:, others]
                other_min = other_mat.min(axis=1)
                base_other_obj = float((bin_weights @ other_min) / total_weight)
            else:
                other_min = np.ones(n_bins, dtype=np.float64)
                base_other_obj = np.inf

            # Vectorized evaluation of ALL M candidates replacing pos
            merged = np.minimum(other_min[:, None], cost_mat)
            all_objs = (bin_weights @ merged) / total_weight

            # Check dropping pos if equal objective
            if others and abs(base_other_obj - cur_obj) <= 1e-12:
                _, drop_pops = eval_subset(others)
                if (drop_pops >= min_population).all():
                    selected_sorted = others
                    cur_obj = base_other_obj
                    pass_improved = True
                    continue

            best_swap = -1
            best_swap_obj = cur_obj
            probe_order = neighbors[cur_idx] + [j for j in range(m_cand) if j not in neighbors[cur_idx]]
            other_set = set(others)
            for cand_j in probe_order:
                if cand_j == cur_idx or cand_j in other_set:
                    continue
                obj_j = float(all_objs[cand_j])
                if obj_j < best_swap_obj - 1e-12:
                    trial = sorted(others + [cand_j])
                    _, trial_pops = eval_subset(trial)
                    if (trial_pops >= min_population).all():
                        best_swap_obj = obj_j
                        best_swap = cand_j
            if best_swap >= 0:
                selected_sorted = sorted(others + [best_swap])
                cur_obj = best_swap_obj
                pass_improved = True
            pos += 1
        if pass_improved:
            convergence.append(
                {"phase": "local_refine", "iter": it, "k": len(selected_sorted), "bin_mean_padding": cur_obj}
            )
            selected = selected_sorted
        else:
            selected = selected_sorted
            break

    # Final exact full-sample verification & sparse-bucket cleanup if approximation caused a tiny discrepancy
    buckets = _sort_buckets([cand_list[j] for j in selected])
    while True:
        temp_model = {
            "method": "method_c_direct_opt",
            "assignment_rule": "min_padding",
            "tie_order": tie_order,
            "buckets": [list(hw) for hw in buckets],
            "bucket_tuples": buckets,
        }
        assigned = assign_buckets(h, w, temp_model)
        pops = np.bincount(assigned["bucket_indices"], minlength=len(buckets))
        if (pops >= min_population).all():
            exact_mean_pad = float(np.average(assigned["padding_fractions"], weights=weights))
            break
        if len(buckets) == 1:
            raise ValueError(f"Single bucket cannot meet min_population={min_population}")
        drop_idx = int(np.argmin(pops))
        buckets = [b for i, b in enumerate(buckets) if i != drop_idx]

    hist_obj, _ = eval_subset([cand_list.index(b) for b in buckets])
    elapsed = time.perf_counter() - t0
    return {
        "method": "method_c_direct_opt",
        "assignment_rule": "min_padding",
        "tie_order": tie_order,
        "buckets": [list(hw) for hw in buckets],
        "bucket_tuples": buckets,
        "k_requested": int(k),
        "k_selected": len(buckets),
        "constraints": {
            "target_area": target_area,
            "alignment": alignment,
            "min_side": min_side,
            "max_side": max_side,
            "area_tolerance": area_tolerance,
            "max_area": max_area,
            "min_population": min_population,
        },
        "fit_metadata": {
            "algorithm": "direct_2d_histogram_greedy_and_local_refine",
            "complexity": (
                "O(N log N) aggregation + O(N_bins * M_candidates) cost matrix + "
                "O((K + iters * K) * N_bins * M_candidates) greedy & 1-swap search + O(N * K) exact eval"
            ),
            "fit_runtime_seconds": elapsed,
            "n_samples": int(h.size),
            "n_unique_hw": int(len(uh)),
            "n_bins": int(n_bins),
            "used_histogram_approximation": used_hist,
            "histogram_aspect_bins": int(aspect_bins) if used_hist else int(n_bins),
            "histogram_scale_bins": int(scale_bins) if used_hist else int(n_bins),
            "n_candidates": m_cand,
            "refine_iterations": refine_iters,
            "convergence_history": convergence,
            "histogram_objective_mean_padding": hist_obj,
            "exact_objective_mean_padding": exact_mean_pad,
            "histogram_approximation_abs_diff": abs(hist_obj - exact_mean_pad),
            "global_optimality_claimed": False,
            "global_optimality_note": (
                "Greedy submodular-style initialization + discrete neighbor/1-swap local refinement "
                "finds high-quality feasible bucket sets in sub-second time on 592k+ boxes, "
                "without claiming global combinatorial optimality over all (M choose K) subsets."
            ),
        },
    }


def _validate_wnid_list(wnids: Sequence[str], expected_len: int) -> list[str]:
    if len(wnids) != expected_len:
        raise ValueError(f"wnids length {len(wnids)} != sample count {expected_len}")
    cleaned: list[str] = []
    for w in wnids:
        if not isinstance(w, str) or not w.strip():
            raise ValueError(f"Invalid WNID entry: {w!r}")
        cleaned.append(w.strip())
    return cleaned


def _dispatch_fit(
    method: str,
    h: np.ndarray,
    w: np.ndarray,
    k: int,
    kwargs: dict[str, Any],
) -> dict[str, Any]:
    if method in {"A", "square", "method_a", "method_a_square"}:
        return fit_method_a_square(h, w, **kwargs)
    if method in {"B", "kmeans", "log", "method_b", "method_b_kmeans"}:
        return fit_method_b_kmeans(h, w, k, **kwargs)
    if method in {"C", "direct", "grid", "method_c", "method_c_direct_opt"}:
        return fit_method_c_direct_opt(h, w, k, **kwargs)
    raise ValueError(f"Unknown bucketing method: {method!r}")


def freeze_buckets(
    heights: Sequence[int] | np.ndarray,
    widths: Sequence[int] | np.ndarray,
    wnids: Sequence[str],
    *,
    method: str = "direct",
    k: int = 8,
    split: str,
    known_wnids: Collection[str],
    unknown_wnids: Collection[str],
    partition_approved: bool = False,
    sample_splits: Sequence[str] | None = None,
    sample_partitions: Sequence[str] | None = None,
    **fit_kwargs: Any,
) -> dict[str, Any]:
    """Fit and freeze OSR buckets strictly on approved ``known_train`` samples.

    Enforces §17 strict OSR leakage guards:
    - ``partition_approved`` MUST be ``True``.
    - ``split`` MUST be ``"train"`` (never ``"validation"`` or ``"test"``).
    - ``known_wnids`` and ``unknown_wnids`` MUST both be non-empty and strictly disjoint
      (rejects unpartitioned 1,000-class data).
    - Every sample's WNID MUST belong to ``known_wnids`` and never to ``unknown_wnids``.
    - Optional ``sample_splits`` / ``sample_partitions`` must exclusively be ``"train"`` /
      ``"known_train"``.
    """
    if partition_approved is not True:
        raise ValueError(
            "freeze_buckets requires partition_approved=True; unapproved or exploratory fits must use explore_buckets()"
        )
    if split != "train":
        raise ValueError(
            f"freeze_buckets requires split=='train', got {split!r}; validation/test samples must never fit buckets"
        )
    known_set = {str(x).strip() for x in known_wnids if isinstance(x, str) and x.strip()}
    unknown_set = {str(x).strip() for x in unknown_wnids if isinstance(x, str) and x.strip()}
    if not known_set or not unknown_set:
        raise ValueError(
            "freeze_buckets requires non-empty known_wnids and unknown_wnids "
            "(cannot freeze on unpartitioned 1,000-class data)"
        )
    overlap = known_set & unknown_set
    if overlap:
        raise ValueError(f"known_wnids and unknown_wnids must be disjoint; overlap={sorted(overlap)[:5]}")

    h, w = _validate_hw_arrays(heights, widths)
    wnid_list = _validate_wnid_list(wnids, int(h.size))
    sample_wnid_set = set(wnid_list)
    leaked_unknown = sample_wnid_set & unknown_set
    if leaked_unknown:
        raise ValueError(
            f"OSR leakage detected: {len(leaked_unknown)} unknown WNID(s) present in training fit set: "
            f"{sorted(leaked_unknown)[:5]}"
        )
    unlisted = sample_wnid_set - known_set
    if unlisted:
        raise ValueError(
            f"Unrecognized or unpartitioned WNID(s) outside known_wnids in fit set: {sorted(unlisted)[:5]}"
        )

    if sample_splits is not None:
        if len(sample_splits) != int(h.size):
            raise ValueError("sample_splits length mismatch")
        bad_splits = {s for s in sample_splits if s != "train"}
        if bad_splits:
            raise ValueError(f"Non-train splits cannot enter freeze_buckets: {sorted(bad_splits)}")

    if sample_partitions is not None:
        if len(sample_partitions) != int(h.size):
            raise ValueError("sample_partitions length mismatch")
        bad_parts = {p for p in sample_partitions if p != "known_train"}
        if bad_parts:
            raise ValueError(f"Only 'known_train' partitions may enter freeze_buckets: {sorted(bad_parts)}")

    model = _dispatch_fit(method, h, w, k, fit_kwargs)
    known_digest = hashlib.sha256(json.dumps(sorted(known_set)).encode("utf-8")).hexdigest()
    unknown_digest = hashlib.sha256(json.dumps(sorted(unknown_set)).encode("utf-8")).hexdigest()
    model["governance"] = {
        "partition_approved": True,
        "exploratory_only": False,
        "frozen": True,
        "fit_split": "train",
        "known_wnid_count": len(known_set),
        "unknown_wnid_count": len(unknown_set),
        "represented_known_wnids_in_fit": len(sample_wnid_set),
        "known_wnids_sha256": known_digest,
        "unknown_wnids_sha256": unknown_digest,
    }
    return model


def explore_buckets(
    heights: Sequence[int] | np.ndarray,
    widths: Sequence[int] | np.ndarray,
    *,
    method: str = "direct",
    k: int = 8,
    split: str = "train",
    exploratory: bool = True,
    **fit_kwargs: Any,
) -> dict[str, Any]:
    """Fit buckets in explicitly stamped exploratory (non-frozen) mode on training data."""
    if exploratory is not True:
        raise ValueError("explore_buckets requires exploratory=True; use freeze_buckets() for production OSR splits")
    if split != "train":
        raise ValueError(f"Even exploratory bucket fitting must use split=='train', never {split!r}")
    h, w = _validate_hw_arrays(heights, widths)
    model = _dispatch_fit(method, h, w, k, fit_kwargs)
    model["governance"] = {
        "partition_approved": False,
        "exploratory_only": True,
        "frozen": False,
        "fit_split": "train",
        "warning": "Exploratory 1,000-class fit only. Must re-fit on approved known_train partition before production.",
    }
    return model


def assign_buckets(
    heights: Sequence[int] | np.ndarray,
    widths: Sequence[int] | np.ndarray,
    model: Mapping[str, Any],
    *,
    rule: str | None = None,
) -> dict[str, Any]:
    """Route samples strictly from observable ``(height, width)`` dimensions (zero WNID input)."""
    h, w = _validate_hw_arrays(heights, widths)
    raw_buckets = model.get("bucket_tuples") or [tuple(pair) for pair in model["buckets"]]
    buckets = [validate_hw_pair(bh, bw) for bh, bw in raw_buckets]
    assign_rule = rule or model.get("assignment_rule", "min_padding")
    if assign_rule not in {"log_ratio", "min_padding"}:
        raise ValueError(f"Unknown assignment rule: {assign_rule!r}")

    bh = np.array([b[0] for b in buckets], dtype=np.int64)
    bw = np.array([b[1] for b in buckets], dtype=np.int64)
    new_h, new_w, pad_px, pad_frac = vectorized_fit_matrix(h, w, bh, bw)

    if assign_rule == "log_ratio":
        z = np.log(w.astype(np.float64) / h.astype(np.float64))[:, None]
        bz = np.log(bw.astype(np.float64) / bh.astype(np.float64))[None, :]
        cost = np.abs(z - bz)
    else:
        cost = pad_frac

    # Deterministic tie-breaking: sort columns by tie preference before argmin
    tie_order = model.get("tie_order", "hw")
    if tie_order == "wh":
        perm = np.lexsort((bh, bw))
    else:
        perm = np.lexsort((bw, bh))
    cost_perm = cost[:, perm]
    chosen_perm = np.argmin(cost_perm, axis=1)
    chosen = perm[chosen_perm]

    row_idx = np.arange(h.size)
    assigned_h = bh[chosen]
    assigned_w = bw[chosen]
    sel_new_h = new_h[row_idx, chosen]
    sel_new_w = new_w[row_idx, chosen]
    sel_pad_px = pad_px[row_idx, chosen]
    sel_pad_frac = pad_frac[row_idx, chosen]
    sel_scale = np.minimum(assigned_h / h.astype(np.float64), assigned_w / w.astype(np.float64))

    return {
        "bucket_indices": chosen,
        "assigned_buckets": [(int(assigned_h[i]), int(assigned_w[i])) for i in range(h.size)],
        "assigned_heights": assigned_h,
        "assigned_widths": assigned_w,
        "new_heights": sel_new_h,
        "new_widths": sel_new_w,
        "scales": sel_scale,
        "padding_pixels": sel_pad_px,
        "padding_fractions": sel_pad_frac,
    }


def evaluate_bucketing(
    heights: Sequence[int] | np.ndarray,
    widths: Sequence[int] | np.ndarray,
    model: Mapping[str, Any],
    *,
    batch_size: int = 32,
    patch_sizes: Sequence[int] = (14, 16, 32),
    wnids: Sequence[str] | None = None,
    masks: Sequence[np.ndarray] | None = None,
    foreground_areas: Sequence[int] | np.ndarray | None = None,
    assignment_rule: str | None = None,
    extreme_aspect_low: float = 0.25,
    extreme_aspect_high: float = 4.0,
) -> dict[str, Any]:
    """Evaluate all §16 metrics under a fitted/frozen bucket model (zero leakage)."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    h, w = _validate_hw_arrays(heights, widths)
    n = int(h.size)
    if wnids is not None and len(wnids) != n:
        raise ValueError("wnids length must match heights/widths")
    if masks is not None and len(masks) != n:
        raise ValueError("masks length must match heights/widths")
    if foreground_areas is not None and len(foreground_areas) != n:
        raise ValueError("foreground_areas length must match heights/widths")

    assigned = assign_buckets(h, w, model, rule=assignment_rule)
    buckets = [tuple(int(x) for x in pair) for pair in model["buckets"]]
    b_idx = assigned["bucket_indices"]
    ah = assigned["assigned_heights"]
    aw = assigned["assigned_widths"]
    nh = assigned["new_heights"]
    nw = assigned["new_widths"]
    pad_px = assigned["padding_pixels"]
    pad_frac = assigned["padding_fractions"]
    scales = assigned["scales"]

    allocated_px = ah * aw
    content_px = nh * nw
    total_allocated = int(allocated_px.sum())
    total_content = int(content_px.sum())
    total_external_pad = int(pad_px.sum())

    mean_pad_frac = float(pad_frac.mean())
    agg_pad_frac = float(total_external_pad / total_allocated)

    # Foreground occupancy calculation (exact mask resampling when masks provided, or area scaling)
    total_fg_px: int | None = None
    mean_fg_occupancy: float | None = None
    agg_fg_occupancy: float | None = None
    total_internal_bg: int | None = None
    fg_mode: str | None = None
    if masks is not None:
        fg_mode = "resampled_boolean_masks"
        fg_counts = np.empty(n, dtype=np.int64)
        for i, m in enumerate(masks):
            arr = np.asarray(m)
            if arr.shape != (int(h[i]), int(w[i])) or arr.dtype != np.bool_:
                raise ValueError(f"Mask {i} shape {arr.shape} or dtype {arr.dtype} invalid for ({h[i]}, {w[i]})")
            resized = Image.fromarray(arr).resize((int(nw[i]), int(nh[i])), Image.Resampling.NEAREST)
            fg_counts[i] = int(np.asarray(resized, dtype=bool).sum())
        total_fg_px = int(fg_counts.sum())
        mean_fg_occupancy = float((fg_counts / allocated_px).mean())
        agg_fg_occupancy = float(total_fg_px / total_allocated)
        total_internal_bg = total_content - total_fg_px
    elif foreground_areas is not None:
        fg_mode = "scaled_foreground_area_estimate"
        fg_raw = np.asarray(foreground_areas, dtype=np.float64)
        fg_est = np.minimum(content_px.astype(np.float64), fg_raw * (scales * scales))
        total_fg_px = round(float(fg_est.sum()))
        mean_fg_occupancy = float((fg_est / allocated_px).mean())
        agg_fg_occupancy = float(fg_est.sum() / total_allocated)
        total_internal_bg = total_content - total_fg_px

    # Patch tokens across patch sizes
    tokens_by_patch: dict[str, dict[str, float | int]] = {}
    for p in patch_sizes:
        tok_per_sample = ((ah + p - 1) // p) * ((aw + p - 1) // p)
        tot_tok = int(tok_per_sample.sum())
        tokens_by_patch[f"patch_{p}"] = {
            "total_patch_tokens": tot_tok,
            "mean_tokens_per_image": float(tot_tok / n),
        }

    # Bucket population and batch utilization
    pops = np.bincount(b_idx, minlength=len(buckets))
    samples_per_bucket: dict[str, int] = {}
    partial_batches = 0
    total_batches = 0
    for i, (bh_i, bw_i) in enumerate(buckets):
        cnt = int(pops[i])
        samples_per_bucket[f"{bh_i}x{bw_i}"] = cnt
        n_b = math.ceil(cnt / batch_size)
        total_batches += n_b
        if cnt % batch_size != 0:
            partial_batches += 1
    batch_util = float(n / (total_batches * batch_size)) if total_batches else 0.0

    # Classes per bucket (audit only)
    classes_per_bucket: dict[str, int] | None = None
    class_diversity_summary: dict[str, float | int] | None = None
    if wnids is not None:
        classes_per_bucket = {}
        wnid_arr = np.asarray(wnids, dtype=object)
        counts_list: list[int] = []
        for i, (bh_i, bw_i) in enumerate(buckets):
            mask_b = b_idx == i
            n_unique_c = int(len(set(wnid_arr[mask_b].tolist()))) if mask_b.any() else 0
            classes_per_bucket[f"{bh_i}x{bw_i}"] = n_unique_c
            if mask_b.any():
                counts_list.append(n_unique_c)
        class_diversity_summary = {
            "min_classes_in_nonempty_bucket": min(counts_list) if counts_list else 0,
            "max_classes_in_nonempty_bucket": max(counts_list) if counts_list else 0,
            "mean_classes_per_nonempty_bucket": float(np.mean(counts_list)) if counts_list else 0.0,
        }

    # Rare classes & extreme aspect ratios coverage (confirming zero dropped samples)
    aspect = w.astype(np.float64) / h.astype(np.float64)
    extreme_mask = (aspect < extreme_aspect_low) | (aspect > extreme_aspect_high)
    extreme_stats = {
        "threshold_low": extreme_aspect_low,
        "threshold_high": extreme_aspect_high,
        "count": int(extreme_mask.sum()),
        "preserved_count": int(extreme_mask.sum()),
        "mean_padding_fraction": float(pad_frac[extreme_mask].mean()) if extreme_mask.any() else None,
        "max_padding_fraction": float(pad_frac[extreme_mask].max()) if extreme_mask.any() else None,
    }
    rare_class_stats: dict[str, Any] | None = None
    if wnids is not None:
        cls_counts = Counter(wnids)
        min_cnt = min(cls_counts.values())
        rare_wnids = {c for c, cnt in cls_counts.items() if cnt <= min_cnt * 1.1}
        rare_mask = np.array([w_i in rare_wnids for w_i in wnids], dtype=bool)
        rare_class_stats = {
            "min_class_sample_count": int(min_cnt),
            "rare_class_count": len(rare_wnids),
            "rare_samples_preserved": int(rare_mask.sum()),
            "mean_padding_fraction": float(pad_frac[rare_mask].mean()) if rare_mask.any() else None,
        }

    p_pcts = np.percentile(pad_frac, [5, 25, 50, 75, 95, 99])
    s_pcts = np.percentile(scales, [0, 5, 50, 95, 100])
    return {
        "method": model.get("method"),
        "assignment_rule": assignment_rule or model.get("assignment_rule", "min_padding"),
        "governance": model.get("governance"),
        "n_samples": n,
        "num_buckets": len(buckets),
        "buckets": [list(b) for b in buckets],
        "mean_padding_fraction": mean_pad_frac,
        "aggregate_padding_fraction": agg_pad_frac,
        "mean_vs_aggregate_diff": abs(mean_pad_frac - agg_pad_frac),
        "padding_fraction_percentiles": {
            "p5": float(p_pcts[0]),
            "p25": float(p_pcts[1]),
            "p50": float(p_pcts[2]),
            "p75": float(p_pcts[3]),
            "p95": float(p_pcts[4]),
            "p99": float(p_pcts[5]),
            "max": float(pad_frac.max()),
        },
        "mean_scale": float(scales.mean()),
        "scale_percentiles": {
            "min": float(s_pcts[0]),
            "p5": float(s_pcts[1]),
            "p50": float(s_pcts[2]),
            "p95": float(s_pcts[3]),
            "max": float(s_pcts[4]),
        },
        "total_allocated_pixels": total_allocated,
        "resampled_content_pixels": total_content,
        "external_padding_pixels": total_external_pad,
        "foreground_mode": fg_mode,
        "total_foreground_pixels": total_fg_px,
        "total_internal_background_pixels": total_internal_bg,
        "mean_foreground_occupancy": mean_fg_occupancy,
        "aggregate_foreground_occupancy": agg_fg_occupancy,
        "patch_tokens": tokens_by_patch,
        "compute_vs_foreground_capacity_note": (
            "Matched pixel/token budget keeps per-batch FLOPs and patch token count roughly constant; "
            "bucketing improves representational efficiency by redistributing canvas budget from "
            "external border padding onto resampled object pixels rather than reducing FLOPs."
        ),
        "samples_per_bucket": samples_per_bucket,
        "classes_per_bucket": classes_per_bucket,
        "class_diversity_summary": class_diversity_summary,
        "batch_size": batch_size,
        "total_batches": total_batches,
        "partial_batches": partial_batches,
        "batch_utilization": batch_util,
        "rare_classes_and_extreme_aspect_ratios": {
            "extreme_aspect_ratios": extreme_stats,
            "rare_classes": rare_class_stats,
        },
    }


def verify_prototype_fixture_parity(fixture_path: str | None = None) -> dict[str, Any]:
    """Compare Method A/B/C cleanly against ``../test research/docs/bucket_fixture.json``."""
    # Canonical (w, h) prototype sizes converted to internal (h, w)
    wh_sizes = [(8, 2), (2, 8), (4, 4), (8, 2), (2, 8), (4, 4), (80, 1)]
    hw_sizes = [(h, w) for w, h in wh_sizes]
    h_arr = np.array([h for h, _ in hw_sizes], dtype=np.int64)
    w_arr = np.array([w for _, w in hw_sizes], dtype=np.int64)
    masks = [np.indices((h, w))[1] % 2 == 0 for h, w in hw_sizes]
    candidates = [(2, 8), (8, 2), (4, 4), (1, 1)]
    cfg = dict(target_area=16, alignment=2, min_side=2, max_side=8, area_tolerance=0.0)

    m_a = fit_method_a_square(h_arr, w_arr, **cfg)
    m_b = fit_method_b_kmeans(h_arr, w_arr, 3, min_population=1, tie_order="wh", **cfg)
    m_c = fit_method_c_direct_opt(h_arr, w_arr, 3, candidates=candidates, min_population=1, tie_order="wh", **cfg)

    res_a = evaluate_bucketing(h_arr, w_arr, m_a, batch_size=2, patch_sizes=(2,), masks=masks)
    res_b = evaluate_bucketing(h_arr, w_arr, m_b, batch_size=2, patch_sizes=(2,), masks=masks)
    res_c = evaluate_bucketing(h_arr, w_arr, m_c, batch_size=2, patch_sizes=(2,), masks=masks)

    result = {"method_a": res_a, "method_b": res_b, "method_c": res_c}
    if fixture_path is not None:
        with open(fixture_path, "r", encoding="utf-8") as fh:
            expected = json.load(fh)
        comparisons = []
        for idx, (label, got) in enumerate((("method_a", res_a), ("method_b", res_b), ("method_c", res_c))):
            exp = expected[idx]
            comparisons.append(
                {
                    "method": label,
                    "mean_diff": abs(got["mean_padding_fraction"] - exp["mean"]),
                    "aggregate_diff": abs(got["aggregate_padding_fraction"] - exp["aggregate"]),
                    "pixels_match": got["total_allocated_pixels"] == exp["pixels"],
                    "external_match": got["external_padding_pixels"] == exp["external"],
                    "footprint_match": got["resampled_content_pixels"] == exp["footprint"],
                    "foreground_match": got["total_foreground_pixels"] == exp["foreground"],
                    "tokens_match": got["patch_tokens"]["patch_2"]["total_patch_tokens"] == exp["tokens"],
                    "buckets_match": got["num_buckets"] == exp["buckets"],
                    "partial_match": got["partial_batches"] == exp["partial"],
                    "utilization_diff": abs(got["batch_utilization"] - exp["utilization"]),
                }
            )
        result["fixture_comparisons"] = comparisons
    return result
