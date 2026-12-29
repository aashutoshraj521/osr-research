"""Comprehensive semantic representation analysis, unknown separability, projections, and attribution.

Extends ``standard_vit.semantic`` without altering existing primary OSR detector inputs
or silently subsampling primary evaluations. Native pooled embeddings are preserved intact;
normalized embeddings are derived only for angular geometry, retrieval, and separability.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.spatial.distance import cdist
import torch
from torch.nn import functional as F

from .metrics import area, cumulative_ties, macro_f1, confusion_matrix
from .repro import seed as derive_seed


def _quantiles(values: np.ndarray) -> dict[str, float] | None:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return None
    qs = np.quantile(arr, [0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0])
    return {
        "min": float(qs[0]),
        "p05": float(qs[1]),
        "p25": float(qs[2]),
        "median": float(qs[3]),
        "p75": float(qs[4]),
        "p95": float(qs[5]),
        "max": float(qs[6]),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "count": int(arr.size),
    }


def _binary_auroc(scores_pos: np.ndarray, scores_neg: np.ndarray) -> float | None:
    """AUROC where higher score favors ``pos`` (e.g. known > unknown for similarity)."""
    if len(scores_pos) == 0 or len(scores_neg) == 0:
        return None
    scores = np.concatenate([scores_pos, scores_neg]).astype(np.float64)
    positive = np.concatenate([np.ones(len(scores_pos), dtype=bool), np.zeros(len(scores_neg), dtype=bool)])
    tp = cumulative_ties(scores, positive)
    fp = cumulative_ties(scores, ~positive)
    return float(area(fp / (~positive).sum(), tp / positive.sum()))


def _to_numpy_2d(tensor_or_array: torch.Tensor | np.ndarray, *, dtype=np.float64) -> np.ndarray:
    if isinstance(tensor_or_array, torch.Tensor):
        arr = tensor_or_array.detach().cpu().numpy().astype(dtype, copy=False)
    else:
        arr = np.asarray(tensor_or_array, dtype=dtype)
    if arr.ndim != 2 or len(arr) == 0 or not np.isfinite(arr).all():
        raise ValueError(f"Expected nonempty finite 2-D array, got shape {arr.shape}")
    return arr


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    if np.any(norms == 0.0):
        raise ValueError("L2 normalization requires nonzero feature vectors")
    return arr / norms


def retrieval_metrics(
    query: torch.Tensor | np.ndarray,
    gallery: torch.Tensor | np.ndarray,
    query_labels: torch.Tensor | np.ndarray,
    gallery_labels: torch.Tensor | np.ndarray,
    query_groups: list[str] | tuple[str, ...],
    gallery_groups: list[str] | tuple[str, ...],
    *,
    ks: tuple[int, ...] = (1, 5, 10),
    knn_k: int = 20,
    chunk_size: int = 128,
) -> dict[str, Any]:
    """Compute exact chunked cosine retrieval metrics with strict same-source exclusion.

    Explicitly distinguishes Hit@k (any match in top-k), Precision@k (fraction of top-k
    matching query class), and majority-vote kNN classification accuracy.
    """
    q = _l2_normalize(_to_numpy_2d(query))
    g = _l2_normalize(_to_numpy_2d(gallery))
    if q.shape[1] != g.shape[1]:
        raise ValueError(f"Query dim {q.shape[1]} != gallery dim {g.shape[1]}")
    ql = np.asarray(query_labels, dtype=np.int64)
    gl = np.asarray(gallery_labels, dtype=np.int64)
    if (len(ql) != len(q) or len(gl) != len(g) or len(query_groups) != len(q) or len(gallery_groups) != len(g)):
        raise ValueError("Retrieval inputs must have aligned lengths")
    if not ks or any(k < 1 for k in ks) or knn_k < 1 or chunk_size < 1:
        raise ValueError("ks, knn_k, and chunk_size must be positive integers")

    valid_ks = sorted({int(k) for k in ks if int(k) <= len(g)})
    eff_knn_k = min(int(knn_k), len(g))
    max_k = max([*valid_ks, eff_knn_k]) if valid_ks else eff_knn_k

    # Pre-index gallery source IDs for O(1) exact same-source exclusion.
    g_by_source: dict[str, list[int]] = defaultdict(list)
    for idx, sid in enumerate(gallery_groups):
        g_by_source[str(sid)].append(idx)

    n_query = len(q)
    hit_per_q: dict[int, np.ndarray] = {k: np.zeros(n_query, dtype=np.float64) for k in valid_ks}
    prec_per_q: dict[int, np.ndarray] = {k: np.zeros(n_query, dtype=np.float64) for k in valid_ks}
    knn_preds = np.empty(n_query, dtype=np.int64)

    for start in range(0, n_query, chunk_size):
        stop = min(start + chunk_size, n_query)
        sim = q[start:stop] @ g.T
        for local_i, sid in enumerate(query_groups[start:stop]):
            hits = g_by_source.get(str(sid))
            if hits:
                sim[local_i, hits] = -np.inf
        allowed_counts = np.isfinite(sim).sum(axis=1)
        if np.any(allowed_counts < max_k):
            raise ValueError(
                f"Too few gallery examples (min={int(allowed_counts.min())}) after excluding same-source exposures for k={max_k}"
            )
        # Deterministic top-max_k selection by descending similarity, then ascending gallery index.
        order = np.argsort(-sim, axis=1, kind="stable")[:, :max_k]
        top_labels = gl[order]
        top_sims = np.take_along_axis(sim, order, axis=1)
        q_lbl = ql[start:stop]
        for k in valid_ks:
            matches = (top_labels[:, :k] == q_lbl[:, None])
            hit_per_q[k][start:stop] = matches.any(axis=1).astype(np.float64)
            prec_per_q[k][start:stop] = matches.mean(axis=1)
        # Majority vote over top eff_knn_k (tie-break: higher total similarity, then smaller label id).
        for local_i in range(stop - start):
            neigh_lbls = top_labels[local_i, :eff_knn_k]
            neigh_sims = top_sims[local_i, :eff_knn_k]
            vote_counts: dict[int, int] = defaultdict(int)
            vote_sim_sum: dict[int, float] = defaultdict(float)
            for lbl, sc in zip(neigh_lbls.tolist(), neigh_sims.tolist(), strict=True):
                vote_counts[lbl] += 1
                vote_sim_sum[lbl] += sc
            winner = min(
                vote_counts.keys(),
                key=lambda c: (-vote_counts[c], -vote_sim_sum[c], c),
            )
            knn_preds[start + local_i] = winner

    present_classes = sorted(int(c) for c in np.unique(ql))
    num_classes = int(max(ql.max(), gl.max()) + 1)
    cm = confusion_matrix(ql, knn_preds, num_classes)
    totals = cm.sum(axis=1)
    present_mask = totals > 0
    recalls = np.divide(cm.diagonal(), totals, out=np.zeros(num_classes, dtype=np.float64), where=present_mask)

    result: dict[str, Any] = {
        "query_count": int(n_query),
        "gallery_count": int(len(g)),
        "excluded_same_source": True,
        "metric_definitions": {
            "hit_at_k": "Fraction of queries with at least one same-class neighbour in top-k.",
            "precision_at_k": "Mean fraction of top-k neighbours sharing the query's class.",
            "knn_majority_vote": "Closed-set accuracy of majority-vote label among top-k neighbours.",
        },
        "knn_k": eff_knn_k,
        "knn_majority_vote_accuracy": float(np.mean(knn_preds == ql)),
        "knn_balanced_accuracy": float(recalls[present_mask].mean()),
        "knn_macro_f1": macro_f1(cm),
        "knn_per_class_recall": {str(c): float(recalls[c]) for c in present_classes},
    }
    for k in valid_ks:
        result[f"hit_at_{k}"] = float(hit_per_q[k].mean())
        result[f"precision_at_{k}"] = float(prec_per_q[k].mean())
        result[f"macro_hit_at_{k}"] = float(np.mean([hit_per_q[k][ql == c].mean() for c in present_classes]))
        result[f"macro_precision_at_{k}"] = float(np.mean([prec_per_q[k][ql == c].mean() for c in present_classes]))
    skipped = [int(k) for k in ks if int(k) > len(g)]
    if skipped:
        result["unavailable_ks"] = skipped
    return result


def select_balanced_subset(
    labels: np.ndarray,
    max_points: int,
    *,
    master_seed: int = 42,
    stream: str = "diagnostic_subset",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Deterministically select a class-balanced subset without silently altering full cohorts."""
    y = np.asarray(labels, dtype=np.int64)
    total = len(y)
    if total <= max_points:
        return np.arange(total, dtype=np.int64), {
            "is_diagnostic_subset": False,
            "selection_method": "full_cohort",
            "covered_count": int(total),
            "total_count": int(total),
            "coverage_fraction": 1.0,
            "seed": None,
        }
    classes = sorted(int(c) for c in np.unique(y))
    rng = np.random.default_rng(derive_seed(stream, run=str(max_points), stream="indices"))
    buckets = {c: rng.permutation(np.flatnonzero(y == c)).tolist() for c in classes}
    selected: list[int] = []
    round_idx = 0
    while len(selected) < max_points:
        added = False
        for c in classes:
            if round_idx < len(buckets[c]):
                selected.append(buckets[c][round_idx])
                added = True
                if len(selected) == max_points:
                    break
        if not added:
            break
        round_idx += 1
    chosen = np.sort(np.asarray(selected, dtype=np.int64))
    return chosen, {
        "is_diagnostic_subset": True,
        "selection_method": "deterministic_class_balanced_round_robin",
        "covered_count": int(len(chosen)),
        "total_count": int(total),
        "coverage_fraction": float(len(chosen) / total),
        "seed": int(master_seed),
        "classes_covered": int(len(np.unique(y[chosen]))),
        "classes_total": int(len(classes)),
    }


def extended_feature_geometry(
    features: torch.Tensor | np.ndarray,
    labels: torch.Tensor | np.ndarray,
    *,
    max_exact_silhouette: int = 4096,
    master_seed: int = 42,
) -> dict[str, Any]:
    """Compute aggregate and per-class normalized angular/Euclidean geometry metrics."""
    raw = _to_numpy_2d(features)
    y = np.asarray(labels, dtype=np.int64)
    if len(raw) != len(y) or (y < 0).any():
        raise ValueError("Feature geometry requires aligned known features (label >= 0)")
    normed = _l2_normalize(raw)
    classes = sorted(int(c) for c in np.unique(y))

    centroids_norm = np.empty((len(classes), normed.shape[1]), dtype=np.float64)
    within_sq: dict[str, float] = {}
    within_eu: dict[str, float] = {}
    within_cos_dist: dict[str, float] = {}
    dispersion_std: dict[str, float] = {}

    for idx, cls in enumerate(classes):
        members = normed[y == cls]
        mean_vec = members.mean(axis=0)
        mean_norm = float(np.linalg.norm(mean_vec))
        c_unit = mean_vec / mean_norm if mean_norm > 0.0 else members[0]
        centroids_norm[idx] = c_unit
        dists = np.linalg.norm(members - c_unit[None, :], axis=1)
        cos_d = 1.0 - np.clip(members @ c_unit, -1.0, 1.0)
        within_sq[str(cls)] = float(np.square(dists).mean())
        within_eu[str(cls)] = float(dists.mean())
        within_cos_dist[str(cls)] = float(cos_d.mean())
        dispersion_std[str(cls)] = float(dists.std())

    per_class_nearest_eu: dict[str, float | None] = {}
    per_class_nearest_cos: dict[str, float | None] = {}
    per_class_max_cos_sim: dict[str, float | None] = {}
    per_class_margin: dict[str, float | None] = {}
    per_class_ratio: dict[str, float | None] = {}
    between_eu_mean = None
    between_eu_min = None
    between_cos_mean = None
    between_cos_min = None
    offdiag_cos_mean = None
    offdiag_cos_max = None

    if len(classes) > 1:
        eu_mat = cdist(centroids_norm, centroids_norm, metric="euclidean")
        cos_sim_mat = np.clip(centroids_norm @ centroids_norm.T, -1.0, 1.0)
        cos_dist_mat = 1.0 - cos_sim_mat
        tri = np.triu_indices(len(classes), k=1)
        between_eu_mean = float(eu_mat[tri].mean())
        between_eu_min = float(eu_mat[tri].min())
        between_cos_mean = float(cos_dist_mat[tri].mean())
        between_cos_min = float(cos_dist_mat[tri].min())
        offdiag_cos_mean = float(cos_sim_mat[tri].mean())
        offdiag_cos_max = float(cos_sim_mat[tri].max())

        np.fill_diagonal(eu_mat, np.inf)
        np.fill_diagonal(cos_dist_mat, np.inf)
        np.fill_diagonal(cos_sim_mat, -np.inf)
        for idx, cls in enumerate(classes):
            key = str(cls)
            n_eu = float(eu_mat[idx].min())
            n_cos = float(cos_dist_mat[idx].min())
            m_sim = float(cos_sim_mat[idx].max())
            intra = within_eu[key]
            per_class_nearest_eu[key] = n_eu
            per_class_nearest_cos[key] = n_cos
            per_class_max_cos_sim[key] = m_sim
            per_class_margin[key] = n_eu - intra
            per_class_ratio[key] = (n_eu / intra) if intra > 1e-12 else None
    else:
        for cls in classes:
            key = str(cls)
            per_class_nearest_eu[key] = None
            per_class_nearest_cos[key] = None
            per_class_max_cos_sim[key] = None
            per_class_margin[key] = None
            per_class_ratio[key] = None

    mean_intra_eu = float(np.mean(list(within_eu.values())))
    mean_intra_sq = float(np.mean(list(within_sq.values())))
    mean_intra_cos = float(np.mean(list(within_cos_dist.values())))
    agg_ratio = (between_eu_mean / mean_intra_eu) if (between_eu_mean is not None and mean_intra_eu > 1e-12) else None
    margins = [v for v in per_class_margin.values() if v is not None]

    # Silhouette coefficient (exact when small, else explicitly labeled deterministic subset).
    sil_info: dict[str, Any]
    if len(classes) < 2 or len(classes) >= len(normed):
        sil_info = {"available": False, "unavailable": "Silhouette requires 2 <= n_classes < n_samples"}
    else:
        from sklearn.metrics import silhouette_score

        sub_idx, sub_meta = select_balanced_subset(y, max_exact_silhouette, master_seed=master_seed, stream="silhouette")
        if len(np.unique(y[sub_idx])) < 2 or len(np.unique(y[sub_idx])) >= len(sub_idx):
            sil_info = {"available": False, "unavailable": "Diagnostic subset lacks valid class contrast"}
        else:
            sil_val = float(silhouette_score(normed[sub_idx], y[sub_idx], metric="cosine"))
            sil_info = {
                "available": True,
                "metric": "cosine",
                "value": sil_val,
                **sub_meta,
            }

    return {
        "normalization": "unit L2",
        "num_samples": int(len(normed)),
        "num_classes": int(len(classes)),
        "aggregate": {
            "intra_class_mean_sq_distance": mean_intra_sq,
            "intra_class_mean_eu_distance": mean_intra_eu,
            "intra_class_mean_cosine_distance": mean_intra_cos,
            "inter_class_centroid_mean_eu_distance": between_eu_mean,
            "inter_class_centroid_min_eu_distance": between_eu_min,
            "inter_class_centroid_mean_cosine_distance": between_cos_mean,
            "inter_class_centroid_min_cosine_distance": between_cos_min,
            "inter_to_intra_separation_ratio": agg_ratio,
            "cosine_centroid_mean_similarity": offdiag_cos_mean,
            "cosine_centroid_max_similarity": offdiag_cos_max,
            "mean_centroid_margin": float(np.mean(margins)) if margins else None,
            "min_centroid_margin": float(np.min(margins)) if margins else None,
            "fraction_positive_margin": float(np.mean([m > 0 for m in margins])) if margins else None,
            "mean_per_class_dispersion_std": float(np.mean(list(dispersion_std.values()))),
        },
        "silhouette": sil_info,
        "per_class": {
            "within_mean_sq_distance": within_sq,
            "within_mean_eu_distance": within_eu,
            "within_mean_cosine_distance": within_cos_dist,
            "dispersion_std": dispersion_std,
            "nearest_competing_eu_distance": per_class_nearest_eu,
            "nearest_competing_cosine_distance": per_class_nearest_cos,
            "max_competing_cosine_similarity": per_class_max_cos_sim,
            "centroid_margin": per_class_margin,
            "inter_to_intra_ratio": per_class_ratio,
        },
        "caveat": (
            "Compactness alone does not demonstrate semantic learning; evaluate jointly with "
            "inter-class separation, retrieval accuracy, effective rank, and background invariance."
        ),
    }


def dimensionality_and_diversity(
    native_features: torch.Tensor | np.ndarray,
    *,
    near_constant_var_threshold: float = 1e-6,
    collapse_rank_ratio_threshold: float = 0.05,
    top_k_spectrum: int = 32,
) -> dict[str, Any]:
    """Compute effective rank, variance spectrum, conditioning, norms, and collapse diagnostics.

    Runs on native unnormalized pooled embeddings. Never mutates or PCA-reduces detector inputs.
    """
    x = _to_numpy_2d(native_features)
    n, d = x.shape
    norms = np.linalg.norm(x, axis=1)
    dim_vars = x.var(axis=0, ddof=0)
    near_const_mask = dim_vars <= near_constant_var_threshold
    near_const_indices = np.flatnonzero(near_const_mask)

    centered = x - x.mean(axis=0, keepdims=True)
    # Use economy SVD for exact spectrum without forming huge D x D matrix unnecessarily.
    _u, svals, _vt = np.linalg.svd(centered, full_matrices=False)
    denom = float(max(n - 1, 1))
    eigs = (svals ** 2) / denom
    total_var = float(eigs.sum())

    if total_var > 0.0:
        evr = eigs / total_var
        cum_evr = np.cumsum(evr)
        pos_eigs = eigs[eigs > 0.0]
        p_eig = pos_eigs / pos_eigs.sum()
        eff_rank_cov = float(np.exp(-np.sum(p_eig * np.log(p_eig))))
        pos_sv = svals[svals > 0.0]
        p_sv = pos_sv / pos_sv.sum()
        eff_rank_sv = float(np.exp(-np.sum(p_sv * np.log(p_sv))))
        tol = float(max(n, d) * np.finfo(np.float64).eps * svals[0])
        num_rank = int(np.count_nonzero(svals > tol))
        # Pad zero-eigenvalues when D > N for exact conditioning check.
        min_eig_full = float(eigs[-1]) if n > d else 0.0
        cond_num = float(eigs[0] / min_eig_full) if min_eig_full > 0.0 else None
        zero_eig_count = int(max(0, d - num_rank))
        dims_for = {
            f"dims_for_{int(t * 100)}pct_variance": int(np.searchsorted(cum_evr, t) + 1)
            for t in (0.50, 0.90, 0.95, 0.99)
        }
        spectrum_top = evr[:min(top_k_spectrum, len(evr))].tolist()
    else:
        eff_rank_cov = 0.0
        eff_rank_sv = 0.0
        num_rank = 0
        min_eig_full = 0.0
        cond_num = None
        zero_eig_count = d
        dims_for = {f"dims_for_{int(t * 100)}pct_variance": None for t in (0.50, 0.90, 0.95, 0.99)}
        spectrum_top = []

    max_possible_rank = max(1, min(n - 1, d))
    rank_ratio = float(eff_rank_cov / max_possible_rank) if n > 1 else 0.0
    near_const_frac = float(len(near_const_indices) / d)
    collapsed = bool(total_var == 0.0 or rank_ratio < collapse_rank_ratio_threshold or near_const_frac > 0.5)

    return {
        "input_space": "native_unnormalized_pooled",
        "num_samples": int(n),
        "feature_dimension": int(d),
        "effective_rank_covariance": eff_rank_cov,
        "effective_rank_singular_values": eff_rank_sv,
        "max_possible_rank": int(max_possible_rank),
        "effective_rank_ratio": rank_ratio,
        "explained_variance_spectrum": {
            "total_variance": total_var,
            "top_k_ratios": spectrum_top,
            **dims_for,
        },
        "covariance_conditioning": {
            "max_eigenvalue": float(eigs[0]) if len(eigs) else 0.0,
            "min_eigenvalue": min_eig_full,
            "condition_number": cond_num,
            "numerical_rank": num_rank,
            "zero_eigenvalue_count": zero_eig_count,
            "trace": total_var,
        },
        "feature_norm_distribution": _quantiles(norms),
        "zero_norm_count": int(np.count_nonzero(norms == 0.0)),
        "per_dimension_variance_distribution": _quantiles(dim_vars),
        "near_constant_dimensions": {
            "threshold": float(near_constant_var_threshold),
            "count": int(len(near_const_indices)),
            "fraction": near_const_frac,
            "sample_indices": near_const_indices[:64].tolist(),
        },
        "collapse_indicators": {
            "effective_rank_ratio": rank_ratio,
            "rank_ratio_warning_threshold": float(collapse_rank_ratio_threshold),
            "near_constant_fraction": near_const_frac,
            "collapsed_warning": collapsed,
            "note": "Diagnostic indicator only; not an automatic training abort criterion.",
        },
    }


def unknown_separability(
    ref_features: torch.Tensor | np.ndarray,
    ref_labels: torch.Tensor | np.ndarray,
    ref_groups: list[str] | tuple[str, ...],
    test_features: torch.Tensor | np.ndarray,
    test_rows: list[dict[str, Any]],
    *,
    class_to_wnid: dict[int, str] | None = None,
    knn_k: int = 20,
    chunk_size: int = 256,
) -> dict[str, Any]:
    """Measure feature-space separation between known and semantically adjacent/distant unknowns.

    Fits centroids and kNN gallery exclusively on ``known_train``. Never touches ``unknown_test``
    for parameter selection.
    """
    from osr.knn import build_source_index, encode_source_digests, knn_topk_similarities

    gallery = _l2_normalize(_to_numpy_2d(ref_features))
    queries = _l2_normalize(_to_numpy_2d(test_features))
    if gallery.shape[1] != queries.shape[1]:
        raise ValueError("Reference and test feature dimensions differ")
    rl = np.asarray(ref_labels, dtype=np.int64)
    if len(rl) != len(gallery) or len(ref_groups) != len(gallery):
        raise ValueError("Reference features, labels, and source groups must align")
    if len(test_rows) != len(queries):
        raise ValueError("Test features and rows must align")

    tl = np.asarray([int(r["label"]) for r in test_rows], dtype=np.int64)
    known_mask = tl >= 0
    unknown_mask = ~known_mask
    if not unknown_mask.any():
        return {"available": False, "unavailable": "No unknown test samples provided"}

    classes = sorted(int(c) for c in np.unique(rl))
    centroids = _l2_normalize(np.stack([gallery[rl == c].mean(axis=0) for c in classes], axis=0))
    id_to_wnid = class_to_wnid or {}

    # Nearest known centroid per query (chunked).
    max_cos = np.empty(len(queries), dtype=np.float64)
    nearest_cls = np.empty(len(queries), dtype=np.int64)
    for start in range(0, len(queries), chunk_size):
        stop = min(start + chunk_size, len(queries))
        sims = np.clip(queries[start:stop] @ centroids.T, -1.0, 1.0)
        choice = sims.argmax(axis=1)
        max_cos[start:stop] = sims[np.arange(stop - start), choice]
        nearest_cls[start:stop] = np.asarray(classes, dtype=np.int64)[choice]
    centroid_eu_dist = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * max_cos))

    # Nearest known-training neighbours (chunked exact, source-disjoint).
    eff_k = min(int(knn_k), len(gallery) - 1) if len(gallery) > 1 else 1
    source_sha = encode_source_digests(ref_groups)
    source_index = build_source_index(source_sha)
    q_sources = [str(r["source_image_id"]) for r in test_rows]
    top_sim, _, _ = knn_topk_similarities(
        queries,
        gallery,
        max_k=eff_k,
        query_source_ids=q_sources,
        source_index=source_index,
        exclude_same_source=True,
        query_chunk_rows=chunk_size,
        gallery_chunk_rows=max(1024, chunk_size * 8),
        return_indices=False,
    )
    nn1_dist = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * top_sim[:, 0]))
    nnk_dist = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * top_sim[:, eff_k - 1]))

    def _summarize_group(mask: np.ndarray) -> dict[str, Any]:
        return {
            "count": int(mask.sum()),
            "nearest_centroid_eu_distance": _quantiles(centroid_eu_dist[mask]),
            "max_centroid_cosine_similarity": _quantiles(max_cos[mask]),
            "nn1_eu_distance": _quantiles(nn1_dist[mask]),
            f"nn{eff_k}_eu_distance": _quantiles(nnk_dist[mask]),
        }

    # Nearest competing known class histogram for unknowns.
    unk_indices = np.flatnonzero(unknown_mask)
    nearest_counter = Counter(int(nearest_cls[i]) for i in unk_indices)
    top_attracting = [
        {"class_index": cls, "wnid": id_to_wnid.get(cls, ""), "unknown_count": cnt}
        for cls, cnt in nearest_counter.most_common(20)
    ]

    # Per-difficulty stratification (always explicitly surface hard/adjacent & easy/distant).
    by_diff: dict[str, Any] = {}
    diff_values = [str(r.get("difficulty") or "unlabeled") for r in test_rows]
    for diff in sorted({diff_values[i] for i in unk_indices}):
        dmask = unknown_mask & np.asarray([dv == diff for dv in diff_values])
        entry = _summarize_group(dmask)
        if known_mask.any():
            entry["separation_auroc_vs_known"] = {
                "centroid_eu_distance": _binary_auroc(centroid_eu_dist[dmask], centroid_eu_dist[known_mask]),
                "max_centroid_cosine_similarity_known_high": _binary_auroc(max_cos[known_mask], max_cos[dmask]),
                "nn1_eu_distance": _binary_auroc(nn1_dist[dmask], nn1_dist[known_mask]),
                f"nn{eff_k}_eu_distance": _binary_auroc(nnk_dist[dmask], nnk_dist[known_mask]),
            }
        by_diff[diff] = entry

    return {
        "available": True,
        "reference_partition": "known_train",
        "normalization": "unit L2",
        "knn_k": int(eff_k),
        "known_distribution": _summarize_group(known_mask) if known_mask.any() else None,
        "unknown_distribution_all": _summarize_group(unknown_mask),
        "separation_auroc_all": (
            {
                "centroid_eu_distance": _binary_auroc(centroid_eu_dist[unknown_mask], centroid_eu_dist[known_mask]),
                "max_centroid_cosine_similarity_known_high": _binary_auroc(max_cos[known_mask], max_cos[unknown_mask]),
                "nn1_eu_distance": _binary_auroc(nn1_dist[unknown_mask], nn1_dist[known_mask]),
                f"nn{eff_k}_eu_distance": _binary_auroc(nnk_dist[unknown_mask], nnk_dist[known_mask]),
            }
            if known_mask.any() else None
        ),
        "by_difficulty": by_diff,
        "unknown_nearest_competing_class_histogram": top_attracting,
        "unknown_nearest_competing_classes": [
            {
                "instance_id": test_rows[int(i)]["instance_id"],
                "difficulty": diff_values[int(i)],
                "nearest_known_class": int(nearest_cls[int(i)]),
                "nearest_known_wnid": id_to_wnid.get(int(nearest_cls[int(i)]), ""),
                "max_cosine_similarity": float(max_cos[int(i)]),
                "nearest_centroid_eu_distance": float(centroid_eu_dist[int(i)]),
                "nn1_eu_distance": float(nn1_dist[int(i)]),
            }
            for i in unk_indices
        ],
    }


def fit_transform_pca(
    ref_features: torch.Tensor | np.ndarray,
    query_features: torch.Tensor | np.ndarray,
    query_rows: list[dict[str, Any]],
    *,
    n_components: int = 2,
    max_plot_points: int | None = None,
    master_seed: int = 42,
) -> dict[str, Any]:
    """Fit PCA strictly on ``known_train`` reference and transform held-out features."""
    ref = _l2_normalize(_to_numpy_2d(ref_features))
    qry = _l2_normalize(_to_numpy_2d(query_features))
    if ref.shape[0] < 2 or ref.shape[1] < n_components:
        return {"available": False, "method": "pca", "unavailable": "Insufficient reference rank for PCA"}
    mean = ref.mean(axis=0, keepdims=True)
    centered = ref - mean
    _u, svals, vt = np.linalg.svd(centered, full_matrices=False)
    variance = (svals ** 2) / max(len(ref) - 1, 1)
    total = float(variance.sum())
    if total <= 0.0:
        return {"available": False, "method": "pca", "unavailable": "Known training features have zero variance"}
    basis = vt[:n_components].T
    coords = (qry - mean) @ basis

    subset_meta = {
        "is_diagnostic_subset": False,
        "selection_method": "full_cohort",
        "covered_count": int(len(query_rows)),
        "total_count": int(len(query_rows)),
        "coverage_fraction": 1.0,
        "seed": int(master_seed),
    }
    keep = np.arange(len(query_rows), dtype=np.int64)
    if max_plot_points is not None and len(query_rows) > max_plot_points:
        y = np.asarray([int(r["label"]) for r in query_rows], dtype=np.int64)
        keep, subset_meta = select_balanced_subset(y, max_plot_points, master_seed=master_seed, stream="pca_plot")

    return {
        "available": True,
        "method": "pca",
        "fit_partition": "known_train",
        "reference_count": int(len(ref)),
        "n_components": int(n_components),
        "explained_variance_fraction": (variance[:n_components] / total).tolist(),
        "total_explained_variance_fraction": float(variance[:n_components].sum() / total),
        "parameters": {"svd": "full_economy", "normalization": "unit_l2", "seed": int(master_seed)},
        "evidence_role": "supporting_visualization_not_quantitative_proof",
        **subset_meta,
        "points": [
            {
                "instance_id": query_rows[int(i)]["instance_id"],
                "wnid": query_rows[int(i)]["wnid"],
                "label": int(query_rows[int(i)]["label"]),
                "partition": query_rows[int(i)]["partition"],
                "difficulty": query_rows[int(i)].get("difficulty", ""),
                "coordinates": coords[int(i)].tolist(),
            }
            for i in keep
        ],
    }


def fit_transform_umap(
    ref_features: torch.Tensor | np.ndarray,
    query_features: torch.Tensor | np.ndarray,
    query_rows: list[dict[str, Any]],
    *,
    n_components: int = 2,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    metric: str = "cosine",
    max_plot_points: int | None = None,
    master_seed: int = 42,
    umap_factory: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Fit UMAP strictly on ``known_train`` reference and transform held-out features.

    Gracefully returns an explicit ``unavailable`` record when ``umap-learn`` is not
    installed in the active Python environment (never substitutes another projection).
    """
    if umap_factory is None:
        try:
            import umap  # type: ignore[import-not-found]
        except ImportError:
            return {
                "available": False,
                "method": "umap",
                "unavailable": (
                    "umap-learn is not installed in the active environment; install it only after "
                    "any active pilot exits to enable real UMAP projections. PCA remains available."
                ),
                "fit_partition": "known_train",
                "evidence_role": "supporting_visualization_not_quantitative_proof",
            }
        umap_factory = umap.UMAP

    ref = _l2_normalize(_to_numpy_2d(ref_features))
    qry = _l2_normalize(_to_numpy_2d(query_features))
    eff_neighbors = min(int(n_neighbors), max(2, len(ref) - 1))
    if len(ref) < 3:
        return {"available": False, "method": "umap", "unavailable": "UMAP requires at least 3 reference samples"}

    params = {
        "n_components": int(n_components),
        "n_neighbors": eff_neighbors,
        "min_dist": float(min_dist),
        "metric": metric,
        "random_state": int(master_seed),
    }
    reducer = umap_factory(**params)
    reducer.fit(ref)
    coords = np.asarray(reducer.transform(qry), dtype=np.float64)
    if coords.shape != (len(qry), n_components) or not np.isfinite(coords).all():
        raise ValueError("UMAP transform returned invalid shape or nonfinite coordinates")

    subset_meta = {
        "is_diagnostic_subset": False,
        "selection_method": "full_cohort",
        "covered_count": int(len(query_rows)),
        "total_count": int(len(query_rows)),
        "coverage_fraction": 1.0,
        "seed": int(master_seed),
    }
    keep = np.arange(len(query_rows), dtype=np.int64)
    if max_plot_points is not None and len(query_rows) > max_plot_points:
        y = np.asarray([int(r["label"]) for r in query_rows], dtype=np.int64)
        keep, subset_meta = select_balanced_subset(y, max_plot_points, master_seed=master_seed, stream="umap_plot")

    return {
        "available": True,
        "method": "umap",
        "fit_partition": "known_train",
        "reference_count": int(len(ref)),
        "parameters": params,
        "evidence_role": "supporting_visualization_not_quantitative_proof",
        **subset_meta,
        "points": [
            {
                "instance_id": query_rows[int(i)]["instance_id"],
                "wnid": query_rows[int(i)]["wnid"],
                "label": int(query_rows[int(i)]["label"]),
                "partition": query_rows[int(i)]["partition"],
                "difficulty": query_rows[int(i)].get("difficulty", ""),
                "coordinates": coords[int(i)].tolist(),
            }
            for i in keep
        ],
    }


def attribution_metrics(
    gradient_map: torch.Tensor | np.ndarray,
    foreground_mask: torch.Tensor | np.ndarray,
    valid_content_mask: torch.Tensor | np.ndarray,
) -> dict[str, float | None]:
    """Compute mass fractions, foreground-to-background ratio, area fraction, and enrichment."""
    if isinstance(gradient_map, torch.Tensor):
        g = gradient_map.detach().float().cpu().numpy()
    else:
        g = np.asarray(gradient_map, dtype=np.float32)
    fg = np.asarray(foreground_mask, dtype=bool)
    valid = np.asarray(valid_content_mask, dtype=bool)
    if g.ndim != 2 or g.shape != fg.shape or fg.shape != valid.shape:
        raise ValueError(f"Expected aligned 2-D maps, got grad={g.shape}, fg={fg.shape}, valid={valid.shape}")
    if not np.isfinite(g).all():
        raise ValueError("Attribution map contains nonfinite values")

    weights = np.abs(g).astype(np.float64)
    total_mass = float(weights.sum())
    bg_mask = valid & ~fg
    pad_mask = ~valid

    fg_area = int(fg.sum())
    valid_area = int(valid.sum())
    canvas_area = int(fg.size)
    fg_area_frac_canvas = float(fg_area / canvas_area) if canvas_area > 0 else None
    fg_area_frac_valid = float(fg_area / valid_area) if valid_area > 0 else None

    if total_mass <= 0.0:
        return {
            "foreground_gradient_mass": None,
            "background_gradient_mass": None,
            "padding_gradient_mass": None,
            "fg_to_bg_attribution_ratio": None,
            "foreground_area_fraction_canvas": fg_area_frac_canvas,
            "foreground_area_fraction_valid": fg_area_frac_valid,
            "area_adjusted_fg_concentration": None,
            "area_adjusted_fg_concentration_valid": None,
        }

    fg_mass = float(weights[fg].sum() / total_mass)
    bg_mass = float(weights[bg_mask].sum() / total_mass)
    pad_mass = float(weights[pad_mask].sum() / total_mass)
    fg_to_bg = (fg_mass / bg_mass) if bg_mass > 1e-12 else None
    conc_canvas = (fg_mass / fg_area_frac_canvas) if (fg_area_frac_canvas and fg_area_frac_canvas > 0) else None
    conc_valid = (fg_mass / fg_area_frac_valid) if (fg_area_frac_valid and fg_area_frac_valid > 0) else None

    return {
        "foreground_gradient_mass": fg_mass,
        "background_gradient_mass": bg_mass,
        "padding_gradient_mass": pad_mass,
        "fg_to_bg_attribution_ratio": fg_to_bg,
        "foreground_area_fraction_canvas": fg_area_frac_canvas,
        "foreground_area_fraction_valid": fg_area_frac_valid,
        "area_adjusted_fg_concentration": conc_canvas,
        "area_adjusted_fg_concentration_valid": conc_valid,
    }


def plot_projection(projection: dict[str, Any], output_path: Path, *, title: str) -> Path:
    """Save a labeled 2-D scatter plot of a fitted PCA or UMAP projection."""
    if not projection.get("available"):
        raise ValueError(f"Cannot plot unavailable projection: {projection.get('unavailable')}")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pts = projection["points"]
    xs = np.asarray([p["coordinates"][0] for p in pts], dtype=np.float64)
    ys = np.asarray([p["coordinates"][1] for p in pts], dtype=np.float64)
    is_known = np.asarray([p["partition"] == "known_test" for p in pts], dtype=bool)
    diffs = np.asarray([p.get("difficulty") or "" for p in pts])

    fig, ax = plt.subplots(figsize=(7, 5.5), dpi=150)
    if is_known.any():
        ax.scatter(xs[is_known], ys[is_known], c="#1f77b4", s=14, alpha=0.65, label="known_test")
    unk = ~is_known
    if unk.any():
        hard = unk & np.isin(diffs, ["hard", "semantically_adjacent"])
        other_unk = unk & ~hard
        if other_unk.any():
            ax.scatter(xs[other_unk], ys[other_unk], c="#2ca02c", s=16, alpha=0.7, marker="^", label="unknown (easy/other)")
        if hard.any():
            ax.scatter(xs[hard], ys[hard], c="#d62728", s=20, alpha=0.8, marker="x", label="unknown (hard/adjacent)")

    method_name = str(projection["method"]).upper()
    subtitle = f"Fit on known_train (n={projection['reference_count']})"
    if projection.get("is_diagnostic_subset"):
        subtitle += f" | subset {projection['covered_count']}/{projection['total_count']}"
    if method_name == "PCA" and projection.get("explained_variance_fraction"):
        ev = projection["explained_variance_fraction"]
        xlabel = f"PC1 ({ev[0] * 100:.1f}% var)"
        ylabel = f"PC2 ({ev[1] * 100:.1f}% var)"
    else:
        xlabel, ylabel = f"{method_name} 1", f"{method_name} 2"

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(f"{title}\n{subtitle} [supporting evidence only]", fontsize=10)
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def render_attribution_overlay(
    rgb_uint8: np.ndarray,
    attribution_map: np.ndarray,
    foreground_mask: np.ndarray,
    output_path: Path,
    *,
    title: str = "Gradient Attribution Overlay",
    method_label: str = "input_gradient_common_comparison",
) -> Path:
    """Save a 3-panel attribution overlay distinguishing method role from causal interventions."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    heat = np.abs(np.asarray(attribution_map, dtype=np.float64))
    hmax = float(heat.max())
    if hmax > 0:
        heat = heat / hmax
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), dpi=150)
    axes[0].imshow(rgb_uint8)
    axes[0].set_title("Input")
    axes[1].imshow(foreground_mask, cmap="gray")
    axes[1].set_title("Instance Mask")
    axes[2].imshow(rgb_uint8)
    axes[2].imshow(heat, cmap="inferno", alpha=0.55)
    axes[2].set_title(f"Attribution ({method_label})")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(f"{title} — attribution evidence (distinct from causal interventions)", fontsize=9)
    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    return output_path
