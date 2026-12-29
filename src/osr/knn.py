"""Memory-bounded exact k-Nearest Neighbours OSR (Sun et al., ICML 2022, arXiv:2204.06507).

Key properties:
- Uses L2-normalized final native pooled embeddings exclusively from ``known_train``.
- Computes exact exhaustive cosine / normalized-Euclidean kNN distances using chunked
  query-by-gallery matrix blocks (never allocates a dense ``[N_query, N_gallery]`` matrix).
- Excludes identical ``source_image_id`` entries via SHA-256 digest lookup to enforce
  source-image separation without pickle serialization.
- Uses higher-is-more-known orientation: ``score = -d_k`` where
  ``d_k = sqrt(max(0, 2 - 2 * cos_sim_k))`` is the exact Euclidean distance on the
  unit hypersphere to the k-th nearest allowed training neighbour.
- Supports sensitivity k values (e.g. ``[5, 10, 50, 100]``) strictly as non-selected
  diagnostics — never selects k using unknown test data.
- Reports computational time, peak memory estimate, and gallery storage bytes.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
from time import perf_counter
from typing import Any

import numpy as np

from .estimators import require_memory, unit_rows


def encode_source_digests(source_ids: list[str] | tuple[str, ...]) -> np.ndarray:
    """Encode source_image_id strings into a uint8 [N, 32] SHA-256 matrix (pickle-free)."""
    out = np.empty((len(source_ids), 32), dtype=np.uint8)
    for idx, sid in enumerate(source_ids):
        if not isinstance(sid, str) or not sid:
            raise ValueError(f"Expected nonempty string source_image_id, got {sid!r}")
        out[idx] = np.frombuffer(hashlib.sha256(sid.encode("utf-8")).digest(), dtype=np.uint8)
    return out


def build_source_index(gallery_source_sha256: np.ndarray) -> dict[bytes, np.ndarray]:
    """Map each gallery source digest to its row indices for O(1) same-source exclusion."""
    grouped: dict[bytes, list[int]] = defaultdict(list)
    arr = np.ascontiguousarray(gallery_source_sha256, dtype=np.uint8)
    if arr.ndim != 2 or arr.shape[1] != 32:
        raise ValueError(f"Expected gallery_source_sha256 shape [N, 32], got {arr.shape}")
    for idx in range(len(arr)):
        grouped[arr[idx].tobytes()].append(idx)
    return {digest_bytes: np.asarray(indices, dtype=np.int64) for digest_bytes, indices in grouped.items()}


def fit_knn_gallery(
    artifact,
    config: dict[str, Any],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Build a normalized exhaustive known-training feature gallery from an export artifact."""
    started = perf_counter()
    options = config["methods"]["knn"]
    dtype_name = options.get("gallery_dtype", "float32")
    if dtype_name not in ("float32", "float64"):
        raise ValueError(f"Unsupported kNN gallery_dtype: {dtype_name!r}")
    gallery_dtype = np.float32 if dtype_name == "float32" else np.float64

    width = artifact.width("features")
    count = artifact.count
    itemsize = np.dtype(gallery_dtype).itemsize
    storage_estimate = count * (width * itemsize + 32 + 8)
    require_memory(config, storage_estimate + 8 * config["resources"]["batch_rows"] * width * 4, "kNN gallery storage")

    gallery = np.empty((count, width), dtype=gallery_dtype)
    labels = np.empty(count, dtype=np.int64)
    source_ids: list[str] = []
    class_counts = np.zeros(len(artifact.classes), dtype=np.int64)

    offset = 0
    for batch in artifact.batches("features", logits=False):
        size = len(batch.rows)
        normed = unit_rows(batch.values)
        gallery[offset:offset + size] = normed.astype(gallery_dtype, copy=False)
        batch_labels = np.asarray([row["label"] for row in batch.rows], dtype=np.int64)
        labels[offset:offset + size] = batch_labels
        class_counts += np.bincount(batch_labels, minlength=len(artifact.classes))
        source_ids.extend(row["source_image_id"] for row in batch.rows)
        offset += size

    if offset != count:
        raise ValueError("Row count changed while building the kNN gallery")
    if np.any(class_counts == 0):
        raise ValueError(f"Known training lacks classes {np.flatnonzero(class_counts == 0).tolist()}")

    source_sha = encode_source_digests(source_ids)
    actual_bytes = int(gallery.nbytes + source_sha.nbytes + labels.nbytes)
    k = int(options["k"])
    if count <= k:
        raise ValueError(f"kNN gallery size ({count}) must exceed k={k}")
    max_sens = max([k, *(int(x) for x in options.get("sensitivity_ks", []))])

    diagnostics = {
        "k": k,
        "sensitivity_ks": [int(x) for x in options.get("sensitivity_ks", [])],
        "max_sensitivity_k": max_sens,
        "metric": "negative_l2_on_unit_sphere",
        "search_mode": "exhaustive_chunked_exact",
        "approximate_search": False,
        "subsampled": False,
        "exclude_same_source": bool(options.get("exclude_same_source", True)),
        "gallery_count": int(count),
        "gallery_dim": int(width),
        "gallery_dtype": dtype_name,
        "gallery_storage_bytes": actual_bytes,
        "estimated_fit_bytes": int(storage_estimate),
        "gallery_chunk_rows": int(options.get("gallery_chunk_rows", 4096)),
        "query_chunk_rows": int(options.get("query_chunk_rows", 256)),
        "class_samples": class_counts.tolist(),
        "class_independent_sources": artifact.source_counts,
        "fit_seconds": perf_counter() - started,
    }
    arrays = {
        "gallery_features": gallery,
        "gallery_labels": labels,
        "gallery_source_sha256": source_sha,
    }
    return arrays, diagnostics


def _validate_ks(k: int, sensitivity_ks: tuple[int, ...] | list[int] = ()) -> tuple[int, list[int]]:
    if type(k) is not int or k < 1:
        raise ValueError(f"k must be a positive integer, got {k!r}")
    extra = sorted({int(x) for x in sensitivity_ks})
    if any(x < 1 for x in extra):
        raise ValueError(f"sensitivity_ks must contain positive integers, got {extra!r}")
    return k, extra


def knn_topk_similarities(
    queries: np.ndarray,
    gallery: np.ndarray,
    *,
    max_k: int,
    query_source_ids: list[str] | tuple[str, ...] | None = None,
    source_index: dict[bytes, np.ndarray] | None = None,
    exclude_same_source: bool = True,
    query_chunk_rows: int = 256,
    gallery_chunk_rows: int = 4096,
    return_indices: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
    """Compute exact chunked top-``max_k`` cosine similarities on normalized embeddings.

    Never materializes the full ``[N_query, N_gallery]`` similarity matrix.
    """
    started = perf_counter()
    if max_k < 1:
        raise ValueError(f"max_k must be >= 1, got {max_k}")
    if query_chunk_rows < 1 or gallery_chunk_rows < 1:
        raise ValueError("Chunk sizes must be positive integers")
    if exclude_same_source:
        if query_source_ids is None or source_index is None:
            raise ValueError("exclude_same_source=True requires query_source_ids and source_index")
        if len(query_source_ids) != len(queries):
            raise ValueError("query_source_ids length must match query row count")

    q_arr = np.asarray(queries)
    g_arr = np.asarray(gallery)
    if q_arr.ndim != 2 or not len(q_arr) or not np.isfinite(q_arr).all():
        raise ValueError(f"Expected nonempty finite 2-D queries, got {q_arr.shape}")
    if g_arr.ndim != 2 or q_arr.shape[1] != g_arr.shape[1]:
        raise ValueError(f"Query dim {q_arr.shape} does not match gallery dim {g_arr.shape}")
    if len(g_arr) < max_k:
        raise ValueError(f"Gallery size ({len(g_arr)}) is smaller than requested max_k={max_k}")

    compute_dtype = np.float64 if g_arr.dtype == np.float64 else np.float32
    n_query = len(q_arr)
    n_gallery = len(g_arr)
    eff_q = min(query_chunk_rows, n_query)
    eff_g = min(gallery_chunk_rows, n_gallery)

    best_sim = np.full((n_query, max_k), -np.inf, dtype=np.float64)
    best_idx = np.full((n_query, max_k), -1, dtype=np.int64) if return_indices else None
    excluded_pairs = 0
    chunk_matrix_bytes = eff_q * eff_g * np.dtype(compute_dtype).itemsize

    for q_start in range(0, n_query, eff_q):
        q_stop = min(q_start + eff_q, n_query)
        q_block = unit_rows(np.asarray(q_arr[q_start:q_stop], dtype=np.float64)).astype(compute_dtype, copy=False)
        q_len = q_stop - q_start
        cur_sim = np.full((q_len, max_k), -np.inf, dtype=np.float64)
        cur_idx = np.full((q_len, max_k), -1, dtype=np.int64) if return_indices else None

        q_excluded: list[np.ndarray | None] = [None] * q_len
        if exclude_same_source and query_source_ids is not None and source_index is not None:
            for local_i, sid in enumerate(query_source_ids[q_start:q_stop]):
                digest_b = hashlib.sha256(sid.encode("utf-8")).digest()
                hits = source_index.get(digest_b)
                if hits is not None:
                    q_excluded[local_i] = hits

        for g_start in range(0, n_gallery, eff_g):
            g_stop = min(g_start + eff_g, n_gallery)
            g_block = g_arr[g_start:g_stop]
            sim_block = (q_block @ g_block.T).astype(np.float64, copy=False)
            g_len = g_stop - g_start

            if exclude_same_source:
                for local_i, hits in enumerate(q_excluded):
                    if hits is None:
                        continue
                    in_chunk = hits[(hits >= g_start) & (hits < g_stop)]
                    if len(in_chunk):
                        sim_block[local_i, in_chunk - g_start] = -np.inf
                        excluded_pairs += int(len(in_chunk))

            merged_sim = np.concatenate([cur_sim, sim_block], axis=1)
            kth = merged_sim.shape[1] - max_k
            if kth > 0:
                part = np.argpartition(merged_sim, kth, axis=1)[:, kth:]
            else:
                part = np.broadcast_to(np.arange(merged_sim.shape[1]), (q_len, merged_sim.shape[1])).copy()
            row_arange = np.arange(q_len)[:, None]
            top_sim = merged_sim[row_arange, part]
            order = np.argsort(-top_sim, axis=1, kind="stable")
            cur_sim = top_sim[row_arange, order]
            if return_indices and cur_idx is not None:
                chunk_indices = np.broadcast_to(np.arange(g_start, g_stop, dtype=np.int64), (q_len, g_len))
                merged_idx = np.concatenate([cur_idx, chunk_indices], axis=1)
                cur_idx = merged_idx[row_arange, part][row_arange, order]

        if not np.all(np.isfinite(cur_sim[:, max_k - 1])):
            raise ValueError("Too few gallery examples remain after excluding same-source exposures")
        best_sim[q_start:q_stop] = np.clip(cur_sim, -1.0, 1.0)
        if return_indices and best_idx is not None and cur_idx is not None:
            best_idx[q_start:q_stop] = cur_idx

    stats = {
        "elapsed_seconds": perf_counter() - started,
        "chunk_matrix_peak_bytes": int(chunk_matrix_bytes),
        "gallery_bytes": int(g_arr.nbytes),
        "estimated_peak_bytes": int(g_arr.nbytes + chunk_matrix_bytes + best_sim.nbytes * 4),
        "excluded_same_source_pairs": int(excluded_pairs),
        "query_count": int(n_query),
        "gallery_count": int(n_gallery),
        "max_k": int(max_k),
        "search_mode": "exhaustive_chunked_exact",
        "approximate_search": False,
        "subsampled": False,
    }
    return best_sim, best_idx, stats


def similarity_to_neg_l2(cosine_sim: np.ndarray) -> np.ndarray:
    """Convert unit-sphere cosine similarity to higher-is-more-known negative L2 distance."""
    clipped = np.clip(cosine_sim, -1.0, 1.0)
    return -np.sqrt(np.maximum(0.0, 2.0 - 2.0 * clipped))


def score_knn_batch(
    queries: np.ndarray,
    gallery_features: np.ndarray,
    *,
    k: int = 20,
    sensitivity_ks: tuple[int, ...] | list[int] = (),
    query_source_ids: list[str] | tuple[str, ...] | None = None,
    source_index: dict[bytes, np.ndarray] | None = None,
    exclude_same_source: bool = True,
    query_chunk_rows: int = 256,
    gallery_chunk_rows: int = 4096,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, Any]]:
    """Score a query batch returning primary ``-d_k`` and optional sensitivity scores."""
    k, extra = _validate_ks(k, sensitivity_ks)
    valid_extra = [x for x in extra if x <= len(gallery_features) - (1 if exclude_same_source else 0)]
    max_k = max([k, *valid_extra])
    top_sim, _, stats = knn_topk_similarities(
        queries,
        gallery_features,
        max_k=max_k,
        query_source_ids=query_source_ids,
        source_index=source_index,
        exclude_same_source=exclude_same_source,
        query_chunk_rows=query_chunk_rows,
        gallery_chunk_rows=gallery_chunk_rows,
        return_indices=False,
    )
    primary_scores = similarity_to_neg_l2(top_sim[:, k - 1])
    sensitivity_scores = {
        str(kv): similarity_to_neg_l2(top_sim[:, kv - 1]) for kv in valid_extra
    }
    stats["primary_k"] = k
    stats["sensitivity_ks_computed"] = valid_extra
    return primary_scores, sensitivity_scores, stats
