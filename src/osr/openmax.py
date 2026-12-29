"""OpenMax post-training detector (Bendale & Boult, CVPR 2016, arXiv:1511.06233).

Implementation notes and documented differences from original C++ libMR:
- Uses original pre-Softmax class activation vectors (raw classifier logits).
- Computes per-class Mean Activation Vectors (MAVs) exclusively from correctly
  classified known-training samples.
- Fits 2-parameter Weibull extreme-distance tail models over the largest
  ``tail_size`` distances per class using ``scipy.stats.weibull_min.fit(tail, floc=0)``
  rather than C++ libMR ``MetaRecognition::FitHigh``.
- Both optimize 2-parameter Weibull maximum likelihood over the upper distance tail;
  however, numerical optimization, convergence criteria, and small-sample tail quantiles
  can differ slightly from libMR. Detector diagnostics explicitly record
  ``libmr_exact_reproduction = False`` and ``evt_backend = "scipy.stats.weibull_min(floc=0)"``.
- Implements Algorithm 1 rank-dependent attenuation and unknown pseudo-activation mass
  redistribution ``v_hat_0 = sum_c v_c * (1 - omega_c)`` with numerically stable
  max-subtracted softmax over the ``K + 1`` vector ``[v_hat_0, v_hat_1, ..., v_hat_K]``.
- Known limitation of Algorithm 1: if pre-softmax logits are negative, multiplying by
  ``omega_c < 1`` reduces their magnitude and subtracting negative mass decreases
  ``v_hat_0``. The exact paper formula is preserved and documented transparently.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.special import logsumexp
from scipy.stats import weibull_min

DISTANCE_METRICS = ("eucos", "euclidean", "cosine")
DEFAULT_EUCOS_WEIGHT = 1.0 / 200.0


def _validate_metric(distance_metric: str, eucos_weight: float) -> None:
    if distance_metric not in DISTANCE_METRICS:
        raise ValueError(f"Unsupported OpenMax distance metric: {distance_metric!r}; expected {DISTANCE_METRICS}")
    if not math.isfinite(eucos_weight) or eucos_weight <= 0:
        raise ValueError(f"eucos_weight must be finite and positive, got {eucos_weight!r}")


def pair_distances(
    activations: np.ndarray,
    center: np.ndarray,
    *,
    distance_metric: str = "eucos",
    eucos_weight: float = DEFAULT_EUCOS_WEIGHT,
) -> np.ndarray:
    """Compute distance from each row of ``activations`` ([N, K]) to ``center`` ([K])."""
    _validate_metric(distance_metric, eucos_weight)
    a = np.asarray(activations, dtype=np.float64)
    c = np.asarray(center, dtype=np.float64)
    if a.ndim != 2 or c.ndim != 1 or a.shape[1] != c.shape[0]:
        raise ValueError(f"Expected activations [N, K] and center [K], got {a.shape} and {c.shape}")
    if not np.isfinite(a).all() or not np.isfinite(c).all():
        raise ValueError("OpenMax distance requires finite activation vectors")

    eu = np.linalg.norm(a - c[None, :], axis=1)
    if distance_metric == "euclidean":
        return eu

    a_norm = np.linalg.norm(a, axis=1)
    c_norm = float(np.linalg.norm(c))
    if c_norm == 0.0 or np.any(a_norm == 0.0):
        raise ValueError("OpenMax cosine/eucos distance requires nonzero activation and MAV vectors")
    cos_sim = np.clip((a @ c) / (a_norm * c_norm), -1.0, 1.0)
    cos_dist = 1.0 - cos_sim
    if distance_metric == "cosine":
        return cos_dist
    return eucos_weight * eu + cos_dist


def fit_weibull_tail(distances: np.ndarray, tail_size: int) -> tuple[float, float, float, dict[str, Any]]:
    """Fit a 2-parameter Weibull (floc=0) to the largest ``tail_size`` distances."""
    d = np.asarray(distances, dtype=np.float64)
    if d.ndim != 1 or not np.isfinite(d).all():
        raise ValueError("Weibull tail distances must be a finite 1-D vector")
    if tail_size < 2:
        raise ValueError(f"OpenMax tail_size must be >= 2, got {tail_size}")
    if len(d) < tail_size:
        raise ValueError(f"Insufficient correctly classified samples ({len(d)}) for tail_size={tail_size}")
    tail = np.sort(d)[-tail_size:]
    if np.any(tail < 0):
        raise ValueError("OpenMax tail distances must be nonnegative")
    if float(tail[-1]) <= 0.0:
        raise ValueError("OpenMax tail distances are identically zero; Weibull MLE is undefined")
    if float(tail[-1] - tail[0]) <= 1e-12:
        raise ValueError("OpenMax tail distances have near-zero spread; Weibull MLE is degenerate")
    # Strict positivity required by scipy weibull_min MLE with floc=0 when any tail element is 0.
    fit_tail = tail if float(tail[0]) > 0.0 else np.maximum(tail, 1e-12)
    shape, loc, scale = weibull_min.fit(fit_tail, floc=0.0)
    shape, loc, scale = float(shape), float(loc), float(scale)
    if not (math.isfinite(shape) and math.isfinite(loc) and math.isfinite(scale)) or shape <= 0.0 or scale <= 0.0:
        raise ValueError(f"Invalid fitted Weibull parameters: shape={shape}, loc={loc}, scale={scale}")
    info = {
        "tail_min": float(tail[0]),
        "tail_max": float(tail[-1]),
        "tail_mean": float(tail.mean()),
        "zero_clamped_count": int(np.count_nonzero(tail <= 0.0)),
        "shape": shape,
        "loc": loc,
        "scale": scale,
    }
    return shape, loc, scale, info


def fit_openmax(
    logits: np.ndarray,
    labels: np.ndarray,
    *,
    num_classes: int,
    tail_size: int = 20,
    alpha: int = 10,
    distance_metric: str = "eucos",
    eucos_weight: float = DEFAULT_EUCOS_WEIGHT,
    min_correct: int | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Fit OpenMax MAVs and per-class Weibull tail models on known-training logits."""
    _validate_metric(distance_metric, eucos_weight)
    values = np.asarray(logits, dtype=np.float64)
    targets = np.asarray(labels, dtype=np.int64)
    if values.ndim != 2 or targets.ndim != 1 or values.shape != (len(targets), num_classes):
        raise ValueError(f"Expected logits [N, {num_classes}] and labels [N], got {values.shape} and {targets.shape}")
    if num_classes < 2:
        raise ValueError(f"OpenMax requires at least 2 known classes, got {num_classes}")
    if not np.isfinite(values).all():
        raise ValueError("OpenMax fit requires finite raw logits")
    if alpha < 1:
        raise ValueError(f"OpenMax alpha must be >= 1, got {alpha}")
    if tail_size < 2:
        raise ValueError(f"OpenMax tail_size must be >= 2, got {tail_size}")
    required_correct = max(tail_size, int(min_correct)) if min_correct is not None else tail_size
    effective_alpha = min(int(alpha), num_classes)

    predictions = values.argmax(axis=1)
    mavs = np.zeros((num_classes, num_classes), dtype=np.float64)
    weibull_params = np.zeros((num_classes, 3), dtype=np.float64)
    tail_sizes = np.zeros(num_classes, dtype=np.int64)
    class_samples = np.zeros(num_classes, dtype=np.int64)
    correct_counts = np.zeros(num_classes, dtype=np.int64)
    failures: dict[str, str] = {}
    tail_stats: list[dict[str, Any]] = []

    for cls in range(num_classes):
        cls_mask = targets == cls
        class_samples[cls] = int(cls_mask.sum())
        corr_mask = cls_mask & (predictions == cls)
        corr_count = int(corr_mask.sum())
        correct_counts[cls] = corr_count
        if corr_count < required_correct:
            failures[str(cls)] = (
                f"Insufficient correctly classified support ({corr_count} < required {required_correct})"
            )
            continue
        cls_logits = values[corr_mask]
        mav = cls_logits.mean(axis=0)
        if not np.isfinite(mav).all():
            failures[str(cls)] = "Nonfinite MAV"
            continue
        try:
            dists = pair_distances(cls_logits, mav, distance_metric=distance_metric, eucos_weight=eucos_weight)
            shape, loc, scale, info = fit_weibull_tail(dists, tail_size)
        except (ValueError, RuntimeError, FloatingPointError) as exc:
            failures[str(cls)] = str(exc)
            continue
        mavs[cls] = mav
        weibull_params[cls] = (shape, loc, scale)
        tail_sizes[cls] = tail_size
        tail_stats.append({"class_index": cls, "correct_count": corr_count, **info})

    diagnostics: dict[str, Any] = {
        "distance_metric": distance_metric,
        "eucos_weight": float(eucos_weight),
        "tail_size": int(tail_size),
        "configured_alpha": int(alpha),
        "effective_alpha": effective_alpha,
        "min_correct": int(required_correct),
        "evt_backend": "scipy.stats.weibull_min(floc=0)",
        "libmr_exact_reproduction": False,
        "difference_from_libmr": (
            "Original Bendale & Boult (CVPR 2016) uses C++ libMR MetaRecognition::FitHigh "
            "(2-parameter Weibull MLE over the tail_size largest distances). This module uses "
            "scipy.stats.weibull_min.fit(tail, floc=0) MLE with fixed loc=0. Verify tail CDFs "
            "against reference calculations."
        ),
        "negative_activation_note": (
            "Implements Algorithm 1 verbatim: v_hat_c = v_c * omega_c and "
            "v_hat_0 = sum_c v_c * (1 - omega_c). Negative pre-softmax activations reduce v_hat_0."
        ),
        "class_samples": class_samples.tolist(),
        "correct_per_class": correct_counts.tolist(),
        "correct_fraction_per_class": [
            (float(c) / float(n) if n > 0 else 0.0) for c, n in zip(correct_counts, class_samples, strict=True)
        ],
        "failed_classes": failures,
        "tail_summaries": tail_stats,
    }
    if failures:
        return {}, diagnostics

    arrays = {
        "mavs": mavs,
        "weibull_params": weibull_params,
        "tail_sizes": tail_sizes,
        "alpha": np.asarray([effective_alpha], dtype=np.int64),
        "eucos_weight": np.asarray([eucos_weight], dtype=np.float64),
    }
    return arrays, diagnostics


def recalibrate_scores(
    logits: np.ndarray,
    mavs: np.ndarray,
    weibull_params: np.ndarray,
    *,
    alpha: int = 10,
    distance_metric: str = "eucos",
    eucos_weight: float = DEFAULT_EUCOS_WEIGHT,
) -> dict[str, np.ndarray]:
    """Apply OpenMax Algorithm 1 to pre-Softmax activation vectors.

    Returns:
        dict containing:
        - ``openmax_probs``: float64 array ``[N, K + 1]`` where index ``0`` is the
          unknown probability ``P(unknown)`` and indices ``1..K`` are revised class
          probabilities ``P(class k)``.
        - ``unknown_prob``: float64 array ``[N]`` (``openmax_probs[:, 0]``).
        - ``knownness``: float64 array ``[N]`` defined as ``1.0 - unknown_prob``.
        - ``native_class``: int64 array ``[N]`` in ``{-1, 0, ..., K-1}`` where ``-1``
          indicates unknown (``argmax(openmax_probs) == 0``).
        - ``revised_activations``: float64 array ``[N, K + 1]`` (``[v_hat_0, v_hat_1..K]``).
        - ``omega``: float64 array ``[N, K]`` attenuation weights in ``[0, 1]``.
    """
    _validate_metric(distance_metric, eucos_weight)
    values = np.asarray(logits, dtype=np.float64)
    centers = np.asarray(mavs, dtype=np.float64)
    params = np.asarray(weibull_params, dtype=np.float64)
    if values.ndim != 2 or not len(values):
        raise ValueError(f"Expected nonempty 2-D logits, got {values.shape}")
    num_samples, num_classes = values.shape
    if centers.shape != (num_classes, num_classes) or params.shape != (num_classes, 3):
        raise ValueError("OpenMax MAV or Weibull parameter dimensions do not match logits")
    if not (np.isfinite(values).all() and np.isfinite(centers).all() and np.isfinite(params).all()):
        raise ValueError("OpenMax inference requires finite logits, MAVs, and Weibull parameters")
    if alpha < 1:
        raise ValueError(f"OpenMax alpha must be >= 1, got {alpha}")
    eff_alpha = min(int(alpha), num_classes)

    ranked = np.argsort(-values, axis=1, kind="stable")[:, :eff_alpha]
    omega = np.ones((num_samples, num_classes), dtype=np.float64)
    for rank_idx in range(eff_alpha):
        rank_weight = (eff_alpha - rank_idx) / float(eff_alpha)
        cls_indices = ranked[:, rank_idx]
        for cls in np.unique(cls_indices):
            mask = cls_indices == cls
            shape, loc, scale = params[cls]
            if shape <= 0.0 or scale <= 0.0:
                raise ValueError(f"Invalid Weibull parameters for class {cls}")
            dists = pair_distances(
                values[mask], centers[cls], distance_metric=distance_metric, eucos_weight=eucos_weight
            )
            w_score = np.clip(weibull_min.cdf(dists, c=shape, loc=loc, scale=scale), 0.0, 1.0)
            omega[mask, cls] = np.clip(1.0 - rank_weight * w_score, 0.0, 1.0)

    v_hat_known = values * omega
    v_hat_unknown = np.sum(values * (1.0 - omega), axis=1, keepdims=True)
    revised = np.concatenate([v_hat_unknown, v_hat_known], axis=1)
    if not np.isfinite(revised).all():
        raise FloatingPointError("OpenMax revised activations overflowed")
    log_norm = logsumexp(revised, axis=1, keepdims=True)
    probs = np.exp(revised - log_norm)
    probs = np.clip(probs, 0.0, 1.0)
    probs /= probs.sum(axis=1, keepdims=True)
    if not np.isfinite(probs).all():
        raise FloatingPointError("OpenMax probability normalization produced nonfinite values")

    unknown_prob = probs[:, 0]
    knownness = 1.0 - unknown_prob
    native_class = probs.argmax(axis=1).astype(np.int64) - 1
    return {
        "openmax_probs": probs,
        "unknown_prob": unknown_prob,
        "knownness": knownness,
        "native_class": native_class,
        "revised_activations": revised,
        "omega": omega,
    }
