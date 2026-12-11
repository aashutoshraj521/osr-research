"""CPU estimators and resource accounting for float64 detector parameters."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.special import logsumexp


LOG_2PI = math.log(2 * math.pi)


def unit_rows(values):
    scale = np.max(np.abs(values), axis=1, keepdims=True)
    if np.any(scale == 0):
        raise ValueError("Cosine scoring requires nonzero vectors")
    scaled = values / scale
    return scaled / np.linalg.norm(scaled, axis=1, keepdims=True)


@dataclass
class Moments:
    count: np.ndarray
    mean: np.ndarray
    m2: np.ndarray

    @classmethod
    def empty(cls, classes, width):
        return cls(np.zeros(classes, dtype=np.int64), np.zeros((classes, width)), np.zeros((classes, width)))

    def add(self, values, labels):
        for label in np.unique(labels):
            group = values[labels == label]
            size = len(group)
            center = group.mean(axis=0)
            delta = center - self.mean[label]
            prior = self.count[label]
            total = prior + size
            self.m2[label] += np.square(group - center).sum(axis=0) + np.square(delta) * (prior * size / total)
            self.mean[label] += delta * (size / total)
            self.count[label] = total


def require_memory(config, estimate, operation):
    limit = config["resources"]["memory_mib"] * 1024**2
    if estimate > limit:
        raise MemoryError(f"{operation} requires an estimated {estimate:,} bytes, budget is {limit:,}")


def full_matrix(artifact, column, config, *, operation, workspace_copies, extra_bytes=0):
    width = artifact.width(column)
    budget = config["resources"]
    estimate = 8 * (workspace_copies * artifact.count * width + 8 * width**2
                    + budget["batch_rows"] * width * 4) + extra_bytes
    require_memory(config, estimate, operation)
    values = np.empty((artifact.count, width))
    offset = 0
    for batch in artifact.batches(column):
        size = len(batch.rows)
        values[offset:offset + size] = batch.values
        offset += size
    if offset != artifact.count:
        raise ValueError("Row count changed while loading the fit matrix")
    return values, estimate


def fit_pca(artifact, config, dimension):
    from sklearn.decomposition import PCA

    if dimension >= artifact.count or dimension > artifact.width("features"):
        raise ValueError("PCA dimension exceeds the possible centered training rank")
    values, estimate = full_matrix(artifact, "features", config, operation="Full-SVD PCA", workspace_copies=7)
    model = PCA(n_components=dimension, svd_solver="full").fit(values)
    cutoff = max(values.shape) * np.finfo(np.float64).eps * model.singular_values_[0]
    if model.singular_values_[-1] <= cutoff:
        raise ValueError("PCA dimension exceeds the numerical training rank")
    return {"pca_components": model.components_, "pca_mean": model.mean_,
            "pca_variance": model.explained_variance_}, estimate


def project(values, params):
    if "pca_components" in params:
        return (values - params["pca_mean"]) @ params["pca_components"].T
    return values


def diagonal_logpdf(features, means, variances):
    squared = np.square(features[:, None, :] - means[None, :, :])
    squared /= variances
    return -0.5 * (squared.sum(axis=-1) + means.shape[-1] * LOG_2PI + np.log(variances).sum(axis=-1))


def mixture_logpdf(features, means, variances, weights):
    return logsumexp(diagonal_logpdf(features, means, variances) + np.log(weights), axis=1)


def fit_mahalanobis(artifact, config, params, means, *, count):
    from sklearn.covariance import LedoitWolf

    options = config["methods"]["mahalanobis"]
    width = means.shape[1]
    if count <= len(means):
        raise ValueError("Shared covariance requires positive within-class degrees of freedom")
    estimate = 8 * (5 * count * width + 8 * width**2
                    + config["resources"]["batch_rows"] * (4 * artifact.width("features") + 4 * width))
    require_memory(config, estimate, "Exact Ledoit-Wolf residual fit")
    residuals = np.empty((count, width))
    offset = 0
    for batch in artifact.batches("features"):
        labels = np.asarray([row["label"] for row in batch.rows])
        end = offset + len(labels)
        residuals[offset:end] = project(batch.values, params) - means[labels]
        if not np.isfinite(residuals[offset:end]).all():
            raise ValueError("Nonfinite within-class residual")
        offset = end
    estimator = LedoitWolf(assume_centered=True, store_precision=False, block_size=options["block_size"])
    estimator.fit(residuals)
    covariance = estimator.covariance_
    if not np.isfinite(covariance).all() or np.trace(covariance) <= 0:
        raise ValueError("Within-class covariance trace is nonpositive or nonfinite")
    covariance.flat[::width + 1] += options["jitter"]
    try:
        factor = cholesky(covariance, lower=True)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Ledoit-Wolf covariance is not positive definite with approved jitter") from exc
    eigenvalues = np.linalg.eigvalsh(covariance)
    positive = eigenvalues[eigenvalues > 0]
    proportions = positive / positive.sum()
    return {"factor": factor, "means": means}, {
        "shrinkage": float(estimator.shrinkage_), "normalization": "N", "assume_centered": True,
        "jitter": options["jitter"], "trace": float(eigenvalues.sum()),
        "condition_number": float(eigenvalues[-1] / eigenvalues[0]) if eigenvalues[0] > 0 else None,
        "effective_rank": float(np.exp(-np.sum(proportions * np.log(proportions)))),
        "estimated_fit_bytes": estimate,
    }


def whiten(features, factor):
    return solve_triangular(factor, features.T, lower=True).T


def fit_mixture(values, sources, options, random_state):
    from sklearn.mixture import GaussianMixture

    candidates = []
    best = None
    for components in options["component_candidates"]:
        record = {"components": components, "bic": None, "converged": False,
                  "derived_seed": random_state(components), "failure": None}
        candidates.append(record)
        if len(values) < max(2, components) or sources < components * options["min_sources_per_component"]:
            record["failure"] = "Insufficient sample or independent-source support"
            continue
        try:
            model = GaussianMixture(
                n_components=components, covariance_type="diag", n_init=options["n_init"],
                max_iter=options["max_iter"], tol=options["tol"], reg_covar=options["reg_covar"],
                init_params=options["init_params"], random_state=record["derived_seed"],
            ).fit(values)
            membership = model.predict_proba(values).sum(axis=0)
            bic = float(model.bic(values))
            record.update(converged=bool(model.converged_), iterations=int(model.n_iter_),
                          bic=bic if math.isfinite(bic) else None,
                          membership=membership.tolist() if np.isfinite(membership).all() else None)
            if not model.converged_:
                raise ValueError("EM did not converge")
            if (not math.isfinite(bic) or not math.isfinite(model.lower_bound_)
                    or not np.isfinite(model.means_).all() or not np.isfinite(membership).all()):
                raise ValueError("Nonfinite fit likelihood, mean or membership")
            if not np.isfinite(model.covariances_).all() or np.any(model.covariances_ <= 0):
                raise ValueError("Nonpositive or nonfinite component covariance")
            if (not np.isfinite(model.weights_).all() or np.any(model.weights_ < options["min_weight"])
                    or not np.isclose(model.weights_.sum(), 1)):
                raise ValueError("Degenerate mixture weights")
            if np.any(membership < options["min_membership"]):
                raise ValueError("Insufficient effective component membership")
            if best is None or bic < best[0] - options["bic_atol"]:
                best = bic, model
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            record["failure"] = str(exc)
    return (None if best is None else best[1]), candidates
