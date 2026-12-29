"""Deferred numerical checks against independent calculations on real classifier features."""

from copy import copy
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from scipy.special import logsumexp
from scipy.stats import Covariance, multivariate_normal

from .adapters import check_logits, effective_parameters
from .detector import Detector, load_detector
from .estimators import project, require_memory, unit_rows


# Verification tolerances compare float64 detector math independently of the
# approved classifier-logit tolerances, which reflect float32 inference.
ATOL = 1e-8
RTOL = 1e-6


def compare(actual, expected, label):
    np.testing.assert_allclose(actual, expected, atol=ATOL, rtol=RTOL, err_msg=label)


def class_samples(artifact, label, arrays, config, column="features"):
    blocks = []
    width = artifact.width(column)
    row_limit = config["resources"]["memory_mib"] * 1024**2 // (8 * width * 6)
    count = 0
    for batch in artifact.batches(column, logits=column == "classifier_input", label=label):
        selected = np.asarray([row["label"] == label for row in batch.rows])
        if column == "classifier_input":
            selected &= batch.logits.argmax(axis=1) == label
        count += int(selected.sum())
        if count > row_limit:
            raise MemoryError(f"Independent reference for class {label} exceeds verification budget")
        blocks.append(project(batch.values[selected], arrays))
    if not blocks or not count:
        raise ValueError(f"No reference features for class {label}")
    return np.concatenate(blocks)


def check_moments(detector, artifact, classes):
    method, arrays = detector.method, detector.arrays
    for label in classes:
        values = class_samples(artifact, label, arrays, detector.config)
        if method == "cosine":
            values = values / np.linalg.norm(values, axis=1, keepdims=True)
        mean = values.mean(axis=0)
        if method == "cosine":
            mean /= np.linalg.norm(mean)
        compare(arrays["means"][label], mean, "Direct class mean")
        if method == "gaussian":
            expected = np.maximum(values.var(axis=0, ddof=0), detector.diagnostics["variance_floor"])
            compare(arrays["variances"][label], expected, "Direct population variance")


def check_covariance(detector, artifact):
    from sklearn.covariance import LedoitWolf

    arrays = detector.arrays
    means = arrays["means"]
    count, width = artifact.count, means.shape[1]
    require_memory(detector.config, 8 * (6 * count * width + 10 * width**2), "Reference Ledoit-Wolf")
    residuals = np.empty((count, width))
    offset = 0
    for batch in artifact.batches("features"):
        for row, value in zip(batch.rows, project(batch.values, arrays), strict=True):
            residuals[offset] = value - means[row["label"]]
            offset += 1
    compare(residuals.mean(axis=0), np.zeros(width), "Centered residual mean")
    options = detector.config["methods"]["mahalanobis"]
    reference = LedoitWolf(assume_centered=True, store_precision=False, block_size=options["block_size"]).fit(residuals)
    compare(reference.shrinkage_, detector.diagnostics["shrinkage"], "Ledoit-Wolf shrinkage")
    covariance = reference.covariance_
    covariance.flat[::width + 1] += options["jitter"]
    compare(arrays["factor"] @ arrays["factor"].T, covariance, "Shared shrinkage covariance")


def gmm_reference(arrays, label):
    from sklearn.mixture import GaussianMixture

    size = arrays["components"][label]
    estimator = GaussianMixture(n_components=size, covariance_type="diag")
    estimator.means_ = arrays["means"][label, :size]
    estimator.covariances_ = arrays["variances"][label, :size]
    estimator.weights_ = arrays["weights"][label, :size]
    estimator.precisions_cholesky_ = estimator.covariances_ ** -0.5
    return estimator


def check_gmm(detector, artifact, classes):
    options = detector.config["methods"]["gmm"]
    for label in classes:
        values = class_samples(artifact, label, detector.arrays, detector.config)
        analysis = detector.diagnostics["classes"][label]
        valid = [item for item in analysis["candidates"] if item["failure"] is None]
        winner = valid[0]
        for candidate in valid[1:]:
            if candidate["bic"] < winner["bic"] - options["bic_atol"]:
                winner = candidate
        size = int(detector.arrays["components"][label])
        if not winner["converged"] or size != winner["components"] or size != analysis["selected"]:
            raise ValueError("GMM winner violates the approved selection or convergence policy")
        reference = gmm_reference(detector.arrays, label)
        log_likelihood = reference.score_samples(values).sum()
        bic = -2 * log_likelihood + (size - 1 + 2 * size * values.shape[1]) * math.log(len(values))
        compare([winner["bic"], reference.bic(values)], [bic, bic], "Selected diagonal GMM BIC")


def check_costarr(detector, artifact, classifier_path, classes):
    params = effective_parameters(classifier_path, artifact)
    for key, value in params.items():
        compare(detector.arrays[key], value, "Effective classifier parameter")
    for label in classes:
        values = class_samples(artifact, label, {}, detector.config, column="classifier_input")
        joined = np.concatenate((values, values * params["weight"][label]), axis=1)
        compare(detector.arrays["prototypes"][label], joined.mean(axis=0), "Direct COSTARR prototype")
    low, high, error = np.inf, -np.inf, 0.0
    options = detector.config["methods"]["costarr"]
    for batch in artifact.batches("classifier_input", logits=True):
        error = max(error, check_logits(batch.values, batch.logits, params,
                      atol=options["logit_atol"], rtol=options["logit_rtol"]))
        correct = np.asarray([row["label"] == row["prediction"] for row in batch.rows])
        if correct.any():
            low, high = min(low, batch.logits[correct].min()), max(high, batch.logits[correct].max())
    compare(detector.arrays["extrema"], [low, high], "Global extrema over all correctly classified row logits")
    return error


def check_openmax(detector, artifact, classes):
    from .openmax import fit_weibull_tail, pair_distances

    opts = detector.config["methods"]["openmax"]
    arrays = detector.arrays
    for label in classes:
        blocks = []
        for batch in artifact.batches(None, logits=True, label=label):
            sel = np.asarray([row["label"] == label and row["prediction"] == label for row in batch.rows])
            if sel.any():
                blocks.append(batch.logits[sel])
        if not blocks:
            raise ValueError(f"No correctly classified OpenMax reference logits for class {label}")
        values = np.concatenate(blocks, axis=0)
        mav = values.mean(axis=0)
        compare(arrays["mavs"][label], mav, "Direct OpenMax MAV")
        dists = pair_distances(
            values, mav, distance_metric=str(opts["distance_metric"]), eucos_weight=float(arrays["eucos_weight"][0])
        )
        shape, loc, scale, _ = fit_weibull_tail(dists, int(opts["tail_size"]))
        compare(arrays["weibull_params"][label], [shape, loc, scale], "Direct OpenMax Weibull parameters")


def reference_scores(detector, batch):
    method, arrays = detector.method, detector.arrays
    if method == "mls":
        return batch.logits.max(axis=1)
    if method == "msp":
        shifted = batch.logits - batch.logits.max(axis=1, keepdims=True)
        exps = np.exp(shifted)
        return (exps / exps.sum(axis=1, keepdims=True)).max(axis=1)
    if method == "energy":
        temperature = detector.config["methods"]["energy"]["temperature"]
        return temperature * logsumexp(batch.logits / temperature, axis=1)
    if method == "openmax":
        from .openmax import recalibrate_scores

        opts = detector.config["methods"]["openmax"]
        res = recalibrate_scores(
            batch.logits, arrays["mavs"], arrays["weibull_params"],
            alpha=int(arrays["alpha"][0]),
            distance_metric=str(opts["distance_metric"]),
            eucos_weight=float(arrays["eucos_weight"][0]),
        )
        return res["knownness"]
    if method == "knn":
        from .knn import encode_source_digests, similarity_to_neg_l2

        opts = detector.config["methods"]["knn"]
        k = int(opts["k"])
        q = unit_rows(batch.values).astype(arrays["gallery_features"].dtype, copy=False)
        g = arrays["gallery_features"]
        sims = (q @ g.T).astype(np.float64)
        if opts.get("exclude_same_source", True):
            q_sha = encode_source_digests([row["source_image_id"] for row in batch.rows])
            g_sha = arrays["gallery_source_sha256"]
            for qi in range(len(q_sha)):
                matches = np.all(g_sha == q_sha[qi], axis=1)
                sims[qi, matches] = -np.inf
        kth_sim = np.sort(sims, axis=1)[:, -k]
        return similarity_to_neg_l2(kth_sim)
    if method == "costarr":
        result = []
        low, high = arrays["extrema"]
        for row, features, logits in zip(batch.rows, batch.values, batch.logits, strict=True):
            label = row["prediction"]
            vector = np.r_[features, features * arrays["weight"][label]]
            prototype = arrays["prototypes"][label]
            similarity = np.dot(vector, prototype) / (np.linalg.norm(vector) * np.linalg.norm(prototype))
            result.append(np.clip((logits[label] - low) / (high - low), 0, 1) * (1 + similarity) / 2)
        return np.asarray(result)
    values = project(batch.values, arrays)
    if method == "gmm":
        return np.maximum.reduce([gmm_reference(arrays, k).score_samples(values) for k in range(len(arrays["means"]))])
    if method == "gaussian":
        return np.maximum.reduce([multivariate_normal.logpdf(
            values, mean, cov=Covariance.from_diagonal(variance)) for mean, variance in
            zip(arrays["means"], arrays["variances"], strict=True)]).reshape(-1)
    if method == "cosine":
        return np.max(unit_rows(values) @ arrays["means"].T, axis=1)
    if method == "mahalanobis":
        from scipy.linalg import solve

        covariance = arrays["factor"] @ arrays["factor"].T
        residuals = (values[:, None] - arrays["means"]).reshape(-1, values.shape[1])
        solved = solve(covariance, residuals.T, assume_a="pos").T
        return -np.einsum("ij,ij->i", residuals, solved).reshape(len(values), -1).min(axis=1)
    return -np.square(values[:, None] - arrays["means"]).sum(axis=2).min(axis=1)


def verify(authorized, *, classifier_path=None, refit=False, class_limit=3):
    from .detector import input_column

    start = perf_counter()
    detector, artifact = authorized.detector, authorized.features
    if (artifact.partitions != {"known_train"} or artifact.view != artifact.reference_view
            or artifact.fingerprints != detector.training["sha256"]):
        raise ValueError("Verification requires the exact real known-training exports from the fit")
    if class_limit < 1:
        raise ValueError("Check at least one class")
    method = detector.method
    classes = range(min(class_limit, len(artifact.classes)))
    report = {"class_indices_checked": list(classes)}
    if method in {"gaussian", "mahalanobis", "euclidean", "cosine"}:
        check_moments(detector, artifact, classes)
    if method == "mahalanobis":
        check_covariance(detector, artifact)
    if method == "gmm":
        check_gmm(detector, artifact, classes)
    if method == "costarr":
        report["max_logit_reconstruction_error"] = check_costarr(detector, artifact, classifier_path, classes)
    if method == "openmax":
        check_openmax(detector, artifact, classes)
    small = copy(artifact)
    small.batch_rows = min(8, artifact.batch_rows)
    first = next(small.batches(input_column(method), logits=True))
    widths = first.values.shape[1] if first.values is not None else 0
    if method == "knn":
        g_bytes = detector.arrays["gallery_features"].nbytes
        require_memory(detector.config, g_bytes + 8 * len(first.rows) * len(detector.arrays["gallery_features"]),
                       "Independent kNN brute-force reference")
    else:
        require_memory(detector.config, 8 * (8 * widths**2 + 8 * len(first.rows) * len(artifact.classes) * widths),
                       "Independent scoring reference")
    scored = next(detector.score(small))
    expected = reference_scores(detector, first)
    tolerance = (
        {"atol": 1e-5, "rtol": 1e-6}
        if method in {"mls", "energy", "msp", "knn"}
        else {"atol": ATOL, "rtol": RTOL}
    )
    np.testing.assert_allclose(scored.knownness, expected, **tolerance, err_msg="Independent score reference")
    with TemporaryDirectory(prefix="osr-verify-") as directory:
        temporary = Path(directory) / "roundtrip.zip"
        detector.save(temporary)
        max_bytes = max(512 * 1024**2, detector.config["resources"]["memory_mib"] * 1024**2) if method == "knn" else None
        restored = load_detector(temporary, max_bytes=max_bytes)
        if restored.identity != detector.identity or restored.training != detector.training:
            raise ValueError("Detector identity changed during serialization")
        for key, value in detector.arrays.items():
            np.testing.assert_array_equal(restored.arrays[key], value)
        first_large = next(restored.score(artifact))
        if first_large.rows[:len(scored.rows)] != scored.rows:
            raise ValueError("Sample order changed with batch size")
        compare(first_large.knownness[:len(scored.rows)], scored.knownness, "Batch-size-independent scores")
    if refit:
        repeated = Detector.fit(method, detector.config, artifact, classifier=classifier_path)
        for key, value in detector.arrays.items():
            compare(repeated.arrays[key], value, "Repeated fit parameters")
    artifact.verify_unchanged()
    return {"schema": 1, "kind": "real_feature_verification", "status": "passed", "method": method,
            "identity": detector.identity, "detector_sha256": authorized.detector_sha256,
            "classifier_parameters_sha256": artifact.parameter_sha if method == "costarr" else None,
            "fit_features": artifact.fingerprints, "checked_score_rows": len(first.rows),
            "refit": refit, "verified_seconds": perf_counter() - start, **report}
