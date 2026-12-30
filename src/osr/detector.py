"""Fit and score the registered post-training detectors."""

from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.distance import cdist
import torch

from standard_vit.metrics import knownness
from standard_vit.repro import json_digest, seed
from .adapters import check_logits, effective_parameters
from .config import METHODS
from .estimators import (Moments, diagonal_logpdf, fit_mahalanobis, fit_mixture, fit_pca,
                         mixture_logpdf, project, require_memory, unit_rows, whiten)
from .knn import build_source_index, fit_knn_gallery, score_knn_batch
from .openmax import fit_openmax, recalibrate_scores
from .serialization import read_package, write_package


def input_column(method):
    if method in {"mls", "energy", "msp", "openmax"}:
        return None
    return "classifier_input" if method == "costarr" else "features"


def labels_of(batch):
    return np.asarray([row["label"] for row in batch.rows])


class FitBlocked(ValueError):
    def __init__(self, message, diagnostics):
        super().__init__(message)
        self.diagnostics = diagnostics


@dataclass(frozen=True)
class Scores:
    knownness: np.ndarray
    classifier_prediction: np.ndarray
    detector_class: np.ndarray | None
    rows: list[dict]
    sensitivity_scores: dict[str, np.ndarray] | None = None


@dataclass
class Detector:
    method: str
    config: dict
    identity: dict
    training: dict
    arrays: dict
    diagnostics: dict

    @classmethod
    def fit(cls, method, config, artifact, *, classifier=None, workspace=None):
        if not config["production_enabled"]:
            raise PermissionError("The scoring configuration disables production detector fitting")
        if method not in METHODS or not config["methods"][method]["enabled"]:
            raise ValueError(f"Detector method is unknown or disabled: {method}")
        if artifact.partitions != {"known_train"} or artifact.view != artifact.reference_view:
            raise ValueError("Detector fit requires only the canonical known-training partition in the training view")
        from threadpoolctl import threadpool_limits

        started = perf_counter()
        with threadpool_limits(limits=config["resources"]["cpu_threads"]):
            arrays, report = fit_parameters(method, config, artifact, classifier, workspace)
        artifact.verify_unchanged()
        libraries = ["numpy", "scipy", "torch", "pyarrow", "scikit-learn", "threadpoolctl", "joblib"]
        report.update(fit_seconds=perf_counter() - started, array_bytes=sum(x.nbytes for x in arrays.values()),
                      software={package: version(package) for package in libraries}, seed_derivation=1)
        training = {"view": artifact.view, "sha256": artifact.fingerprints, "rows": artifact.count,
                    "classifier_parameters_sha256": artifact.parameter_sha if method == "costarr" else None}
        return cls(method, config, artifact.identity, training, arrays, report)

    def check_compatibility(self, artifact):
        if self.identity != artifact.identity:
            raise ValueError("Detector and features differ in checkpoint, cohort, recipe, classes or transform")
        if self.method == "costarr" and self.training["classifier_parameters_sha256"] != artifact.parameter_sha:
            raise ValueError("COSTARR features disagree with fitted classifier parameters")

    def score(self, artifact, *, predictions=False):
        from threadpoolctl import threadpool_limits

        self.check_compatibility(artifact)
        column = input_column(self.method)
        needs_logits = predictions or self.method in {"mls", "energy", "msp", "openmax", "costarr"}
        budget = self.config["resources"]
        width = artifact.width(column) if column else 0
        classes = len(artifact.classes)
        if self.method == "knn":
            opts = self.config["methods"]["knn"]
            itemsize = self.arrays["gallery_features"].dtype.itemsize
            peak = (
                sum(x.nbytes for x in self.arrays.values())
                + opts["query_chunk_rows"] * opts["gallery_chunk_rows"] * itemsize
                + 8 * budget["batch_rows"] * (4 * width + 2 * classes)
            )
            require_memory(self.config, peak, "kNN detector score batch")
            source_index = build_source_index(self.arrays["gallery_source_sha256"])
        else:
            block = min(classes, budget["class_block"])
            peak = 8 * budget["batch_rows"] * (6 * width + 4 * classes + 3 * max(block, 8) * width)
            require_memory(self.config, peak + 3 * sum(x.nbytes for x in self.arrays.values()), "Detector score batch")
            source_index = None
        with threadpool_limits(limits=budget["cpu_threads"]):
            options = {"concepts": True} if self.method == "mls" and self.identity.get("concept_scores") else {}
            for batch in artifact.batches(column, logits=needs_logits, **options):
                primary = np.asarray([row["prediction"] for row in batch.rows])
                values = project(batch.values, self.arrays) if column else None
                sens = None
                if self.method == "knn":
                    opts = self.config["methods"]["knn"]
                    q_sources = [row["source_image_id"] for row in batch.rows]
                    scores, sens, stats = score_knn_batch(
                        values,
                        self.arrays["gallery_features"],
                        k=int(opts["k"]),
                        sensitivity_ks=tuple(int(x) for x in opts.get("sensitivity_ks", ())),
                        query_source_ids=q_sources,
                        source_index=source_index,
                        exclude_same_source=bool(opts.get("exclude_same_source", True)),
                        query_chunk_rows=int(opts.get("query_chunk_rows", 256)),
                        gallery_chunk_rows=int(opts.get("gallery_chunk_rows", 4096)),
                    )
                    self.diagnostics["last_score_stats"] = stats
                    extra = None
                else:
                    scores, extra = score_batch(self, values, batch.logits, primary)
                if not np.isfinite(scores).all():
                    raise FloatingPointError("Detector produced a nonfinite knownness score")
                rows = batch.rows
                if predictions:
                    rankings = np.argsort(-batch.logits, axis=1, kind="stable")[:, :5]
                    rows = [{**row, "top_classes": ranking.tolist()} for row, ranking in zip(rows, rankings, strict=True)]
                yield Scores(scores, primary, extra, rows, sens)

    def save(self, path):
        if self.method == "knn":
            pkg_bytes = sum(x.nbytes for x in self.arrays.values()) + 1024**2
            require_memory(self.config, pkg_bytes, "kNN detector package serialization")
        write_package(path, {
            "kind": "osr_detector", "method": self.method, "config": self.config,
            "identity": self.identity, "training": self.training, "diagnostics": self.diagnostics,
        }, self.arrays)


def load_detector(path, *, max_bytes=None):
    limit = (512 * 1024**2) if max_bytes is None else int(max_bytes)
    info, arrays = read_package(path, max_bytes=limit)
    if info.get("kind") != "osr_detector" or info.get("method") not in METHODS:
        raise ValueError("Not a supported fitted OSR detector")
    detector = Detector(info["method"], info["config"], info["identity"], info["training"],
                        arrays, info["diagnostics"])
    expected = {
        "mls": set(), "energy": set(), "msp": set(),
        "openmax": {"mavs", "weibull_params", "tail_sizes", "alpha", "eucos_weight"},
        "knn": {"gallery_features", "gallery_labels", "gallery_source_sha256"},
        "euclidean": {"means"}, "cosine": {"means"},
        "gaussian": {"means", "variances"}, "mahalanobis": {"means", "factor"},
        "gmm": {"means", "variances", "weights", "components"},
        "costarr": {"weight", "bias", "prototypes", "extrema"},
    }[detector.method]
    if detector.config["feature_transform"]["pca_dimension"] and detector.method not in {
        "mls", "energy", "msp", "openmax", "costarr", "knn"
    }:
        expected |= {"pca_components", "pca_mean", "pca_variance"}
    if arrays.keys() != expected:
        raise ValueError("Detector parameter manifest does not match the fitted method")
    return detector


def streaming_moments(artifact, column, method, params, config, classifier, *, known_width):
    classes = len(artifact.classes)
    moments = Moments.empty(classes, known_width)
    counts = np.zeros(classes, dtype=np.int64)
    extrema = [float("inf"), float("-inf")]
    reconstruction = 0.0
    for batch in artifact.batches(column, logits=method == "costarr"):
        labels = labels_of(batch)
        counts += np.bincount(labels, minlength=classes)
        values = project(batch.values, params)
        if method == "cosine":
            values = unit_rows(values)
        if method == "costarr":
            options = config["methods"]["costarr"]
            reconstruction = max(reconstruction, check_logits(
                values, batch.logits, classifier, atol=options["logit_atol"], rtol=options["logit_rtol"]))
            valid = labels == batch.logits.argmax(axis=1)
            if not valid.any():
                continue
            limits = batch.logits[valid]
            extrema = [min(extrema[0], limits.min()), max(extrema[1], limits.max())]
            labels, values = labels[valid], values[valid]
        moments.add(values, labels)
    report = {"class_samples": counts.tolist(), "class_independent_sources": artifact.source_counts}
    if np.any(counts == 0):
        raise FitBlocked(f"Known training lacks classes {np.flatnonzero(counts == 0).tolist()}", report)
    if method == "costarr":
        report.update(correct_per_class=moments.count.tolist(),
                      correct_fraction_per_class=(moments.count / counts).tolist(), max_logit_error=reconstruction)
        missing = np.flatnonzero(moments.count == 0)
        if len(missing):
            raise FitBlocked(f"COSTARR prototypes are undefined for classes {missing.tolist()}", report)
    if not np.isfinite(moments.mean).all() or not np.isfinite(moments.m2).all():
        raise FitBlocked("Training moments overflowed", report)
    return moments, extrema, report


def fit_parameters(method, config, artifact, classifier_path, workspace):
    if method == "knn":
        return fit_knn_gallery(artifact, config)
    if method == "openmax":
        options = config["methods"]["openmax"]
        classes = len(artifact.classes)
        require_memory(
            config,
            8 * (3 * artifact.count * classes + classes * classes + config["resources"]["batch_rows"] * classes * 2),
            "OpenMax logit collection and Weibull fit",
        )
        all_logits = np.empty((artifact.count, classes), dtype=np.float64)
        all_labels = np.empty(artifact.count, dtype=np.int64)
        offset = 0
        for batch in artifact.batches(None, logits=True):
            size = len(batch.rows)
            all_logits[offset:offset + size] = batch.logits
            all_labels[offset:offset + size] = labels_of(batch)
            offset += size
        if offset != artifact.count:
            raise ValueError("Row count changed while loading OpenMax fitting logits")
        arrays, report = fit_openmax(
            all_logits, all_labels, num_classes=classes,
            tail_size=int(options["tail_size"]),
            alpha=int(options["alpha"]),
            distance_metric=str(options["distance_metric"]),
            eucos_weight=float(options["eucos_weight"]),
        )
        report["class_independent_sources"] = artifact.source_counts
        if not arrays:
            raise FitBlocked(
                f"OpenMax fit failed for classes {sorted(report['failed_classes'])}", report
            )
        return arrays, report
    column = input_column(method)
    if column is None:
        counts = np.zeros(len(artifact.classes), dtype=np.int64)
        for batch in artifact.batches(None, logits=True):
            counts += np.bincount(labels_of(batch), minlength=len(counts))
        if np.any(counts == 0):
            raise FitBlocked("The known-training export lacks mapped classes", {"class_samples": counts.tolist()})
        return {}, {"class_samples": counts.tolist(), "class_independent_sources": artifact.source_counts}
    classifier = effective_parameters(classifier_path, artifact) if method == "costarr" else None
    native_width = artifact.width(column)
    dimension = config["feature_transform"]["pca_dimension"] if method != "costarr" else None
    width = dimension or native_width
    classes = len(artifact.classes)
    baseline = 8 * (8 * classes * width + config["resources"]["batch_rows"] * (4 * native_width + 4 * classes))
    require_memory(config, baseline, "Training moment accumulation")
    params, pca_peak = fit_pca(artifact, config, dimension) if dimension else ({}, 0)
    moments, extrema, report = streaming_moments(
        artifact, column, method, params, config, classifier, known_width=width)
    report.update(estimated_fit_bytes=max(baseline, pca_peak), feature_dimension=width)
    if method != "costarr":
        nearest = np.full(classes, np.inf)
        stride = config["resources"]["class_block"]
        for start in range(0, classes, stride):
            stop = min(start + stride, classes)
            distances = cdist(moments.mean[start:stop], moments.mean, metric="euclidean")
            distances[np.arange(stop - start), np.arange(start, stop)] = np.inf
            nearest[start:stop] = distances.min(axis=1)
        report["nearest_other_centroid_distance"] = nearest.tolist()
    if method == "costarr":
        span = extrema[1] - extrema[0]
        if not np.isfinite(span) or span <= 0:
            raise FitBlocked("COSTARR global logit span is invalid", report)
        prototypes = np.concatenate([moments.mean, moments.mean * classifier["weight"]], axis=1)
        unit_rows(prototypes)
        return {**classifier, "prototypes": prototypes, "extrema": np.asarray(extrema)}, report
    if method in {"gaussian", "mahalanobis"}:
        options = config["methods"][method]
        insufficient = np.flatnonzero(np.asarray(artifact.source_counts) < options["min_sources"])
        if len(insufficient):
            raise FitBlocked(f"Insufficient independent sources for classes {insufficient.tolist()}", report)
    if method == "gaussian":
        variance = moments.m2 / moments.count[:, None]
        scale = float(moments.m2.sum() / (moments.count.sum() * width))
        floor = max(options["absolute_floor"], options["relative_floor"] * scale)
        report.update(variance_scale=scale, variance_floor=floor,
                      regularized_dimensions=(variance < floor).sum(axis=1).tolist(),
                      constant_dimensions=(variance == 0).sum(axis=1).tolist(),
                      mean_within_class_variance=variance.mean(axis=1).tolist())
        return {**params, "means": moments.mean, "variances": np.maximum(variance, floor)}, report
    if method == "mahalanobis":
        fitted, stats = fit_mahalanobis(artifact, config, params, moments.mean, count=int(moments.count.sum()))
        stats["estimated_fit_bytes"] = max(stats["estimated_fit_bytes"], report["estimated_fit_bytes"])
        return {**params, **fitted}, {**report, **stats}
    if method == "gmm":
        fitted, stats = fit_gmm(artifact, config, params, moments.count, width, workspace)
        stats["estimated_fit_bytes"] = max(stats["estimated_fit_bytes"], report["estimated_fit_bytes"])
        return {**params, **fitted}, {**report, **stats}
    means = unit_rows(moments.mean) if method == "cosine" else moments.mean
    report["mean_within_class_variance"] = (moments.m2 / moments.count[:, None]).mean(axis=1).tolist()
    return {**params, "means": means}, report


def fit_gmm(artifact, config, params, counts, width, workspace):
    from standard_vit.repro import exclusive_writer

    options = config["methods"]["gmm"]
    classes = len(counts)
    largest = max(options["component_candidates"])
    output_bytes = 8 * classes * largest * (2 * width + 1)
    peak = int(max(counts)) * 8 * (8 * width + 12 * largest) + 3 * output_bytes
    peak += 8 * config["resources"]["batch_rows"] * (4 * artifact.width("features") + 4 * width)
    require_memory(config, peak, "Exact per-class GMM")
    means = np.zeros((classes, largest, width))
    variances = np.ones_like(means)
    weights = np.zeros((classes, largest))
    components = np.zeros(classes, dtype=np.int64)
    report = {"classes": [], "estimated_fit_bytes": peak}
    from standard_vit.evidence import git_commit

    identity = {
        "features": artifact.fingerprints, "classifier": artifact.identity, "config": config,
        "estimator_revision": git_commit(),
        "sklearn": version("scikit-learn"), "numpy": version("numpy"),
    }
    fingerprint = json_digest(identity)
    if workspace is not None:
        workspace = Path(workspace) / fingerprint
    for label, size in enumerate(counts):
        def fit_one():
            values = np.empty((size, width))
            offset = 0
            for batch in artifact.batches("features", label=int(label)):
                selected = labels_of(batch) == label
                block = project(batch.values[selected], params)
                values[offset:offset + len(block)] = block
                offset += len(block)
            if offset != size:
                raise ValueError("GMM class row count changed")
            model, candidates = fit_mixture(values, artifact.source_counts[label], options,
                lambda n: seed("osr_gmm", run=json_digest(artifact.identity), stream=f"{label}:{n}"))
            info = {"class_index": label, "candidates": candidates, "fingerprint": fingerprint,
                    "selected": None if model is None else model.n_components}
            if model is None:
                return info, {}
            return info, {"means": model.means_, "variances": model.covariances_, "weights": model.weights_}

        if workspace is None:
            info, arrays = fit_one()
        else:
            path = workspace / f"class-{label}.zip"
            with exclusive_writer(workspace / f"class-{label}.lock"):
                if path.exists():
                    info, arrays = read_package(path)
                    if info["fingerprint"] != fingerprint or info["class_index"] != label:
                        raise ValueError("Incompatible GMM recovery checkpoint")
                else:
                    info, arrays = fit_one()
                    if arrays:
                        write_package(path, info, arrays)
        report["classes"].append(info)
        if arrays:
            limit = info["selected"]
            means[label, :limit], variances[label, :limit], weights[label, :limit] = (
                arrays["means"], arrays["variances"], arrays["weights"])
            components[label] = limit
    if np.any(components == 0):
        raise FitBlocked(f"No valid mixture for classes {np.flatnonzero(components == 0).tolist()}", report)
    return {"means": means, "variances": variances, "weights": weights, "components": components}, report


def score_batch(detector, values, logits, primary):
    method, arrays, config = detector.method, detector.arrays, detector.config
    if method in {"mls", "energy", "msp"}:
        temperature = config["methods"][method].get("temperature", 1.0)
        return knownness(torch.from_numpy(logits), mode=method, temperature=temperature).double().numpy(), None
    if method == "openmax":
        opts = config["methods"]["openmax"]
        res = recalibrate_scores(
            logits, arrays["mavs"], arrays["weibull_params"],
            alpha=int(arrays["alpha"][0]),
            distance_metric=str(opts["distance_metric"]),
            eucos_weight=float(arrays["eucos_weight"][0]),
        )
        return res["knownness"], res["native_class"]
    if method == "costarr":
        settings = config["methods"]["costarr"]
        check_logits(values, logits, arrays, atol=settings["logit_atol"], rtol=settings["logit_rtol"])
        features = unit_rows(np.concatenate([values, values * arrays["weight"][primary]], axis=1))
        prototypes = unit_rows(arrays["prototypes"][primary])
        low, high = arrays["extrema"]
        selected = logits[np.arange(len(primary)), primary]
        scale = np.clip((selected - low) / (high - low), 0, 1)
        cosine = np.clip(np.sum(features * prototypes, axis=1), -1, 1)
        return scale * (1 + cosine) * 0.5, None
    means = arrays["means"]
    if method == "mahalanobis":
        values, means = whiten(values, arrays["factor"]), whiten(means, arrays["factor"])
    if method == "cosine":
        values = unit_rows(values)
    score = np.full(len(values), -np.inf)
    prediction = np.zeros(len(values), dtype=np.int64)
    block = config["resources"]["class_block"]
    for start in range(0, len(means), block):
        stop = min(start + block, len(means))
        centers = means[start:stop]
        if method in {"mahalanobis", "euclidean"}:
            partial = -cdist(values, centers, metric="sqeuclidean")
        elif method == "cosine":
            partial = np.clip(values @ centers.T, -1, 1)
        elif method == "gaussian":
            partial = diagonal_logpdf(values, centers, arrays["variances"][start:stop])
        else:
            partial = np.empty((len(values), stop - start))
            for column, label in enumerate(range(start, stop)):
                n = arrays["components"][label]
                partial[:, column] = mixture_logpdf(values, means[label, :n],
                    arrays["variances"][label, :n], arrays["weights"][label, :n])
        if not np.isfinite(partial).all():
            raise FloatingPointError("Nonfinite class scores")
        choice = partial.argmax(axis=1)
        best = partial[np.arange(len(values)), choice]
        better = best > score
        prediction[better], score[better] = start + choice[better], best[better]
    return score, prediction
