"""Configuration validation without importing numerical dependencies."""

import json
import math
from pathlib import Path


DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs/osr.json"
METHODS = (
    "mls", "energy", "gaussian", "mahalanobis", "gmm", "costarr", "euclidean", "cosine",
    "msp", "openmax", "knn",
)
OPENMAX_DISTANCE_METRICS = ("eucos", "euclidean", "cosine")
KNN_GALLERY_DTYPES = ("float32", "float64")
OVR_IMBALANCE_POLICIES = ("class_balanced", "uniform_k_minus_1", "none")


def shape(value, template, path):
    if isinstance(template, dict):
        if not isinstance(value, dict) or value.keys() != template.keys():
            raise ValueError(f"{path}: expected fields {', '.join(template)}")
        for key, entry in template.items():
            shape(value[key], entry, f"{path}.{key}")
    elif isinstance(template, list):
        if path.endswith(".sensitivity_ks"):
            if (not isinstance(value, list) or any(type(x) is not int or x <= 0 for x in value)):
                raise ValueError(f"{path}: expected a list of positive integers")
        elif value != template or not isinstance(value, list) or any(type(x) is not int for x in value):
            raise ValueError(f"{path}: expected {template}")
    elif template is None:
        if value is not None and type(value) is not int:
            raise ValueError(f"{path}: expected integer or null")
    elif type(template) is float:
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (value == 0 and template != 0):
            minimum = "nonnegative" if template == 0 else "positive"
            raise ValueError(f"{path}: expected a finite {minimum} number")
    elif type(template) is int:
        if type(value) is not int or value <= 0:
            raise ValueError(f"{path}: expected a positive integer")
    elif type(value) is not type(template):
        raise ValueError(f"{path}: expected {type(template).__name__}")


def load_config(path=DEFAULT_CONFIG):
    template = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    config = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    # These fields admit positive real numbers, including integral JSON values.
    template["methods"]["energy"]["temperature"] = 1.0
    template["methods"]["gmm"]["min_membership"] = 5.0
    template["methods"]["mahalanobis"]["jitter"] = 0.0
    template["methods"]["openmax"]["eucos_weight"] = 0.005
    template["secondary_ovr"]["learning_rate"] = 0.05
    template["secondary_ovr"]["weight_decay"] = 0.0001
    shape(config, template, "osr")
    transform = config["feature_transform"]
    if (config["schema"] != 1 or config["seed"] != 42 or config["fitting_precision"] != "float64"
            or transform["representation"] != "native_pooled"
            or transform["pca_dimension"] not in [None, *transform["pca_candidates"]]):
        raise ValueError("Unsupported schema, seed, precision or feature transform")
    if (config["calibration"]["known_acceptance_target"] != 0.95
            or config["methods"]["gmm"]["init_params"] not in {"kmeans", "k-means++", "random", "random_from_data"}
            or config["methods"]["gmm"]["min_weight"] >= 1):
        raise ValueError("Invalid reference calibration target or GMM initialization/support settings")
    openmax = config["methods"]["openmax"]
    if openmax["distance_metric"] not in OPENMAX_DISTANCE_METRICS or openmax["tail_size"] < 2:
        raise ValueError("Invalid OpenMax distance_metric or tail_size (must be >= 2)")
    knn = config["methods"]["knn"]
    if knn["gallery_dtype"] not in KNN_GALLERY_DTYPES:
        raise ValueError("Invalid kNN gallery_dtype (expected float32 or float64)")
    ovr = config["secondary_ovr"]
    if ovr["imbalance_policy"] not in OVR_IMBALANCE_POLICIES:
        raise ValueError("Invalid secondary_ovr imbalance_policy")
    if tuple(config["methods"].keys()) != METHODS:
        raise ValueError("OSR methods configuration does not match canonical S01-S11 METHODS order")
    return config
