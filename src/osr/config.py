"""Configuration validation without importing numerical dependencies."""

import json
import math
from pathlib import Path


DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs/osr.json"
METHODS = ("mls", "energy", "gaussian", "mahalanobis", "gmm", "costarr", "euclidean", "cosine")


def shape(value, template, path):
    if isinstance(template, dict):
        if not isinstance(value, dict) or value.keys() != template.keys():
            raise ValueError(f"{path}: expected fields {', '.join(template)}")
        for key, entry in template.items():
            shape(value[key], entry, f"{path}.{key}")
    elif isinstance(template, list):
        if value != template or not isinstance(value, list) or any(type(x) is not int for x in value):
            raise ValueError(f"{path}: expected {template}")
    elif template is None:
        if value is not None and type(value) is not int:
            raise ValueError(f"{path}: expected integer or null")
    elif type(template) is float:
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{path}: expected a finite positive number")
    elif type(template) is int:
        if type(value) is not int or value <= 0:
            raise ValueError(f"{path}: expected a positive integer")
    elif type(value) is not type(template):
        raise ValueError(f"{path}: expected {type(template).__name__}")


def load_config(path=DEFAULT_CONFIG):
    template = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    config = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    # These two fields admit positive real numbers, including integral JSON values.
    template["methods"]["energy"]["temperature"] = 1.0
    template["methods"]["mahalanobis"]["jitter"] = 1.0
    jitter = config.get("methods", {}).get("mahalanobis", {}).get("jitter") if isinstance(config, dict) else None
    if type(jitter) not in (int, float) or not math.isfinite(jitter) or jitter < 0:
        raise ValueError("Mahalanobis jitter must be finite and nonnegative")
    checked = {**config, "methods": {**config["methods"],
               "mahalanobis": {**config["methods"]["mahalanobis"], "jitter": 1.0}}}
    shape(checked, template, "osr")
    transform = config["feature_transform"]
    if (config["schema"] != 1 or config["seed"] != 42 or config["fitting_precision"] != "float64"
            or transform["representation"] != "native_pooled"
            or transform["pca_dimension"] not in [None, *transform["pca_candidates"]]):
        raise ValueError("Unsupported schema, seed, precision or feature transform")
    if (config["calibration"]["known_acceptance_target"] != 0.95
            or config["methods"]["gmm"]["init_params"] not in {"kmeans", "k-means++", "random", "random_from_data"}
            or config["methods"]["gmm"]["min_weight"] >= 1):
        raise ValueError("Invalid reference calibration target or GMM initialization/support settings")
    return config
