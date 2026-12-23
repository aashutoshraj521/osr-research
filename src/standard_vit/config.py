"""Shared model identifiers and JSON loader retained for active ViT-SupCon and Hiera-MAE pipelines."""

import json
from pathlib import Path


VIT_MODEL = "vit_base_patch16_224"
HIERA_MODEL = "hiera_base_224"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))
