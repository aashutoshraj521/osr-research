"""Canonical matched rows adapted to the approved dynamic ResNet-50 conditions."""

from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset
from pyarrow.parquet import ParquetFile

from convnextv2.data import MASK_COLUMNS, PackedMaskIndex, unpack_record
from experiments.bucketing import assign_buckets
from experiments.conditions import normalize_uint8_to_chw_float32
from experiments.diagnostics import PreprocessMode, apply_diagnostic_mode
from experiments.dynamic import Augmentation, augmentation, render
from experiments.sampler import BucketBatchSampler


GEOMETRY = ("instance_id", "orig_height", "orig_width", "crop_h", "crop_w", "crop_y0", "crop_x0",
            "foreground_pixel_count")
OPTIONAL_GEOMETRY = ("storage_layout", "stored_height", "stored_width", "mask_height", "mask_width")
NATIVE_MASK_COLUMNS = tuple(k for k in MASK_COLUMNS if not k.startswith("pad_"))
LEGACY = ("canvas_size", "pad_left", "pad_right", "pad_top", "pad_bottom")
EVAL = {"original": "E2", "foreground": "E4"}


def read_geometry(manifest, rows):
    ids = {row.instance_id for row in rows}
    result = {}
    with ParquetFile(manifest) as source:
        available = set(source.schema_arrow.names)
        columns = [*GEOMETRY, *(k for k in OPTIONAL_GEOMETRY if k in available)]
        for batch in source.iter_batches(columns=columns):
            for row in batch.to_pylist():
                iid = row["instance_id"]
                if iid not in ids:
                    continue
                vals = tuple(row[k] for k in GEOMETRY[1:])
                if any(v is None for v in vals):
                    raise ValueError(f"Invalid canonical crop geometry for {iid}")
                h, w, ch, cw, y, x, area = vals
                if (iid in result or min(h, w, ch, cw, area) <= 0 or min(y, x) < 0
                        or y + ch > h or x + cw > w or area > ch * cw):
                    raise ValueError(f"Invalid canonical crop geometry for {iid}")
                if row.get("storage_layout") == "native_tight_rect_v1":
                    if "stored_height" in row and "stored_width" in row and (
                        row["stored_height"], row["stored_width"]
                    ) != (ch, cw):
                        raise ValueError(f"Invalid stored tight rectangle dimensions for {iid}")
                    if "mask_height" in row and "mask_width" in row and (
                        row["mask_height"], row["mask_width"]
                    ) != (ch, cw):
                        raise ValueError(f"Invalid native mask dimensions for {iid}")
                result[iid] = row
    if result.keys() != ids:
        raise ValueError("Missing canonical crop geometry for selected instances")
    return result


def fit_rows(samples, geometry):
    sources, objects = {}, []
    for sample in samples:
        if sample.partition != "known_train":
            continue
        row = geometry[sample.instance_id]
        shared = dict(source_image_id=sample.source_id, wnid=sample.wnid, split=sample.source_split,
                      partition=sample.partition)
        source = dict(shared, height=row["orig_height"], width=row["orig_width"])
        if sources.setdefault(sample.source_id, source) != source:
            raise ValueError(f"Conflicting approved source geometry for {sample.source_id}")
        objects.append(dict(shared, instance_id=sample.instance_id, height=row["crop_h"], width=row["crop_w"],
                            foreground_area=row["foreground_pixel_count"]))
    return list(sources.values()), objects


def _rgb(path, *, foreground=False):
    with Image.open(path) as image:
        orientation = image.getexif().get(274, 1)
        if orientation not in range(1, 9) or foreground and (orientation != 1 or image.format != "PNG"):
            raise ValueError(f"Invalid image format or orientation for {path.name}")
        return np.array(ImageOps.exif_transpose(image).convert("RGB"))


class DynamicDataset(Dataset):
    def __init__(self, samples, partitions, condition, manifest, geometry, bank, *, training=False,
                 seed_run="", atlas=None, known=()):
        self.rows = [row for row in samples if row.partition in partitions]
        self.condition, self.training, self.seed_run = condition, training, seed_run
        self.epoch = 0
        self.view = condition if not training else None
        self.operation = condition if training else EVAL[condition]
        if self.operation not in {"E1", "E2", "E3", "E4", "E5"}:
            raise ValueError("Unsupported dynamic ResNet-50 condition")
        self.geometry = {row.instance_id: geometry[row.instance_id] for row in self.rows}
        self.atlas, self.known = atlas, frozenset(known)
        if training and (partitions != {"known_train"} or any(
                row.label < 0 or row.wnid not in self.known or row.source_split != "train" for row in self.rows)):
            raise ValueError("Dynamic training requires approved known-training samples")
        if self.operation == "E5" and (atlas is None or not training):
            raise ValueError("E5 class noise requires an approved training atlas")
        self.masks = None
        if self.operation in {"E3", "E4", "E5"}:
            self.masks = PackedMaskIndex(
                Path(manifest),
                self.rows,
                columns=NATIVE_MASK_COLUMNS,
                optional_columns=("storage_layout", "stored_height", "stored_width", *LEGACY),
            )
            if self.masks.missing_columns or len(self.masks.locations) != len(self.rows):
                raise ValueError("Canonical foreground manifest lacks selected packed masks")
        self.shapes = [(224, 224)] * len(self.rows)
        if self.operation != "E1" and self.rows:
            dimensions = ("orig_height", "orig_width") if self.operation == "E2" else ("crop_h", "crop_w")
            h, w = ([self.geometry[row.instance_id][key] for row in self.rows] for key in dimensions)
            self.shapes = assign_buckets(h, w, bank)["assigned_buckets"]

    def __len__(self):
        return len(self.rows)

    def render(self, index, *, natural=False):
        row = self.rows[index]
        record = self.geometry[row.instance_id]
        draw = (augmentation(row.source_id, row.instance_id, self.seed_run, self.epoch)
                if self.training else Augmentation())
        operation = "E3" if natural else self.operation
        source = _rgb(row.original) if operation in {"E1", "E2", "E3"} else None
        if source is not None and source.shape[:2] != (record["orig_height"], record["orig_width"]):
            raise ValueError(f"EXIF-oriented source dimensions differ for {row.instance_id}")
        mask = foreground = None
        if self.masks is not None:
            packed = self.masks.get(row.instance_id)
            record = {**packed, **record}
            mask = unpack_record(record)
            foreground = _rgb(row.foreground, foreground=True)
        return render(operation, self.shapes[index], source=source, foreground=foreground,
                      mask=mask, record=record, draw=draw, noise=self.atlas,
                      known_training_wnid=row.wnid if operation == "E5" else None)

    def __getitem__(self, index):
        row = self.rows[index]
        view = self.render(index)
        return {"image": torch.from_numpy(normalize_uint8_to_chw_float32(view.rgb_uint8)),
                "valid": torch.from_numpy(view.valid_content_mask[None]),
                "instance_id": row.instance_id, "source_image_id": row.source_id, "source_split": row.source_split,
                "box_idx": row.box_idx, "wnid": row.wnid, "partition": row.partition,
                "condition": self.condition, "difficulty": row.difficulty, "label": row.label}

    def batch_sampler(self, batch_size):
        return BucketBatchSampler(self.shapes, batch_size, training=self.training, epoch=self.epoch,
                                  run_id=self.seed_run)

    def summary(self):
        sources = Counter(row.source_id for row in self.rows)
        return {"samples": len(self), "sources": len(sources), "max_source_exposures": max(sources.values(), default=0),
                "class_counts": dict(Counter(row.wnid for row in self.rows)),
                "buckets": {f"{h}x{w}": n for (h, w), n in Counter(self.shapes).items()}}

    def diagnostic(self, index, mode, **options):
        if self.training or self.view != "foreground":
            raise ValueError("Use the deterministic foreground evaluation view for background diagnostics")
        mode = PreprocessMode(mode)
        row = self.rows[index]
        split_role = row.partition.split("_", 1)[1]
        if split_role not in {"validation", "test"} or mode is PreprocessMode.TRAIN_CLASS_CONDITIONED:
            raise ValueError("Diagnostics require held-out instances and a diagnostic mode")
        view = self.render(index)
        natural = (self.render(index, natural=True).rgb_uint8 if mode in {
            PreprocessMode.EVAL_ORIGINAL, PreprocessMode.EVAL_BACKGROUND_ONLY, PreprocessMode.EVAL_OCCLUDED,
        } else None)
        use_label = mode is PreprocessMode.DIAGNOSTIC_ORACLE_KNOWN_NOISE
        diagnostic_wnid = row.wnid if use_label or mode is PreprocessMode.EVAL_SWAPPED_NOISE else None
        return apply_diagnostic_mode(
            mode, view.rgb_uint8, view.mask, natural_rgb=natural, valid_content_mask=view.valid_content_mask,
            instance_id=row.instance_id, split_role=split_role, true_wnid=diagnostic_wnid,
            use_true_wnid_for_bg=use_label, noise_generator=self.atlas, crop_rule="centered_origin", **options)
