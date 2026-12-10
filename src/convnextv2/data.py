"""Aspect-preserving input adaptation over the canonical paired cohort."""

from collections import Counter, defaultdict
from itertools import groupby
import math
import random

import numpy as np
from PIL import Image, ImageOps
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF

from ablation import fit, letterbox
from standard_vit.repro import seed
from storage import unpack_mask


def bucket_for(size, buckets):
    width, height = size
    ratio = math.log(width / height)
    return min(buckets, key=lambda shape: abs(ratio - math.log(shape[1] / shape[0])))


def aligned_mask(mask, size, target, *, flip=False):
    width, height = fit(size, target)
    left, top = (target[0] - width) // 2, (target[1] - height) // 2
    canvas = np.zeros(target[::-1], dtype=bool)
    resized = Image.fromarray(mask).resize((width, height), Image.Resampling.NEAREST)
    canvas[top:top + height, left:left + width] = np.asarray(resized)
    return torch.from_numpy(canvas[:, ::-1].copy() if flip else canvas)


def diagnostic_masks(manifest, rows):
    selected = {row.instance_id for row in rows}
    columns = (
        "instance_id", "mask_packed", "mask_height", "mask_width", "mask_bit_order",
        "mask_encoding_version", "mask_packed_sha256", "foreground_pixel_count",
        "crop_x0", "crop_y0", "crop_w", "crop_h", "pad_left", "pad_top",
        "orig_width", "orig_height",
    )
    records = {}
    with pq.ParquetFile(manifest) as table:
        if not set(columns) <= set(table.schema_arrow.names):
            return records
        for batch in table.iter_batches(columns=columns, batch_size=512):
            use = [i for i, iid in enumerate(batch.column("instance_id").to_pylist()) if iid in selected]
            if use:
                for record in batch.take(use).to_pylist():
                    if record["mask_packed"] is not None:
                        records[record["instance_id"]] = record
    return records


def native_diagnostic_mask(record, condition, size):
    if record is None:
        return None
    mask = unpack_mask(
        record["mask_packed"], record["mask_height"], record["mask_width"],
        bit_order=record["mask_bit_order"], encoding_version=record["mask_encoding_version"],
        expected_sha256=record["mask_packed_sha256"], expected_fg_count=record["foreground_pixel_count"],
    )
    if condition == "original":
        w, h = record["crop_w"], record["crop_h"]
        x, y = record["crop_x0"], record["crop_y0"]
        left, top = record["pad_left"], record["pad_top"]
        if size != (record["orig_width"], record["orig_height"]) or not (
            0 <= x < x + w <= size[0] and 0 <= y < y + h <= size[1]
            and 0 <= left < left + w <= mask.shape[1] and 0 <= top < top + h <= mask.shape[0]
        ):
            raise ValueError("Stored foreground mask geometry does not match source image")
        source = np.zeros(size[::-1], dtype=bool)
        source[y:y + h, x:x + w] = mask[top:top + h, left:left + w]
        return source
    if mask.shape != size[::-1]:
        raise ValueError("Stored foreground mask geometry does not match foreground image")
    return mask


class BucketDataset(Dataset):
    def __init__(self, samples, partitions, condition, settings, *, training=False, masks=None, images=None,
                 seed_run=""):
        self.rows = [row for row in samples if row.partition in partitions]
        self.condition = condition
        self.settings = settings
        self.training = training
        self.seed_run = seed_run
        self.masks = masks
        self.epoch = 0
        self.paths = [getattr(row, condition) if images is None else images[row.instance_id] for row in self.rows]
        self.shapes = []
        cache = {}
        buckets = tuple(map(tuple, settings["buckets"]))
        for path in self.paths:
            if path not in cache:
                if len(buckets) == 1:
                    cache[path] = buckets[0]
                else:
                    with Image.open(path) as image:
                        size = image.size[::-1] if image.getexif().get(274) in (5, 6, 7, 8) else image.size
                    cache[path] = bucket_for(size, buckets)
            self.shapes.append(cache[path])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        height, width = self.shapes[index]
        target = width, height
        with Image.open(self.paths[index]) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
        flip = self.training and random.Random(seed(
            "convnextv2_flip", source=row.source_id, instance=row.instance_id,
            run=self.seed_run, epoch=self.epoch, stream="augmentation"
        )).random() < self.settings["flip_probability"]
        resampling = Image.Resampling[self.settings["resampling"].upper()]
        rgb = letterbox(np.asarray(image), target, resample=resampling)
        image_tensor = TF.to_tensor(rgb[:, ::-1].copy() if flip else rgb)
        inside_width, inside_height = fit(image.size, target)
        left, top = (width - inside_width) // 2, (height - inside_height) // 2
        valid = torch.zeros((1, height, width), dtype=torch.bool)
        valid[:, top:top + inside_height, left:left + inside_width] = True
        sample = {
            "image": TF.normalize(image_tensor, self.settings["mean"], self.settings["std"]),
            "valid": valid.flip(-1) if flip else valid,
            "instance_id": row.instance_id, "source_image_id": row.source_id, "source_split": row.source_split,
            "box_idx": row.box_idx, "wnid": row.wnid, "partition": row.partition,
            "condition": self.condition, "difficulty": row.difficulty, "label": row.label,
        }
        if self.masks is not None:
            mask = native_diagnostic_mask(self.masks.get(row.instance_id), self.condition, image.size)
            sample["has_segment"] = mask is not None
            sample["segment"] = (aligned_mask(mask, image.size, target, flip=flip) if mask is not None
                                 else torch.zeros((height, width), dtype=torch.bool))
        return sample

    def summary(self):
        return {
            "samples": len(self.rows),
            "sources": len({row.source_id for row in self.rows}),
            "class_counts": dict(Counter(row.wnid for row in self.rows)),
            "buckets": {f"{h}x{w}": n for (h, w), n in Counter(self.shapes).items()},
        }


def epoch_groups(dataset, runtime, epoch, generator):
    micro = runtime["micro_batch_size"]
    effective = micro * runtime["accumulation"]
    generator.manual_seed(seed("convnextv2_order", run=dataset.seed_run, epoch=epoch, stream="shuffle"))
    order = torch.randperm(len(dataset), generator=generator).tolist()
    groups = []
    for start in range(0, len(order) - effective + 1, effective):
        group = sorted(order[start:start + effective], key=dataset.shapes.__getitem__)
        groups.append([indices[i:i + micro]
                       for _, same_shape in groupby(group, dataset.shapes.__getitem__)
                       for indices in [list(same_shape)]
                       for i in range(0, len(indices), micro)])
    if not groups:
        raise ValueError("Known training sample count is below the effective batch size")
    return groups


def evaluation_batches(dataset, micro):
    buckets = defaultdict(list)
    for index, shape in enumerate(dataset.shapes):
        buckets[shape].append(index)
    return [indices[i:i + micro] for indices in buckets.values() for i in range(0, len(indices), micro)]


def loader(dataset, batches, runtime, device):
    return DataLoader(
        dataset, batch_sampler=batches, num_workers=runtime["workers"],
        pin_memory=runtime["pin_memory"] and device.type == "cuda",
        generator=torch.Generator().manual_seed(seed("convnextv2_loader", run=dataset.seed_run, epoch=dataset.epoch)),
    )
