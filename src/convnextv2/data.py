"""Aspect-preserving input adaptation over the canonical paired cohort."""

from collections import Counter, defaultdict
from itertools import groupby
import math
import random

import numpy as np
from PIL import Image, ImageOps
import torch
import pyarrow.parquet as pq
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF

from ablation import fit, letterbox
from experiments.dataloader import resolve_prefetch_factor, worker_loader_kwargs
from standard_vit.repro import make_worker_init_fn, seed
from storage import reconstruct_native_mask, unpack_mask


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


MASK_COLUMNS = (
    "instance_id", "mask_packed", "mask_height", "mask_width", "mask_bit_order",
    "mask_encoding_version", "mask_packed_sha256", "foreground_pixel_count",
    "crop_x0", "crop_y0", "crop_w", "crop_h", "pad_left", "pad_top", "orig_width", "orig_height",
)
MASK_BATCH_ROWS = 32
MASK_CACHE_BYTES = 32 * 1024 ** 2


def oriented_size(path, condition):
    with Image.open(path) as image:
        orientation = image.getexif().get(274, 1)
        if orientation not in range(1, 9):
            raise ValueError("Image has an invalid EXIF orientation")
        if condition == "foreground" and orientation != 1:
            raise ValueError("Stored foreground PNG has an unexpected EXIF orientation")
        return image.size[::-1] if orientation in (5, 6, 7, 8) else image.size


class PackedMaskIndex:
    """Index row locations, then read packed masks with worker-local Parquet handles."""

    def __init__(self, manifest, rows, *, columns=MASK_COLUMNS,
                 optional_columns=("storage_layout", "stored_height", "stored_width", "canvas_size")):
        self.manifest = manifest
        selected = {row.instance_id for row in rows}
        self.locations = {}
        self.file = self.cached_table = self.cached_group = None
        with pq.ParquetFile(manifest) as table:
            names = set(table.schema_arrow.names)
            self.columns = (*columns, *(key for key in optional_columns if key in names))
            self.missing_columns = sorted(set(columns) - names)
            if self.missing_columns:
                return
            for group in range(table.num_row_groups):
                ids = table.read_row_group(group, columns=["instance_id"]).column("instance_id").to_pylist()
                for offset, iid in enumerate(ids):
                    if iid in selected:
                        if iid in self.locations:
                            raise ValueError(f"Duplicate packed mask record for {iid}")
                        self.locations[iid] = (group, offset)

    def __getstate__(self):
        return dict(self.__dict__, file=None, cached_table=None, cached_group=None)

    def close(self):
        if self.file is not None:
            self.file.close()
        self.file = self.cached_table = self.cached_group = None

    def get(self, instance_id):
        location = self.locations.get(instance_id)
        if location is None:
            return None
        if self.file is None:
            self.file = pq.ParquetFile(self.manifest)
        group, offset = location
        if group != self.cached_group:
            self.cached_group, self.cached_table = None, None
            meta = self.file.metadata.row_group(group)
            projected_bytes = sum(
                meta.column(i).total_uncompressed_size for i in range(meta.num_columns)
                if meta.column(i).path_in_schema in self.columns
            )
            if projected_bytes <= MASK_CACHE_BYTES:
                table = self.file.read_row_group(group, columns=list(self.columns))
                if table.nbytes <= MASK_CACHE_BYTES:
                    self.cached_group, self.cached_table = group, table
                return table.slice(offset, 1).to_pylist()[0]
        if self.cached_group == group:
            return self.cached_table.slice(offset, 1).to_pylist()[0]
        for batch in self.file.iter_batches(
            row_groups=[group], columns=list(self.columns), batch_size=MASK_BATCH_ROWS,
        ):
            if offset < batch.num_rows:
                return batch.slice(offset, 1).to_pylist()[0]
            offset -= batch.num_rows
        raise ValueError(f"Missing indexed Parquet row for {instance_id}")

    def audit(self, rows):
        """Verify selected records sequentially and report affected source/instance IDs."""
        by_id = {row.instance_id: row for row in rows}
        errors = []
        groups = defaultdict(dict)
        for iid, (group, offset) in self.locations.items():
            groups[group][offset] = iid

        def failure(iid, reason):
            row = by_id[iid]
            errors.append({"instance_id": iid, "source_image_id": row.source_id, "reason": str(reason)})

        for iid in by_id.keys() - self.locations.keys():
            failure(iid, f"Missing mask columns {self.missing_columns}" if self.missing_columns
                    else "Missing packed mask record")
        with pq.ParquetFile(self.manifest) as table:
            for group, positions in groups.items():
                offset = 0
                for batch in table.iter_batches(
                    row_groups=[group], columns=list(self.columns), batch_size=MASK_BATCH_ROWS,
                ):
                    for local in range(batch.num_rows):
                        iid = positions.get(offset + local)
                        if iid is None:
                            continue
                        row = by_id[iid]
                        try:
                            record = batch.slice(local, 1).to_pylist()[0]
                            mask = unpack_record(record)
                            original = oriented_size(row.original, "original")
                            foreground = oriented_size(row.foreground, "foreground")
                            map_native_mask(record, mask, "original", original)
                            map_native_mask(record, mask, "foreground", foreground)
                        except (ValueError, OSError, TypeError) as error:
                            failure(iid, error)
                    offset += batch.num_rows
        return {"checked_instances": len(rows), "invalid_instances": len(errors),
                "errors": sorted(errors, key=lambda error: error["instance_id"])}


def unpack_record(record):
    if record["mask_packed"] is None or not record["mask_packed_sha256"] or not record["foreground_pixel_count"]:
        raise ValueError("Missing packed mask, SHA-256 or positive foreground pixel count")
    return unpack_mask(
        record["mask_packed"], record["mask_height"], record["mask_width"],
        bit_order=record["mask_bit_order"], encoding_version=record["mask_encoding_version"],
        expected_sha256=record["mask_packed_sha256"], expected_fg_count=record["foreground_pixel_count"],
    )


def map_native_mask(record, mask, condition, size):
    layout = record.get("storage_layout")
    if layout == "native_tight_rect_v1":
        if any(record.get(key) is not None for key in ("canvas_size", "pad_top", "pad_bottom", "pad_left", "pad_right")):
            raise ValueError("native_tight_rect_v1 record must have null square padding fields")
        if "stored_height" in record and record["stored_height"] != record["crop_h"]:
            raise ValueError("Stored tight rectangle height differs from crop_h")
        if "stored_width" in record and record["stored_width"] != record["crop_w"]:
            raise ValueError("Stored tight rectangle width differs from crop_w")
    elif layout is not None:
        raise ValueError(f"Unsupported storage_layout: {layout!r}")

    pad_top = record.get("pad_top")
    pad_left = record.get("pad_left")
    if (pad_top is None) != (pad_left is None):
        raise ValueError("Incomplete padding geometry")

    if condition == "original":
        if size != (record["orig_width"], record["orig_height"]):
            raise ValueError("Stored source dimensions differ from EXIF-transposed image dimensions")
        if pad_top is None and pad_left is None:
            orig_w, orig_h = size
            x0, y0 = int(record["crop_x0"]), int(record["crop_y0"])
            cw, ch = int(record["crop_w"]), int(record["crop_h"])
            if cw < 1 or ch < 1 or x0 < 0 or y0 < 0 or x0 + cw > orig_w or y0 + ch > orig_h:
                raise ValueError("Native crop bounds exceed source dimensions")
            if mask.shape != (ch, cw):
                raise ValueError("Stored native mask geometry does not match crop dimensions")
            native = np.zeros((orig_h, orig_w), dtype=bool)
            native[y0:y0 + ch, x0:x0 + cw] = mask
            return native
        return reconstruct_native_mask(
            mask, size[1], size[0], record["crop_y0"], record["crop_x0"],
            record["crop_h"], record["crop_w"], pad_top, pad_left,
        )
    if mask.shape != size[::-1]:
        raise ValueError("Stored foreground mask geometry does not match foreground image")
    if (layout == "native_tight_rect_v1" or (pad_top is None and pad_left is None)) and mask.shape != (
        int(record["crop_h"]), int(record["crop_w"])
    ):
        raise ValueError("Stored foreground mask geometry does not match tight rectangle crop")
    return mask


def native_diagnostic_mask(record, condition, size):
    if record is None or record["mask_packed"] is None:
        return None
    return map_native_mask(record, unpack_record(record), condition, size)


class BucketDataset(Dataset):
    def __init__(self, samples, partitions, condition, settings, *, training=False, masks=None, images=None,
                 seed_run="", require_masks=False):
        self.rows = [row for row in samples if row.partition in partitions]
        self.condition = condition
        self.settings = settings
        self.training = training
        self.seed_run = seed_run
        self.masks = masks
        self.require_masks = require_masks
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
                    cache[path] = bucket_for(oriented_size(path, condition), buckets)
            self.shapes.append(cache[path])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        height, width = self.shapes[index]
        target = width, height
        with Image.open(self.paths[index]) as image:
            if self.masks is not None and self.condition == "foreground" and image.getexif().get(274, 1) != 1:
                raise ValueError(f"Unexpected EXIF orientation for foreground instance {row.instance_id}")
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
            try:
                mask = native_diagnostic_mask(self.masks.get(row.instance_id), self.condition, image.size)
                if mask is None and self.require_masks:
                    raise ValueError("Missing required packed target-instance mask")
            except (ValueError, OSError, TypeError) as error:
                raise ValueError(f"Mask for {row.instance_id} (source {row.source_id}): {error}") from error
            sample["has_segment"] = mask is not None
            aligned = (aligned_mask(mask, image.size, target, flip=flip) if mask is not None
                       else torch.zeros((height, width), dtype=torch.bool))
            sample["foreground_mask"] = aligned[None] & sample["valid"]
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
    if hasattr(dataset, "batch_sampler"):
        return dataset.batch_sampler(micro)
    buckets = defaultdict(list)
    for index, shape in enumerate(dataset.shapes):
        buckets[shape].append(index)
    return [indices[i:i + micro] for indices in buckets.values() for i in range(0, len(indices), micro)]


def loader(dataset, batches, runtime, device):
    opts = worker_loader_kwargs(
        runtime["workers"],
        pin_memory=runtime["pin_memory"],
        device_type=device.type,
        prefetch_factor=resolve_prefetch_factor(runtime),
        persistent_workers=runtime.get("persistent_workers"),
    )
    return DataLoader(
        dataset, batch_sampler=batches,
        worker_init_fn=make_worker_init_fn(dataset.seed_run, dataset.epoch),
        generator=torch.Generator().manual_seed(seed("convnextv2_loader", run=dataset.seed_run, epoch=dataset.epoch)),
        **opts,
    )
