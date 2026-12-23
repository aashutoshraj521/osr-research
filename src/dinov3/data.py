"""Paired cohort integration, seeded multi-crop augmentation, and iBOT masks."""

import hashlib
import math
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import v2
from torchvision.transforms.v2 import functional as TF

from standard_vit.data import (
    ClassSplit, active_membership, annotation_audit, exposure_summary, paired_samples, verify_paired_images,
)
from standard_vit.repro import digest, make_worker_init_fn, seed
from storage import decode, unpack_mask

from .config import read_json


def read_study(path, *, include_training_geometry=True, verified=None):
    path = Path(path).resolve()
    spec = read_json(path)
    if verified is not None or isinstance(spec, dict) and "production_config" in spec:
        from standard_vit.study import dataset_report, load_cohort

        cohort, report = verified or (load_cohort(path, paired_options=True), None)
        report = report or dataset_report(cohort)
        if not report["verified"]:
            raise ValueError("Resolve the canonical cohort's training exposure or repeated-source label conflicts")
        exposure = {**report["exposures"], "verified_image_paths": report["checked_images"],
                    "multi_label_sources": len(report["annotations"]["multi_label_annotations"]),
                    "multi_label_selected_sources": 0}
        if include_training_geometry:
            exposure["training_geometry"] = training_geometry(cohort.manifest, cohort.samples)
        return cohort.samples, cohort.classes, cohort.manifest, cohort.identity, exposure
    fields = {"bbox_root", "foreground_root", "class_split", "cohort", "sampling", "selection_condition"}
    if not isinstance(spec, dict) or spec.keys() != fields:
        raise ValueError(f"Dataset specification needs fields {sorted(fields)}")
    if spec["sampling"] != "matched_instance_exposures":
        raise ValueError("Supply a reviewed cohort with a matched instance exposure list")
    if spec["selection_condition"] not in {"original", "foreground"}:
        raise ValueError("Specify one shared, approved validation selection condition")
    bbox, foreground, split, cohort = (path.parent / spec[key] for key in
                                      ("bbox_root", "foreground_root", "class_split", "cohort"))
    manifest = foreground / "annotations" / "metadata.parquet"
    lists = [foreground / "splits" / f"{name}.csv" for name in ("train", "validation")]
    identity = {name: digest(file) for name, file in
                zip(("class_split", "cohort", "foreground_manifest", "train_membership", "validation_membership"),
                    (split, cohort, manifest, *lists), strict=True)}
    classes = ClassSplit.from_json(split)
    samples = paired_samples(manifest, cohort, classes, bbox, foreground, active=active_membership(foreground))
    audit = annotation_audit(samples, classes, known_only=True)
    exposed = audit["annotated_unknown_training_exposure"]
    if exposed:
        raise ValueError(f"{len(exposed)} training sources contain annotated non-known classes. "
                         "Resolve these sources in the shared cohort before either condition can train.")
    identity["selection_condition"] = spec["selection_condition"]
    identity["sampling"] = spec["sampling"]
    exposure = exposure_summary(samples)
    exposure["verified_image_paths"] = verify_paired_images(samples)
    exposure["multi_label_sources"] = len(audit["multi_label_annotations"])
    exposure["multi_label_selected_sources"] = len(audit["conflicting_cohort_labels"])
    if include_training_geometry:
        exposure["training_geometry"] = training_geometry(manifest, samples)
    return samples, classes, manifest, identity, exposure


def training_geometry(manifest, samples):
    """Summarize native mask scale before any model-specific crops."""
    ids = {row.instance_id for row in samples if row.partition == "known_train"}
    fractions = []
    base_columns = ["instance_id", "orig_height", "orig_width", "foreground_pixel_count"]
    optional_columns = ["canvas_size", "crop_h", "crop_w", "storage_layout"]
    with pq.ParquetFile(manifest) as parquet:
        available = set(parquet.schema_arrow.names)
        columns = [*base_columns, *(name for name in optional_columns if name in available)]
        selected_ids = pa.array(sorted(ids), type=parquet.schema_arrow.field("instance_id").type)
        for batch in parquet.iter_batches(columns=columns):
            selected = batch.filter(pc.is_in(batch.column("instance_id"), value_set=selected_ids))
            for row in selected.to_pylist():
                count = row["foreground_pixel_count"]
                orig_area = row["orig_height"] * row["orig_width"]
                if orig_area <= 0:
                    raise ValueError(f"Invalid source dimensions in training geometry for {row['instance_id']}")
                canvas_size = row.get("canvas_size")
                if canvas_size is not None:
                    if row.get("storage_layout") == "native_tight_rect_v1":
                        raise ValueError(f"Unexpected canvas_size for native_tight_rect_v1 row {row['instance_id']}")
                    if canvas_size <= 0:
                        raise ValueError(f"Invalid canvas_size in training geometry for {row['instance_id']}")
                    fg_area = canvas_size ** 2
                else:
                    crop_h, crop_w = row.get("crop_h"), row.get("crop_w")
                    if crop_h is None or crop_w is None or crop_h <= 0 or crop_w <= 0:
                        raise ValueError(f"Missing crop_h/crop_w in training geometry for {row['instance_id']}")
                    fg_area = crop_h * crop_w
                fractions.append((count / orig_area, count / fg_area))
    if len(fractions) != len(ids):
        raise ValueError("Missing training geometry in canonical metadata")
    original, foreground = np.median(fractions, axis=0).tolist()
    return {"median_mask_fraction_original": original, "median_mask_fraction_foreground": foreground}


def diagnostic_masks(manifest, rows, limit):
    if not limit:
        return {}
    selected = {row.instance_id for row in rows[:limit]}
    columns = ["instance_id", "mask_packed", "mask_height", "mask_width", "mask_bit_order",
               "mask_encoding_version", "mask_packed_sha256", "foreground_pixel_count"]
    records = {}
    with pq.ParquetFile(manifest) as parquet:
        for batch in parquet.iter_batches(columns=columns, batch_size=512):
            indices = [i for i, value in enumerate(batch.column("instance_id").to_pylist())
                       if value in selected]
            for row in batch.take(indices).to_pylist() if indices else ():
                if row["mask_encoding_version"] == "packbits_v1" and row["mask_packed"] is not None:
                    records[row["instance_id"]] = row
    return records


class MultiCrop:
    def __init__(self, crops, *, anchor_size=None, nearly_empty=0.01):
        self.crops = crops
        self.anchor_size = anchor_size
        self.nearly_empty = nearly_empty
        self.color = v2.Compose([
            v2.RandomApply([v2.ColorJitter(*crops["jitter_strength"])], p=crops["jitter_probability"]),
            v2.RandomGrayscale(p=crops["grayscale_probability"]),
        ])
        self.blur = v2.GaussianBlur(9, sigma=tuple(crops["blur_sigma"]))
        self.solarize = v2.RandomSolarize(crops["solarize_threshold"], p=crops["solarize_probability"])
        self.normalize = v2.Compose([
            v2.ToImage(), v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=crops["mean"], std=crops["std"]),
        ])

    def __call__(self, image, mask, seed_value):
        global_views, local_views, anchor_views = [], [], []
        diagnostic = [0, 0, 0, 0]
        # Scope torchvision's CPU RNG per sample without touching the CUDA RNG.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed_value)
            for kind, output in (("global", global_views), ("local", local_views)):
                size = self.crops[f"{kind}_size"]
                scale = self.crops[f"{kind}_scale"]
                anchor = self.anchor_size if kind == "global" else None
                for index in range(self.crops[f"{kind}_count"]):
                    top, left, height, width = v2.RandomResizedCrop.get_params(image, scale, (0.75, 4 / 3))
                    flip = torch.rand(()).item() < self.crops["flip_probability"]
                    base_size = max(size, anchor or size)
                    crop = TF.resized_crop(image, top, left, height, width, [base_size, base_size],
                                           InterpolationMode.BICUBIC)
                    if flip:
                        crop = TF.horizontal_flip(crop)
                    if anchor is not None:
                        anchor_views.append(self.normalize(TF.resize(crop, [anchor, anchor],
                                                                     InterpolationMode.BICUBIC)))
                    if base_size != size:
                        crop = TF.resize(crop, [size, size], InterpolationMode.BICUBIC)
                    crop = self.color(crop)
                    probability = (self.crops["global_blur_probability"][index % 2] if kind == "global"
                                   else self.crops["local_blur_probability"])
                    if torch.rand(()).item() < probability:
                        crop = self.blur(crop)
                    if kind == "global" and index % 2:
                        crop = self.solarize(crop)
                    output.append(self.normalize(crop))
                    if mask is not None and kind == "local":
                        fraction = float(mask[top:top + height, left:left + width].mean())
                        diagnostic[0] += 1
                        diagnostic[1] += fraction == 0
                        diagnostic[2] += fraction <= self.nearly_empty
                        diagnostic[3] += fraction
        return {
            "global": torch.stack(global_views),
            "local": torch.stack(local_views) if local_views else torch.empty(0, 3, size, size),
            "anchor": torch.stack(anchor_views) if anchor_views else torch.empty(0),
            "foreground_diagnostic": torch.tensor(diagnostic),
        }


class SSLDataset(Dataset):
    def __init__(self, samples, condition, transform, *, run_seed, masks=None):
        self.rows = [sample for sample in samples if sample.partition == "known_train"]
        self.condition = condition
        self.transform = transform
        self.run_seed = str(run_seed)
        self.masks = masks or {}
        self.epoch = 0

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        content = getattr(row, self.condition).read_bytes()
        expected = row.source_digest if self.condition == "original" else row.foreground_digest
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"Image changed for training instance {row.instance_id}")
        rgb, _, _, _ = decode(content)
        record = self.masks.get(row.instance_id)
        mask = None
        if record is not None:
            mask = unpack_mask(record["mask_packed"], record["mask_height"], record["mask_width"],
                               bit_order=record["mask_bit_order"], expected_sha256=record["mask_packed_sha256"],
                               expected_fg_count=record["foreground_pixel_count"])
            if mask.shape != rgb.shape[:2]:
                raise ValueError(f"Diagnostic mask is misaligned for {row.instance_id}")
        augmentation_seed = seed("dinov3_multicrop", source=row.source_id, instance=row.instance_id,
                                 run=self.run_seed, epoch=self.epoch, stream="augmentation")
        return self.transform(Image.fromarray(rgb), mask, augmentation_seed)


def block_mask(grid, count, rng):
    rows, cols = grid
    mask = np.zeros(grid, dtype=bool)
    remaining = count
    while remaining:
        for _ in range(10):
            area = rng.uniform(4, remaining)
            aspect = math.exp(rng.uniform(math.log(0.3), -math.log(0.3)))
            height, width = round(math.sqrt(area * aspect)), round(math.sqrt(area / aspect))
            if not (0 < height < rows and 0 < width < cols):
                continue
            row, col = rng.randrange(rows - height + 1), rng.randrange(cols - width + 1)
            rectangle = mask[row:row + height, col:col + width]
            added = rectangle.size - int(rectangle.sum())
            if 0 < added <= remaining:
                rectangle[:] = True
                remaining -= added
                break
        else:
            break
    if remaining:
        flat = mask.reshape(-1)
        flat[rng.sample(np.flatnonzero(~flat).tolist(), remaining)] = True
    return mask.reshape(-1)


def make_masks(n_views, grid, probability, ratios, seed_value):
    rng = random.Random(seed_value)
    n_masked = int(n_views * probability)
    patches = math.prod(grid)
    assignments = list(range(n_views))
    rng.shuffle(assignments)
    masks = np.zeros((n_views, patches), dtype=bool)
    for index, row in enumerate(assignments[:n_masked], 1):
        max_ratio = ratios[0] + (ratios[1] - ratios[0]) * index / n_masked
        masks[row] = block_mask(grid, int(patches * max_ratio), rng)
    return torch.from_numpy(masks)


def loader(dataset, runtime, device, **options):
    workers = runtime["workers"]
    run_id = str(getattr(dataset, "run_seed", getattr(dataset, "seed_run", "dinov3")))
    epoch = getattr(dataset, "epoch", None)
    generator = torch.Generator().manual_seed(seed("dinov3_loader", run=run_id, epoch=epoch, stream="loader"))
    return DataLoader(dataset, num_workers=workers, pin_memory=runtime["pin_memory"] and device.type == "cuda",
                      multiprocessing_context="spawn" if workers else None,
                      worker_init_fn=make_worker_init_fn(run_id, epoch), generator=generator, **options)
