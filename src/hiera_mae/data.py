"""Known-training-only paired dataset for Hiera-Base sparse MAE pretraining.

Propagates runtime content validity masks (`valid_mask`) and optional diagnostic
foreground masks (`fg_mask`) through the exact same letterbox + flip geometry.
Foreground masks are strictly diagnostic and never enter the primary MAE loss.
"""

from __future__ import annotations

import random

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from ablation import letterbox
from standard_vit.data import Sample
from standard_vit.repro import seed

from .masking import generate_mask_unit_mask


def letterbox_with_validity(
    rgb: np.ndarray,
    size: tuple[int, int],
    *,
    resample,
    fg_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Apply aspect-preserving letterbox to RGB, returning exact runtime validity mask.

    Validity is derived strictly from image geometry (never from black RGB pixel values).
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB array, got shape {rgb.shape}")
    h, w, _ = rgb.shape
    tw, th = size
    fitted = letterbox(rgb, size, resample=resample)

    ones = np.ones((h, w), dtype=np.uint8)
    valid = letterbox(ones, size, resample=Image.Resampling.NEAREST).astype(bool)

    fg_out = None
    if fg_mask is not None:
        if fg_mask.shape != (h, w) or fg_mask.dtype != bool:
            raise ValueError("Diagnostic fg_mask must match RGB HxW and be bool")
        fg_out = letterbox(fg_mask.astype(np.uint8), size, resample=Image.Resampling.NEAREST).astype(bool) & valid

    return fitted, valid, fg_out


class HieraMAEDataset(Dataset):
    """Paired dataset for Hiera MAE Stage 1 pretraining (restricted to known_train)."""

    def __init__(
        self,
        samples: list[Sample],
        partitions: set[str],
        condition: str,
        recipe: dict,
        *,
        run: str = "",
        fg_masks_by_instance: dict[str, np.ndarray] | None = None,
        size: tuple[int, int] = (224, 224),
    ):
        if condition not in {"original", "foreground"}:
            raise ValueError(f"Unknown image condition: {condition!r}")
        if not partitions or any(p != "known_train" for p in partitions):
            raise ValueError("Hiera MAE Stage 1 pretraining is strictly restricted to known_train")
        self.rows = [sample for sample in samples if sample.partition in partitions]
        if not self.rows:
            raise ValueError("Hiera MAE known_train cohort is empty")
        if any(sample.label < 0 for sample in self.rows):
            raise ValueError("Hiera MAE Stage 1 forbids unknown/negative labels")
        self.condition = condition
        self.recipe = recipe
        self.run = run
        self.epoch = 1
        self.size = size
        self.resample = {
            "bilinear": Image.Resampling.BILINEAR,
            "bicubic": Image.Resampling.BICUBIC,
        }[recipe["resampling"]]
        self.normalize = transforms.Compose(
            (transforms.ToTensor(), transforms.Normalize(recipe["mean"], recipe["std"]))
        )
        self.flip_probability = float(recipe["flip_probability"])
        self.mask_ratio = float(recipe["mask_ratio"])
        self.num_units = (size[0] // recipe["mask_unit_pixels"]) * (size[1] // recipe["mask_unit_pixels"])
        self.fg_masks_by_instance = fg_masks_by_instance

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        sample = self.rows[index]
        path = getattr(sample, self.condition)
        try:
            with Image.open(path) as image:
                rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"), dtype=np.uint8)
        except OSError as error:
            raise OSError(f"Could not decode paired instance {sample.instance_id}: {path}") from error

        diag_fg = self.fg_masks_by_instance.get(sample.instance_id) if self.fg_masks_by_instance else None
        fitted, valid, fg_out = letterbox_with_validity(
            rgb,
            self.size,
            resample=self.resample,
            fg_mask=diag_fg,
        )

        flip_seed = seed(
            "horizontal_flip",
            source=sample.source_id,
            instance=sample.instance_id,
            run=self.run,
            epoch=self.epoch,
            stream="augmentation",
        )
        flipped = self.flip_probability > 0 and random.Random(flip_seed).random() < self.flip_probability
        if flipped:
            fitted = np.ascontiguousarray(fitted[:, ::-1])
            valid = np.ascontiguousarray(valid[:, ::-1])
            if fg_out is not None:
                fg_out = np.ascontiguousarray(fg_out[:, ::-1])

        keep_mask = generate_mask_unit_mask(
            num_units=self.num_units,
            mask_ratio=self.mask_ratio,
            source_id=sample.source_id,
            instance_id=sample.instance_id,
            run=self.run,
            epoch=self.epoch,
        )

        item = {
            "image": self.normalize(fitted),
            "valid_mask": torch.from_numpy(valid),
            "keep_mask": keep_mask,
            "instance_id": sample.instance_id,
            "source_image_id": sample.source_id,
            "wnid": sample.wnid,
            "label": sample.label,
            "partition": sample.partition,
            "condition": self.condition,
            "flipped": bool(flipped),
        }
        if fg_out is not None:
            item["fg_mask"] = torch.from_numpy(fg_out)
        return item
