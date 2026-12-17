"""Approved matched augmentation and rendering for the five dynamic views."""

from dataclasses import dataclass, replace
import random

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
from torchvision.transforms.functional import adjust_hue

from .conditions import (
    deterministic_flip_flag, preprocess_e1, preprocess_e2, preprocess_e3, preprocess_e4,
)
from .noise import seed_v1
from .resampling import recover_tight_rectangle


@dataclass(frozen=True)
class Augmentation:
    flip: bool = False
    jitter: tuple = ()
    grayscale: bool = False


def augmentation(source_id, instance_id, run, epoch):
    rng = random.Random(seed_v1("color_augmentation", source_id, instance_id, run, epoch, "photometric"))
    operations = []
    if rng.random() < .5:
        operations = [(name, rng.uniform(center - delta, center + delta))
                      for name, center, delta in (("brightness", 1, .2), ("contrast", 1, .2),
                                                  ("saturation", 1, .2), ("hue", 0, .05))]
        rng.shuffle(operations)
    return Augmentation(deterministic_flip_flag(source_id=source_id, instance_id=instance_id,
                                               run_id=run, epoch=epoch), tuple(operations), rng.random() < .1)


def photometry(rgb, support, draw, *, reference=None, foreground=None):
    """Transform visible content and optionally a paired foreground with shared statistics."""
    if not draw.jitter and not draw.grayscale:
        return rgb
    # Crop away the letterbox before transforming. PIL operations round on the
    # same RGB bytes in every condition.
    rows, cols = np.where(support)
    if not len(rows):
        raise ValueError("Photometric transform requires visible content")
    region = np.s_[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    current = Image.fromarray(rgb[region])
    refs = Image.fromarray(reference[region]) if reference is not None else current
    mask = (foreground if foreground is not None else support)[region]
    for operation, factor in draw.jitter:
        if operation == "contrast":
            mean = int(np.asarray(refs.convert("L"))[mask].mean() + .5)
            base = Image.new("RGB", current.size, (mean,) * 3)
            transform = lambda image: Image.blend(base, image, factor)
        elif operation == "brightness":
            transform = lambda image: ImageEnhance.Brightness(image).enhance(factor)
        elif operation == "saturation":
            transform = lambda image: ImageEnhance.Color(image).enhance(factor)
        else:
            transform = lambda image: adjust_hue(image, factor)
        current, refs = transform(current), transform(refs)
    if draw.grayscale:
        current, refs = ImageOps.grayscale(current).convert("RGB"), ImageOps.grayscale(refs).convert("RGB")
    out = np.zeros_like(rgb)
    out[region] = np.asarray(current)
    if reference is not None:
        out[region][mask] = np.asarray(refs)[mask]
    out[~support] = 0
    return out


def render(condition, target_hw, *, source=None, foreground=None, mask=None, record=None,
           draw=Augmentation(), noise=None, known_training_wnid=None):
    """Apply the approved geometry, then augment and composite using explicit masks."""
    if condition in {"E1", "E2"}:
        if condition == "E1" and tuple(target_hw) != (224, 224):
            raise ValueError("Dynamic ResNet-50 E1 uses the 224 × 224 reference crop")
        build = preprocess_e1 if condition == "E1" else preprocess_e2
        result = build(source, target_hw=target_hw, flip=draw.flip)
        rgb = photometry(result.rgb_uint8, result.valid_content_mask, draw)
        return replace(result, rgb_uint8=rgb, metadata={**result.metadata, "condition_version": 2})
    if condition not in {"E3", "E4", "E5"}:
        raise ValueError(f"Unsupported dynamic condition {condition!r}")
    fg = preprocess_e4(foreground, mask, record, target_hw=target_hw, flip=draw.flip)
    if not fg.mask.any():
        raise ValueError("Foreground has no positive output coverage")
    if condition == "E3":
        rect, membership = recover_tight_rectangle(foreground, mask, record)
        y, x = record["crop_y0"], record["crop_x0"]
        h, w = membership.shape
        if not np.array_equal(source[y:y + h, x:x + w][membership], rect[membership]):
            raise ValueError("Stored foreground RGB differs from its native source crop")
        natural = preprocess_e3(source, record, target_hw=target_hw, flip=draw.flip)
        if natural.geometry != fg.geometry:
            raise ValueError("Original crop and native foreground geometry disagree")
        combined = np.where(fg.mask[..., None], fg.rgb_uint8, natural.rgb_uint8)
        rgb = photometry(combined, fg.valid_content_mask, draw,
                         reference=fg.rgb_uint8, foreground=fg.mask)
    else:
        rgb = photometry(fg.rgb_uint8, fg.mask, draw)
        if condition == "E5":
            if noise is None or known_training_wnid is None:
                raise ValueError("E5 requires a verified atlas for a known training WNID")
            rgb = np.where(fg.mask[..., None], rgb, noise.sample(
                known_training_wnid, *target_hw, require_active=True))
    return replace(fg, condition=condition, rgb_uint8=rgb,
                   metadata={**fg.metadata, "review_status": "approved", "condition_version": 2})
