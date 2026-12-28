"""Shared architecture-independent E1-E5 preprocessing adapters.

Reuses ``experiments.dynamic`` (``render``, ``augmentation``, ``Augmentation``,
``photometry``), ``experiments.bucketing.assign_buckets``, ``experiments.atlas.Atlas``,
``experiments.conditions.normalize_uint8_to_chw_float32``, ``experiments.sampler.BucketBatchSampler``,
``convnextv2.data.PackedMaskIndex``, and ``resnet50.data.read_geometry`` directly so
all six architectures share identical scientific E1-E5 semantics without duplication.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from convnextv2.data import PackedMaskIndex, unpack_record
from experiments.bucketing import assign_buckets
from experiments.conditions import normalize_uint8_to_chw_float32
from experiments.dataloader import SharedEpoch
from experiments.dynamic import Augmentation, augmentation, render
from experiments.sampler import BucketBatchSampler
from resnet50.data import LEGACY, NATIVE_MASK_COLUMNS, _rgb, read_geometry

ALL_CONDITIONS: tuple[str, ...] = ("E1", "E2", "E3", "E4", "E5")
LEGACY_TO_CONDITION: dict[str, str] = {"original": "E1", "foreground": "E4"}
EVAL_VIEW_TO_CONDITION: dict[str, str] = {"original": "E2", "foreground": "E4"}

# Architecture-specific spatial grid and batch constraints for E2-E5 buckets.
ARCHITECTURE_ALIGNMENT: dict[str, dict[str, Any]] = {
    "vit": {"stride": 16, "min_side": 16, "min_units": 1, "e1_mode": "letterbox_224"},
    "hiera": {"stride": 32, "min_side": 32, "min_units": 2, "e1_mode": "letterbox_224"},
    "dinov3": {"stride": 16, "min_side": 16, "min_units": 1, "e1_mode": "letterbox_224"},
    "convnextv2": {"stride": 32, "min_side": 64, "min_units": 1, "e1_mode": "letterbox_224"},
    "siglip2": {"stride": 16, "min_side": 16, "min_units": 1, "e1_mode": "letterbox_224"},
    "resnet50": {"stride": 1, "min_side": 33, "min_units": 1, "e1_mode": "conventional_crop"},
}


def resolve_condition_code(value: str, *, training: bool = True, eval_original: str = "E2") -> str:
    """Map canonical E1-E5 or legacy original/foreground labels to an E-code."""
    if value in ALL_CONDITIONS:
        return value
    if value == "foreground":
        return "E4"
    if value == "original":
        return "E1" if training else eval_original
    raise ValueError(f"Unsupported preprocessing condition: {value!r}")


def validate_architecture_buckets(arch_key: str, buckets: Sequence[Sequence[int]]) -> list[tuple[int, int]]:
    """Validate that every (H, W) bucket obeys architecture stride/size/unit constraints."""
    if arch_key not in ARCHITECTURE_ALIGNMENT:
        raise ValueError(f"Unknown architecture key {arch_key!r}; valid: {sorted(ARCHITECTURE_ALIGNMENT)}")
    if not buckets:
        raise ValueError(f"Bucket list for {arch_key} cannot be empty")
    spec = ARCHITECTURE_ALIGNMENT[arch_key]
    stride = int(spec["stride"])
    min_side = int(spec["min_side"])
    min_units = int(spec["min_units"])
    validated: list[tuple[int, int]] = []
    for pair in buckets:
        if len(pair) != 2 or any(isinstance(v, bool) or not isinstance(v, int) for v in pair):
            raise ValueError(f"Bucket must contain two integer sides (H, W), got {pair!r}")
        h, w = int(pair[0]), int(pair[1])
        if h < min_side or w < min_side:
            raise ValueError(f"{arch_key} bucket {(h, w)} violates min_side={min_side}")
        if stride > 1 and (h % stride or w % stride):
            raise ValueError(f"{arch_key} bucket {(h, w)} must be divisible by stride={stride}")
        units = (h // max(stride, 1)) * (w // max(stride, 1))
        if stride > 1 and units < min_units:
            raise ValueError(f"{arch_key} bucket {(h, w)} has {units} units < required min_units={min_units}")
        validated.append((h, w))
    if len(set(validated)) != len(validated):
        raise ValueError(f"Duplicate buckets configured for {arch_key}")
    return validated


def validate_bucket_bank_for_architecture(arch_key: str, bank: Mapping[str, Any]) -> list[tuple[int, int]]:
    """Validate a bucket bank dict against architecture alignment rules."""
    buckets = bank.get("buckets")
    if not isinstance(buckets, (list, tuple)):
        raise ValueError("Bucket bank must provide a 'buckets' list of [H, W] pairs")
    return validate_architecture_buckets(arch_key, buckets)


def render_architecture_view(
    condition: str,
    target_hw: tuple[int, int],
    *,
    arch_key: str,
    source: np.ndarray | None = None,
    foreground: np.ndarray | None = None,
    mask: np.ndarray | None = None,
    record: Mapping[str, Any] | None = None,
    draw: Augmentation | None = None,
    noise: Any = None,
    known_training_wnid: str | None = None,
    e1_mode: str | None = None,
):
    """Render one E1-E5 view using shared ResNet-50 scientific semantics.

    - ``E1`` preserves conventional preprocessing distinct from ``E2`` bucketing:
      * ``letterbox_224`` (ViT, Hiera, DINOv3, ConvNeXt V2, SigLIP 2): fixed 224x224
        aspect-preserving letterbox on the complete original photo (never bucketed).
      * ``conventional_crop`` (ResNet-50): 256-short-side resize + 224x224 center crop.
    - ``E2`` applies dynamic rectangular bucketing on the complete original photo.
    - ``E3`` uses native tight-rectangle coordinates from canonical metadata + original RGB
      retaining natural local background with geometry/photometry matched to ``E4``/``E5``.
    - ``E4`` uses stored foreground PNG + explicit packed mask on black background.
    - ``E5`` composites fixed class-specific binary noise strictly by explicit mask
      membership after shared geometry/photometry, keeping ``E4[M] == E5[M]`` bit-identical
      and preserving genuine ``[0, 0, 0]`` black foreground pixels.
    """
    draw = Augmentation() if draw is None else draw
    if condition == "E1":
        if tuple(target_hw) != (224, 224):
            raise ValueError("E1 conventional preprocessing uses fixed 224x224 target_hw")
        mode = e1_mode or ARCHITECTURE_ALIGNMENT[arch_key]["e1_mode"]
        if mode == "letterbox_224":
            # Distinct from E2: fixed square 224x224 letterbox, zero rectangular bucketing.
            from dataclasses import replace
            from .conditions import ConditionConfig, preprocess_e1
            from .dynamic import photometry

            cfg = ConditionConfig(target_hw=(224, 224), e1_policy="letterbox")
            result = preprocess_e1(source, config=cfg, target_hw=(224, 224), flip=draw.flip)
            rgb = photometry(result.rgb_uint8, result.valid_content_mask, draw)
            return replace(
                result,
                rgb_uint8=rgb,
                metadata={**result.metadata, "condition_version": 2, "e1_mode": mode, "distinct_from_e2": True},
            )
        if mode != "conventional_crop":
            raise ValueError(f"Unsupported e1_mode: {mode!r}")
        res = render("E1", target_hw, source=source, draw=draw)
        res.metadata.update(e1_mode=mode, distinct_from_e2=True)
        return res

    if condition in {"E2", "E3", "E4", "E5"}:
        validate_architecture_buckets(arch_key, [list(target_hw)])
    if condition == "E5":
        if noise is None or known_training_wnid is None:
            raise ValueError("E5 requires a verified noise atlas and an approved known training WNID")
    return render(
        condition,
        target_hw,
        source=source,
        foreground=foreground,
        mask=mask,
        record=record,
        draw=draw,
        noise=noise,
        known_training_wnid=known_training_wnid,
    )


def verify_e3_e4_e5_alignment(
    e3_sample,
    e4_sample,
    e5_sample,
    *,
    require_identical_e3_e4_fg: bool = True,
) -> dict[str, Any]:
    """Verify scientific alignment guarantees across matched E3, E4, and E5 outputs."""
    if e3_sample.geometry != e4_sample.geometry or e4_sample.geometry != e5_sample.geometry:
        raise ValueError("E3, E4, and E5 crop/scale/padding geometry disagree")
    if e4_sample.mask is None or e5_sample.mask is None:
        raise ValueError("E4 and E5 require explicit Boolean foreground masks")
    if not np.array_equal(e4_sample.mask, e5_sample.mask):
        raise ValueError("E4 and E5 foreground masks differ")
    if not np.array_equal(e4_sample.valid_content_mask, e5_sample.valid_content_mask):
        raise ValueError("E4 and E5 valid-content masks differ")
    if not np.array_equal(e3_sample.valid_content_mask, e4_sample.valid_content_mask):
        raise ValueError("E3 and E4 valid-content masks differ")
    if not np.array_equal(e4_sample.rgb_uint8[e4_sample.mask], e5_sample.rgb_uint8[e5_sample.mask]):
        raise ValueError("E4 and E5 foreground pixels are not bit-identical before normalization")
    if require_identical_e3_e4_fg and e3_sample.mask is not None:
        if not np.array_equal(e3_sample.mask, e4_sample.mask):
            raise ValueError("E3 and E4 foreground masks differ")
        if not np.array_equal(e3_sample.rgb_uint8[e3_sample.mask], e4_sample.rgb_uint8[e4_sample.mask]):
            raise ValueError("E3 and E4 foreground pixels are not bit-identical")
    return {
        "aligned": True,
        "target_hw": list(e4_sample.rgb_uint8.shape[:2]),
        "foreground_pixels": int(e4_sample.mask.sum()),
        "valid_pixels": int(e4_sample.valid_content_mask.sum()),
    }


def load_bucket_bank_dict(bank_path: Path | None, bank: Mapping[str, Any] | None, arch_key: str) -> dict[str, Any]:
    """Load/validate a bucket bank mapping from either path or in-memory dict."""
    import json

    if bank is None:
        if bank_path is None:
            raise ValueError(f"{arch_key} E2-E5 dynamic preprocessing requires a bucket bank")
        data = json.loads(Path(bank_path).read_text(encoding="utf-8-sig"))
    else:
        data = dict(bank)
    validate_bucket_bank_for_architecture(arch_key, data)
    return data


class SharedDynamicDataset(Dataset):
    """Reusable E1-E5 PyTorch dataset backed by canonical two-dataset metadata."""

    def __init__(
        self,
        samples,
        partitions: set[str],
        condition: str,
        manifest: Path,
        geometry: Mapping[str, Any],
        bank: Mapping[str, Any] | None,
        *,
        arch_key: str,
        mean: Sequence[float],
        std: Sequence[float],
        flip_probability: float = 0.5,
        training: bool = False,
        seed_run: str = "",
        atlas: Any = None,
        known: Sequence[str] = (),
        eval_original: str = "E2",
        e1_mode: str | None = None,
        include_fg_mask: bool = False,
        allow_eval_e5: bool = False,
        read_masks_for_e1_diag: bool = False,
        post_render_fn: Callable[[Any, Any, Augmentation], dict[str, Any]] | None = None,
    ):
        if arch_key not in ARCHITECTURE_ALIGNMENT:
            raise ValueError(f"Unknown architecture key: {arch_key!r}")
        self.rows = [row for row in samples if row.partition in partitions]
        self.arch_key = arch_key
        self.condition = condition
        self.training = bool(training)
        self.seed_run = str(seed_run)
        self._shared_epoch = SharedEpoch(0)
        self.mean = tuple(float(v) for v in mean)
        self.std = tuple(float(v) for v in std)
        self.flip_probability = float(flip_probability)
        self.e1_mode = e1_mode or ARCHITECTURE_ALIGNMENT[arch_key]["e1_mode"]
        self.include_fg_mask = bool(include_fg_mask)
        self.read_masks_for_e1_diag = bool(read_masks_for_e1_diag)
        self.post_render_fn = post_render_fn

        self.operation = resolve_condition_code(condition, training=training, eval_original=eval_original)
        if self.operation not in ALL_CONDITIONS:
            raise ValueError(f"Unsupported condition {condition!r}")
        self.geometry = {row.instance_id: geometry[row.instance_id] for row in self.rows}
        self.atlas = atlas
        self.known = frozenset(known)

        if self.training and (
            partitions != {"known_train"}
            or any(row.label < 0 or row.wnid not in self.known or row.source_split != "train" for row in self.rows)
        ):
            raise ValueError(f"{arch_key} dynamic training requires approved known_train samples only")
        if self.operation == "E5":
            if not self.training and not allow_eval_e5:
                raise ValueError("E5 class-specific noise is strictly forbidden during evaluation")
            if self.atlas is None:
                raise ValueError("E5 class-specific noise requires a verified Atlas")

        self.bank = None
        if self.operation != "E1":
            self.bank = load_bucket_bank_dict(None, bank, arch_key)

        self.masks = None
        need_masks = self.operation in {"E3", "E4", "E5"} or (read_masks_for_e1_diag and self.include_fg_mask)
        if need_masks and self.rows:
            self.masks = PackedMaskIndex(
                Path(manifest),
                self.rows,
                columns=NATIVE_MASK_COLUMNS,
                optional_columns=("storage_layout", "stored_height", "stored_width", *LEGACY),
            )
            if self.operation in {"E3", "E4", "E5"} and (
                self.masks.missing_columns or len(self.masks.locations) != len(self.rows)
            ):
                raise ValueError("Canonical foreground manifest lacks selected packed masks for E3-E5")

        self.shapes: list[tuple[int, int]] = [(224, 224)] * len(self.rows)
        if self.operation != "E1" and self.rows:
            dims = ("orig_height", "orig_width") if self.operation == "E2" else ("crop_h", "crop_w")
            hs = [self.geometry[row.instance_id][dims[0]] for row in self.rows]
            ws = [self.geometry[row.instance_id][dims[1]] for row in self.rows]
            self.shapes = assign_buckets(hs, ws, self.bank)["assigned_buckets"]
            validate_architecture_buckets(arch_key, list(set(self.shapes)))

    @property
    def epoch(self) -> int:
        return self._shared_epoch.value

    @epoch.setter
    def epoch(self, value: int) -> None:
        self._shared_epoch.set(int(value))

    def __len__(self) -> int:
        return len(self.rows)

    def draw_for(self, row, *, stream: str = "") -> Augmentation:
        if not self.training:
            return Augmentation()
        run_key = f"{self.seed_run}:{stream}" if stream else self.seed_run
        base = augmentation(row.source_id, row.instance_id, run_key, self.epoch)
        if self.flip_probability == 0.0:
            return Augmentation(flip=False, jitter=base.jitter, grayscale=base.grayscale)
        if self.flip_probability == 1.0:
            return Augmentation(flip=True, jitter=base.jitter, grayscale=base.grayscale)
        if self.flip_probability != 0.5:
            from .conditions import deterministic_flip_flag

            flip = deterministic_flip_flag(
                source_id=row.source_id,
                instance_id=row.instance_id,
                run_id=run_key,
                epoch=self.epoch,
                flip_prob=self.flip_probability,
            )
            return Augmentation(flip=flip, jitter=base.jitter, grayscale=base.grayscale)
        return base

    def render_sample(self, index: int, *, operation: str | None = None, draw: Augmentation | None = None):
        row = self.rows[index]
        op = self.operation if operation is None else operation
        record = self.geometry[row.instance_id]
        chosen_draw = self.draw_for(row) if draw is None else draw
        source = _rgb(row.original) if op in {"E1", "E2", "E3"} else None
        if source is not None and source.shape[:2] != (record["orig_height"], record["orig_width"]):
            raise ValueError(f"EXIF-oriented source dimensions differ for {row.instance_id}")
        mask = foreground = None
        if self.masks is not None and (op in {"E3", "E4", "E5"} or self.include_fg_mask):
            packed = self.masks.get(row.instance_id)
            if packed is not None:
                record = {**packed, **record}
                mask = unpack_record(record)
                foreground = _rgb(row.foreground, foreground=True)
        view = render_architecture_view(
            op,
            self.shapes[index],
            arch_key=self.arch_key,
            source=source,
            foreground=foreground,
            mask=mask,
            record=record,
            draw=chosen_draw,
            noise=self.atlas,
            known_training_wnid=row.wnid if op == "E5" else None,
            e1_mode=self.e1_mode,
        )
        if op in {"E1", "E2"} and self.include_fg_mask and mask is not None and view.mask is None:
            aligned_fg = align_source_mask_to_view(
                record, mask, view.rgb_uint8.shape[:2],
                e1_mode=self.e1_mode if op == "E1" else "letterbox",
                flip=chosen_draw.flip,
            )
            from dataclasses import replace

            view = replace(view, mask=aligned_fg & view.valid_content_mask)
        return view

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        draw = self.draw_for(row)
        view = self.render_sample(index, draw=draw)
        if self.post_render_fn is not None:
            return self.post_render_fn(row, view, draw)
        item: dict[str, Any] = {
            "image": torch.from_numpy(
                normalize_uint8_to_chw_float32(view.rgb_uint8, mean=self.mean, std=self.std)
            ),
            "valid": torch.from_numpy(view.valid_content_mask[None].copy()),
            "valid_mask": torch.from_numpy(view.valid_content_mask.copy()),
            "instance_id": row.instance_id,
            "source_image_id": row.source_id,
            "source_split": row.source_split,
            "box_idx": row.box_idx,
            "wnid": row.wnid,
            "partition": row.partition,
            "condition": self.condition,
            "operation": self.operation,
            "difficulty": row.difficulty,
            "label": row.label,
            "flipped": bool(draw.flip),
        }
        if self.include_fg_mask:
            if view.mask is not None:
                item["foreground_mask"] = torch.from_numpy(view.mask[None].copy() & view.valid_content_mask[None])
                item["fg_mask"] = torch.from_numpy(view.mask.copy() & view.valid_content_mask)
                item["has_segment"] = True
            else:
                h, w = view.rgb_uint8.shape[:2]
                item["foreground_mask"] = torch.zeros((1, h, w), dtype=torch.bool)
                item["fg_mask"] = torch.zeros((h, w), dtype=torch.bool)
                item["has_segment"] = False
        return item

    def batch_sampler(self, batch_size: int) -> BucketBatchSampler:
        return BucketBatchSampler(
            self.shapes,
            batch_size,
            training=self.training,
            epoch=self.epoch,
            run_id=self.seed_run,
        )

    def summary(self) -> dict[str, Any]:
        sources = Counter(row.source_id for row in self.rows)
        return {
            "architecture": self.arch_key,
            "condition": self.condition,
            "operation": self.operation,
            "e1_mode": self.e1_mode if self.operation == "E1" else None,
            "samples": len(self.rows),
            "sources": len(sources),
            "max_source_exposures": max(sources.values(), default=0),
            "class_counts": dict(Counter(row.wnid for row in self.rows)),
            "buckets": {f"{h}x{w}": n for (h, w), n in Counter(self.shapes).items()},
        }


def close_dataset_masks(dataset: Any) -> None:
    masks = getattr(dataset, "masks", None)
    if masks is not None and hasattr(masks, "close"):
        masks.close()


def load_atlas_for_bank(
    manifest_path: Path,
    bank_path: Path,
    bank: Mapping[str, Any],
    known_classes: Mapping[str, int],
    class_mapping_path: Path,
):
    """Instantiate and verify an on-disk Atlas bound to a frozen bucket bank."""
    from experiments.atlas import Atlas
    from experiments.noise import load_canonical_wnids

    wnids = load_canonical_wnids(class_mapping_path)
    atlas = Atlas(manifest_path, bank_path, bank, known_classes, wnids)
    atlas.verify_all()
    return atlas


def align_source_mask_to_view(
    record: Mapping[str, Any],
    packed_mask: np.ndarray,
    target_hw: tuple[int, int],
    *,
    e1_mode: str = "letterbox_224",
    flip: bool = False,
) -> np.ndarray:
    """Align a native foreground mask onto an E1 or E2 full-source view geometry."""
    from convnextv2.data import map_native_mask
    from .conditions import ConditionConfig, preprocess_e1, preprocess_e2
    from .resampling import resample_foreground

    orig_hw = (int(record["orig_height"]), int(record["orig_width"]))
    native_full = map_native_mask(record, packed_mask, "original", (orig_hw[1], orig_hw[0]))
    if flip:
        native_full = np.ascontiguousarray(native_full[:, ::-1])
    h, w = int(target_hw[0]), int(target_hw[1])
    if e1_mode == "conventional_crop":
        cfg = ConditionConfig(target_hw=(h, w), e1_policy="resize_short_center_crop")
        dummy = native_full.astype(np.uint8)[..., None].repeat(3, axis=2) * 255
        cropped = preprocess_e1(dummy, config=cfg, target_hw=(h, w), flip=False).rgb_uint8[..., 0]
        return cropped >= 128
    res = resample_foreground(
        np.zeros((*orig_hw, 3), dtype=np.uint8),
        native_full,
        (h, w),
        resample_mode="standard_rgb_interp",
        interpolation="nearest",
    )
    return np.asarray(res.mask, dtype=bool)


def load_geometry_for_samples(manifest: Path, samples) -> dict[str, Any]:
    return read_geometry(manifest, samples)
