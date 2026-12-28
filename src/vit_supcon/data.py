"""Matched two-view augmentation and class-balanced contrastive batch sampling for ViT-SupCon."""

from __future__ import annotations

from collections import Counter, defaultdict
import math
import random
from typing import Iterator

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
import torch
from torch.utils.data import Dataset, Sampler

from ablation import letterbox
from experiments.dataloader import SharedEpoch
from standard_vit.data import InputTransform, Sample
from standard_vit.repro import json_digest, seed


def _rng_for(operation: str, sample: Sample, run: str, epoch: int, stream: str) -> random.Random:
    return random.Random(
        seed(
            operation,
            source=sample.source_id,
            instance=sample.instance_id,
            run=run,
            epoch=epoch,
            stream=stream,
        )
    )


def _apply_candidate_rgb_augmentations(rgb: np.ndarray, sample: Sample, recipe: dict, run: str, epoch: int, stream: str) -> np.ndarray:
    """Apply optional documented candidate augmentations without destructive cropping.

    Only invoked when recipe['augmentation_policy'] == 'candidate_strong' and
    recipe['candidate_augmentations']['enabled'] is True.
    """
    cand = recipe["candidate_augmentations"]
    image = Image.fromarray(rgb, mode="RGB")

    # Independent sub-streams keep every transform invariant to worker order and batching.
    cj = cand.get("color_jitter")
    if cj is not None and cj["probability"] > 0:
        rng = _rng_for("supcon_color_jitter", sample, run, epoch, f"{stream}:color_jitter")
        if rng.random() < cj["probability"]:
            ops = [
                ("brightness", ImageEnhance.Brightness, cj["brightness"]),
                ("contrast", ImageEnhance.Contrast, cj["contrast"]),
                ("saturation", ImageEnhance.Saturation, cj["saturation"]),
            ]
            rng.shuffle(ops)
            for _name, enhancer, mag in ops:
                if mag > 0:
                    factor = rng.uniform(max(0.0, 1.0 - mag), 1.0 + mag)
                    image = enhancer(image).enhance(factor)
            hue = cj["hue"]
            if hue > 0:
                delta = rng.uniform(-hue, hue)
                hsv = np.asarray(image.convert("HSV"), dtype=np.int16)
                hsv[..., 0] = (hsv[..., 0] + round(delta * 255.0)) % 256
                image = Image.fromarray(hsv.astype(np.uint8), mode="HSV").convert("RGB")

    gs_p = cand.get("grayscale_probability")
    if gs_p is not None and gs_p > 0:
        rng = _rng_for("supcon_grayscale", sample, run, epoch, f"{stream}:grayscale")
        if rng.random() < gs_p:
            image = image.convert("L").convert("RGB")

    rot_deg = cand.get("rotation_degrees")
    tr_frac = cand.get("translate_fraction")
    if (rot_deg is not None and rot_deg > 0) or (tr_frac is not None and tr_frac > 0):
        rng = _rng_for("supcon_mild_affine", sample, run, epoch, f"{stream}:affine")
        angle = rng.uniform(-rot_deg, rot_deg) if (rot_deg and rot_deg > 0) else 0.0
        w, h = image.size
        dx = rng.uniform(-tr_frac * w, tr_frac * w) if (tr_frac and tr_frac > 0) else 0.0
        dy = rng.uniform(-tr_frac * h, tr_frac * h) if (tr_frac and tr_frac > 0) else 0.0
        image = image.rotate(
            angle,
            resample=Image.Resampling.BILINEAR,
            translate=(round(dx), round(dy)),
            fillcolor=(0, 0, 0),
        )

    return np.asarray(image, dtype=np.uint8)


class SupConTwoViewDataset(Dataset):
    """Generates two independently seeded, label-preserving augmented views of the same image.

    - Never combines an original photograph and its extracted foreground across conditions.
    - Never saves augmented images to disk.
    - Preserves aspect-ratio-preserving 224x224 letterboxing and matched seed derivation v1.
    """

    def __init__(
        self,
        samples: list[Sample],
        partitions: set[str],
        condition: str,
        recipe: dict,
        *,
        run: str = "",
        size: tuple[int, int] = (224, 224),
    ):
        if condition not in {"original", "foreground"}:
            raise ValueError(f"Unknown image condition: {condition!r}")
        if partitions not in ({"known_train"}, {"known_validation"}):
            raise ValueError("SupCon Stage 1 contrastive dataset is strictly restricted to known_train")
        self.rows = [sample for sample in samples if sample.partition in partitions]
        if not self.rows:
            raise ValueError("SupCon Stage 1 known_train cohort is empty")
        if any(sample.label < 0 for sample in self.rows):
            raise ValueError("SupCon Stage 1 forbids unknown/negative labels")
        self.condition = condition
        self.recipe = recipe
        self.transform = InputTransform(recipe, size=size)
        self.flip_probability = float(recipe["flip_probability"]) if partitions == {"known_train"} else 0.0
        self.use_candidate_aug = partitions == {"known_train"} and (
            recipe.get("augmentation_policy") == "candidate_strong"
            and recipe.get("candidate_augmentations", {}).get("enabled") is True
        )
        self.run = run
        self._shared_epoch = SharedEpoch(1)

    @property
    def epoch(self) -> int:
        return self._shared_epoch.value

    @epoch.setter
    def epoch(self, value: int) -> None:
        self._shared_epoch.set(int(value))

    def __len__(self) -> int:
        return len(self.rows)

    def _render_view(self, rgb: np.ndarray, sample: Sample, stream: str) -> tuple[torch.Tensor, dict]:
        if self.use_candidate_aug:
            view_rgb = _apply_candidate_rgb_augmentations(rgb, sample, self.recipe, self.run, self.epoch, stream)
        else:
            view_rgb = rgb
        flip_seed = seed(
            "supcon_horizontal_flip",
            source=sample.source_id,
            instance=sample.instance_id,
            run=self.run,
            epoch=self.epoch,
            stream=stream,
        )
        flip = self.flip_probability > 0 and random.Random(flip_seed).random() < self.flip_probability
        tensor = self.transform(view_rgb, flip=flip)
        return tensor, {"stream": stream, "flip_seed": flip_seed, "flipped": bool(flip)}

    def __getitem__(self, index: int) -> dict:
        sample = self.rows[index]
        path = getattr(sample, self.condition)
        try:
            with Image.open(path) as image:
                rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"), dtype=np.uint8)
        except OSError as error:
            raise OSError(f"Could not decode paired instance {sample.instance_id}: {path}") from error
        view1, meta1 = self._render_view(rgb, sample, "view_1")
        view2, meta2 = self._render_view(rgb, sample, "view_2")
        return {
            "view1": view1,
            "view2": view2,
            "label": sample.label,
            "instance_id": sample.instance_id,
            "source_image_id": sample.source_id,
            "source_split": sample.source_split,
            "box_idx": sample.box_idx,
            "wnid": sample.wnid,
            "partition": sample.partition,
            "condition": self.condition,
            "difficulty": sample.difficulty,
            "view1_flipped": meta1["flipped"],
            "view2_flipped": meta2["flipped"],
        }


def build_class_balanced_batches(
    rows: list[Sample],
    *,
    classes_per_batch: int,
    samples_per_class: int,
    run: str,
    epoch: int,
    prefer_distinct_sources: bool = True,
    rare_class_policy: str = "report_and_fail",
    drop_last: bool = False,
) -> tuple[list[list[int]], dict]:
    """Build deterministic class-balanced contrastive batches with full exposure telemetry.

    - Selects distinct source_image_id values within each class before reusing additional
      instances from the same source photograph.
    - Never silently oversamples rare classes or discards difficult samples.
    - Identical inputs + paired_run + epoch produce identical sample-index schedules across
      VIT-E1 (original) and VIT-E4 (foreground) paired runs.
    """
    if type(classes_per_batch) is not int or classes_per_batch < 2:
        raise ValueError("classes_per_batch must be an integer >= 2")
    if type(samples_per_class) is not int or samples_per_class < 1:
        raise ValueError("samples_per_class must be an integer >= 1")
    if rare_class_policy not in {"report_and_fail", "allow_partial_no_oversample"}:
        raise ValueError(f"Unknown rare_class_policy: {rare_class_policy!r}")
    if not rows:
        raise ValueError("Cannot build contrastive batches from an empty cohort")

    rng = random.Random(seed("supcon_batch_sampler", run=run, epoch=epoch, stream="class_balanced"))

    by_class: dict[int, list[int]] = defaultdict(list)
    for idx, sample in enumerate(rows):
        if sample.label < 0:
            raise ValueError(f"Unknown/negative label in contrastive sampler: {sample.instance_id}")
        by_class[sample.label].append(idx)

    available_classes = sorted(by_class.keys())
    if len(available_classes) < 2:
        raise ValueError("Contrastive training requires at least 2 distinct known classes")
    if len(available_classes) < classes_per_batch:
        msg = (
            f"Cohort has {len(available_classes)} known classes, fewer than "
            f"requested classes_per_batch={classes_per_batch}"
        )
        if rare_class_policy == "report_and_fail":
            raise ValueError(msg)

    # Order indices within each class in rounds of distinct source images.
    class_queues: dict[int, list[int]] = {}
    rare_shortfalls: dict[str, int] = {}
    for label in available_classes:
        indices = list(by_class[label])
        if len(indices) < samples_per_class:
            rare_shortfalls[str(label)] = samples_per_class - len(indices)
            if rare_class_policy == "report_and_fail":
                raise ValueError(
                    f"Class {label} has {len(indices)} sample(s), fewer than "
                    f"samples_per_class={samples_per_class}; refusing to silently oversample"
                )
        if prefer_distinct_sources:
            by_source: dict[str, list[int]] = defaultdict(list)
            for idx in indices:
                by_source[rows[idx].source_id].append(idx)
            source_keys = sorted(by_source.keys())
            rng.shuffle(source_keys)
            for src in source_keys:
                rng.shuffle(by_source[src])
            ordered: list[int] = []
            max_round = max(len(v) for v in by_source.values())
            for r in range(max_round):
                round_keys = [src for src in source_keys if r < len(by_source[src])]
                rng.shuffle(round_keys)
                for src in round_keys:
                    ordered.append(by_source[src][r])
            class_queues[label] = ordered
        else:
            rng.shuffle(indices)
            class_queues[label] = indices

    batches: list[list[int]] = []
    tail_batches: list[int] = []
    dropped_indices: list[int] = []
    exposure_counts: Counter[str] = Counter()

    while True:
        active_classes = [c for c in available_classes if class_queues[c]]
        if not active_classes:
            break
        if len(active_classes) < 2:
            leftover = [idx for c in active_classes for idx in class_queues[c]]
            dropped_indices.extend(leftover)
            for c in active_classes:
                class_queues[c].clear()
            break

        # Prioritize classes with the most remaining samples to keep batches balanced and avoid early exhaustion.
        rng.shuffle(active_classes)
        active_classes.sort(key=lambda c: len(class_queues[c]), reverse=True)
        chosen_classes = active_classes[: min(classes_per_batch, len(active_classes))]

        batch: list[int] = []
        is_tail = len(chosen_classes) < classes_per_batch
        for c in chosen_classes:
            queue = class_queues[c]
            take = min(samples_per_class, len(queue))
            if take < samples_per_class:
                is_tail = True
            # When preferring distinct sources within a batch, pick distinct sources first from remaining queue.
            if prefer_distinct_sources and take > 1:
                picked: list[int] = []
                used_sources: set[str] = set()
                deferred: list[int] = []
                for idx in queue:
                    if len(picked) == take:
                        deferred.append(idx)
                        continue
                    src = rows[idx].source_id
                    if src not in used_sources:
                        picked.append(idx)
                        used_sources.add(src)
                    else:
                        deferred.append(idx)
                while len(picked) < take and deferred:
                    picked.append(deferred.pop(0))
                class_queues[c] = deferred
                batch.extend(picked)
            else:
                batch.extend(queue[:take])
                class_queues[c] = queue[take:]

        if is_tail and drop_last:
            dropped_indices.extend(batch)
            tail_batches.append(len(batch))
            continue

        if len({rows[idx].label for idx in batch}) < 2:
            dropped_indices.extend(batch)
            continue

        batches.append(batch)
        if is_tail:
            tail_batches.append(len(batch))
        for idx in batch:
            exposure_counts[rows[idx].instance_id] += 1

    # Compute exact contrastive telemetry across the realized epoch schedule.
    per_batch_classes: list[int] = []
    per_batch_sources: list[int] = []
    per_batch_repeated_sources: list[int] = []
    pos_per_anchor_all: list[int] = []
    neg_per_anchor_all: list[int] = []
    for batch in batches:
        class_counts = Counter(rows[idx].label for idx in batch)
        src_counts = Counter(rows[idx].source_id for idx in batch)
        total_views = 2 * len(batch)
        per_batch_classes.append(len(class_counts))
        per_batch_sources.append(len(src_counts))
        per_batch_repeated_sources.append(len(batch) - len(src_counts))
        for label, cnt in class_counts.items():
            # Each sample contributes 2 views; positives = (2 * cnt - 1), negatives = total_views - 2 * cnt.
            pos = 2 * cnt - 1
            neg = total_views - 2 * cnt
            pos_per_anchor_all.extend([pos] * (2 * cnt))
            neg_per_anchor_all.extend([neg] * (2 * cnt))

    batch_ids = [[rows[idx].instance_id for idx in batch] for batch in batches]
    telemetry = {
        "mode": "class_balanced",
        "epoch": epoch,
        "requested_classes_per_batch": classes_per_batch,
        "requested_samples_per_class": samples_per_class,
        "requested_physical_samples": classes_per_batch * samples_per_class,
        "requested_physical_views": 2 * classes_per_batch * samples_per_class,
        "prefer_distinct_sources": prefer_distinct_sources,
        "rare_class_policy": rare_class_policy,
        "drop_last": drop_last,
        "num_batches": len(batches),
        "tail_batch_count": len(tail_batches),
        "tail_batch_sizes": tail_batches,
        "dropped_sample_count": len(dropped_indices),
        "dropped_instance_ids": [rows[idx].instance_id for idx in dropped_indices],
        "rare_class_shortfalls": rare_shortfalls,
        "distinct_classes_per_batch": {
            "min": min(per_batch_classes) if per_batch_classes else 0,
            "max": max(per_batch_classes) if per_batch_classes else 0,
            "mean": float(np.mean(per_batch_classes)) if per_batch_classes else 0.0,
        },
        "positives_per_anchor": {
            "min": min(pos_per_anchor_all) if pos_per_anchor_all else 0,
            "max": max(pos_per_anchor_all) if pos_per_anchor_all else 0,
            "mean": float(np.mean(pos_per_anchor_all)) if pos_per_anchor_all else 0.0,
        },
        "negatives_per_anchor": {
            "min": min(neg_per_anchor_all) if neg_per_anchor_all else 0,
            "max": max(neg_per_anchor_all) if neg_per_anchor_all else 0,
            "mean": float(np.mean(neg_per_anchor_all)) if neg_per_anchor_all else 0.0,
        },
        "independent_source_images_per_batch": {
            "min": min(per_batch_sources) if per_batch_sources else 0,
            "max": max(per_batch_sources) if per_batch_sources else 0,
            "mean": float(np.mean(per_batch_sources)) if per_batch_sources else 0.0,
        },
        "total_repeated_source_exposures": int(sum(per_batch_repeated_sources)),
        "total_sample_exposures": int(sum(exposure_counts.values())),
        "unique_instances_exposed": len(exposure_counts),
        "max_exposures_per_instance": max(exposure_counts.values()) if exposure_counts else 0,
        "plan_sha256": json_digest(batch_ids),
    }
    return batches, telemetry


class ClassBalancedBatchSampler(Sampler[list[int]]):
    """Epoch-reproducible PyTorch BatchSampler returning matched contrastive index batches."""

    def __init__(
        self,
        rows: list[Sample],
        *,
        classes_per_batch: int = 8,
        samples_per_class: int = 4,
        run: str = "",
        prefer_distinct_sources: bool = True,
        rare_class_policy: str = "report_and_fail",
        drop_last: bool = False,
    ):
        self.rows = rows
        self.classes_per_batch = classes_per_batch
        self.samples_per_class = samples_per_class
        self.run = run
        self.prefer_distinct_sources = prefer_distinct_sources
        self.rare_class_policy = rare_class_policy
        self.drop_last = drop_last
        self.epoch = 1
        self._batches: list[list[int]] = []
        self.last_telemetry: dict = {}
        self.plan_epoch(1)

    def plan_epoch(self, epoch: int) -> dict:
        self.epoch = epoch
        self._batches, self.last_telemetry = build_class_balanced_batches(
            self.rows,
            classes_per_batch=self.classes_per_batch,
            samples_per_class=self.samples_per_class,
            run=self.run,
            epoch=epoch,
            prefer_distinct_sources=self.prefer_distinct_sources,
            rare_class_policy=self.rare_class_policy,
            drop_last=self.drop_last,
        )
        return self.last_telemetry

    def __iter__(self) -> Iterator[list[int]]:
        return iter(self._batches)

    def __len__(self) -> int:
        return len(self._batches)

    def state_dict(self) -> dict:
        return {
            "epoch": self.epoch,
            "plan_sha256": self.last_telemetry.get("plan_sha256"),
        }

    def load_state_dict(self, state: dict) -> None:
        self.plan_epoch(int(state["epoch"]))
        if state.get("plan_sha256") and self.last_telemetry.get("plan_sha256") != state["plan_sha256"]:
            raise ValueError("Restored contrastive batch sampler plan digest mismatch")


class DynamicSupConTwoViewDataset(Dataset):
    """Matched E1-E5 two-view ViT-SupCon dataset backed by ``SharedDynamicDataset``.

    Both augmented views of one instance share the exact same assigned stride-16 bucket
    while drawing independent deterministic ``view_1`` / ``view_2`` flips and photometric
    (plus optional ``candidate_strong``) streams.
    """

    def __init__(
        self,
        samples: list[Sample],
        partitions: set[str],
        condition: str,
        recipe: dict,
        manifest,
        geometry: dict,
        bank: dict | None,
        *,
        run: str = "",
        atlas=None,
        known=(),
    ):
        from experiments.adapters import SharedDynamicDataset

        if partitions not in ({"known_train"}, {"known_validation"}):
            raise ValueError("SupCon Stage 1 contrastive dataset is strictly restricted to known_train")
        self.shared = SharedDynamicDataset(
            samples,
            partitions,
            condition,
            manifest,
            geometry,
            bank,
            arch_key="vit",
            mean=recipe["mean"],
            std=recipe["std"],
            flip_probability=float(recipe["flip_probability"]),
            training=partitions == {"known_train"},
            seed_run=run,
            atlas=atlas,
            known=known,
        )
        self.rows = self.shared.rows
        self.shapes = self.shared.shapes
        self.condition = condition
        self.operation = self.shared.operation
        self.recipe = recipe
        self.run = run
        self.use_candidate_aug = partitions == {"known_train"} and (
            recipe.get("augmentation_policy") == "candidate_strong"
            and recipe.get("candidate_augmentations", {}).get("enabled") is True
        )

    @property
    def epoch(self) -> int:
        return self.shared.epoch

    @epoch.setter
    def epoch(self, value: int) -> None:
        self.shared.epoch = int(value)

    def batch_sampler(self, batch_size):
        return self.shared.batch_sampler(batch_size)

    @property
    def masks(self):
        return self.shared.masks

    def __len__(self) -> int:
        return len(self.rows)

    def _view_tensor(self, index: int, sample: Sample, stream: str) -> tuple[torch.Tensor, torch.Tensor, dict]:
        from experiments.conditions import normalize_uint8_to_chw_float32

        draw = self.shared.draw_for(sample, stream=stream)
        if self.use_candidate_aug and self.operation == "E5":
            # Render E4 foreground on black first so candidate augmentations never bleed noise into foreground.
            view = self.shared.render_sample(index, operation="E4", draw=draw)
            rgb = _apply_candidate_rgb_augmentations(view.rgb_uint8, sample, self.recipe, self.run, self.epoch, stream)
            if view.mask is None:
                raise ValueError("VIT-E5 candidate augmentation requires an explicit foreground mask")
            bg = self.shared.atlas.sample(sample.wnid, *rgb.shape[:2], require_active=True)
            rgb = np.where(view.mask[..., None], rgb, bg)
        else:
            view = self.shared.render_sample(index, draw=draw)
            rgb = view.rgb_uint8
            if self.use_candidate_aug:
                rgb = _apply_candidate_rgb_augmentations(rgb, sample, self.recipe, self.run, self.epoch, stream)
                rgb = np.where(view.valid_content_mask[..., None], rgb, np.uint8(0))
        tensor = torch.from_numpy(
            normalize_uint8_to_chw_float32(rgb, mean=self.shared.mean, std=self.shared.std)
        )
        valid = torch.from_numpy(view.valid_content_mask.copy())
        return tensor, valid, {"stream": stream, "flipped": bool(draw.flip)}

    def __getitem__(self, index: int) -> dict:
        sample = self.rows[index]
        view1, valid1, meta1 = self._view_tensor(index, sample, "view_1")
        view2, valid2, meta2 = self._view_tensor(index, sample, "view_2")
        return {
            "view1": view1,
            "view2": view2,
            "valid1": valid1,
            "valid2": valid2,
            "label": sample.label,
            "instance_id": sample.instance_id,
            "source_image_id": sample.source_id,
            "source_split": sample.source_split,
            "box_idx": sample.box_idx,
            "wnid": sample.wnid,
            "partition": sample.partition,
            "condition": self.condition,
            "operation": self.operation,
            "difficulty": sample.difficulty,
            "view1_flipped": meta1["flipped"],
            "view2_flipped": meta2["flipped"],
        }


class ClassBalancedBucketBatchSampler(Sampler[list[int]]):
    """Homogeneous-bucket class-balanced contrastive sampler with zero silent drops or oversampling."""

    def __init__(
        self,
        rows: list[Sample],
        bucket_assignments: list[tuple[int, int]],
        *,
        classes_per_batch: int = 8,
        samples_per_class: int = 4,
        run: str = "",
        prefer_distinct_sources: bool = True,
        rare_class_policy: str = "report_and_fail",
        drop_last: bool = False,
    ):
        if len(rows) != len(bucket_assignments):
            raise ValueError("bucket_assignments length must match rows length")
        if rare_class_policy not in {"report_and_fail", "allow_partial_no_oversample"}:
            raise ValueError(f"Unknown rare_class_policy: {rare_class_policy!r}")
        self.rows = rows
        self.bucket_assignments = [tuple(hw) for hw in bucket_assignments]
        self.classes_per_batch = classes_per_batch
        self.samples_per_class = samples_per_class
        self.run = run
        self.prefer_distinct_sources = prefer_distinct_sources
        self.rare_class_policy = rare_class_policy
        self.drop_last = drop_last
        self.epoch = 1
        self._batches: list[list[int]] = []
        self.last_telemetry: dict = {}
        self.plan_epoch(1)

    def plan_epoch(self, epoch: int) -> dict:
        self.epoch = int(epoch)
        groups: dict[tuple[int, int], list[int]] = defaultdict(list)
        for idx, hw in enumerate(self.bucket_assignments):
            groups[hw].append(idx)
        all_batches: list[list[int]] = []
        per_bucket: dict[str, dict] = {}
        single_class_buckets: dict[str, list[str]] = {}
        dropped_ids: list[str] = []
        for hw in sorted(groups, key=lambda pair: (math.log(pair[1] / pair[0]), pair[0], pair[1])):
            g_indices = groups[hw]
            g_rows = [self.rows[i] for i in g_indices]
            label_set = {r.label for r in g_rows}
            key = f"{hw[0]}x{hw[1]}"
            if len(label_set) < 2:
                msg = (
                    f"Bucket {key} contains only {len(label_set)} known class(es) "
                    f"({len(g_indices)} sample(s)); SupCon requires >= 2 classes per contrastive batch"
                )
                if self.rare_class_policy == "report_and_fail":
                    raise ValueError(msg)
                single_class_buckets[key] = [r.instance_id for r in g_rows]
                dropped_ids.extend(r.instance_id for r in g_rows)
                continue
            local_batches, local_tel = build_class_balanced_batches(
                g_rows,
                classes_per_batch=self.classes_per_batch,
                samples_per_class=self.samples_per_class,
                run=f"{self.run}:bucket={key}",
                epoch=self.epoch,
                prefer_distinct_sources=self.prefer_distinct_sources,
                rare_class_policy=self.rare_class_policy,
                drop_last=self.drop_last,
            )
            for batch in local_batches:
                all_batches.append([g_indices[i] for i in batch])
            per_bucket[key] = local_tel
            dropped_ids.extend(local_tel["dropped_instance_ids"])
        rng = random.Random(seed("supcon_bucket_batch_order", run=self.run, epoch=self.epoch, stream="order"))
        rng.shuffle(all_batches)
        self._batches = all_batches
        batch_ids = [[self.rows[i].instance_id for i in b] for b in all_batches]
        self.last_telemetry = {
            "mode": "class_balanced_bucketed",
            "epoch": self.epoch,
            "num_buckets": len(groups),
            "num_batches": len(all_batches),
            "homogeneous_buckets_verified": all(
                len({self.bucket_assignments[i] for i in b}) == 1 for b in all_batches
            ),
            "accumulation_expands_similarity_matrix": False,
            "single_class_bucket_leftovers": single_class_buckets,
            "dropped_sample_count": len(dropped_ids),
            "dropped_instance_ids": dropped_ids,
            "per_bucket": per_bucket,
            "total_sample_exposures": sum(len(b) for b in all_batches),
            "plan_sha256": json_digest(batch_ids),
        }
        return self.last_telemetry

    def __iter__(self) -> Iterator[list[int]]:
        return iter(self._batches)

    def __len__(self) -> int:
        return len(self._batches)

    def state_dict(self) -> dict:
        return {"epoch": self.epoch, "plan_sha256": self.last_telemetry.get("plan_sha256")}

    def load_state_dict(self, state: dict) -> None:
        self.plan_epoch(int(state["epoch"]))
        if state.get("plan_sha256") and self.last_telemetry.get("plan_sha256") != state["plan_sha256"]:
            raise ValueError("Restored bucketed contrastive batch sampler plan digest mismatch")
