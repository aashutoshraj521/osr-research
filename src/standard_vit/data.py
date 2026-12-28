"""Canonical paired source and foreground data, adapted from the archived cohort reader."""

from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import random
import xml.etree.ElementTree as ET

import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms

import numpy as np
from ablation import letterbox

from .repro import seed


PARTITIONS = ("known_train", "known_validation", "known_test", "unknown_validation", "unknown_test")
COLUMNS = ("instance_id", "source_image_id", "source_split", "box_idx", "wnid",
           "disposition", "active_membership", "bbox_image_path", "final_image_path",
           "source_image_sha256", "final_image_sha256", "bbox_annotation_path", "source_xml_sha256")
ELIGIBLE = {"PASS", "FLAGGED_FOR_REVIEW"}


def read_input(path, label):
    if path is None or not Path(path).is_file():
        raise FileNotFoundError(f"Missing {label}: {path}. Supply an approved local input.")
    return Path(path)


@dataclass(frozen=True)
class ClassSplit:
    classes: dict
    partitions: dict
    difficulty: dict

    @classmethod
    def from_json(cls, path):
        spec = json.loads(read_input(path, "OSR class split").read_text(encoding="utf-8-sig"))
        if not isinstance(spec, dict):
            raise ValueError("The class split must be a JSON object")
        partitions = {}
        for name in PARTITIONS:
            values = spec.get(name, [])
            if not isinstance(values, list) or any(
                not isinstance(v, str) or not re.fullmatch(r"n[0-9]{8}", v)
                for v in values
            ) or len(set(values)) != len(values):
                raise ValueError(f"Invalid or duplicate class identifiers in {name}")
            if not values and name != "unknown_validation":
                raise ValueError(f"Class split requires {name}")
            partitions[name] = set(values)
        known = partitions["known_train"]
        if len(known) < 2 or any(not partitions[name] <= known for name in
                                 ("known_validation", "known_test")):
            raise ValueError("Require at least two known training classes and known validation/test subsets")
        unknown_validation = partitions["unknown_validation"]
        unknown_test = partitions["unknown_test"]
        if known & (unknown_validation | unknown_test) or unknown_validation & unknown_test:
            raise ValueError("Known, unknown validation and unknown test classes must be disjoint")
        difficulty = spec.get("unknown_difficulty", {})
        if not isinstance(difficulty, dict) or any(
            key not in unknown_test or not isinstance(value, str) or not value.strip()
            for key, value in difficulty.items()
        ):
            raise ValueError("Semantic difficulty requires valid unknown test class IDs")
        return cls({wnid: i for i, wnid in enumerate(spec["known_train"])}, partitions, difficulty)


def manifest_rows(path):
    path = read_input(path, "instance manifest")
    if path.suffix.lower() == ".parquet":
        from pyarrow.parquet import ParquetFile
        with path.open("rb") as stream:
            parquet = ParquetFile(stream)
            missing = set(COLUMNS) - set(parquet.schema_arrow.names)
            if missing:
                raise ValueError(f"Instance manifest missing columns: {sorted(missing)}")
            for batch in parquet.iter_batches(batch_size=8192, columns=list(COLUMNS)):
                yield from batch.to_pylist()
    elif path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            missing = set(COLUMNS) - set(reader.fieldnames or ())
            if missing:
                raise ValueError(f"Fixture manifest missing columns: {sorted(missing)}")
            yield from reader
    else:
        raise ValueError("Expected a canonical Parquet manifest or CSV with its matching projection")


def cohort_assignments(path):
    with read_input(path, "source-group cohort").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"instance_id", "partition"}.issubset(reader.fieldnames or ()):
            raise ValueError("Cohort CSV needs instance_id and partition")
        rows = {}
        for row in reader:
            instance, partition = row["instance_id"], row["partition"]
            if not instance or partition not in PARTITIONS or instance in rows:
                raise ValueError(f"Invalid cohort assignment: {row}")
            rows[instance] = partition
    if not rows:
        raise ValueError("Cohort has no instance assignments")
    return rows


def rooted(root, relative):
    if not isinstance(relative, str) or not relative:
        raise ValueError("Image path is missing from manifest")
    relative = PurePosixPath(relative.replace("\\", "/"))
    if (not relative.parts or relative.is_absolute() or ".." in relative.parts
            or any(":" in part for part in relative.parts)):
        raise ValueError(f"Expected a root-relative image path: {relative}")
    # Verified filesystem links are supported by the canonical storage policy.
    return Path(root).joinpath(*relative.parts)


@dataclass(frozen=True)
class Sample:
    instance_id: str
    source_id: str
    source_split: str
    box_idx: int
    wnid: str
    label: int
    partition: str
    original: Path
    foreground: Path
    annotation: Path
    difficulty: str
    source_digest: str
    foreground_digest: str
    annotation_digest: str


def paired_samples(manifest, cohort, classes, bbox_root, foreground_root, *, active=None):
    assignments = cohort_assignments(cohort)
    samples = {}
    by_source = {}
    digest_partition = {}
    boxes = set()
    for row in manifest_rows(manifest):
        iid = row["instance_id"]
        if iid not in assignments:
            continue
        if (iid in samples or row["disposition"] not in ELIGIBLE
                or str(row["active_membership"]).lower() != "true"):
            raise ValueError(f"Duplicate or inactive cohort instance: {iid}")
        partition = assignments[iid]
        wnid = row["wnid"]
        if wnid not in classes.partitions[partition]:
            raise ValueError(f"Class {wnid} is not allowed in {partition} for {iid}")
        sid, source_split = row["source_image_id"], row["source_split"]
        idx = int(row["box_idx"])
        if not isinstance(sid, str) or not sid or idx < 0 or (sid, idx) in boxes:
            raise ValueError(f"Invalid or duplicate source box: {iid}")
        boxes.add((sid, idx))
        if source_split not in {"train", "validation"}:
            raise ValueError(f"Invalid canonical source partition for {iid}: {source_split}")
        if source_split != "train" and partition == "known_train":
            raise ValueError(f"Known training instance came from an official evaluation partition: {iid}")
        original = rooted(bbox_root, row["bbox_image_path"])
        foreground = rooted(foreground_root, row["final_image_path"])
        annotation = rooted(bbox_root, row["bbox_annotation_path"])
        if active is not None and active.get(iid) != (source_split, wnid, row["final_image_path"]):
            raise ValueError(f"Cohort disagrees with canonical active split membership: {iid}")
        group = partition.split("_", 1)[1]
        source_digest = row["source_image_sha256"]
        foreground_digest = row["final_image_sha256"]
        annotation_digest = row["source_xml_sha256"]
        if any(not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
               for digest in (source_digest, foreground_digest, annotation_digest)):
            raise ValueError(f"Missing or invalid SHA-256 metadata for {iid}")
        identity = (source_split, original, annotation, group, source_digest, annotation_digest)
        if by_source.setdefault(sid, identity) != identity:
            raise ValueError(f"Source {sid} crosses partitions or has conflicting provenance")
        if digest_partition.setdefault(source_digest, group) != group:
            raise ValueError(f"An identical source digest crosses downstream partitions: {iid}")
        samples[iid] = Sample(
            iid, sid, source_split, idx, wnid, classes.classes.get(wnid, -1), partition,
            original, foreground, annotation, classes.difficulty.get(wnid, ""), source_digest,
            foreground_digest, annotation_digest,
        )
    missing = assignments.keys() - samples.keys()
    if missing:
        raise ValueError(f"Cohort refers to {len(missing)} missing instance(s): {sorted(missing)[:5]}")
    for path in sorted({path for sample in samples.values()
                        for path in (sample.original, sample.foreground, sample.annotation)}):
        if not path.is_file():
            raise FileNotFoundError(f"Missing paired image: {path}")
    ordered = [samples[iid] for iid in sorted(samples)]
    coverage = {p: {s.wnid for s in ordered if s.partition == p} for p in PARTITIONS}
    for partition, allowed in classes.partitions.items():
        if coverage[partition] != allowed:
            raise ValueError(f"Missing assigned classes in {partition}: {sorted(allowed - coverage[partition])}")
    return ordered


def patch_grid(height, width):
    """Validate a candidate ViT-B/16 image shape and return its patch grid."""
    if any(type(side) is not int or side < 16 or side % 16 for side in (height, width)):
        raise ValueError("ViT-B/16 dimensions must be positive multiples of 16")
    return height // 16, width // 16


class InputTransform:
    def __init__(self, recipe, *, size=(224, 224)):
        height, width = size
        patch_grid(height, width)
        self.target = width, height
        self.convert = transforms.Compose((transforms.ToTensor(),
                                           transforms.Normalize(recipe["mean"], recipe["std"])))
        self.resample = {"bilinear": Image.Resampling.BILINEAR,
                         "bicubic": Image.Resampling.BICUBIC}[recipe["resampling"]]

    def __call__(self, image, flip=False):
        rgb = letterbox(np.asarray(image, dtype=np.uint8), self.target, resample=self.resample)
        return self.convert(np.ascontiguousarray(rgb[:, ::-1] if flip else rgb))


class PairedDataset(Dataset):
    def __init__(self, samples, partitions, condition, recipe, *, run="", training=False):
        if condition not in {"original", "foreground"}:
            raise ValueError(f"Unknown image condition: {condition}")
        self.rows = [sample for sample in samples if sample.partition in partitions]
        self.condition = condition
        self.transform = InputTransform(recipe)
        self.flip_probability = recipe["flip_probability"] if training else 0.0
        self.run = run
        self._shared_epoch = None
        self._epoch_value = 0

    @property
    def epoch(self) -> int:
        return self._shared_epoch.value if self._shared_epoch is not None else self._epoch_value

    @epoch.setter
    def epoch(self, value: int) -> None:
        v = int(value)
        if self._shared_epoch is None:
            from experiments.dataloader import SharedEpoch

            self._shared_epoch = SharedEpoch(v)
        else:
            self._shared_epoch.set(v)
        self._epoch_value = v

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        sample = self.rows[index]
        path = getattr(sample, self.condition)
        flip = self.flip_probability and random.Random(seed(
            "horizontal_flip", source=sample.source_id, instance=sample.instance_id,
            run=self.run, epoch=self.epoch, stream="augmentation")).random() < self.flip_probability
        try:
            with Image.open(path) as image:
                tensor = self.transform(ImageOps.exif_transpose(image).convert("RGB"), flip)
        except OSError as error:
            raise OSError(f"Could not decode paired instance {sample.instance_id}: {path}") from error
        return {
            "image": tensor, "instance_id": sample.instance_id, "source_image_id": sample.source_id,
            "source_split": sample.source_split, "box_idx": sample.box_idx, "wnid": sample.wnid,
            "label": sample.label, "partition": sample.partition, "condition": self.condition,
            "difficulty": sample.difficulty,
        }


def verify_paired_images(samples):
    """Verify image byte provenance and complete decode once per unique path."""
    expected = {}
    for sample in samples:
        for path, digest in ((sample.original, sample.source_digest),
                             (sample.foreground, sample.foreground_digest)):
            if expected.setdefault(path, digest) != digest:
                raise ValueError(f"Conflicting manifest SHA-256 values for {path}")
    for path, digest in expected.items():
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != digest:
                raise ValueError(f"Image SHA-256 mismatch for {path}")
            stream.seek(0)
            with Image.open(stream) as image:
                image.verify()
        with Image.open(path) as image:
            ImageOps.exif_transpose(image).convert("RGB").load()
    return len(expected)


def exposure_summary(samples):
    counts = {p: Counter() for p in PARTITIONS}
    for sample in samples:
        counts[sample.partition][sample.wnid] += 1
    return {
        "samples": {partition: sum(count.values()) for partition, count in counts.items()},
        "class_counts": {p: dict(count) for p, count in counts.items()},
        "source_images": len({sample.source_id for sample in samples}),
        "repeated_original_exposures": len(samples) - len({sample.source_id for sample in samples}),
        "multi_instance_sources": sum(
            count > 1 for count in Counter(sample.source_id for sample in samples).values()
        ),
    }

def active_membership(root):
    active = {}
    for split in ("train", "validation"):
        path = Path(root) / "splits" / f"{split}.csv"
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                iid = row["instance_id"]
                if iid in active:
                    raise ValueError(f"Instance appears twice in canonical split lists: {iid}")
                active[iid] = (split, row["wnid"], row["image"])
    return active


def annotation_audit(samples, classes, *, known_only=False):
    """Report annotated co-occurrence and conflicting cohort labels by source."""
    from .repro import digest

    groups = {}
    for sample in samples:
        groups.setdefault(sample.source_id, []).append(sample)
    conflicts, unknown_exposure, multi_label = {}, {}, {}
    unknown = classes.partitions["unknown_validation"] | classes.partitions["unknown_test"]
    for sid, rows in groups.items():
        first = rows[0]
        if digest(first.annotation) != first.annotation_digest:
            raise ValueError(f"Source annotation digest differs for {sid}")
        root = ET.parse(first.annotation).getroot()
        if known_only and first.partition == "known_train" and any(
            not re.fullmatch(r"n[0-9]{8}", obj.findtext("name", default="").strip())
            for obj in root.findall("object")
        ):
            raise ValueError(f"Missing or invalid training object label for {sid}")
        tags = {value.text.strip() for value in root.findall("object/name") if value.text and value.text.strip()}
        assigned = {sample.wnid for sample in rows}
        if not assigned <= tags:
            raise ValueError(f"Cohort label absent from original annotation for {sid}")
        if len(assigned) > 1:
            conflicts[sid] = sorted(assigned)
        if len(tags) > 1:
            multi_label[sid] = sorted(tags)
        forbidden = tags - classes.partitions["known_train"] if known_only else tags & unknown
        if first.partition == "known_train" and forbidden:
            unknown_exposure[sid] = sorted(forbidden)
    return {"conflicting_cohort_labels": conflicts, "multi_label_annotations": multi_label,
            "annotated_unknown_training_exposure": unknown_exposure}
