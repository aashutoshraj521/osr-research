"""Versioned on-disk E5 atlases bound to the selected bucket manifest."""

from dataclasses import asdict
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from standard_vit.repro import digest, json_digest, write_json
from .noise import ClassNoiseConfig, ClassNoiseGenerator, load_canonical_wnids


def atlas_geometry(buckets):
    return tuple(map(max, zip(*buckets, strict=True)))


def centered_crop(array, height, width):
    h, w = array.shape[:2]
    if not 0 < height <= h or not 0 < width <= w:
        raise ValueError("Requested dimensions exceed the centered noise atlas")
    y, x = h // 2 - height // 2, w // 2 - width // 2
    return array[y:y + height, x:x + width]


def atlas_generator(wnids, shape, known, *, expected_count=1000):
    return ClassNoiseGenerator(
        wnids, active_known_wnids=known, expected_canonical_count=expected_count,
        config=ClassNoiseConfig(noise_version="v2", crop_rule="centered_origin",
                                reference_shape=shape, review_status="approved"),
    )


def _pixel_hash(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def build_atlases(destination, bank_path, bank, class_source, known, *, expected_count=1000):
    if not bank.get("governance", {}).get("frozen"):
        raise ValueError("Atlas generation requires a frozen bucket bank")
    bank_bytes = Path(bank_path).read_bytes()
    if json_digest(json.loads(bank_bytes)) != json_digest(bank):
        raise ValueError("Atlas bank differs from the bank on disk")
    bank_sha256 = hashlib.sha256(bank_bytes).hexdigest()
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    wnids = load_canonical_wnids(class_source, expected_count=expected_count)
    shape = atlas_geometry(bank["buckets"])
    generator = atlas_generator(wnids, shape, known, expected_count=expected_count)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / "atlas"
        staged.mkdir()
        records = {}
        for wnid in wnids:
            pixels = generator.sample(wnid, *shape)
            png = staged / f"{wnid}.png"
            Image.fromarray(pixels).save(png, format="PNG")
            records[wnid] = {"seed": generator.seed_for_wnid(wnid), "file_sha256": digest(png),
                             "pixel_sha256": _pixel_hash(pixels)}
        manifest = staged / "manifest.json"
        write_json(manifest, {"schema": 1, "bucket_bank_sha256": bank_sha256,
                              "config": asdict(generator.config), "origin": "negative_floor_half",
                              "active_known_wnids": sorted(known), "atlases": records})
        Atlas(manifest, bank_path, bank, known, wnids, expected_count=expected_count).verify_all()
        staged.rename(destination)
    return destination / "manifest.json"


class Atlas:
    def __init__(self, manifest, bank_path, bank, known, canonical_wnids, *, expected_count=1000):
        manifest = Path(manifest)
        config = json.loads(manifest.read_bytes())
        self.root = manifest.parent
        self.shape = atlas_geometry(bank["buckets"])
        self.known = frozenset(known)
        self.active_known_wnids = tuple(sorted(self.known))
        self.generator = atlas_generator(canonical_wnids, self.shape, self.known, expected_count=expected_count)
        self.records = config["atlases"]
        expected_config = asdict(self.generator.config)
        expected_config["reference_shape"] = list(self.shape)
        if (config["schema"] != 1 or config["bucket_bank_sha256"] != digest(bank_path)
                or config["active_known_wnids"] != sorted(self.known) or config["config"] != expected_config
                or config["origin"] != "negative_floor_half"
                or set(self.records) != set(self.generator.canonical_wnids)):
            raise ValueError("Noise atlas manifest disagrees with the approved bank and class partition")
        for field in ("seed", "pixel_sha256"):
            if len({record[field] for record in self.records.values()}) != len(self.records):
                raise ValueError(f"Duplicate noise atlas {field}")
        if any(record["seed"] != self.generator.seed_for_wnid(wnid) for wnid, record in self.records.items()):
            raise ValueError("Noise atlas seed mismatch")

    @lru_cache(maxsize=32)
    def _read(self, wnid):
        record = self.records[wnid]
        data = (self.root / f"{wnid}.png").read_bytes()
        if hashlib.sha256(data).hexdigest() != record["file_sha256"]:
            raise ValueError(f"Noise atlas file checksum mismatch for {wnid}")
        with Image.open(io.BytesIO(data)) as image:
            if image.format != "PNG" or image.mode != "RGB" or image.size != self.shape[::-1]:
                raise ValueError(f"Invalid noise atlas PNG for {wnid}")
            array = np.array(image)
        if _pixel_hash(array) != record["pixel_sha256"]:
            raise ValueError(f"Noise atlas content checksum mismatch for {wnid}")
        array.flags.writeable = False
        return array

    def verify_all(self):
        for wnid in self.records:
            if not np.array_equal(self._read(wnid), self.generator.sample(wnid, *self.shape)):
                raise ValueError(f"Noise atlas differs from the approved generator for {wnid}")

    def is_active_known(self, wnid):
        return wnid in self.known

    def sample(self, wnid, height, width, *, require_active=False):
        if require_active and not self.is_active_known(wnid):
            raise ValueError("E5 class noise is restricted to approved known training WNIDs")
        return centered_crop(self._read(wnid), height, width)
