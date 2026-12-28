"""WNID-keyed deterministic class-specific synthetic noise generation for E5.

NOTE: The synthetic noise distribution (`symmetric_binary_0_255`) and channel
policy (`identical_rgb`) remain configurable and explicitly marked
``PENDING_RESEARCH_REVIEW`` in ``docs/EXPERIMENT_PLAN.md``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import loadmat

PENDING_REVIEW_STATUS = "PENDING_RESEARCH_REVIEW"
DEFAULT_ALGORITHM = "sha256_coord_tile_v1"
DEFAULT_NOISE_VERSION = "v1"
DEFAULT_MASTER_SEED = 42
DEFAULT_DISTRIBUTION = "symmetric_binary_0_255"
DEFAULT_CHANNEL_POLICY = "identical_rgb"
DEFAULT_CROP_RULE = "top_left"
DEFAULT_TILE_SIZE = 64
DEFAULT_REFERENCE_SHAPE = (224, 224)

ALLOWED_DISTRIBUTIONS = (
    "symmetric_binary_0_255",
    "uniform_uint8",
    "gaussian_clamped_uint8",
)
ALLOWED_CHANNEL_POLICIES = (
    "identical_rgb",
    "independent_rgb",
)
ALLOWED_CROP_RULES = (
    "top_left",
    "centered_origin",
)

_WNID_RE = re.compile(r"n\d{8}")
_DEFAULT_WNID_SOURCES = (
    Path("C:/OSR-Training/acquisition/devkit/data/meta.mat"),
    Path("C:/OSR-Training/acquisition/inventory/train.json"),
    Path("D:/OSR-Datasets/devkit/data/meta.mat"),
    Path("D:/OSR-Datasets/inventory/train.json"),
)


def validate_wnid(wnid: str) -> str:
    """Validate canonical ImageNet WNID format ``n########``."""
    if not isinstance(wnid, str) or _WNID_RE.fullmatch(wnid) is None:
        raise ValueError(f"Invalid ImageNet WNID format: {wnid!r}")
    return wnid


def seed_v1(
    operation: str,
    source: str = "",
    instance: str = "",
    run: str = "",
    epoch: int | None = None,
    stream: str = "",
    *,
    master_seed: int = DEFAULT_MASTER_SEED,
) -> int:
    """Canonical SHA-256 32-bit big-endian seed derivation compatible with ``vision.seed``."""
    if isinstance(master_seed, bool) or not isinstance(master_seed, int):
        raise ValueError(f"master_seed must be an int, got {master_seed!r}")
    payload = json.dumps(
        [master_seed, operation, source, instance, run, epoch, stream],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def derive_wnid_seed(
    wnid: str,
    *,
    noise_version: str = DEFAULT_NOISE_VERSION,
    algorithm: str = DEFAULT_ALGORITHM,
    master_seed: int = DEFAULT_MASTER_SEED,
) -> int:
    """Derive a per-WNID uint32 seed solely from ``(wnid, noise_version, algorithm, master_seed)``.

    Independent of image_id, instance_id, epoch, batch_pos, worker_id, active split,
    and execution order.
    """
    clean_wnid = validate_wnid(wnid)
    if not isinstance(noise_version, str) or not noise_version:
        raise ValueError("noise_version must be a non-empty string")
    if not isinstance(algorithm, str) or not algorithm:
        raise ValueError("algorithm must be a non-empty string")
    return seed_v1(
        f"e5_class_noise:{algorithm}",
        source=clean_wnid,
        instance="",
        run=noise_version,
        epoch=None,
        stream="class_noise",
        master_seed=master_seed,
    )


def load_canonical_wnids(
    source: Path | str | Iterable[str] | Mapping[str, Any] | None = None,
    *,
    expected_count: int | None = 1000,
) -> tuple[str, ...]:
    """Load and validate canonical ILSVRC2012 WNIDs from devkit, inventory, or explicit iterable."""
    resolved = source
    if resolved is None:
        for candidate in _DEFAULT_WNID_SOURCES:
            if candidate.exists():
                resolved = candidate
                break
        if resolved is None:
            raise FileNotFoundError(
                "No canonical WNID source provided and neither D:/OSR-Datasets/devkit/data/meta.mat "
                "nor D:/OSR-Datasets/inventory/train.json was found."
            )

    raw_wnids: list[str]
    if isinstance(resolved, (str, Path)):
        path = Path(resolved)
        if path.is_dir():
            meta_candidate = path / "meta.mat"
            if meta_candidate.is_file():
                path = meta_candidate
            else:
                raise FileNotFoundError(f"Expected meta.mat inside directory {path}")
        if not path.is_file():
            raise FileNotFoundError(f"WNID source file not found: {path}")

        suffix = path.suffix.lower()
        if suffix == ".mat":
            meta = loadmat(path, squeeze_me=True, struct_as_record=False)["synsets"]
            raw_wnids = [str(s.WNID) for s in meta if int(s.num_children) == 0]
        elif suffix == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
            raw_wnids = _extract_wnids_from_mapping_or_seq(data)
        else:
            raw_wnids = [tok.strip() for tok in path.read_text(encoding="utf-8").split() if tok.strip()]
    elif isinstance(resolved, Mapping):
        raw_wnids = _extract_wnids_from_mapping_or_seq(resolved)
    elif isinstance(resolved, Iterable):
        raw_wnids = [str(w) for w in resolved]
    else:
        raise TypeError(f"Unsupported WNID source type: {type(resolved)!r}")

    validated = [validate_wnid(w) for w in raw_wnids]
    unique_sorted = tuple(sorted(set(validated)))
    if len(unique_sorted) != len(validated):
        raise ValueError(f"Duplicate WNIDs found in source ({len(validated)} total, {len(unique_sorted)} unique)")
    if expected_count is not None and len(unique_sorted) != int(expected_count):
        raise ValueError(f"Expected {int(expected_count)} canonical WNIDs, got {len(unique_sorted)}")
    return unique_sorted


def _extract_wnids_from_mapping_or_seq(data: Any) -> list[str]:
    if isinstance(data, list):
        return [str(x) for x in data]
    if not isinstance(data, Mapping):
        raise ValueError("JSON WNID source must be a list or object")
    if "candidate_wnid_counts" in data and isinstance(data["candidate_wnid_counts"], Mapping):
        return [str(k) for k in data["candidate_wnid_counts"].keys()]
    if "wnids" in data and isinstance(data["wnids"], list):
        return [str(x) for x in data["wnids"]]
    if "classes" in data and isinstance(data["classes"], Mapping):
        return [str(k) for k in data["classes"].keys()]
    if all(isinstance(k, str) and _WNID_RE.fullmatch(k) for k in data.keys()):
        return list(data.keys())
    raise ValueError("Could not locate WNIDs in JSON structure")


def _generate_tile(
    *,
    domain: str,
    key: str,
    noise_version: str,
    algorithm: str,
    master_seed: int,
    distribution: str,
    channel_policy: str,
    tile_y: int,
    tile_x: int,
    tile_size: int,
    gaussian_std: float,
) -> np.ndarray:
    payload = json.dumps(
        [
            int(master_seed),
            domain,
            key,
            noise_version,
            algorithm,
            distribution,
            channel_policy,
            int(tile_y),
            int(tile_x),
            int(tile_size),
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    rng = np.random.Generator(np.random.PCG64(int.from_bytes(digest, "big")))

    shape = (tile_size, tile_size) if channel_policy == "identical_rgb" else (tile_size, tile_size, 3)
    if distribution == "symmetric_binary_0_255":
        arr = rng.integers(0, 2, size=shape, dtype=np.uint8) * np.uint8(255)
    elif distribution == "uniform_uint8":
        arr = rng.integers(0, 256, size=shape, dtype=np.uint8)
    elif distribution == "gaussian_clamped_uint8":
        arr = np.clip(np.rint(rng.normal(127.5, gaussian_std, size=shape)), 0.0, 255.0).astype(np.uint8)
    else:
        raise ValueError(f"Unsupported noise distribution: {distribution!r}")

    if channel_policy == "identical_rgb":
        return np.repeat(arr[..., None], 3, axis=2)
    return arr


def _sample_coordinate_field(
    *,
    domain: str,
    key: str,
    height: int,
    width: int,
    noise_version: str,
    algorithm: str,
    master_seed: int,
    distribution: str,
    channel_policy: str,
    crop_rule: str,
    tile_size: int,
    gaussian_std: float,
) -> np.ndarray:
    if isinstance(height, bool) or isinstance(width, bool) or height < 1 or width < 1:
        raise ValueError(f"height and width must be positive integers, got ({height!r}, {width!r})")
    if distribution not in ALLOWED_DISTRIBUTIONS:
        raise ValueError(f"Unsupported distribution {distribution!r}; expected one of {ALLOWED_DISTRIBUTIONS}")
    if channel_policy not in ALLOWED_CHANNEL_POLICIES:
        raise ValueError(f"Unsupported channel_policy {channel_policy!r}; expected one of {ALLOWED_CHANNEL_POLICIES}")
    if crop_rule not in ALLOWED_CROP_RULES:
        raise ValueError(f"Unsupported crop_rule {crop_rule!r}; expected one of {ALLOWED_CROP_RULES}")
    if tile_size < 1:
        raise ValueError(f"tile_size must be >= 1, got {tile_size!r}")

    y0 = 0 if crop_rule == "top_left" else -(height // 2)
    x0 = 0 if crop_rule == "top_left" else -(width // 2)
    y1 = y0 + height
    x1 = x0 + width

    ty0 = y0 // tile_size
    ty1 = (y1 - 1) // tile_size
    tx0 = x0 // tile_size
    tx1 = (x1 - 1) // tile_size

    out = np.empty((height, width, 3), dtype=np.uint8)
    for ty in range(ty0, ty1 + 1):
        tile_y_start = ty * tile_size
        sy0 = max(y0, tile_y_start)
        sy1 = min(y1, tile_y_start + tile_size)
        dy0, dy1 = sy0 - y0, sy1 - y0
        ly0, ly1 = sy0 - tile_y_start, sy1 - tile_y_start

        for tx in range(tx0, tx1 + 1):
            tile_x_start = tx * tile_size
            sx0 = max(x0, tile_x_start)
            sx1 = min(x1, tile_x_start + tile_size)
            dx0, dx1 = sx0 - x0, sx1 - x0
            lx0, lx1 = sx0 - tile_x_start, sx1 - tile_x_start

            tile = _generate_tile(
                domain=domain,
                key=key,
                noise_version=noise_version,
                algorithm=algorithm,
                master_seed=master_seed,
                distribution=distribution,
                channel_policy=channel_policy,
                tile_y=ty,
                tile_x=tx,
                tile_size=tile_size,
                gaussian_std=gaussian_std,
            )
            out[dy0:dy1, dx0:dx1] = tile[ly0:ly1, lx0:lx1]
    return out


def sample_independent_noise(
    noise_key: str,
    height: int,
    width: int,
    *,
    domain: str = "e5_eval_independent_noise_tile",
    noise_version: str = DEFAULT_NOISE_VERSION,
    algorithm: str = DEFAULT_ALGORITHM,
    master_seed: int = DEFAULT_MASTER_SEED,
    distribution: str = DEFAULT_DISTRIBUTION,
    channel_policy: str = DEFAULT_CHANNEL_POLICY,
    crop_rule: str = DEFAULT_CROP_RULE,
    tile_size: int = DEFAULT_TILE_SIZE,
    gaussian_std: float = 64.0,
) -> np.ndarray:
    """Sample deterministic class-independent noise for evaluation/unseen-noise modes."""
    if not isinstance(noise_key, str) or not noise_key:
        raise ValueError("noise_key must be a non-empty string")
    if domain == "e5_class_noise_tile":
        raise ValueError("Class-independent noise must use a separate domain from WNID class noise")
    return _sample_coordinate_field(
        domain=domain,
        key=noise_key,
        height=height,
        width=width,
        noise_version=noise_version,
        algorithm=algorithm,
        master_seed=master_seed,
        distribution=distribution,
        channel_policy=channel_policy,
        crop_rule=crop_rule,
        tile_size=tile_size,
        gaussian_std=gaussian_std,
    )


@dataclass(frozen=True)
class ClassNoiseConfig:
    """Configuration for WNID-keyed E5 noise generation (marked PENDING_RESEARCH_REVIEW)."""

    noise_version: str = DEFAULT_NOISE_VERSION
    algorithm: str = DEFAULT_ALGORITHM
    master_seed: int = DEFAULT_MASTER_SEED
    distribution: str = DEFAULT_DISTRIBUTION
    channel_policy: str = DEFAULT_CHANNEL_POLICY
    crop_rule: str = DEFAULT_CROP_RULE
    tile_size: int = DEFAULT_TILE_SIZE
    gaussian_std: float = 64.0
    reference_shape: tuple[int, int] = DEFAULT_REFERENCE_SHAPE
    review_status: str = PENDING_REVIEW_STATUS

    def validate(self) -> None:
        if not isinstance(self.noise_version, str) or not self.noise_version:
            raise ValueError("noise_version must be non-empty")
        if not isinstance(self.algorithm, str) or not self.algorithm:
            raise ValueError("algorithm must be non-empty")
        if isinstance(self.master_seed, bool) or not isinstance(self.master_seed, int):
            raise ValueError("master_seed must be an int")
        if self.distribution not in ALLOWED_DISTRIBUTIONS:
            raise ValueError(f"Unsupported distribution: {self.distribution!r}")
        if self.channel_policy not in ALLOWED_CHANNEL_POLICIES:
            raise ValueError(f"Unsupported channel_policy: {self.channel_policy!r}")
        if self.crop_rule not in ALLOWED_CROP_RULES:
            raise ValueError(f"Unsupported crop_rule: {self.crop_rule!r}")
        if self.tile_size < 1:
            raise ValueError("tile_size must be >= 1")
        if self.gaussian_std <= 0:
            raise ValueError("gaussian_std must be > 0")
        rh, rw = self.reference_shape
        if rh < 1 or rw < 1:
            raise ValueError("reference_shape dimensions must be >= 1")


class ClassNoiseGenerator:
    """Deterministic WNID-keyed coordinate-field noise generator for all 1,000 ILSVRC2012 classes.

    Coordinate convention (``crop_rule``):
    - ``"top_left"`` (default): pixel ``(y, x)`` maps directly to canonical field coordinate
      ``(y, x)`` for ``0 <= y < height``, ``0 <= x < width``. Any two shapes ``(H1, W1)`` and
      ``(H2, W2)`` share the exact bit-identical sub-region ``[0:min(H1, H2), 0:min(W1, W2)]``
      without any interpolation or resizing.
    - ``"centered_origin"``: pixel ``(y, x)`` maps to ``(y - height // 2, x - width // 2)``
      around the canonical origin ``(0, 0)``, aligning centered regions across sizes.
    """

    def __init__(
        self,
        canonical_wnids: Path | str | Sequence[str] | Mapping[str, Any] | None = None,
        *,
        active_known_wnids: Collection[str] | None = None,
        config: ClassNoiseConfig | None = None,
        expected_canonical_count: int | None = 1000,
    ) -> None:
        self.config = config or ClassNoiseConfig()
        self.config.validate()
        self.canonical_wnids: tuple[str, ...] = load_canonical_wnids(
            canonical_wnids, expected_count=expected_canonical_count
        )
        self._canonical_set: frozenset[str] = frozenset(self.canonical_wnids)

        if active_known_wnids is None:
            self.active_known_wnids: tuple[str, ...] = self.canonical_wnids
        else:
            active_clean = tuple(sorted({validate_wnid(w) for w in active_known_wnids}))
            if not active_clean:
                raise ValueError("active_known_wnids cannot be empty when explicitly supplied")
            unknown = set(active_clean) - self._canonical_set
            if unknown:
                raise ValueError(f"active_known_wnids contains WNIDs outside canonical mapping: {sorted(unknown)[:5]}")
            self.active_known_wnids = active_clean
        self._active_set: frozenset[str] = frozenset(self.active_known_wnids)

        # Deterministic seed map across all canonical WNIDs (invariant to active_known_wnids).
        self.per_wnid_seed: dict[str, int] = {
            w: derive_wnid_seed(
                w,
                noise_version=self.config.noise_version,
                algorithm=self.config.algorithm,
                master_seed=self.config.master_seed,
            )
            for w in self.canonical_wnids
        }

    def is_active_known(self, wnid: str) -> bool:
        return validate_wnid(wnid) in self._active_set

    def seed_for_wnid(self, wnid: str) -> int:
        clean = validate_wnid(wnid)
        if clean not in self._canonical_set:
            raise KeyError(f"WNID {clean!r} is not in canonical_wnids")
        return self.per_wnid_seed[clean]

    def sample(
        self,
        wnid: str,
        height: int,
        width: int,
        *,
        require_active: bool = False,
    ) -> np.ndarray:
        """Return uint8 ``(height, width, 3)`` deterministic noise for ``wnid`` without interpolation."""
        clean = validate_wnid(wnid)
        if clean not in self._canonical_set:
            raise KeyError(f"WNID {clean!r} is not in canonical_wnids")
        if require_active and clean not in self._active_set:
            raise ValueError(f"WNID {clean!r} is not in active_known_wnids")
        return _sample_coordinate_field(
            domain="e5_class_noise_tile",
            key=clean,
            height=height,
            width=width,
            noise_version=self.config.noise_version,
            algorithm=self.config.algorithm,
            master_seed=self.config.master_seed,
            distribution=self.config.distribution,
            channel_policy=self.config.channel_policy,
            crop_rule=self.config.crop_rule,
            tile_size=self.config.tile_size,
            gaussian_std=self.config.gaussian_std,
        )

    def pattern_sha256(
        self,
        wnid: str,
        *,
        shape: tuple[int, int] | None = None,
    ) -> str:
        ref_h, ref_w = shape or self.config.reference_shape
        arr = self.sample(wnid, ref_h, ref_w, require_active=False)
        return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()

    def build_manifest(
        self,
        *,
        reference_shape: tuple[int, int] | None = None,
        strict: bool = True,
    ) -> dict[str, Any]:
        """Build complete noise manifest and verify zero seed/pattern collisions across all WNIDs."""
        ref_h, ref_w = reference_shape or self.config.reference_shape
        seeds = dict(self.per_wnid_seed)
        patterns = {w: self.pattern_sha256(w, shape=(ref_h, ref_w)) for w in self.canonical_wnids}

        seed_collisions = len(seeds) - len(set(seeds.values()))
        pattern_collisions = len(patterns) - len(set(patterns.values()))
        duplicate_check_passed = (seed_collisions == 0) and (pattern_collisions == 0)
        if strict and not duplicate_check_passed:
            raise RuntimeError(
                f"Noise collision detected: seed_collisions={seed_collisions}, "
                f"pattern_collisions={pattern_collisions}"
            )

        return {
            "schema": 1,
            "review_status": self.config.review_status,
            "algorithm": self.config.algorithm,
            "version": self.config.noise_version,
            "master_seed": self.config.master_seed,
            "distribution": self.config.distribution,
            "channel_policy": self.config.channel_policy,
            "crop_rule": self.config.crop_rule,
            "tile_size": self.config.tile_size,
            "reference_shape": [int(ref_h), int(ref_w)],
            "canonical_class_count": len(self.canonical_wnids),
            "active_known_count": len(self.active_known_wnids),
            "active_known_wnids": list(self.active_known_wnids),
            "per_wnid_seed": seeds,
            "pattern_sha256": patterns,
            "seed_collision_count": seed_collisions,
            "pattern_collision_count": pattern_collisions,
            "duplicate_check_passed": duplicate_check_passed,
        }

    def save_manifest(
        self,
        path: Path | str,
        *,
        reference_shape: tuple[int, int] | None = None,
        strict: bool = True,
    ) -> dict[str, Any]:
        manifest = self.build_manifest(reference_shape=reference_shape, strict=strict)
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(out_path.suffix + ".part")
        try:
            with tmp.open("wb") as f:
                f.write((json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8"))
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, out_path)
        finally:
            tmp.unlink(missing_ok=True)
        return manifest
