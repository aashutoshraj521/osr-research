"""Canonical seed derivation, artifact integrity and exclusive writers."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile

import torch
import numpy as np


MASTER_SEED = 42
INITIAL_REPEATS = 1
RESERVED_ADDITIONAL_REPEAT_SEEDS = (43, 44)
RESERVED_REPEAT_SEEDS = (MASTER_SEED, *RESERVED_ADDITIONAL_REPEAT_SEEDS)
SEED_DERIVATION_VERSION = 1


def seed(operation, *, source="", instance="", run="", epoch=None, stream=""):
    value = [MASTER_SEED, operation, source, instance, run, epoch, stream]
    encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return int.from_bytes(hashlib.sha256(encoded).digest()[:4], "big")


def repeat_policy(repeat=1, *, run_prefix=""):
    """Describe the canonical master seed, repeat index, reserved label seed, and derived global seed."""
    if type(repeat) is not int or repeat < 1:
        raise ValueError(f"repeat must be a positive integer, got {repeat!r}")
    max_repeats = len(RESERVED_REPEAT_SEEDS)
    if repeat > max_repeats:
        raise ValueError(f"repeat {repeat} exceeds max_supported_repeats ({max_repeats})")
    run_id = f"{run_prefix}:repeat-{repeat}" if run_prefix else f"repeat-{repeat}"
    return {
        "master_seed": MASTER_SEED,
        "seed_derivation_version": SEED_DERIVATION_VERSION,
        "initial_repeats": INITIAL_REPEATS,
        "additional_repeats_reserved": len(RESERVED_ADDITIONAL_REPEAT_SEEDS),
        "max_supported_repeats": max_repeats,
        "reserved_additional_repeat_seeds": list(RESERVED_ADDITIONAL_REPEAT_SEEDS),
        "repeat_index": repeat,
        "reserved_repeat_seed": RESERVED_REPEAT_SEEDS[repeat - 1],
        "derived_global_seed": seed("training", run=run_id, stream="global"),
    }


def validate_repeat_policy_fields(config, *, repeats_key="repeats"):
    """Validate optional repeat-reservation metadata without rejecting historical configs."""
    repeats = config.get(repeats_key, INITIAL_REPEATS)
    if type(repeats) is not int or repeats < 1:
        raise ValueError(f"{repeats_key} must be a positive integer")
    max_repeats = config.get("max_supported_repeats", max(repeats, len(RESERVED_REPEAT_SEEDS)))
    if type(max_repeats) is not int or max_repeats < repeats:
        raise ValueError("max_supported_repeats must be an integer >= initial repeats")
    reserved = config.get("reserved_additional_repeat_seeds")
    if reserved is not None:
        if (not isinstance(reserved, list) or any(type(v) is not int or v < 0 for v in reserved)
                or len(set(reserved)) != len(reserved)):
            raise ValueError("reserved_additional_repeat_seeds must be a list of unique nonnegative integers")
        if MASTER_SEED in reserved:
            raise ValueError("reserved_additional_repeat_seeds must be distinct from master_seed 42")
    return max_repeats


class WorkerInit:
    """Picklable DataLoader worker initializer deriving independent uint32 seeds per worker."""

    def __init__(self, run, epoch=None):
        self.run = str(run)
        self.epoch = None if epoch is None else int(epoch)

    def __call__(self, worker_id):
        value = seed("dataloader_worker", run=self.run, epoch=self.epoch, stream=str(int(worker_id)))
        random.seed(value)
        np.random.seed(value)
        torch.manual_seed(value)


def make_worker_init_fn(run, epoch=None):
    return WorkerInit(run, epoch)


def initialize_rng(run, device):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    value = seed("training", run=run, stream="global")
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(value)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def capture_rng(device, sampler):
    algorithm, keys, offset, gaussian, cached = np.random.get_state()
    return {
        "python": random.getstate(), "numpy": (algorithm, keys.tolist(), offset, gaussian, cached),
        "torch": torch.get_rng_state(), "sampler": sampler.get_state(),
        "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
    }


def restore_rng(state, sampler, device):
    if len(state["cuda"]) != (torch.cuda.device_count() if device.type == "cuda" else 0):
        raise ValueError("Checkpoint CUDA topology differs")
    random.setstate(state["python"])
    algorithm, keys, *rest = state["numpy"]
    np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32), *rest))
    torch.set_rng_state(state["torch"])
    sampler.set_state(state["sampler"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_digest(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def atomic_write(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".tmp",
                                         delete=False) as stream:
            temporary = Path(stream.name)
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_json(path, value):
    atomic_write(path, lambda stream: stream.write(
        (json.dumps(value, indent=2, allow_nan=False) + "\n").encode("utf-8")))


@contextmanager
def exclusive_writer(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise PermissionError(f"An active writer holds {path}") from error
        yield


def bind_initialization(directory, fingerprint):
    path = directory / "initialization.json"
    with exclusive_writer(directory / "initialization.lock"):
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8"))["sha256"] != fingerprint:
                raise ValueError("Both conditions must start from identical parameters and buffers")
        else:
            write_json(path, {"sha256": fingerprint})
