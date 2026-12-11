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


def seed(operation, *, source="", instance="", run="", epoch=None, stream=""):
    value = [42, operation, source, instance, run, epoch, stream]
    encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return int.from_bytes(hashlib.sha256(encoded).digest()[:4], "big")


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
