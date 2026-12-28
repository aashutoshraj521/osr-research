"""Shared Windows-safe DataLoader configuration and cross-process epoch counter (BUG-026)."""

from __future__ import annotations

import platform
from typing import Any

import torch

DEFAULT_PREFETCH_FACTOR = 4


class SharedEpoch:
    """Picklable cross-process integer epoch counter safe under Windows ``spawn``.

    Allows ``persistent_workers=True`` DataLoaders to observe updated epoch numbers
    for deterministic per-epoch augmentation seeding without tearing down and
    respawning worker processes every epoch.
    """

    def __init__(self, initial: int = 0) -> None:
        self._value = torch.tensor([int(initial)], dtype=torch.int64)
        self._value.share_memory_()

    @property
    def value(self) -> int:
        return int(self._value[0].item())

    def set(self, epoch: int) -> None:
        self._value[0] = int(epoch)

    def __int__(self) -> int:
        return self.value


def worker_loader_kwargs(
    num_workers: int,
    *,
    pin_memory: bool = True,
    device_type: str = "cuda",
    prefetch_factor: int | None = None,
    persistent_workers: bool | None = None,
    multiprocessing_context: str | None = None,
) -> dict[str, Any]:
    """Return consistent, Windows-safe PyTorch DataLoader keyword arguments.

    Guarantees:
    - ``persistent_workers=(num_workers > 0)`` unless explicitly overridden, avoiding
      the severe Windows ``spawn`` teardown/respawn cliff (2.9 vs 424.9 img/s in BUG-026).
    - ``prefetch_factor`` defaults to ``DEFAULT_PREFETCH_FACTOR`` (4) when ``num_workers > 0``
      and is omitted when ``num_workers == 0`` (required by PyTorch).
    - ``pin_memory`` is enabled only when CUDA is the target device.
    - On Windows with ``num_workers > 0``, ``multiprocessing_context='spawn'``.
    """
    nw = int(num_workers)
    if nw < 0:
        raise ValueError(f"num_workers must be >= 0, got {nw}")
    kwargs: dict[str, Any] = {
        "num_workers": nw,
        "pin_memory": bool(pin_memory and device_type == "cuda"),
    }
    if nw > 0:
        persist = (nw > 0) if persistent_workers is None else bool(persistent_workers)
        pf = DEFAULT_PREFETCH_FACTOR if prefetch_factor is None else int(prefetch_factor)
        if pf < 1:
            raise ValueError(f"prefetch_factor must be >= 1 when num_workers > 0, got {pf}")
        kwargs["persistent_workers"] = persist
        kwargs["prefetch_factor"] = pf
        if multiprocessing_context is not None:
            kwargs["multiprocessing_context"] = multiprocessing_context
        elif platform.system() == "Windows":
            kwargs["multiprocessing_context"] = "spawn"
    return kwargs


def resolve_prefetch_factor(runtime_cfg: dict[str, Any], default: int = DEFAULT_PREFETCH_FACTOR) -> int:
    raw = runtime_cfg.get("prefetch_factor")
    if raw is None:
        return int(default)
    val = int(raw)
    if val < 1:
        raise ValueError(f"prefetch_factor must be >= 1, got {raw!r}")
    return val
