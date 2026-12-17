"""Experimental E1-E5 preprocessing, geometry, bucketing, and compatibility utilities.

``sampler`` (which imports ``torch``) is loaded first to prevent Windows PyTorch
``c10.dll`` initialization errors (WinError 1114) when callers import ``experiments``
before ``torch`` alongside ``pyarrow`` and ``cv2``.
"""

from . import (
    sampler,
    bucketing,
    compatibility,
    conditions,
    diagnostics,
    exposure,
    geometry,
    noise,
    resampling,
)

__all__ = [
    "bucketing",
    "compatibility",
    "conditions",
    "diagnostics",
    "exposure",
    "geometry",
    "noise",
    "resampling",
    "sampler",
]
