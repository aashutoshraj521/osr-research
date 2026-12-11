"""Bounded synthetic supervised resource measurements on the selected device."""

from importlib.metadata import version
import math
import platform
from statistics import mean
import subprocess
import time

import torch
from torch.nn.functional import cross_entropy

from .engine import optimizer_and_scheduler, precision
from .model import MODEL, build_model
from .repro import initialize_rng, json_digest, write_json


MEASUREMENT = "synthetic_vit_training_steps"


def measurement_kind(model_id):
    return MEASUREMENT if model_id == MODEL else "synthetic_hiera_training_steps"


def runtime(device):
    return {
        "python": platform.python_version(), "platform": platform.platform(), "cuda": torch.version.cuda,
        "packages": {name: version(name) for name in ("torch", "torchvision", "timm", "numpy", "pyarrow", "Pillow")},
        "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "gpu_capability": list(torch.cuda.get_device_capability(device)) if device.type == "cuda" else None,
    }


def free_gpu_bytes(device):
    """Check available CUDA memory and detect the Windows preprocessing worker."""
    if platform.system() == "Windows":
        processes = subprocess.check_output(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
             "Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | "
             "Where-Object CommandLine -Match 'src[/\\\\]build\\.py| -m src\\.build( |$)' | "
             "Select-Object -ExpandProperty ProcessId"], text=True, timeout=20,
        )
        if processes.strip():
            raise InterruptedError("ImageNet preprocessing is active")
    return torch.cuda.mem_get_info(device)[0]


def resource_check(device, settings, evidence, *, classes, model_id=MODEL):
    if (not isinstance(evidence, dict) or evidence.get("schema") != 1
            or evidence.get("measurement") != measurement_kind(model_id) or evidence.get("model") != model_id
            or evidence.get("known_classes") != classes or evidence.get("runtime") != runtime(device)
            or evidence.get("recipe_sha256") != json_digest(settings)
            or type(evidence.get("warmup_updates")) is not int or evidence["warmup_updates"] < 1
            or type(evidence.get("timed_updates")) is not int or evidence["timed_updates"] < 2
            or not isinstance(evidence.get("measurements"), list)):
        raise ValueError("Provide a measured resource assessment for this recipe, class count and runtime")
    matches = [row for row in evidence["measurements"] if isinstance(row, dict)
               and row.get("micro_batch_size") == settings["micro_batch_size"]]
    if len(matches) != 1:
        raise ValueError("Resource assessment must cover the recipe micro-batch")
    row = matches[0]
    if (row.get("effective_batch_size") != settings["micro_batch_size"] * settings["accumulation"]
            or row.get("precision") != settings["precision"]
            or any(type(row.get(key)) not in (int, float) or not math.isfinite(row[key]) or row[key] <= 0
                   for key in ("forward_seconds", "backward_seconds", "update_seconds", "images_per_second"))):
        raise ValueError("Resource measurements are incomplete or inconsistent")
    if device.type == "cuda":
        allocated, reserved, free = (row.get(key) for key in
                                     ("peak_allocated_bytes", "peak_reserved_bytes", "free_before_bytes"))
        if (any(type(value) is not int for value in (allocated, reserved, free))
                or not 0 < allocated <= reserved < free
                or settings["precision"] == "bf16" and evidence.get("native_bf16") is not True):
            raise ValueError("Resource assessment lacks GPU memory headroom or native BF16 support")
        check_capacity(device, reserved)
    elif row.get("peak_reserved_bytes") is not None:
        raise ValueError("CPU resource evidence cannot report a CUDA reservation")
    return row


def check_capacity(device, reserved_bytes):
    if device.type == "cuda" and free_gpu_bytes(device) + torch.cuda.memory_reserved(device) < reserved_bytes:
        raise InterruptedError("Free CUDA capacity fell below the measured peak reservation")


def assess(settings, device, classes, batches, warmup, timed, output, *, model_id=MODEL):
    if (not batches or len(set(batches)) != len(batches) or not all(1 <= n <= 16 for n in batches)
            or not 1 <= warmup <= 5 or not 2 <= timed <= 10
            or sum(batches) * (warmup + timed) * settings["accumulation"] > 8192):
        raise ValueError("Use unique micro-batches from 1 to 16 and at most 8,192 synthetic images")
    if not 2 <= classes <= 1000 or device.type not in {"cpu", "cuda"}:
        raise ValueError("Assessment requires 2 to 1,000 known classes and a CPU or CUDA device")

    native_bf16 = None
    if device.type == "cuda":
        with torch.cuda.device(device):
            native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
        if settings["precision"] == "bf16" and not native_bf16:
            raise ValueError("The selected CUDA device lacks native BF16 support")

    rows = [measure(settings, device, classes, n, warmup, timed, model_id=model_id) for n in sorted(batches)]
    report = {"schema": 1, "measurement": measurement_kind(model_id), "model": model_id, "known_classes": classes,
              "recipe_sha256": json_digest(settings), "runtime": runtime(device), "native_bf16": native_bf16,
              "warmup_updates": warmup, "timed_updates": timed, "measurements": rows}
    write_json(output, report)
    return report


def measure(settings, device, classes, batch, warmup, timed, *, model_id=MODEL):
    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    free = None
    if device.type == "cuda":
        torch.cuda.empty_cache()
        free = free_gpu_bytes(device)
        # Conservative admission guard for this bounded synthetic probe, not a batch-size estimate.
        if free * .75 < (4 * 1024 + 512 * batch) * 1024**2:
            raise InterruptedError(f"Insufficient free CUDA memory for the bounded micro-batch {batch} probe")
    initialize_rng("resource-assessment", device)
    model = build_model(classes, drop_path_rate=settings["drop_path_rate"],
                        gradient_checkpointing=settings["gradient_checkpointing"], model_id=model_id).to(device).train()
    options = {**settings, "warmup_updates": 0}
    optimizer, _ = optimizer_and_scheduler(model, options, warmup + timed)
    dtype, scaler = precision(device, settings["precision"])
    images = torch.rand(batch, 3, 224, 224, device=device)
    labels = torch.arange(batch, device=device) % classes
    accumulation = settings["accumulation"]
    timings = []

    for iteration in range(warmup + timed):
        if iteration == warmup and device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        optimizer.zero_grad(set_to_none=True)
        forward = backward = 0.0
        for _ in range(accumulation):
            synchronize()
            start = time.perf_counter()
            with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
                loss = cross_entropy(model(images).float(), labels,
                                     label_smoothing=settings["label_smoothing"]) / accumulation
            synchronize()
            forward += time.perf_counter() - start
            start = time.perf_counter()
            (scaler.scale(loss) if scaler is not None else loss).backward()
            synchronize()
            backward += time.perf_counter() - start
        start = time.perf_counter()
        if scaler is not None:
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip"] or float("inf"),
                                      error_if_nonfinite=True)
        if scaler is None:
            optimizer.step()
        else:
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() < scale:
                raise FloatingPointError("AMP overflow during resource assessment")
        synchronize()
        if iteration >= warmup:
            timings.append((forward / accumulation, backward / accumulation, time.perf_counter() - start))

    forward, backward, update = (mean(values) for values in zip(*timings, strict=True))
    return {
        "micro_batch_size": batch, "effective_batch_size": batch * accumulation,
        "input_shape": list(images.shape), "objective": "cross_entropy",
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "optimizer_state_bytes": sum(value.numel() * value.element_size() for state in optimizer.state.values()
                                     for value in state.values() if torch.is_tensor(value)),
        "precision": settings["precision"], "free_before_bytes": free,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if free is not None else None,
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if free is not None else None,
        "forward_seconds": forward, "backward_seconds": backward, "update_seconds": update,
        "images_per_second": batch * accumulation / ((forward + backward) * accumulation + update),
    }
