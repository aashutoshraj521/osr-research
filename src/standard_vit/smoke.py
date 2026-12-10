"""Full architecture verification with generated RGB images."""

from contextlib import ExitStack
import hashlib
from importlib.metadata import version
from pathlib import Path
import platform
import time
from unittest.mock import patch

import torch
from torch import nn

from .model import build_model, create_initial, initial_model, parameter_counts, restore_initial
from .repro import initialize_rng, write_json


def tensor_digest(model):
    checksum = hashlib.sha256()
    for name, value in model.state_dict().items():
        checksum.update(name.encode("utf-8"))
        checksum.update(memoryview(value.detach().cpu().contiguous().numpy()).cast("B"))
    return checksum.hexdigest()


def run(output, device):
    torch.set_num_threads(4)
    initialize_rng("architecture-smoke", device)
    output.mkdir(parents=True, exist_ok=False)
    known = ("synthetic-a", "synthetic-b", "synthetic-c")
    init = output / "initial.pt"
    with patch("socket.socket.connect", side_effect=AssertionError("Unexpected network access")), patch(
        "torch.load", side_effect=AssertionError("Unexpected checkpoint read during initialization")
    ):
        provenance, file_sha = create_initial(init, known, 0)
        repeated, _ = initial_model(known, 0)
        expected = tensor_digest(repeated)
        del repeated
        other, _ = initial_model(known, 1)
        if expected == tensor_digest(other):
            raise AssertionError("Independent trials unexpectedly have identical weights")
        del other
    model = build_model(len(known))
    restore_initial(model, init, file_sha, known, 0, "scratch")
    left = tensor_digest(model)
    other = build_model(len(known))
    restore_initial(other, init, file_sha, known, 0, "scratch")
    if left != expected or tensor_digest(other) != expected:
        raise AssertionError("Paired initialization differs")
    del other
    model.to(device)
    counts = parameter_counts(model)
    if counts != {"total": 85_800_963, "trainable": 85_800_963, "frozen": 0,
                  "position": 151_296, "head": 2307}:
        raise AssertionError(counts)
    if (model.patch_embed.proj.kernel_size != (16, 16)
            or model.patch_embed.proj.stride != (16, 16)
            or model.patch_embed.proj.in_channels != 3 or model.embed_dim != 768
            or model.global_pool != "token" or len(model.blocks) != 12
            or model.num_prefix_tokens != 1):
        raise AssertionError("ViT geometry differs")
    for block in model.blocks:
        if (block.attn.num_heads != 12 or block.attn.head_dim != 64 or block.attn.scale != 0.125
                or block.attn.qkv.out_features != 2304 or block.mlp.fc1.out_features != 3072
                or not isinstance(block.mlp.act, nn.GELU) or not isinstance(block.norm1, nn.LayerNorm)):
            raise AssertionError("ViT attention, MLP, or normalization differs")

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    if {id(p) for group in optimizer.param_groups for p in group["params"]} != {
        id(p) for p in model.parameters()
    }:
        raise AssertionError("Optimizer parameter coverage differs")
    selected = {
        "patch": model.patch_embed.proj.weight, "position": model.pos_embed, "cls": model.cls_token,
        **{f"block_{i}": model.blocks[i].attn.qkv.weight for i in (0, 5, 11)},
        "head": model.head.weight, "normalization": model.norm.weight,
    }
    before = {name: value.detach().clone() for name, value in selected.items()}
    tensors = {}

    def record(name):
        def hook(_module, _inputs, output):
            tensors[name] = output.detach()
        return hook

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    precision = "bf16" if device.type == "cuda" and torch.cuda.is_bf16_supported() else "fp32"
    data = torch.utils.data.TensorDataset(torch.rand(2, 3, 224, 224), torch.tensor([0, 1]))
    started = time.perf_counter()
    images, labels = next(iter(torch.utils.data.DataLoader(data, batch_size=2, pin_memory=device.type == "cuda")))
    loader_seconds = time.perf_counter() - started
    images, labels = images.to(device), labels.to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    baseline_bytes = torch.cuda.memory_allocated(device) if device.type == "cuda" else None
    with ExitStack() as stack:
        for name, module in (("patch_projection", model.patch_embed.proj), ("patches", model.patch_embed),
                             ("positioned", model.pos_drop), ("normalized", model.norm), ("cls_pool", model.fc_norm)):
            stack.callback(module.register_forward_hook(record(name)).remove)
        for index, block in enumerate(model.blocks):
            stack.callback(block.register_forward_hook(record(f"block_{index:02}")).remove)
        synchronize()
        started = time.perf_counter()
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=precision == "bf16"):
            logits = model(images)
            loss = nn.functional.cross_entropy(logits, labels)
        synchronize()
        forward_seconds = time.perf_counter() - started
        forward_bytes = torch.cuda.memory_allocated(device) if device.type == "cuda" else None
        started = time.perf_counter()
        loss.backward()
        synchronize()
        backward_seconds = time.perf_counter() - started
    patches = tensors["patches"]
    expected = torch.cat((model.cls_token.expand(2, -1, -1), patches), dim=1) + model.pos_embed
    torch.testing.assert_close(tensors["positioned"], expected, rtol=0, atol=0)
    torch.testing.assert_close(patches, tensors["patch_projection"].flatten(2).transpose(1, 2), rtol=0, atol=0)
    torch.testing.assert_close(tensors["cls_pool"], tensors["normalized"][:, 0], rtol=0, atol=0)
    shapes = {"input": list(images.shape), "logits": list(logits.shape),
              **{name: list(value.shape) for name, value in tensors.items()}}
    if (shapes["patches"] != [2, 196, 768] or shapes["positioned"] != [2, 197, 768]
            or shapes["cls_pool"] != [2, 768] or shapes["logits"] != [2, 3]
            or any(shapes[f"block_{i:02}"] != [2, 197, 768] for i in range(12))):
        raise AssertionError(shapes)
    if not loss.isfinite() or not all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters()):
        raise AssertionError("Missing or nonfinite model gradient")
    gradients = {name: value.grad.norm().item() for name, value in selected.items()}
    if not all(value > 0 for value in gradients.values()):
        raise AssertionError(gradients)
    started = time.perf_counter()
    optimizer.step()
    synchronize()
    step_seconds = time.perf_counter() - started
    changes = {name: (value.detach() - before[name]).abs().amax().item() for name, value in selected.items()}
    if not all(value > 0 for value in changes.values()):
        raise AssertionError(changes)
    optimizer_bytes = sum(value.numel() * value.element_size() for state in optimizer.state.values()
                          for value in state.values() if isinstance(value, torch.Tensor))
    total = forward_seconds + backward_seconds + step_seconds
    report = {
        "verification": "synthetic RGB only", "weights": provenance, "initial_sha256": file_sha,
        "paired_tensor_sha256": left, "shapes": shapes, "parameters": counts,
        "loss": loss.item(), "gradient_l2": gradients, "maximum_parameter_change": changes,
        "precision": precision, "device": device.type,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "python": platform.python_version(), "cuda": torch.version.cuda,
        "packages": {name: version(name) for name in ("torch", "torchvision", "timm")},
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "forward_allocation_delta_bytes": forward_bytes - baseline_bytes if forward_bytes is not None else None,
        "optimizer_tensor_bytes": optimizer_bytes, "forward_seconds": forward_seconds,
        "backward_seconds": backward_seconds, "update_seconds": step_seconds,
        "synthetic_images_per_second": 2 / total, "optimizer_updates_per_second": 1 / total,
        "loader_seconds": loader_seconds, "synthetic_loader_images_per_second": 2 / loader_seconds,
    }
    write_json(output / "smoke.json", report)
    return report
