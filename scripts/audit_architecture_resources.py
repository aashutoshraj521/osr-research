"""Run a bounded, synthetic CUDA audit for one multistage or convolutional workload."""
import argparse
import json
from pathlib import Path
from statistics import mean
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch
from torch.nn import functional as F

from convnextv2.config import DEFAULT as CNX_CONFIG, load_config as convnext_config
from convnextv2.fcmae import transfer_encoder, weighted_reconstruction_terms
from convnextv2.trainer import build_model as build_convnext
from dinov3.config import DEFAULT as DINO_CONFIG, load_config as dino_config
from dinov3.data import make_masks
from dinov3.trainer import build_optimizer, make_model
from models import DinoLinearClassifier, build_classifier, forward_with_features
from standard_vit.repro import initialize_rng
from standard_vit.resources import runtime

STAGES = ("resnet50", "convnext-fcmae", "convnext-finetune", "dinov3-ssl", "dinov3-gram", "dinov3-linear")


def run(stage):
    device = torch.device("cuda:0")
    initialize_rng("architecture-audit", device)
    torch.set_num_threads(2)
    images = torch.rand(2, 3, 224, 224, device=device)
    labels = torch.tensor([0, 1], device=device)
    precision = "bf16"
    expected_features = None

    def classification():
        logits, features = forward_with_features(model, images)
        assert logits.shape == (2, 3) and features.shape == (2, expected_features)
        return F.cross_entropy(logits.float(), labels)

    if stage == "resnet50":
        model = build_classifier("resnet50", 3).to(device).train()
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-3, momentum=.9, weight_decay=1e-4)
        expected_features = 2048
        objective = classification
    elif stage.startswith("convnext-"):
        config = convnext_config(CNX_CONFIG)
        task = "pretrain" if stage.endswith("fcmae") else "finetune"
        model = build_convnext(config, 3, task).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=.05)
        if task == "pretrain":
            valid = torch.ones_like(images[:, :1], dtype=torch.bool)
            valid[..., :12] = False
            fg = torch.zeros_like(valid)
            fg[..., 32:192, 32:192] = True
            images[..., 48, 48] = 0

            def objective():
                predicted, mask = model(images, valid=valid)
                assert predicted.shape == (2, 49, 3072)
                numerator, denominator = weighted_reconstruction_terms(
                    images, predicted, mask, valid, fg, True, background_weight=0.0,
                    target_normalization="foreground")
                return numerator / denominator
        else:
            parent = build_convnext(config, 3, "pretrain").cpu()
            transfer_encoder(model.cpu(), parent.state_dict())
            del parent
            model.to(device)
            expected_features = 1024
            objective = classification
    elif stage == "dinov3-linear":
        model = build_classifier("dinov3_vitb16", 3).to(device).train()
        assert isinstance(model, DinoLinearClassifier) and not model.backbone.training
        optimizer = torch.optim.AdamW(model.head.parameters(), lr=1e-3, weight_decay=0)
        expected_features = 768
        objective = classification
        precision = "fp32"
    else:
        config = dino_config(DINO_CONFIG)
        gram = stage == "dinov3-gram"
        model = make_model(config, gram=gram).to(device).train()
        if gram:
            model.refresh_anchor()
        optimizer = build_optimizer(model, config)
        global_views = torch.rand(2, 2, 3, 224, 224, device=device)
        local = torch.rand(4, 2, 3, 96, 96, device=device)
        anchor = F.interpolate(global_views.flatten(0, 1), size=(448, 448),
                               mode="bicubic", align_corners=False).unflatten(0, (2, 2)) if gram else None
        masks = make_masks(4, (14, 14), .5, (.1, .5), 42).to(device)
        precision = "fp32"

        def objective():
            losses = model(global_views, local, masks, .07, anchor_views=anchor)
            assert all(loss.isfinite() for loss in losses.values())
            return losses["total"]

    def timestamp():
        torch.cuda.synchronize(device)
        return perf_counter()

    times = []
    for step in range(6):
        if step == 2:
            torch.cuda.reset_peak_memory_stats(device)
        optimizer.zero_grad(set_to_none=True)
        start = timestamp()
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=precision == "bf16"):
            loss = objective()
        fwd = timestamp()
        loss.backward()
        bwd = timestamp()
        assert loss.isfinite()
        assert any(p.grad is not None and p.grad.count_nonzero() and p.grad.isfinite().all()
                   for p in model.parameters() if p.requires_grad)
        update_start = timestamp()
        optimizer.step()
        if stage in ("dinov3-ssl", "dinov3-gram"):
            model.update_teacher(.992)
        done = timestamp()
        if step >= 2:
            times.append((fwd - start, bwd - fwd, done - update_start))
    fwd, bwd, opt = map(mean, zip(*times, strict=True))
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "state.pt"
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict()}, path)
        checkpoint_bytes = path.stat().st_size
    return {"stage": stage, "input": [2, 3, 224, 224], "micro_batch_size": 2, "effective_batch_size": 2,
            "precision": precision, "warmup_updates": 2, "timed_updates": 4,
            "parameters": sum(p.numel() for p in model.parameters()),
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "optimizer_state_bytes": sum(x.numel() * x.element_size() for s in optimizer.state.values()
                                         for x in s.values() if torch.is_tensor(x)),
            "measured_model_optimizer_file_bytes": checkpoint_bytes,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "forward_seconds": fwd, "backward_seconds": bwd, "update_seconds": opt,
            "images_per_second": 2 / (fwd + bwd + opt), "runtime": runtime(device)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    args = parser.parse_args()
    print(json.dumps(run(args.stage), indent=2, allow_nan=False))
