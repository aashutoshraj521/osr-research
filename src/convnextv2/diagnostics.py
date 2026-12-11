"""Count-weighted masked reconstruction diagnostics and optional PNG panels."""

from collections import Counter

import torch
from PIL import Image, ImageDraw
from torchvision.transforms import functional as TF

from standard_vit.repro import atomic_write

from .config import loss_settings
from .evaluate import batches_for
from .fcmae import patch_grid, reconstruction_error, spatial_mask, unpatchify
from .trainer import mask_batch, mask_coverage, summarize_coverage


def image_rgb(tensor, settings):
    mean = tensor.new_tensor(settings["mean"])[None, :, None, None]
    std = tensor.new_tensor(settings["std"])[None, :, None, None]
    return tensor * std + mean


def save_panels(path, source, foreground, hidden, visible, reconstruction, fg_only, weights, fg_error,
                *, has_mask, weighted):
    height, width = source.shape[-2:]
    panel_width = max(width, 154)
    panels = (("Input RGB", source), ("Target instance" if has_mask else "Mask unavailable", foreground),
              ("Random patch mask", hidden), ("Masked encoder input", visible),
              ("Diagnostic reconstruction", reconstruction), ("Foreground only", fg_only),
              ("Effective weights" if weighted else "Scored pixels", weights),
              ("Foreground RGB RMSE", fg_error))
    canvas = Image.new("RGB", (panel_width * 4, (height + 18) * 2))
    draw = ImageDraw.Draw(canvas)
    for i, (label, tensor) in enumerate(panels):
        left, top = (i % 4) * panel_width, (i // 4) * (height + 18)
        draw.text((left + 2, top + 2), label, fill="white")
        canvas.paste(TF.to_pil_image(tensor.float().clamp(0, 1).cpu()).convert("RGB"), (left, top + 18))
    atomic_write(path, lambda stream: canvas.save(stream, format="PNG"))


@torch.inference_mode()
def reconstruct(model, dataset, base, device, *, grid_dir=None, grids=0):
    if not len(dataset):
        raise ValueError("Reconstruction diagnostics require a nonempty partition")
    sums = {name: [0, 0.0, 0.0] for name in ("all", "foreground", "background")}
    coverage = Counter()
    valid_count = saved = 0
    patch_error = 0.0
    panels = []
    settings = base["recipe"]["input"]
    objective = loss_settings(base["recipe"])
    weighted = objective["reconstruction_loss"] == "foreground_weighted"
    background_weight = objective["background_weight"]
    fg_norm = objective["target_normalization"] == "foreground"
    score_background = not weighted or background_weight > 0
    model.eval()
    for batch in batches_for(dataset, base, device):
        hidden, _ = mask_batch(batch, model.mask_ratio)
        coverage.update(mask_coverage(batch, hidden))
        image = batch["image"].to(device)
        valid = batch["valid"].to(device)
        hidden = hidden.to(device)
        pixel_mask = spatial_mask(hidden, 32)
        masked = valid & pixel_mask
        grid = patch_grid(*image.shape[-2:])
        prediction, _ = model(image, hidden=hidden, valid=valid)
        segment = batch["foreground_mask"].to(device)
        has_mask = batch["has_segment"].to(device)[:, None, None, None]
        squared, elements, mean, inv_std = reconstruction_error(
            image, prediction, valid, model.norm_pix_loss,
            foreground=segment if fg_norm else None, normalize_background=score_background,
        )
        if not fg_norm:
            count = elements.sum(-1)
            scored = hidden.flatten(1) & (count > 0)
            patch_mse = squared.sum(-1) / count.clamp_min(1)
            patch_error += float(patch_mse.masked_fill(~scored, 0).sum(dtype=torch.float64))
        objective_error = unpatchify(squared, grid).mean(1, keepdim=True)
        rgb_patches = prediction.float() / inv_std + mean if model.norm_pix_loss else prediction.float()
        source = image_rgb(image, settings)
        reconstructed = image_rgb(unpatchify(rgb_patches, grid), settings)
        rgb_error = (reconstructed - source).square().mean(1, keepdim=True)
        foreground = masked & has_mask & segment
        background = masked & has_mask & ~segment if score_background else torch.zeros_like(masked)
        scored_pixels = masked if score_background else foreground
        valid_count += int(valid.sum())
        for key, selection in (("all", scored_pixels), ("foreground", foreground), ("background", background)):
            sums[key][0] += int(selection.sum())
            sums[key][1] += float(objective_error.masked_fill(~selection, 0).sum(dtype=torch.float64))
            sums[key][2] += float(rgb_error.masked_fill(~selection, 0).sum(dtype=torch.float64))
        if saved < grids:
            visible = source.masked_fill(pixel_mask, 0)
            composite = torch.where(pixel_mask, reconstructed.masked_fill(~scored_pixels, 0), source)
            fg_only = composite.masked_fill(~segment, 0)
            weights = foreground.float() + background.float() * background_weight if weighted else masked.float()
            fg_error = rgb_error.masked_fill(~foreground, 0).sqrt().mul(4)
            for i in range(min(grids - saved, len(image))):
                filename = f"{saved:04d}.png"
                save_panels(grid_dir / filename, source[i], segment[i], masked[i], visible[i], composite[i],
                            fg_only[i], weights[i], fg_error[i], has_mask=bool(has_mask[i]), weighted=weighted)
                panels.append({"image": filename, "instance_id": batch["instance_id"][i]})
                saved += 1
    results = {}
    for key, (count, error, rgb) in sums.items():
        if key == "all":
            masked_count = denominator_count = coverage["masked_valid_pixels"]
        else:
            masked_count = coverage[f"masked_{key}_pixels"] if coverage["samples_with_masks"] else None
            denominator_count = coverage["masked_pixels_with_masks"]
        results[key] = {
            "masked_pixels": masked_count,
            "proportion_of_covered_masked_pixels": masked_count / denominator_count if denominator_count else None,
            "evaluated_masked_pixels": count,
            "target_space_mse": error / count if count else None,
            "diagnostic_rgb_mse": rgb / count if count else None,
        }
    standard_count = coverage["masked_eligible_patches"]
    standard_mse = patch_error / standard_count if standard_count and not fg_norm else None
    if weighted:
        fg_count, fg_error, _ = sums["foreground"]
        bg_count, bg_error, _ = sums["background"]
        denominator = fg_count + background_weight * bg_count
        weighted_mse = (fg_error + background_weight * bg_error) / denominator if denominator else None
    else:
        denominator = standard_count
        weighted_mse = None
    return {
        **objective, "results": results, "mask_coverage": summarize_coverage(coverage),
        "mask_covered_images": coverage["samples_with_masks"],
        "mask_covered_masked_pixels": coverage["masked_pixels_with_masks"], "masked_patches": standard_count,
        "valid_evaluated_pixels": valid_count, "images": len(dataset), "saved_grids": saved, "grids": panels,
        "masked_patch_objective_mse": standard_mse, "weighted_reconstruction_objective": weighted_mse,
        "active_reconstruction_objective": weighted_mse if weighted else standard_mse,
        "effective_reconstruction_denominator": denominator,
        "background_reconstruction_supervised": score_background,
        "target_space": "patch-normalized standardized RGB" if model.norm_pix_loss else "standardized RGB",
        "rgb_uses_ground_truth_patch_statistics": model.norm_pix_loss,
        "segment_definition": "target instance and its complement, within images with stored masks",
    }
