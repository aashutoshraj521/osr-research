"""Count-weighted masked reconstruction diagnostics and optional PNG panels."""

import torch
from PIL import Image, ImageDraw
from torchvision.transforms import functional as TF

from standard_vit.repro import atomic_write

from .evaluate import batches_for
from .fcmae import patch_grid, reconstruction_error, spatial_mask, unpatchify
from .trainer import mask_batch


def image_rgb(tensor, settings):
    mean = tensor.new_tensor(settings["mean"])[None, :, None, None]
    std = tensor.new_tensor(settings["std"])[None, :, None, None]
    return tensor * std + mean


def save_panels(path, source, visible, reconstruction, hidden, segment, error, valid):
    height, width = source.shape[-2:]
    error = (error.clamp(min=0).sqrt() * 4).clamp(max=1) * hidden * valid
    if segment is None:
        heat = error.expand(3, -1, -1)
        segmentation = torch.zeros_like(hidden)
    else:
        heat = torch.cat((error * segment, error * ~segment, torch.zeros_like(error)), dim=0)
        segmentation = segment
    panels = (("Input RGB", source), ("Random mask (valid pixels)", hidden & valid),
              ("Masked encoder input", visible), ("Diagnostic reconstruction", reconstruction),
              ("Target-instance mask" if segment is not None else "Mask unavailable", segmentation),
              ("RGB RMSE (red FG, green BG)" if segment is not None else "Masked RGB RMSE", heat))
    canvas = Image.new("RGB", (width * 3, (height + 18) * 2))
    draw = ImageDraw.Draw(canvas)
    for i, (label, tensor) in enumerate(panels):
        left, top = (i % 3) * width, (i // 3) * (height + 18)
        draw.text((left + 2, top + 2), label, fill="white")
        canvas.paste(TF.to_pil_image(tensor.float().clamp(0, 1).cpu()).convert("RGB"), (left, top + 18))
    atomic_write(path, lambda stream: canvas.save(stream, format="PNG"))


@torch.inference_mode()
def reconstruct(model, dataset, base, device, *, grid_dir=None, grids=0):
    sums = {name: [0, 0.0, 0.0] for name in ("all", "foreground", "background")}
    valid_count = covered_masked = covered_images = saved = 0
    patch_error = 0.0
    patch_count = 0
    panels = []
    settings = base["recipe"]["input"]
    model.eval()
    for batch in batches_for(dataset, base, device):
        image = batch["image"].to(device)
        valid = batch["valid"].to(device)
        hidden = mask_batch(batch, model.mask_ratio)[0].to(device)
        pixel_mask = spatial_mask(hidden, 32)
        masked = valid & pixel_mask
        grid = patch_grid(*image.shape[-2:])
        prediction, _ = model(image, hidden=hidden, valid=valid)
        squared, elements, mean, inv_std = reconstruction_error(image, prediction, valid, model.norm_pix_loss)
        count = elements.sum(-1)
        scored = hidden.flatten(1) & (count > 0)
        patch_count += int(scored.sum())
        patch_mse = squared.sum(-1) / count.clamp_min(1)
        patch_error += float(patch_mse.masked_fill(~scored, 0).sum(dtype=torch.float64))
        objective_error = unpatchify(squared, grid).mean(1, keepdim=True)
        rgb_patches = prediction.float() / inv_std + mean if model.norm_pix_loss else prediction.float()
        source = image_rgb(image, settings)
        reconstructed = image_rgb(unpatchify(rgb_patches, grid), settings)
        rgb_error = (reconstructed - source).square().mean(1, keepdim=True)
        has_mask = batch["has_segment"].to(device)[:, None, None, None]
        segment = batch["segment"].to(device)[:, None]
        covered = masked & has_mask
        covered_images += int(has_mask.sum())
        covered_masked += int(covered.sum())
        valid_count += int(valid.sum())
        for key, selection in (("all", masked), ("foreground", covered & segment),
                               ("background", covered & ~segment)):
            sums[key][0] += int(selection.sum())
            sums[key][1] += float(objective_error.masked_fill(~selection, 0).sum(dtype=torch.float64))
            sums[key][2] += float(rgb_error.masked_fill(~selection, 0).sum(dtype=torch.float64))
        if saved < grids:
            visible = image_rgb(image.masked_fill(pixel_mask, 0), settings).masked_fill(pixel_mask, 0)
            composite = torch.where(pixel_mask, reconstructed, source)
            for i in range(min(grids - saved, len(image))):
                filename = f"{saved:04d}.png"
                save_panels(grid_dir / filename, source[i], visible[i], composite[i],
                            pixel_mask[i], segment[i] if bool(has_mask[i]) else None, rgb_error[i], valid[i])
                panels.append({"image": filename, "instance_id": batch["instance_id"][i]})
                saved += 1
    results = {}
    for key, (count, objective, rgb) in sums.items():
        denominator = sums["all"][0] if key == "all" else covered_masked
        results[key] = {
            "masked_pixels": count if key == "all" or covered_images else None,
            "proportion_of_covered_masked_pixels": count / denominator if denominator else None,
            "target_space_mse": objective / count if count else None,
            "diagnostic_rgb_mse": rgb / count if count else None,
        }
    return {
        "results": results, "valid_evaluated_pixels": valid_count, "mask_covered_images": covered_images,
        "mask_covered_masked_pixels": covered_masked, "images": len(dataset), "saved_grids": saved,
        "grids": panels, "masked_patches": patch_count,
        "masked_patch_objective_mse": patch_error / patch_count if patch_count else None,
        "target_space": "patch-normalized standardized RGB" if model.norm_pix_loss else "standardized RGB",
        "rgb_uses_ground_truth_patch_statistics": model.norm_pix_loss,
        "segment_definition": "target instance and its complement, within images with stored masks",
    }
