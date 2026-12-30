"""Pooled feature analysis and native-mask diagnostics for fixed checkpoints."""

import random
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import torch
import numpy as np
from PIL import Image
from torch.nn import functional as F

from ablation import composite, letterbox, matched
from models.classification import forward_with_features
from storage import decode, load_final_sample, reconstruct_native_mask
from .config import read_json
from .data import InputTransform
from .metrics import knownness
from .repro import seed


def difficulty_subsets(rows):
    categories = sorted({row["difficulty"] for row in rows
                         if row["partition"] == "unknown_test" and row["difficulty"]})
    known = [row for row in rows if row["partition"] == "known_test"]
    return {category: known + [row for row in rows if row["partition"] == "unknown_test"
                               and row["difficulty"] == category] for category in categories}


def class_geometry(features, labels):
    if len(features) == 0 or len(features) != len(labels) or (labels < 0).any():
        raise ValueError("Class geometry requires aligned known features")
    means, compactness = [], {}
    for label in torch.unique(labels):
        members = features[labels == label]
        centroid = members.mean(0)
        means.append(centroid)
        compactness[str(int(label))] = float((members - centroid).square().sum(-1).mean())
    return {"within_mean_sq_distance": compactness,
            "between_mean_distance": float(torch.pdist(torch.stack(means).float()).mean())
            if len(means) > 1 else None}


def retrieval_accuracy(query, gallery, query_labels, gallery_labels, query_groups, gallery_groups, k=1):
    if (k < 1 or not len(query) or len(gallery) < k
            or len(query) != len(query_labels) or len(query) != len(query_groups)
            or len(gallery) != len(gallery_labels) or len(gallery) != len(gallery_groups)):
        raise ValueError("Retrieval requires aligned data and an available k")
    groups = {group: index for index, group in enumerate(sorted(set(query_groups) | set(gallery_groups)))}
    query_ids = torch.tensor([groups[group] for group in query_groups], device=query.device)
    gallery_ids = torch.tensor([groups[group] for group in gallery_groups], device=query.device)
    base = F.normalize(gallery.float(), dim=-1)
    hits = 0
    for start in range(0, len(query), 128):
        stop = start + 128
        allowed = query_ids[start:stop, None] != gallery_ids[None, :]
        if (allowed.sum(1) < k).any():
            raise ValueError("Too few gallery examples after excluding same-source exposures")
        affinity = F.normalize(query[start:stop].float(), dim=-1) @ base.T
        nearest = affinity.masked_fill(~allowed, -torch.inf).argsort(descending=True, stable=True)[:, :k]
        hits += int((gallery_labels[nearest] == query_labels[start:stop, None]).any(dim=1).sum())
    return hits / len(query)


def foreground_attribution(attribution, foreground_fraction):
    if (attribution.shape != foreground_fraction.shape or attribution.ndim < 2
            or not attribution.isfinite().all() or not foreground_fraction.isfinite().all()
            or (foreground_fraction < 0).any() or (foreground_fraction > 1).any()):
        raise ValueError("Expected aligned finite attribution and foreground membership")
    weights = attribution.abs().flatten(1)
    totals = weights.sum(-1)
    return (weights * foreground_fraction.flatten(1)).sum(-1) / totals.masked_fill(totals == 0, torch.nan)


def background_probe(rgb, foreground_mask, replacement=None):
    if (rgb.ndim != 4 or rgb.shape[1] != 3 or rgb.dtype != torch.uint8
            or foreground_mask.shape != rgb.shape[:1] + rgb.shape[2:] or foreground_mask.dtype != torch.bool):
        raise ValueError("Expected NCHW uint8 RGB and an aligned NHW Boolean mask")
    mask = foreground_mask.unsqueeze(1)
    if replacement is None:
        return rgb.masked_fill(mask, 0)
    if replacement.shape != rgb.shape or replacement.dtype != rgb.dtype:
        raise ValueError("Replacement must match the RGB tensor")
    return torch.where(mask, rgb, replacement)


@torch.inference_mode()
def extract_features(model, batches, device, checkpoint):
    model.eval()
    values, scores, rows = [], [], []
    feature_dim = getattr(model, "num_features", None) or getattr(model, "feature_dim", None) or model.embed_dim
    columns = ("instance_id", "source_image_id", "source_split", "wnid", "partition", "condition", "difficulty")
    for batch in batches:
        images = batch["image"].to(device)
        logits, pooled = forward_with_features(model, images)
        features = pooled.float().cpu()
        if (features.ndim != 2 or features.shape != (len(images), feature_dim)
                or not features.isfinite().all()):
            raise ValueError("Feature extraction requires finite pre-head pooled embeddings")
        values.append(features)
        if logits.ndim != 2 or len(logits) != len(features) or not logits.isfinite().all():
            raise ValueError("Feature export requires finite raw logits aligned with pooled vectors")
        scores.append(logits.float().cpu())
        rows.extend({**{key: batch[key][i] for key in columns}, "label": int(label), "known": label >= 0}
                    for i, label in enumerate(batch["label"].tolist()))
    if not values:
        raise ValueError("Feature extraction requires a nonempty cohort")
    return {"cls": torch.cat(values), "logits": torch.cat(scores), "rows": rows, "checkpoint_sha256": checkpoint,
            "feature_dimension": feature_dim}


def feature_report(reference, test, *, projection=None):
    if any(row["partition"] != "known_train" or not row["known"] for row in reference["rows"]):
        raise ValueError("Semantic reference fitting requires known training exposures")
    if any(row["partition"] not in {"known_test", "unknown_test"} for row in test["rows"]):
        raise ValueError("Semantic queries require final test exposures")
    if reference["checkpoint_sha256"] != test["checkpoint_sha256"]:
        raise ValueError("Fit and query features must come from the same checkpoint")
    gallery_rows, test_rows = reference["rows"], test["rows"]
    gallery_groups = [row["source_image_id"] for row in gallery_rows]
    if ({row["instance_id"] for row in gallery_rows} & {row["instance_id"] for row in test_rows}
            or set(gallery_groups) & {row["source_image_id"] for row in test_rows}):
        raise ValueError("Semantic reference and query cohorts share instances or source groups")
    labels = torch.tensor([row["label"] for row in gallery_rows])
    targets = torch.tensor([row["label"] for row in test_rows])
    known = targets >= 0
    gallery = F.normalize(reference["cls"].float(), dim=-1)
    queries = F.normalize(test["cls"].float(), dim=-1)
    label_order = labels.unique()
    centres = F.normalize(torch.stack([gallery[labels == label].mean(0) for label in label_order]), dim=-1)
    nearest = [value for block in queries[~known].split(256) for value in (block @ centres.T).amax(1).tolist()]
    by_difficulty = defaultdict(list)
    unknown_rows = [row for row in test_rows if not row["known"]]
    from osr.semantic import tier

    for row, value in zip(unknown_rows, nearest, strict=True):
        group = tier(row["difficulty"]) if row["difficulty"] else "unlabeled"
        by_difficulty[group].append(value)

    def describe(values):
        return {"count": len(values), "mean_cosine": sum(values) / len(values) if values else None}

    query_groups = [row["source_image_id"] for row in test_rows if row["known"]]
    from .representation import (
        dimensionality_and_diversity,
        extended_feature_geometry,
        fit_transform_pca,
        fit_transform_umap,
        retrieval_metrics,
        unknown_separability,
    )

    class_to_wnid = {}
    for row in gallery_rows:
        class_to_wnid.setdefault(int(row["label"]), str(row["wnid"]))

    ext_retrieval = None
    ext_geometry = None
    ext_diversity = None
    if known.any():
        ext_retrieval = retrieval_metrics(
            queries[known], gallery, targets[known], labels,
            query_groups, gallery_groups, ks=(1, 5, 10), knn_k=20,
        )
        ext_geometry = extended_feature_geometry(queries[known], targets[known])
        ext_diversity = dimensionality_and_diversity(test["cls"][known])
    ref_diversity = dimensionality_and_diversity(reference["cls"])
    unk_sep = unknown_separability(
        reference["cls"], labels, gallery_groups,
        test["cls"], test_rows, class_to_wnid=class_to_wnid, knn_k=20,
    )

    # Reuse exact chunked retrieval output to avoid duplicate nearest-neighbour scans.
    legacy_retrieval = {}
    if ext_retrieval is not None:
        for k in (1, 5):
            key = f"hit_at_{k}"
            if key in ext_retrieval:
                legacy_retrieval[key] = ext_retrieval[key]

    result = {
        "normalization": "unit L2 before distances or cosine similarity",
        "feature_dimension": test["feature_dimension"],
        "known_class_geometry": class_geometry(queries[known], targets[known]) if known.any() else
        {"unavailable": "No known test features"},
        "extended_feature_geometry": ext_geometry if ext_geometry is not None else
        {"unavailable": "No known test features"},
        "class_identity_retrieval": legacy_retrieval,
        "extended_retrieval": ext_retrieval if ext_retrieval is not None else
        {"unavailable": "No known test features"},
        "retrieval_reference": "known_train",
        "reference_dimensionality_and_diversity": ref_diversity,
        "test_known_dimensionality_and_diversity": ext_diversity if ext_diversity is not None else
        {"unavailable": "No known test features"},
        "unknown_separability": unk_sep,
        "known_distance_to_training_centroid": {
            str(int(label)): float((queries[targets == label] - centroid).square().sum(1).mean())
            for label, centroid in zip(label_order, centres, strict=True) if (targets == label).any()
        },
        "unknown_nearest_centroid_cosine": {"reference": "known_train",
                                           "all": describe(nearest),
                                           "by_difficulty": {key: describe(values)
                                                             for key, values in sorted(by_difficulty.items())}},
    }
    if projection == "pca":
        result["projection"] = pca(gallery, queries, test_rows)
        result["projections"] = {"pca": fit_transform_pca(reference["cls"], test["cls"], test_rows)}
    elif projection == "umap":
        result["projections"] = {"umap": fit_transform_umap(reference["cls"], test["cls"], test_rows)}
    elif projection == "both":
        result["projection"] = pca(gallery, queries, test_rows)
        result["projections"] = {
            "pca": fit_transform_pca(reference["cls"], test["cls"], test_rows),
            "umap": fit_transform_umap(reference["cls"], test["cls"], test_rows),
        }
    return result


def pca(reference, queries, rows):
    if min(reference.shape) < 2:
        return {"unavailable": "PCA requires at least two reference features and dimensions"}
    mean = reference.mean(0)
    centered = reference - mean
    eigenvalues, eigenvectors = torch.linalg.eigh(centered.T @ centered)
    variance = eigenvalues.clamp_min(0)
    if variance.sum() == 0:
        return {"unavailable": "Known training features have zero variance"}
    values = (queries - mean) @ eigenvectors[:, -2:].flip(1)
    return {
        "method": "pca", "fit_partition": "known_train",
        "explained_variance_fraction": (variance[-2:].flip(0) / variance.sum()).tolist(),
        "points": [{"instance_id": row["instance_id"], "wnid": row["wnid"], "coordinates": coords}
                   for row, coords in zip(rows, values.tolist(), strict=True)],
    }


def representation_stability(original, foreground):
    columns = ("instance_id", "source_image_id", "source_split", "wnid", "partition", "label", "difficulty")

    def indexed(artifact, condition):
        if any(row["condition"] != condition for row in artifact["rows"]):
            raise ValueError("Incorrect input conditions for matched stability")
        identities = [tuple(row[key] for key in columns) for row in artifact["rows"]]
        if len(set(identities)) != len(identities):
            raise ValueError("Duplicate identities in matched stability dataset")
        return {identity: index for index, identity in enumerate(identities)}

    left, right = indexed(original, "original"), indexed(foreground, "foreground")
    if (not left or left.keys() != right.keys()
            or original["checkpoint_sha256"] != foreground["checkpoint_sha256"]
            or original["feature_dimension"] != foreground["feature_dimension"]):
        raise ValueError("Stability requires matched inputs from the same checkpoint and feature space")
    first = F.normalize(original["cls"], dim=-1)
    second = F.normalize(foreground["cls"][[right[key] for key in left]], dim=-1)
    cosine = F.cosine_similarity(first, second)
    l2 = torch.linalg.vector_norm(first - second, dim=1)
    rows = [{"instance_id": key[0], "source_image_id": key[1], "wnid": key[3],
             "cosine": float(sim), "l2": float(distance)}
            for key, sim, distance in zip(left, cosine, l2, strict=True)]
    return {"count": len(rows), "mean_cosine": float(cosine.mean()), "mean_l2": float(l2.mean()),
            "normalization": "unit L2", "rows": rows}


def select_donors(samples, spec):
    ids = spec["instance_ids"]
    swaps = spec.get("swap_donors", {})
    swap_seed = spec.get("swap_seed")
    if (not isinstance(ids, list) or not ids or any(not isinstance(i, str) for i in ids)
            or len(set(ids)) != len(ids) or not isinstance(swaps, dict) or not set(swaps) <= set(ids)
            or any(not isinstance(donor, str) for donor in swaps.values())
            or (swap_seed is not None and (type(swap_seed) is not int or swap_seed < 0))):
        raise ValueError("Use unique diagnostic IDs, valid donor IDs and an optional nonnegative swap seed")
    known_test = {sample.instance_id: sample for sample in samples if sample.partition == "known_test"}
    if not set(ids) | set(swaps.values()) <= known_test.keys():
        raise ValueError("Targets and donors must belong to known test")

    def distinct(target, donor):
        return target.source_id != donor.source_id and target.source_digest != donor.source_digest

    chosen = dict(swaps)
    for identity in ids:
        target = known_test[identity]
        if identity in chosen:
            if not distinct(target, known_test[chosen[identity]]):
                raise ValueError("Background donors must come from a distinct source and source digest")
        elif swap_seed is not None:
            # Uniform among distinct sources using a stable representative per source.
            by_source = {}
            for donor in sorted(known_test.values(), key=lambda row: row.instance_id):
                if distinct(target, donor):
                    by_source.setdefault(donor.source_id, donor.instance_id)
            if not by_source:
                raise ValueError("No distinct known-test donor is available")
            draw = seed("background_swap", source=target.source_id, instance=identity, run=str(swap_seed))
            chosen[identity] = random.Random(draw).choice(list(by_source.values()))
    return chosen


def resolve_mls_threshold(calibration_path, *, expected_checkpoint_sha256=None):
    """Load and validate a checkpoint-bound calibrated MLS threshold JSON."""
    if calibration_path is None:
        return None
    cal = read_json(calibration_path)
    if (not isinstance(cal, dict) or cal.get("kind") != "osr_calibration"
            or cal.get("method") != "mls" or cal.get("partition") != "known_validation"):
        raise ValueError("Expected a known_validation MLS calibration artifact")
    if expected_checkpoint_sha256 is not None:
        actual_ckpt = (cal.get("identity") or {}).get("checkpoint_sha256")
        if actual_ckpt != expected_checkpoint_sha256:
            raise ValueError("MLS calibration checkpoint_sha256 disagrees with the evaluated model")
    threshold = cal.get("threshold")
    if type(threshold) not in (int, float) or not np.isfinite(threshold):
        raise ValueError("MLS calibration threshold must be finite")
    return float(threshold)


def diagnostic_report(model, cohort, recipe, device, spec, *, attribution=False, osr_threshold=None,
                      overlay_dir=None, max_overlays=4):
    """Evaluate native-mask interventions on approved held-out test instances."""
    import pyarrow.parquet as pq
    from .representation import attribution_metrics, render_attribution_overlay

    ids = spec["instance_ids"]
    swaps = select_donors(cohort.samples, spec)
    requested = set(ids) | set(swaps.values())
    samples = {s.instance_id: s for s in cohort.samples if s.instance_id in requested}
    records = {}
    required_columns = ["instance_id", "mask_packed", "mask_height", "mask_width", "mask_encoding_version",
                        "mask_bit_order", "mask_packed_sha256", "foreground_pixel_count",
                        "final_image_path", "final_image_sha256", "orig_height", "orig_width", "crop_x0",
                        "crop_y0", "crop_w", "crop_h"]
    optional_columns = ["storage_layout", "stored_height", "stored_width", "canvas_size", "pad_top", "pad_left",
                        "pad_bottom", "pad_right", "dx", "dy"]
    with cohort.manifest.open("rb") as stream:
        parquet = pq.ParquetFile(stream)
        available = set(parquet.schema_arrow.names)
        columns = [*required_columns, *(name for name in optional_columns if name in available)]
        for batch in parquet.iter_batches(columns=columns, batch_size=128):
            for row in batch.to_pylist():
                if row["instance_id"] in requested:
                    records[row["instance_id"]] = row
            if records.keys() == requested:
                break
    if records.keys() != requested:
        raise ValueError("Diagnostic mask records are missing")
    transform = InputTransform(recipe)
    model.eval()

    def original(instance):
        row = records[instance]
        if row.get("storage_layout") == "native_tight_rect_v1" and any(
            row.get(key) is not None for key in ("canvas_size", "pad_top", "pad_left", "pad_bottom", "pad_right", "dx", "dy")
        ):
            raise ValueError(f"Unexpected non-null square padding fields for {instance}")
        foreground, mask, _ = load_final_sample(cohort.foreground_root, record=row)
        native = reconstruct_native_mask(mask, row["orig_height"], row["orig_width"], row["crop_y0"],
                                         row["crop_x0"], row["crop_h"], row["crop_w"], row.get("pad_top"),
                                         row.get("pad_left"))
        content = samples[instance].original.read_bytes()
        if sha256(content).hexdigest() != samples[instance].source_digest:
            raise ValueError("Diagnostic source bytes differ from the validated cohort")
        rgb, _, _, _ = decode(content)
        if rgb.shape[:2] != native.shape:
            raise ValueError("Diagnostic image and reconstructed native mask dimensions differ")
        return rgb, native, matched(rgb, row, foreground, mask)

    @torch.inference_mode()
    def represent(rgb):
        tensor = transform(Image.fromarray(rgb)).unsqueeze(0).to(device)
        logits, feature = forward_with_features(model, tensor)
        logits, feature = logits.float(), feature.float()
        return F.normalize(feature, dim=-1), int(logits.argmax(-1)), float(knownness(logits).item())

    from experiments.diagnostics import PreprocessMode, apply_diagnostic_mode
    from experiments.atlas import atlas_generator

    known = sorted({sample.wnid for sample in cohort.samples if sample.partition == "known_train"})
    noise = atlas_generator(known, (224, 224), known, expected_count=None)
    modes = [mode for mode in PreprocessMode if mode.value.startswith("EVAL_")]
    if spec.get("allow_oracle") is True:
        modes.append(PreprocessMode.DIAGNOSTIC_ORACLE_KNOWN_NOISE)
    overlay_paths = []
    rows = []
    for instance in ids:
        rgb, mask, crop = original(instance)
        base, prediction, score = represent(rgb)
        target = samples[instance]
        views = {"background": composite(np.zeros_like(rgb), mask, rgb),
                 "foreground": composite(rgb, mask, np.zeros_like(rgb)), "natural_crop": crop}
        # Render the common diagnostic canvas first so class-noise pixels retain
        # the approved centered atlas coordinates without interpolation.
        aligned_rgb = letterbox(rgb, (224, 224), resample=transform.resample)
        aligned_mask = letterbox(mask.astype(np.uint8), (224, 224), resample=Image.Resampling.NEAREST).astype(bool)
        valid = letterbox(np.ones(mask.shape, dtype=np.uint8), (224, 224), resample=Image.Resampling.NEAREST).astype(bool)
        interventions = {}
        for mode in modes:
            oracle = mode == PreprocessMode.DIAGNOSTIC_ORACLE_KNOWN_NOISE
            result = apply_diagnostic_mode(
                mode, aligned_rgb, aligned_mask, natural_rgb=aligned_rgb, valid_content_mask=valid, instance_id=instance,
                split_role="known_test", noise_generator=noise,
                true_wnid=target.wnid if oracle or mode == PreprocessMode.EVAL_SWAPPED_NOISE else None,
                allow_oracle=oracle, use_true_wnid_for_bg=oracle, primary_metric=False,
                noise_version=noise.config.noise_version, crop_rule=noise.config.crop_rule,
            )
            views[mode.value] = result.image
            interventions[mode.value] = result.metadata
        views["EVAL_PADDING_ONLY"] = apply_diagnostic_mode(
            PreprocessMode.EVAL_PADDING_SILHOUETTE, aligned_rgb, aligned_mask,
            valid_content_mask=valid, silhouette_variant="canvas_padding_only",
            instance_id=instance, split_role="known_test",
        ).image
        row = {"instance_id": instance, "source_image_id": target.source_id, "wnid": target.wnid,
               "label": target.label, "source_sha256": target.source_digest, "interventions": interventions, "original_prediction": prediction, "original_mls": score}
        if instance in swaps:
            donor_id = swaps[instance]
            donor, donor_mask, _ = original(donor_id)
            donor = composite(np.zeros_like(donor), donor_mask, donor)
            replacement = np.asarray(Image.fromarray(donor).resize((rgb.shape[1], rgb.shape[0]),
                                                                    Image.Resampling.BILINEAR))
            views["swapped"] = composite(rgb, mask, replacement)
            row.update(donor=donor_id, donor_source_image_id=samples[donor_id].source_id,
                       donor_source_sha256=samples[donor_id].source_digest)
        if attribution:
            normalized = transform(Image.fromarray(rgb)).unsqueeze(0).to(device).requires_grad_()
            gradient, = torch.autograd.grad(model(normalized)[0, target.label], normalized)
            aligned = letterbox(mask.astype(np.uint8), (224, 224), resample=Image.Resampling.NEAREST)
            valid = letterbox(np.ones(mask.shape, dtype=np.uint8), (224, 224), resample=Image.Resampling.NEAREST)
            attr_map = gradient.abs().sum(1)[0]
            attr_stats = attribution_metrics(attr_map, aligned.astype(bool), valid.astype(bool))
            row.update(attr_stats)
            if overlay_dir is not None and len(overlay_paths) < int(max_overlays):
                out_png = render_attribution_overlay(
                    aligned_rgb,
                    attr_map.detach().cpu().numpy(),
                    aligned.astype(bool),
                    Path(overlay_dir) / f"{instance}.png",
                    title=f"{target.wnid} ({instance})",
                )
                row["overlay_path"] = str(out_png)
                overlay_paths.append(str(out_png))
        row["views"] = {}
        orig_accepted = (score >= osr_threshold) if osr_threshold is not None else None
        for name, probe in views.items():
            features, predicted, mls = represent(probe)
            view_entry = {
                "prediction": predicted, "mls": mls, "mls_delta": mls - score,
                "matches_original_prediction": predicted == prediction,
                "cls_cosine": float(F.cosine_similarity(base, features)),
                "cls_l2": float(torch.linalg.vector_norm(base - features)),
            }
            if osr_threshold is not None:
                probe_accepted = bool(mls >= osr_threshold)
                view_entry["osr_accepted_original"] = bool(orig_accepted)
                view_entry["osr_accepted_probe"] = probe_accepted
                view_entry["osr_acceptance_changed"] = bool(probe_accepted != orig_accepted)
                view_entry["osr_accept_to_reject"] = bool(orig_accepted and not probe_accepted)
                view_entry["osr_reject_to_accept"] = bool(not orig_accepted and probe_accepted)
            row["views"][name] = view_entry
        rows.append(row)

    summary = {}
    for name in ("background", "foreground", "natural_crop", "swapped", *(m.value for m in modes), "EVAL_PADDING_ONLY"):
        entries = [(row, row["views"][name]) for row in rows if name in row["views"]]
        if not entries:
            summary[name] = {"unavailable": "No eligible configured probes"}
            continue
        count = len(entries)
        accuracy = sum(probe["prediction"] == row["label"] for row, probe in entries) / count
        original_accuracy = sum(row["original_prediction"] == row["label"] for row, _ in entries) / count
        per_class_buckets = defaultdict(list)
        for row, probe in entries:
            per_class_buckets[str(row["wnid"])].append((row, probe))
        per_class_summary = {}
        for wnid, items in sorted(per_class_buckets.items()):
            cn = len(items)
            c_acc = sum(p["prediction"] == r["label"] for r, p in items) / cn
            c_orig = sum(r["original_prediction"] == r["label"] for r, _ in items) / cn
            per_class_summary[wnid] = {
                "count": cn,
                "accuracy_delta": c_acc - c_orig,
                "prediction_consistency": sum(p["matches_original_prediction"] for _, p in items) / cn,
                "mean_cls_cosine": sum(p["cls_cosine"] for _, p in items) / cn,
                "mean_cls_l2": sum(p["cls_l2"] for _, p in items) / cn,
                "mean_mls_delta": sum(p["mls_delta"] for _, p in items) / cn,
            }
        entry_summary = {
            "count": count,
            "accuracy": accuracy,
            "accuracy_delta": accuracy - original_accuracy,
            "prediction_consistency": sum(p["matches_original_prediction"] for _, p in entries) / count,
            **{f"mean_{key}": sum(p[key] for _, p in entries) / count
               for key in ("mls_delta", "cls_cosine", "cls_l2")},
            "per_class": per_class_summary,
        }
        if osr_threshold is not None:
            entry_summary["osr_threshold"] = float(osr_threshold)
            entry_summary["osr_acceptance_change_rate"] = sum(
                p["osr_acceptance_changed"] for _, p in entries
            ) / count
            entry_summary["osr_accept_to_reject_rate"] = sum(
                p["osr_accept_to_reject"] for _, p in entries
            ) / count
            entry_summary["osr_reject_to_accept_rate"] = sum(
                p["osr_reject_to_accept"] for _, p in entries
            ) / count
            entry_summary["osr_rejection_consistency"] = 1.0 - entry_summary["osr_acceptance_change_rate"]
        summary[name] = entry_summary
    oracle_name = PreprocessMode.DIAGNOSTIC_ORACLE_KNOWN_NOISE.value
    oracle_report = None
    if oracle_name in summary:
        oracle_report = {"summary": summary.pop(oracle_name), "rows": [
            {"instance_id": row["instance_id"], "intervention": row["interventions"].pop(oracle_name),
             **row["views"].pop(oracle_name)} for row in rows
        ]}
    canonical_probes = {
        "original": "EVAL_ORIGINAL",
        "foreground_only": "foreground",
        "matched_natural_crop": "natural_crop",
        "background_only": "background",
        "independent_noise": "EVAL_INDEPENDENT_NOISE",
        "unseen_noise": "EVAL_UNSEEN_NOISE",
        "swapped_natural_background": "swapped",
        "swapped_class_noise": "EVAL_SWAPPED_NOISE",
        "occluded_foreground": "EVAL_OCCLUDED",
        "silhouette_only": "EVAL_PADDING_SILHOUETTE",
        "padding_geometry_only": "EVAL_PADDING_ONLY",
    }
    return {
        "rows": rows,
        "summary": summary,
        "canonical_probe_mapping": canonical_probes,
        "oracle_diagnostic": oracle_report,
        "oracle_excluded_from_primary": True,
        "swap_seed": spec.get("swap_seed"),
        "attribution": "absolute target-logit input gradient (common comparison; distinct from causal interventions)" if attribution else None,
        "overlay_paths": overlay_paths,
        "osr_threshold": float(osr_threshold) if osr_threshold is not None else None,
    }


def add_probe_arguments(parser):
    parser.add_argument("--probes", type=Path, help="Evaluate shared native-mask interventions on known test instances")
    parser.add_argument("--attribution", action="store_true", help="Measure foreground, background and padding gradient mass")
    parser.add_argument("--overlay-dir", type=Path, help="Optional directory to save representative attribution overlay PNGs")
    parser.add_argument("--osr-calibration", type=Path, help="Optional checkpoint-bound MLS calibration JSON for acceptance-change tracking")


def study_diagnostics(model, samples, data, recipe, device, probes, *, attribution=False,
                      overlay_dir=None, osr_calibration=None, expected_checkpoint_sha256=None):
    """Adapt a paired study to the existing square native-mask inference protocol."""
    foreground = Path(data).parent / read_json(data)["foreground_root"]
    cohort = SimpleNamespace(samples=samples, foreground_root=foreground,
                             manifest=foreground / "annotations/metadata.parquet")
    threshold = resolve_mls_threshold(osr_calibration, expected_checkpoint_sha256=expected_checkpoint_sha256)
    return diagnostic_report(
        model, cohort, recipe, device, read_json(probes),
        attribution=attribution, osr_threshold=threshold, overlay_dir=overlay_dir,
    )
