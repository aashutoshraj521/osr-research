"""Logit and concept scorers over the shared calibration and OSR metrics."""

import json

import torch
from torch.nn import functional as F

from convnextv2.evaluate import FeatureArtifact, batches_for
from resnet50.evaluate import score_results
from standard_vit.metrics import calibration_threshold, predict_rows
from standard_vit.repro import atomic_write
from standard_vit.semantic import class_geometry, retrieval_accuracy

LOGIT_SCORES = ("mls", "msp", "energy")
CONCEPT_SCORES = ("max_image_text_cosine", "max_sigmoid", "mcm")
CENTROID_SCORE = "visual_centroid_cosine"
SCORES = LOGIT_SCORES + CONCEPT_SCORES + (CENTROID_SCORE,)


def concept_scores(logits, cosine, temperature):
    # Subtract before scaling to keep softmax defined even at very small temperatures.
    shifted = cosine.double() - cosine.amax(1, keepdim=True).double()
    return {
        "max_image_text_cosine": cosine.amax(1),
        "max_sigmoid": logits.double().amax(1).sigmoid(),
        "mcm": (shifted / temperature).softmax(dim=1).amax(1),
    }


def alignment_values(cosine, labels):
    correct = cosine.gather(1, labels[:, None]).squeeze(1)
    best_other = cosine.scatter(1, labels[:, None], -torch.inf).amax(1)
    return correct, correct - best_other


@torch.inference_mode()
def visual_reference(model, reference, base, device, *, retrieval):
    if not len(reference) or any(row.partition != "known_train" or row.label < 0 for row in reference.rows):
        raise ValueError("Visual reference fitting requires exclusively labeled known training exposures")
    sums = torch.zeros(model.num_classes, model.num_features, dtype=torch.float64)
    counts = torch.zeros(model.num_classes, dtype=torch.long)
    gallery, labels, groups = [], [], []
    for batch in batches_for(reference, base, device):
        image = batch["image"].to(device)
        visual = F.normalize(model.forward_features(image).float(), dim=1).cpu()
        target = batch["label"]
        sums.index_add_(0, target, visual.double())
        counts.index_add_(0, target, torch.ones_like(target))
        if retrieval:
            gallery.append(visual)
            labels.append(target)
            groups.extend(batch["source_image_id"])
    if (counts == 0).any() or not sums.isfinite().all() or (sums.norm(dim=1) == 0).any():
        raise ValueError("Visual reference requires a finite nonzero centroid for every known class")
    centroids = F.normalize(sums, dim=1).float().to(device)
    return centroids, (torch.cat(gallery), torch.cat(labels), groups) if retrieval else None


def collect(model, dataset, base, device, methods, *, temperatures, centroids=None, sink=None, semantics=None):
    supplemental = []
    extra_logits = tuple(mode for mode in LOGIT_SCORES[1:] if mode in methods)

    def record(batch, pooled, logits):
        alignment = F.normalize(pooled.float(), dim=1)
        cosine = alignment @ model.text_embeddings.T
        native = concept_scores(logits, cosine, temperatures["mcm_temperature"])
        if centroids is not None:
            native[CENTROID_SCORE] = (alignment @ centroids.T).amax(1)
        values = {key: native[key].tolist() for key in methods if key in native}
        supplemental.extend({key: values[key][i] for key in values} for i in range(len(logits)))
        if sink:
            sink(batch, pooled, logits)
        if semantics is not None:
            mask = batch["label"] >= 0
            if mask.any():
                labels = batch["label"][mask]
                correct, margin = alignment_values(cosine[mask.to(device)], labels.to(device))
                semantics["features"].append(alignment[mask.to(device)].cpu())
                semantics["labels"].append(labels)
                for i, value, difference in zip(mask.nonzero().flatten().tolist(), correct.tolist(),
                                                margin.tolist(), strict=True):
                    semantics["rows"].append({
                        "instance_id": batch["instance_id"][i], "source_image_id": batch["source_image_id"][i],
                        "label": int(batch["label"][i]), "correct_text_cosine": value, "semantic_margin": difference,
                    })

    rows = predict_rows(model, batches_for(dataset, base, device), device, score="mls",
                        temperature=temperatures["energy_temperature"], feature_sink=record,
                        include_logits=False, additional_scores=extra_logits)
    for row, extra in zip(rows, supplemental, strict=True):
        row.setdefault("additional_scores", {}).update(extra)
    return rows


def evaluate(model, validation, test, base, device, artifact, metadata, methods, *,
             reference=None, retrieval=False):
    model.eval()
    temperatures = base["recipe"]["evaluation"]
    centroids = gallery = None
    if reference is not None:
        centroids, gallery = visual_reference(model, reference, base, device, retrieval=retrieval)
    calibration = collect(model, validation, base, device, methods, temperatures=temperatures, centroids=centroids)
    result = {}

    def for_score(rows, method):
        return rows if method == "mls" else [{**row, "score": row["additional_scores"][method]} for row in rows]

    for method in methods:
        calibration_threshold(for_score(calibration, method))
    if not len(test):
        raise ValueError("Evaluation requires a final test cohort")

    def write(stream):
        semantics = {"rows": [], "features": [], "labels": []}
        with FeatureArtifact(stream, {"osr": json.dumps(metadata)}) as sink:
            rows = collect(model, test, base, device, methods, temperatures=temperatures, centroids=centroids,
                           sink=sink, semantics=semantics)
        result.update(scores={
            method: score_results(for_score(calibration, method), for_score(rows, method), model.num_classes,
                                  method=method, identity=metadata["feature_contract"])
            for method in methods
        }, test_size=len(rows))
        if metadata["feature_contract"]["training_condition"] is None:
            result["reference"] = {
                "role": "unfine_tuned_siglip2", "included_in_primary_study": False,
                "external_pretraining_unknown_class_exposure_possible": True,
            }
        equivalent = [method for method in ("mls", "max_image_text_cosine", "max_sigmoid") if method in methods]
        if len(equivalent) > 1:
            result["same_ranking_up_to_numerical_ties"] = equivalent
        items = semantics["rows"]
        semantic_report = {"known_count": len(items), "rows": items, "visual_space": "unit_normalized_native_pool"}
        if items:
            features, labels = torch.cat(semantics["features"]), torch.cat(semantics["labels"])
            semantic_report.update(class_geometry(features, labels))
            for name in ("correct_text_cosine", "semantic_margin"):
                semantic_report[f"mean_{name}"] = sum(row[name] for row in items) / len(items)
            if gallery is not None:
                vectors, targets, groups = gallery
                query_groups = [row["source_image_id"] for row in items]
                semantic_report["class_identity_retrieval"] = {
                    f"hit_at_{k}": retrieval_accuracy(features, vectors, labels, targets, query_groups, groups, k)
                    for k in (1, 5) if len(vectors) >= k
                }
        result["semantics"] = semantic_report

    atomic_write(artifact, write)
    return result


@torch.inference_mode()
def export_features(model, dataset, base, device, output, metadata, representation):
    from osr.export import classifier_input

    if not len(dataset):
        raise ValueError("Feature export requires a nonempty partition")
    model.eval()

    def write(stream):
        with FeatureArtifact(stream, {"osr": json.dumps(metadata)}) as sink:
            for batch in batches_for(dataset, base, device):
                pooled = model.forward_features(batch["image"].to(device)).float()
                logits, cosine, alignment = model.matching(pooled)
                features = pooled if representation == "pooled" else alignment
                supplemental = concept_scores(logits, cosine, base["recipe"]["evaluation"]["mcm_temperature"])
                sink(batch, features, logits, classifier_input=classifier_input(metadata, features),
                     supplemental=supplemental)

    atomic_write(output, write)
