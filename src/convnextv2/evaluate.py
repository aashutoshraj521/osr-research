"""Shared MLS evaluation and bounded-memory checkpoint feature artifacts."""

import json
from pathlib import Path

import torch
from torch.nn import functional as F
import pyarrow as pa
import pyarrow.parquet as pq

from standard_vit.metrics import calibration_threshold, evaluate_test_rows, predict_rows
from standard_vit.repro import atomic_write

from .data import evaluation_batches, loader
from .trainer import build_model, read_best, stage_identity


def load_model(root, base, stage, device):
    parent = None
    if stage == "finetune":
        _, parent_record = read_best(root / "pretrain", stage_identity(base, "pretrain"))
        parent = parent_record["sha256"]
    directory = root / stage
    identity = stage_identity(base, stage, parent=parent)
    checkpoint, record = read_best(directory, identity)
    model = build_model(base["recipe"], len(base["class_to_index"]), stage)
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.to(device).eval(), record


def batches_for(dataset, base, device):
    runtime = base["recipe"]["runtime"]
    return loader(dataset, evaluation_batches(dataset, runtime["micro_batch_size"]), runtime, device)


class FeatureArtifact:
    def __init__(self, stream, metadata):
        self.stream = stream
        self.metadata = metadata
        self.writer = None

    def __enter__(self):
        return self.write

    def __exit__(self, *_):
        if self.writer is not None:
            self.writer.close()

    def write(self, batch, features, logits=None, *, classifier_input=None, supplemental=None):
        arrays = {
            key: pa.array(batch[key]) for key in
            ("instance_id", "source_image_id", "source_split", "wnid",
             "partition", "condition", "difficulty")
        }
        arrays["box_idx"] = pa.array(batch["box_idx"].numpy())
        arrays["label"] = pa.array(batch["label"].numpy())
        arrays["features"] = self.vectors(features)
        if classifier_input is not None:
            arrays["classifier_input"] = self.vectors(classifier_input)
        if logits is not None:
            arrays["logits"] = self.vectors(logits)
            scores, labels = logits.max(dim=1)
            arrays["mls"] = pa.array(scores.cpu().numpy())
            arrays["prediction"] = pa.array(labels.cpu().numpy())
        for name, scores in (supplemental or {}).items():
            arrays[name] = pa.array(scores.detach().cpu().numpy())
        table = pa.table(arrays).replace_schema_metadata(self.metadata)
        if self.writer is None:
            self.writer = pq.ParquetWriter(self.stream, table.schema, compression="zstd")
        self.writer.write_table(table)

    @staticmethod
    def vectors(tensor):
        values = tensor.detach().float().cpu().contiguous()
        if values.ndim != 2 or not values.isfinite().all():
            raise ValueError("Feature export requires finite two-dimensional vectors")
        return pa.FixedSizeListArray.from_arrays(pa.array(values.reshape(-1).numpy()), values.shape[1])


def evaluate(model, validation, test, base, device, artifact, metadata):
    calibration = predict_rows(model, batches_for(validation, base, device), device,
                               score="mls", temperature=1.0, include_logits=False)
    threshold = calibration_threshold(calibration, target=0.95)

    def write(stream):
        with FeatureArtifact(stream, metadata) as sink:
            return predict_rows(model, batches_for(test, base, device), device, score="mls",
                                temperature=1.0, feature_sink=sink, include_logits=False)

    rows = []
    atomic_write(artifact, lambda stream: rows.extend(write(stream)))
    classes = len(base["class_to_index"])
    from osr.evaluation import secondary_scores

    metrics = evaluate_test_rows(rows, classes, threshold)
    metrics.update(secondary_scores(calibration, rows, classes, threshold, method="mls", identity=base))
    known = [row for row in rows if row["partition"] == "known_test"]
    by_difficulty = {}
    for difficulty in sorted({row["difficulty"] for row in rows if row["difficulty"]}):
        cohort = known + [row for row in rows if row["partition"] == "unknown_test" and row["difficulty"] == difficulty]
        by_difficulty[difficulty] = evaluate_test_rows(cohort, classes, threshold)["unknown_detection"]
    return {**metrics, "by_difficulty": by_difficulty, "knownness_score": "mls",
            "greater_is_known": True, "threshold": threshold, "calibration_size": len(calibration),
            "test_size": len(rows), "feature_artifact": str(Path(artifact).resolve())}


@torch.inference_mode()
def extract_features(model, dataset, base, device, stage, output, metadata):
    if not len(dataset):
        raise ValueError("Cannot export features for an empty partition")

    from osr.export import classifier_input

    contract = json.loads(metadata["osr"])

    def write(stream):
        with FeatureArtifact(stream, metadata) as sink:
            for batch in batches_for(dataset, base, device):
                images = batch["image"].to(device)
                if stage == "pretrain":
                    pooled = model.encoder(images).float().mean(dim=(2, 3))
                    features = F.layer_norm(pooled, (pooled.shape[1],), eps=1e-6)
                    sink(batch, features)
                else:
                    logits, features = model.forward_with_features(images)
                    sink(batch, features, logits.float(),
                         classifier_input=classifier_input(contract, features))

    atomic_write(output, write)
