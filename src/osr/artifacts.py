"""Column-selective classifier artifact readers and an exact cohort join."""

from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from standard_vit.features import ROW_FIELDS
from standard_vit.repro import digest, json_digest


PARTITIONS = {"known_train", "known_validation", "known_test", "unknown_test"}
VIEWS = {"original", "foreground"}
MODEL_FEATURES = {
    "vit_base_patch16_224": (768, "cls_final_layer_norm"),
    "hiera_base_224": (768, "mean_pool_then_layer_norm"),
    "dinov3_vitb16": (768, "cls_final_layer_norm"),
    "convnextv2_base": (1024, "spatial_mean_then_affine_layer_norm"),
    "resnet50": (2048, "native_adaptive_average_pool"),
    "siglip2_base_patch16_224": (768, "native_attention_pool"),
}


def is_sha(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


@dataclass(frozen=True)
class Batch:
    rows: list[dict]
    values: np.ndarray | None
    logits: np.ndarray | None


class Features:
    """Read one or more Parquet exports covering a single canonical image view."""

    def __init__(self, paths, hashes, cohort, partitions, view, batch_rows):
        if not partitions or not partitions <= PARTITIONS or view not in VIEWS:
            raise ValueError("Invalid requested dataset partitions or image view")
        self.partitions, self.view, self.batch_rows = frozenset(partitions), view, batch_rows
        self.files = []
        self.identity = None
        self.count = 0
        self.widths = {}
        expected = {sample.instance_id: sample for sample in cohort.samples if sample.partition in partitions}
        self.classes = dict(cohort.classes.classes)
        self.manifest = None
        if len(self.classes) == 700:
            from .semantic import study_binding

            self.manifest = study_binding(cohort)
            if self.classes != {w: i for i, w in enumerate(self.manifest["known_train"])}:
                raise ValueError("Incompatible known class index mapping")
        if len(self.classes) < 2 or set(self.classes.values()) != set(range(len(self.classes))):
            raise ValueError("Known-class mapping must be contiguous and include at least two classes")
        self.fingerprints = []
        self.parameter_sha = None
        self.source_counts = None
        if not expected:
            raise ValueError("Requested partitions are empty in the approved cohort")
        for path in paths:
            path = Path(path)
            checksum = hashes.get(str(path.resolve()))
            if not is_sha(checksum) or digest(path) != checksum:
                raise ValueError(f"Missing approved feature SHA-256 or checksum mismatch: {path}")
            parquet = pq.ParquetFile(path)
            metadata = json.loads((parquet.schema_arrow.metadata or {}).get(b"osr", b"{}"))
            contract = metadata.get("feature_contract", {})
            width, norm = MODEL_FEATURES.get(contract.get("model_id"), (None, None))
            required_sha = ("checkpoint_sha256", "dataset_sha256", "recipe_sha256", "feature_transform_sha256")
            if (metadata.get("diagnostic_images_sha256") or contract.get("schema") != 1
                    or contract.get("raw_logits_available") is not True
                    or any(not is_sha(contract.get(key)) for key in required_sha)
                    or contract.get("dataset_sha256") != json_digest(cohort.identity)
                    or contract.get("class_to_index") != self.classes or norm is None
                    or contract.get("normalization") != norm or not contract.get("seed_identity")
                    or not contract.get("experiment") or contract.get("clean_checkout") is not True
                    or not re.fullmatch(r"[a-f0-9]{40}", str(contract.get("code_revision")))
                    or not isinstance(contract.get("software"), dict)):
                raise ValueError(f"Incomplete or incompatible classifier provenance: {path}; re-export current native features")
            if contract["model_id"] == "siglip2_base_patch16_224" and not is_sha(contract.get("text_cache_sha256")):
                raise ValueError("SigLIP 2 requires frozen text cache provenance")
            if contract["model_id"] == "dinov3_vitb16" and not is_sha(contract.get("teacher_sha256")):
                raise ValueError("DINOv3 requires the checkpointed EMA teacher identity")
            tc = str(contract.get("training_condition"))
            dynamic = (
                contract.get("reference_condition") in VIEWS
                and contract.get("reference_condition") == cohort.identity.get("selection_condition")
                and (
                    (contract.get("model_id") == "resnet50"
                     and re.fullmatch(r"RESNET-E[1-5](?:-v2)?", tc) is not None
                     and contract.get("experiment") == tc)
                    or (contract.get("model_id") in MODEL_FEATURES
                        and tc in {"E1", "E2", "E3", "E4", "E5"})
                )
            )
            if not dynamic and contract.get("training_condition") not in VIEWS and not (
                    contract.get("model_id") == "siglip2_base_patch16_224"
                    and contract.get("training_condition") is None
                    and contract.get("reference_condition") == cohort.identity.get("selection_condition")):
                raise ValueError("Unsupported classifier training or reference condition")
            names = set(parquet.schema_arrow.names)
            if "concept_scores" in contract:
                from siglip2.evaluate import CONCEPT_SCORES

                if (contract["model_id"] != "siglip2_base_patch16_224"
                        or contract["concept_scores"] != list(CONCEPT_SCORES)
                        or not set(CONCEPT_SCORES) <= names):
                    raise ValueError("Incompatible native concept score export")
            if not (set(ROW_FIELDS) | {"box_idx", "prediction", "features", "logits"}) <= names:
                raise ValueError("Export lacks required row, feature or raw-logit columns")
            widths = {"features": width, "logits": len(self.classes)}
            if "classifier_input" in names:
                widths["classifier_input"] = width
            for column, length in widths.items():
                dtype = parquet.schema_arrow.field(column).type
                if (not pa.types.is_fixed_size_list(dtype) or dtype.list_size != length
                        or not pa.types.is_floating(dtype.value_type)):
                    raise ValueError(f"Invalid {column} array width or type in {path}")
            identity = {key: value for key, value in contract.items() if key != "classifier_parameters_sha256"}
            param = contract.get("classifier_parameters_sha256")
            if param is not None and not is_sha(param):
                raise ValueError("Invalid classifier parameter sidecar checksum")
            if self.files and (self.identity != identity or self.widths != widths or self.parameter_sha != param):
                raise ValueError("Artifact shards have incompatible classifier provenance")
            self.identity, self.widths, self.parameter_sha = identity, widths, param
            self.files.append(path)
            self.fingerprints.append(checksum)
            self.count += parquet.metadata.num_rows
            parquet.close()
        if not self.files or len(set(self.fingerprints)) != len(self.fingerprints) or self.count != len(expected):
            raise ValueError("Artifact list does not cover the full requested cohort once")
        sources = [set() for _ in self.classes]
        for batch in self.batches(None, logits=False):
            for row in batch.rows:
                instance = row["instance_id"]
                sample = expected.pop(instance, None)
                if sample is None:
                    raise ValueError(f"Unexpected or duplicate cohort instance: {instance}")
                canonical = (sample.source_id, sample.source_split, sample.wnid, sample.partition,
                             sample.difficulty, sample.label, sample.box_idx, view)
                fields = ("source_image_id", "source_split", "wnid", "partition", "difficulty",
                          "label", "box_idx", "condition")
                if tuple(row[key] for key in fields) != canonical:
                    raise ValueError(f"Feature record disagrees with the validated cohort: {instance}")
                prediction = row["prediction"]
                if type(prediction) is not int or not 0 <= prediction < len(self.classes):
                    raise ValueError(f"Invalid classifier class index: {instance}")
                if row["label"] >= 0:
                    sources[row["label"]].add(sample.source_id)
        if expected:
            raise ValueError("Artifact leaves approved cohort instances uncovered")
        self.source_counts = [len(group) for group in sources]

    @property
    def reference_view(self):
        training = self.identity["training_condition"]
        return training if training in VIEWS else self.identity["reference_condition"]

    def width(self, column):
        try:
            return self.widths[column]
        except KeyError as exc:
            raise ValueError(f"Export lacks {column}; re-export with the required representation") from exc

    def batches(self, column, *, logits=False, label=None, concepts=False):
        selected = [*ROW_FIELDS, "box_idx", "prediction"]
        if column:
            self.width(column)
            selected.append(column)
        if logits:
            selected.append("logits")
        extras = self.identity.get("concept_scores", []) if concepts else []
        selected.extend(extras)
        for path in self.files:
            with pq.ParquetFile(path) as parquet:
                groups = None
                if label is not None:
                    index = parquet.schema.names.index("label")
                    groups = []
                    for group in range(parquet.num_row_groups):
                        statistics = parquet.metadata.row_group(group).column(index).statistics
                        if statistics is None or not statistics.has_min_max or statistics.min <= label <= statistics.max:
                            groups.append(group)
                for raw in parquet.iter_batches(batch_size=self.batch_rows, columns=selected, row_groups=groups):
                    if label is not None:
                        from pyarrow.compute import equal

                        raw = raw.filter(equal(raw.column("label"), label))
                        if not len(raw):
                            continue
                    def vectors(name):
                        values = raw.column(name).flatten()
                        if raw.column(name).null_count or values.null_count:
                            raise ValueError(f"Missing {name} vectors in {path}")
                        result = values.to_numpy(zero_copy_only=False).astype(np.float64).reshape(
                            len(raw), self.width(name))
                        if not np.isfinite(result).all():
                            raise ValueError(f"Nonfinite {name} values in {path}")
                        return result

                    rows = raw.select([*ROW_FIELDS, "box_idx", "prediction", *extras]).to_pylist()
                    raw_logits = vectors("logits") if logits else None
                    if logits and any(row["prediction"] != prediction
                                      for row, prediction in zip(rows, raw_logits.argmax(axis=1), strict=True)):
                        raise ValueError("Stored classifier prediction disagrees with raw logits")
                    yield Batch(rows, vectors(column) if column else None, raw_logits)

    def verify_unchanged(self):
        if any(digest(path) != sha for path, sha in zip(self.files, self.fingerprints, strict=True)):
            raise ValueError("Feature artifact changed during use")

    def inspect(self):
        for batch in self.batches("features", logits=True):
            if not batch.rows:
                raise ValueError("Unexpected empty artifact batch")
        if "classifier_input" in self.widths:
            for _ in self.batches("classifier_input"):
                pass
        self.verify_unchanged()
        return {"rows": self.count, "widths": self.widths, "class_source_counts": self.source_counts,
                "partitions": sorted(self.partitions), "view": self.view, "sha256": self.fingerprints,
                "identity": self.identity}
