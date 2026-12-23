"""Verified Google checkpoint, native tokenizer and content-addressed text cache."""

from collections import Counter
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save

from models.classification import build_classifier
from standard_vit.repro import atomic_write, digest, exclusive_writer, json_digest

WEIGHTS_SHA256 = "612923381c76ec5a9bed335d1c48827e3f2e506ac31b044b63b2031fadee6a0b"

# Disambiguations use the WNIDs and glosses in the ILSVRC2012 devkit leaf synsets.
CLASS_NAMES = {
    "n02113186": "Cardigan Welsh corgi",
    "n02963159": "cardigan sweater",
    "n02012849": "crane bird",
    "n03126707": "lifting crane",
    "n03710637": "maillot dance tights",
    "n03710721": "one-piece swimsuit",
}


def prompt_rows(classes, mapping, template):
    ordered = sorted(classes, key=classes.__getitem__)
    if [classes[wnid] for wnid in ordered] != list(range(len(ordered))):
        raise ValueError("Expected contiguous indices in the reviewed known-class split")
    rows = []
    for wnid in ordered:
        entry = mapping.get(wnid)
        if (type(entry) is not list or len(entry) != 2 or type(entry[0]) is not int
                or not isinstance(entry[1], str) or not entry[1].split(",")[0].strip()):
            raise ValueError(f"Missing or invalid canonical ImageNet metadata for {wnid}")
        class_name = CLASS_NAMES.get(wnid, entry[1].split(",")[0].strip())
        prompt = template.format(class_name=class_name)
        rows.append({"index": classes[wnid], "wnid": wnid, "imagenet_id": entry[0],
                     "synset_names": entry[1], "class_name": class_name,
                     "prompt": prompt, "tokenizer_text": prompt.lower()})
    duplicates = [name for name, count in Counter(row["tokenizer_text"] for row in rows).items() if count > 1]
    if duplicates or len({row["imagenet_id"] for row in rows}) != len(rows):
        raise ValueError(f"Distinct synsets require distinct canonical IDs and prompts. Collisions: {duplicates}")
    return rows


class Pretrained:
    def __init__(self, recipe, *, download=False):
        from transformers import AutoTokenizer, SiglipConfig, SiglipImageProcessor

        self.recipe = recipe
        self.source = recipe["checkpoint"]
        self.options = {"revision": recipe["revision"], "local_files_only": not download}
        self.config = SiglipConfig.from_pretrained(self.source, **self.options)
        self.tokenizer = AutoTokenizer.from_pretrained(self.source, use_fast=True, **self.options)
        processor = SiglipImageProcessor.from_pretrained(self.source, **self.options)
        vision, text = self.config.vision_config, self.config.text_config
        if (vision.image_size, vision.patch_size, vision.num_channels) != (224, 16, 3):
            raise ValueError("Checkpoint is incompatible with the primary fixed-grid recipe")
        if vision.hidden_size != text.projection_size:
            raise ValueError("Native visual output and text projection dimensions differ")
        if (processor.size != {"height": 224, "width": 224} or not processor.do_resize
                or not processor.do_rescale or processor.rescale_factor != 1 / 255
                or not processor.do_normalize or processor.image_mean != recipe["input"]["mean"]
                or processor.image_std != recipe["input"]["std"]
                or processor.resample != Image.Resampling.BILINEAR):
            raise ValueError("Native processor and shared letterbox normalization disagree")
        self.preprocessing = {"size": processor.size, "resampling": "bilinear", "rgb": True,
                              "geometry": "aspect_preserving_black_letterbox",
                              "rescale_factor": processor.rescale_factor, "raw_range": [0, 255],
                              "mean": processor.image_mean, "std": processor.image_std}
        self.tokenization = {
            "class": type(self.tokenizer).__name__,
            "backend_sha256": sha256(self.tokenizer.backend_tokenizer.to_str().encode()).hexdigest(),
            "padding": "max_length", "padding_side": self.tokenizer.padding_side,
            "max_length": text.max_position_embeddings, "truncation": False, "lowercase": True,
            "return_attention_mask": False, "special_tokens": self.tokenizer.special_tokens_map,
            "special_token_ids": self.tokenizer.all_special_ids,
        }
        self.versions = {name: version(name) for name in ("torch", "transformers", "tokenizers",
                                                           "huggingface-hub", "safetensors")}

    def load(self):
        from huggingface_hub import hf_hub_download
        from transformers import SiglipModel

        weights = Path(hf_hub_download(self.source, "model.safetensors", **self.options))
        if digest(weights) != WEIGHTS_SHA256:
            raise ValueError("Pinned Google SigLIP 2 weight checksum differs")
        model, loading = SiglipModel.from_pretrained(
            weights.parent, local_files_only=True, config=self.config, use_safetensors=True, output_loading_info=True,
            dtype=torch.float32, attn_implementation="sdpa",
        )
        if any(loading.values()):
            raise ValueError(f"Cannot load all native SigLIP 2 weights: {loading}")
        model.text_model.requires_grad_(False).eval()
        return model

    def encode(self, native, rows):
        """Encode in a fixed CPU, FP32, evaluation context independent of image training."""
        text = native.text_model.requires_grad_(False).cpu().float().eval()
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            vectors = []
            with torch.inference_mode(), torch.autocast("cpu", enabled=False):
                for start in range(0, len(rows), 32):
                    phrases = [row["tokenizer_text"] for row in rows[start:start + 32]]
                    inputs = self.tokenizer(phrases, padding="max_length", truncation=False,
                                            max_length=self.tokenization["max_length"],
                                            return_attention_mask=False)
                    if any(len(ids) != self.tokenization["max_length"] for ids in inputs["input_ids"]):
                        raise ValueError("A known-class prompt exceeds the native text sequence length")
                    ids = torch.tensor(inputs["input_ids"], dtype=torch.long)
                    output = text(input_ids=ids).pooler_output.float()
                    vectors.append(F.normalize(output, dim=-1))
        finally:
            torch.set_num_threads(previous_threads)
        return torch.cat(vectors).detach()

    def cache_metadata(self, rows, split_sha256):
        return {
            "schema": 1, "checkpoint": self.source, "revision": self.options["revision"],
            "weights_sha256": WEIGHTS_SHA256, "known_split_sha256": split_sha256,
            "tokenizer": self.tokenization, "prompt_template": self.recipe["prompt_template"],
            "classes": rows, "dimensions": [len(rows), self.config.text_config.projection_size],
            "normalization": "unit_l2", "dtype": "float32", "device": "cpu", "threads": 1,
            "versions": self.versions, "attention": "sdpa",
        }

    def classifier(self, embeddings, native=None, *, allow_rectangular=False):
        if native is None:
            from transformers import SiglipVisionModel

            vision = SiglipVisionModel(self.config.vision_config).vision_model
            logit_scale, logit_bias = torch.zeros(1), torch.zeros(1)
        else:
            vision, logit_scale, logit_bias = native.vision_model, native.logit_scale, native.logit_bias
        return build_classifier(
            self.recipe["model"], len(embeddings), vision=vision, text_embeddings=embeddings,
            logit_scale=logit_scale, logit_bias=logit_bias, allow_rectangular=allow_rectangular,
        )

    def architecture(self, model, *, native=False):
        vision, text = self.config.vision_config, self.config.text_config
        native_vision = model.vision_model if native else model.vision
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if native:
            frozen = sum(p.numel() for p in model.text_model.parameters())
        else:
            # Meta construction counts parameters without allocating frozen weights.
            from transformers import SiglipTextModel

            with torch.device("meta"):
                frozen = sum(p.numel() for p in SiglipTextModel(text).parameters())
        properties = ("num_hidden_layers", "hidden_size", "intermediate_size", "num_attention_heads")
        return {
            "vision": {**{key: getattr(vision, key) for key in properties}, "patch_size": vision.patch_size,
                       "image_size": vision.image_size, "absolute_positions": list(
                           native_vision.embeddings.position_embedding.weight.shape),
                       "pooling": type(native_vision.head).__name__},
            "text": {**{key: getattr(text, key) for key in properties}, "vocab_size": text.vocab_size,
                     "max_position_embeddings": text.max_position_embeddings,
                     "projection_size": text.projection_size, "pooling": "last_position_then_linear"},
            "parameters": {"total": trainable + frozen, "trainable": trainable, "frozen": frozen},
        }


def text_cache(directory, metadata, generate):
    """Publish one checksummed file containing both prompt provenance and vectors."""
    fingerprint = json_digest(metadata)
    directory = Path(directory)
    path = directory / f"{fingerprint}.safetensors"

    def read():
        with safe_open(path, framework="pt", device="cpu") as cache:
            stored = json.loads(cache.metadata()["osr"])
            # Small CPU cache tensors should not keep a Windows file mapping alive.
            embeddings = cache.get_tensor("text_embeddings").clone()
        bytes_sha256 = sha256(embeddings.numpy().tobytes()).hexdigest()
        if stored != {"metadata": metadata, "fingerprint": fingerprint, "vectors_sha256": bytes_sha256}:
            raise ValueError(f"Text cache metadata or vector checksum differs: {path}")
        validate_embeddings(embeddings, metadata)
        return embeddings, {"fingerprint": fingerprint, "vectors_sha256": bytes_sha256}

    if path.exists():
        return read()
    with exclusive_writer(path.with_suffix(".lock")):
        if not path.exists():
            embeddings = generate().detach().cpu().contiguous()
            identity = {"metadata": metadata, "fingerprint": fingerprint,
                        "vectors_sha256": sha256(embeddings.numpy().tobytes()).hexdigest()}
            validate_embeddings(embeddings, metadata)
            atomic_write(path, lambda stream: stream.write(save(
                {"text_embeddings": embeddings}, metadata={"osr": json.dumps(identity, sort_keys=True)}
            )))
        return read()


def validate_embeddings(embeddings, metadata):
    if (list(embeddings.shape) != metadata["dimensions"] or embeddings.dtype != torch.float32
            or not embeddings.isfinite().all()
            or not torch.allclose(embeddings.norm(dim=-1), torch.ones(len(embeddings)), atol=1e-6, rtol=1e-6)):
        raise ValueError("Expected a finite FP32 unit-normalized embedding for every indexed prompt")
