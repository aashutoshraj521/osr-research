"""Offline sigmoid math, cache identity and paired SigLIP 2 integration checks."""

import copy
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F
import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq

from models.classification import build_classifier, forward_with_features
from models.siglip2 import SIGLIP2_MODEL_ID, class_aware_loss
from resnet50.evaluate import score_results
from siglip2.cli import main
from siglip2.config import DEFAULT, PROFILES, REFERENCE, load_config
from siglip2.evaluate import SCORES, alignment_values, concept_scores
from siglip2.pretrained import Pretrained, prompt_rows, text_cache
from standard_vit.repro import digest
from test_dinov3 import FIXTURE_EVIDENCE, fixture, fixture_authorization


class Siglip2MathTests(unittest.TestCase):
    def test_class_loss_and_concept_scores(self):
        logits = torch.tensor([[1000., -2., .5], [3., 0., -1000.], [0., 3., 1.]], requires_grad=True)
        labels = torch.tensor([0, 0, 2])
        matches = labels[:, None] == torch.arange(3)
        reference = F.softplus(torch.where(matches, -logits, logits))
        mean, positive, negative = class_aware_loss(logits, labels)
        torch.testing.assert_close(mean, reference.mean())
        torch.testing.assert_close(positive, reference[matches].mean())
        torch.testing.assert_close(negative, reference[~matches].mean())
        mean.backward()
        self.assertTrue(logits.grad.isfinite().all())
        cosine = torch.tensor([[.2, .1, 0.], [.6, 0., .2], [.3, .4, .2]])
        logits = cosine * 2 - 1
        scores = concept_scores(logits, cosine, .6)
        torch.testing.assert_close(scores["mcm"], (cosine.double() / .6).softmax(1).amax(1))
        torch.testing.assert_close(scores["max_sigmoid"], logits.double().sigmoid().amax(1))
        self.assertEqual(scores["max_image_text_cosine"].argsort().tolist(),
                         scores["max_sigmoid"].argsort().tolist())
        self.assertTrue(concept_scores(logits, cosine, 1e-320)["mcm"].isfinite().all())
        correct, margin = alignment_values(cosine, labels)
        torch.testing.assert_close(correct, torch.tensor([.2, .6, .2]))
        torch.testing.assert_close(margin, torch.tensor([.1, .4, -.2]))
        calibration = [{"partition": "known_validation", "label": 0, "score": .7}]
        test = [
            {"partition": "known_test", "label": 0, "score": .8, "prediction": 0, "top_classes": [0, 1]},
            {"partition": "unknown_test", "label": -1, "score": .2, "prediction": 1, "difficulty": "hard"},
        ]
        evaluated = score_results(calibration, test, 2)
        self.assertEqual(evaluated["unknown_detection"]["auroc"], 1.)
        self.assertEqual(evaluated["unknown_detection"]["oscr"], 1.)
        self.assertEqual(evaluated["unknown_detection"]["fpr_at_95_tpr"], 0.)

    def test_prompt_and_cache_identities(self):
        mapping = {"n02012849": [1, "crane"], "n03126707": [2, "crane"], "n00000001": [3, "unknown"]}
        classes = {"n02012849": 1, "n03126707": 0}
        rows = prompt_rows(classes, mapping, "A photo of a {class_name}.")
        self.assertEqual([r["wnid"] for r in rows], ["n03126707", "n02012849"])
        self.assertEqual([r["prompt"] for r in rows], ["A photo of a lifting crane.", "A photo of a crane bird."])
        with TemporaryDirectory() as tmp:
            metadata = {"dimensions": [2, 2], "classes": rows, "split": "one"}
            first, identity = text_cache(tmp, metadata, lambda: torch.eye(2))
            callback = unittest.mock.Mock(side_effect=AssertionError("cache miss"))
            cached, again = text_cache(tmp, metadata, callback)
            callback.assert_not_called()
            self.assertTrue(torch.equal(first, cached))
            self.assertEqual(identity, again)
            _, changed = text_cache(tmp, {**metadata, "split": "two"}, lambda: torch.eye(2))
            self.assertNotEqual(changed["fingerprint"], identity["fingerprint"])
            path = Path(tmp) / (identity["fingerprint"] + ".safetensors")
            content = path.read_bytes()
            path.write_bytes(content[:-1] + bytes([content[-1] ^ 1]))
            with self.assertRaisesRegex(ValueError, "checksum"):
                text_cache(tmp, metadata, callback)
        self.assertEqual(load_config(DEFAULT)["input"]["buckets"], [[224, 224]])


@unittest.skipUnless(find_spec("transformers"), "Install the optional SigLIP 2 requirements")
class Siglip2IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def assets(self, recipe):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast, SiglipConfig, SiglipModel

        result = Pretrained.__new__(Pretrained)
        result.recipe, result.source = recipe, recipe["checkpoint"]
        result.options = {"revision": recipe["revision"]}
        settings = dict(hidden_size=24, intermediate_size=48, num_hidden_layers=1, num_attention_heads=4)
        result.config = SiglipConfig(text_config={**settings, "vocab_size": 16, "max_position_embeddings": 12},
                                     vision_config={**settings, "image_size": 224, "patch_size": 32})
        tokens = {part: i for i, part in enumerate(("<pad>", "<unk>", "a", "photo", "of", "cat", "dog", "."))}
        backend = Tokenizer(WordLevel(tokens, unk_token="<unk>"))
        backend.pre_tokenizer = Whitespace()
        result.tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>", pad_token="<pad>")
        result.preprocessing = {"size": {"width": 224, "height": 224}}
        result.tokenization = {"max_length": 12}
        result.versions = {"fixture": "tiny"}
        with torch.random.fork_rng():
            torch.manual_seed(4)
            native = SiglipModel(result.config).eval()
        native.text_model.requires_grad_(False)
        result.load = lambda: copy.deepcopy(native)
        return result

    def test_native_forward_update_and_frozen_text(self):
        recipe = load_config(DEFAULT)
        assets = self.assets(recipe)
        native = assets.load()
        rows = [{"tokenizer_text": "a photo of a cat."}, {"tokenizer_text": "a photo of a dog."}]
        embeddings = assets.encode(native, rows)
        torch.testing.assert_close(embeddings.norm(dim=1), torch.ones(2))
        model = build_classifier(SIGLIP2_MODEL_ID, 2, vision=native.vision_model, text_embeddings=embeddings,
                                 logit_scale=native.logit_scale, logit_bias=native.logit_bias).eval()
        inputs = torch.randn(3, 3, 224, 224)
        with torch.no_grad():
            logits, pooled = forward_with_features(model, inputs)
            self.assertEqual(pooled.shape, (3, 24))
            ids = assets.tokenizer([r["tokenizer_text"] for r in rows], padding="max_length", max_length=12,
                                   return_attention_mask=False, return_tensors="pt")
            torch.testing.assert_close(logits, native(pixel_values=inputs, **ids).logits_per_image)
            torch.testing.assert_close(model.matching(pooled)[2].norm(dim=1), torch.ones(3))
            with self.assertRaisesRegex(ValueError, "fixed"):
                model(torch.zeros(1, 3, 112, 448))
        frozen = {name: value.detach().clone() for name, value in native.text_model.named_parameters()}
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
        params = {id(p) for group in optimizer.param_groups for p in group["params"]}
        self.assertTrue(all(id(p) not in params and not p.requires_grad for p in native.text_model.parameters()))
        patch_weight = model.vision.embeddings.patch_embedding.weight
        before = patch_weight.detach().clone()
        class_aware_loss(model.train()(inputs), torch.tensor([0, 0, 1]))[0].backward()
        for weight in (patch_weight, model.vision.head.attention.in_proj_weight, model.logit_scale, model.logit_bias):
            self.assertTrue(weight.grad.isfinite().all() and weight.grad.abs().max() > 0)
        optimizer.step()
        self.assertFalse(torch.equal(before, patch_weight))
        for name, parameter in native.text_model.named_parameters():
            self.assertIsNone(parameter.grad)
            self.assertTrue(torch.equal(parameter, frozen[name]))
        self.assertFalse(model.text_embeddings.requires_grad)
        self.assertNotIn("text_embeddings", model.state_dict())
        restored = assets.classifier(embeddings).eval()
        restored.load_state_dict(model.state_dict(), strict=True)
        with torch.inference_mode():
            torch.testing.assert_close(restored(inputs), model.eval()(inputs), atol=0, rtol=0)

    def test_cli_pair_restart_scores_and_probes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            study = fixture(root)
            root.joinpath("metadata").mkdir()
            mapping = {"n00000001": [1, "cat"], "n00000002": [2, "dog"], "n00000003": [3, "tiger"]}
            for folder in ("metadata", "annotations"):
                (root / folder / "class_mapping.json").write_text(json.dumps(mapping))
            manifest = root / "annotations" / "metadata.parquet"
            records = pq.read_table(manifest).to_pylist()
            for row in records:
                row.update(crop_x0=0, crop_y0=0, crop_w=36, crop_h=36, pad_top=0, pad_left=0)
                with Image.open(root / row["bbox_image_path"]) as image:
                    array = np.asarray(image.convert("RGB")).copy()
                array[:9] = array[27:] = 0
                array[:, :9] = array[:, 27:] = 0
                image_path = root / row["final_image_path"]
                Image.fromarray(array).save(image_path)
                row["final_image_sha256"] = digest(image_path)
            pq.write_table(pa.Table.from_pylist(records), manifest)
            recipe = load_config(DEFAULT)
            recipe["runtime"].update(micro_batch_size=2, accumulation=2)
            recipe["training"].update(epochs=2, warmup_epochs=1)
            recipe_path = root / "recipe.json"
            recipe_path.write_text(json.dumps(recipe))
            cache_dir = root / "cache"
            common = ["--config", str(recipe_path), "--cache-dir", str(cache_dir)]
            paired = [*common, "--data", str(study), "--device", "cpu"]
            original, foreground = "SIGLIP2-E1", "SIGLIP2-E4"
            runs = root / "runs"

            def invoke(action, profile, *args, run_dir=runs):
                main([action, *paired, "--profile", profile, "--run-dir", str(run_dir), *args])

            def stop_after_epoch_one(report):
                if report.get("epoch") == 1:
                    raise InterruptedError("fixture interruption")

            with (patch("siglip2.cli.Pretrained", side_effect=lambda recipe, **_: self.assets(recipe)),
                  patch("siglip2.cli.authorize_training", side_effect=fixture_authorization)):
                with patch("siglip2.cli.report", side_effect=stop_after_epoch_one):
                    with self.assertRaises(InterruptedError):
                        invoke("train", original, "--authorize-training", *FIXTURE_EVIDENCE)
                with patch("siglip2.cli.report"):
                    invoke("train", original, "--authorize-training", *FIXTURE_EVIDENCE, "--resume")
                    invoke("train", original, "--authorize-training", *FIXTURE_EVIDENCE, run_dir=root / "uninterrupted")
                    invoke("train", foreground, "--authorize-training", *FIXTURE_EVIDENCE)
                    for profile in (original, foreground, REFERENCE):
                        thresholds = {}
                        for condition in ("original", "foreground"):
                            output = root / f"{profile}-{condition}.json"
                            artifact = output.with_suffix(".parquet")
                            invoke("evaluate", profile, "--condition", condition, "--output", str(output),
                                   "--artifacts", str(artifact), "--scores", *SCORES, "--retrieval")
                            evaluation = json.loads(output.read_text())
                            self.assertEqual(set(evaluation["scores"]), set(SCORES))
                            self.assertEqual(evaluation["same_ranking_up_to_numerical_ties"],
                                             ["mls", "max_image_text_cosine", "max_sigmoid"])
                            self.assertEqual(evaluation["scores"]["mls"]["calibration_size"], 2)
                            self.assertIn("hard", evaluation["scores"]["mcm"]["by_difficulty"])
                            self.assertEqual(evaluation["semantics"]["known_count"], 2)
                            self.assertIn("hit_at_1", evaluation["semantics"]["class_identity_retrieval"])
                            self.assertEqual(pq.read_table(artifact).num_rows, 3)
                            for method, result in evaluation["scores"].items():
                                self.assertEqual(thresholds.setdefault(method, result["threshold"]),
                                                 result["threshold"])
                    feature_artifact = root / "features.parquet"
                    invoke("features", original, "--condition", "foreground", "--partition", "known_train",
                           "--representation", "alignment", "--output", str(feature_artifact))
                    features = torch.tensor(pq.read_table(feature_artifact)["features"].to_pylist())
                    torch.testing.assert_close(features.norm(dim=1), torch.ones(8))
                    from scripts.semantic_analysis import analyze

                    gallery = root / "pooled-train.parquet"
                    invoke("features", original, "--condition", "original", "--partition", "known_train",
                           "--output", str(gallery))
                    measured = analyze(gallery, {view: root / f"{original}-{view}.parquet"
                                                 for view in ("original", "foreground")})
                    self.assertEqual(measured["feature_contract"]["normalization"], "native_attention_pool")
                    self.assertEqual(measured["representation_stability"]["count"], 3)
                    gallery_contract = json.loads(pq.read_schema(gallery).metadata[b"osr"])["feature_contract"]
                    for view in ("original", "foreground"):
                        eval_contract = json.loads(
                            pq.read_schema(root / f"{original}-{view}.parquet").metadata[b"osr"]
                        )["feature_contract"]
                        for key in ("code_revision", "clean_checkout", "software",
                                    "feature_transform_sha256", "text_cache_sha256"):
                            self.assertIn(key, eval_contract)
                            self.assertIsNotNone(eval_contract[key])
                            self.assertEqual(eval_contract[key], gallery_contract[key])
                    probes = root / "probes.json"
                    probes.write_text(json.dumps({"instance_ids": ["source-10-box"],
                                                 "swap_donors": {"source-10-box": "source-11-box"}}))
                    diagnostic = root / "diagnostic.json"
                    invoke("diagnostics", original, "--probes", str(probes), "--attribution", "--output", str(diagnostic))
                    result = json.loads(diagnostic.read_text())
                    self.assertEqual(result["summary"]["swapped"]["count"], 1)
                    self.assertAlmostEqual(sum(result["rows"][0][f"{name}_gradient_mass"]
                                               for name in ("foreground", "background", "padding")), 1, places=6)
                    inference = root / "inference.json"
                    invoke("predict", original, "--image", str(root / "source-10.jpg"), "--output", str(inference))
                    self.assertIn("mcm", json.loads(inference.read_text())["predictions"][0]["scores"])

            self.assertEqual(len(list(cache_dir.glob("*.safetensors"))), 1)
            states = []
            for run_dir in (runs, root / "uninterrupted"):
                directory = run_dir / "repeat-1" / original
                record = json.loads((directory / "latest.json").read_text())
                states.append(torch.load(directory / f"state-{record['slot']}.pt", weights_only=True))
            self.assertEqual(states[0]["global_step"], 4)
            self.assertEqual(states[0]["metrics"]["sample_exposures"], 16)
            for key, value in states[0]["model"].items():
                torch.testing.assert_close(value, states[1]["model"][key], atol=0, rtol=0)
