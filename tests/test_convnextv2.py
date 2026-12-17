"""Dataset-independent acceptance tests for Architecture 04."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image
from timm.models.convnext import ConvNeXt, ConvNeXtBlock

from convnextv2.cli import bind_pair, main
from convnextv2.config import DEFAULT, STANDARD_LOSS, load_config, loss_settings
from convnextv2.data import BucketDataset, PackedMaskIndex, epoch_groups, loader, native_diagnostic_mask
from convnextv2.fcmae import (
    FCMAE, masked_block, masked_encode, patch_grid, patch_targets, patchify, random_mask,
    reconstruction_loss_terms, transfer_encoder, unpatchify, weighted_reconstruction_terms,
)
from convnextv2.trainer import latest, optimizer_update, read_checkpoint
from dinov3.data import read_study
from models import build_convnextv2_base
from models.convnextv2 import ConvNeXtV2Classifier
from storage import pack_mask
from test_dinov3 import FIXTURE_EVIDENCE, fixture, fixture_authorization


def small_classifier(num_classes, *, drop_path_rate=0.0):
    network = ConvNeXt(depths=(1, 1, 1, 1), dims=(8, 16, 24, 32), use_grn=True,
                       ls_init_value=None, num_classes=num_classes, drop_path_rate=drop_path_rate)
    return ConvNeXtV2Classifier(network)


def with_mask_geometry(manifest):
    records = pq.read_table(manifest).to_pylist()
    for record in records:
        record.update(crop_x0=0, crop_y0=0, crop_w=36, crop_h=36, pad_left=0, pad_top=0)
    pq.write_table(pa.Table.from_pylist(records), manifest, row_group_size=3)


class ConvNeXtTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    @torch.no_grad()
    def test_base_architecture_and_reference_shapes(self):
        model = build_convnextv2_base(1000, drop_path_rate=0.2).eval()
        stages = model.encoder.stages
        self.assertEqual([len(stage.blocks) for stage in stages], [3, 3, 27, 3])
        self.assertEqual([stage.blocks[0].conv_dw.out_channels for stage in stages], [128, 256, 512, 1024])
        self.assertEqual(sum(p.numel() for p in model.parameters()), 88_717_800)
        self.assertTrue(all(p.requires_grad for p in model.parameters()))
        self.assertEqual(model.encoder.stem[0].kernel_size, (4, 4))
        self.assertEqual(model.encoder.stem[0].stride, (4, 4))
        self.assertIsInstance(model.encoder.stem[1], torch.nn.LayerNorm)
        self.assertIsInstance(stages[0].downsample, torch.nn.Identity)
        self.assertAlmostEqual(stages[-1].blocks[-1].drop_path.drop_prob, 0.2)
        self.assertIsInstance(stages[0].blocks[0].drop_path, torch.nn.Identity)
        self.assertIsInstance(model.head.norm, torch.nn.LayerNorm)
        x = torch.linspace(-4, 4, 9)
        for stage in stages[1:]:
            self.assertIsInstance(stage.downsample[0], torch.nn.LayerNorm)
            self.assertEqual(stage.downsample[1].kernel_size, (2, 2))
            self.assertEqual(stage.downsample[1].stride, (2, 2))
        for stage in stages:
            for block in stage.blocks:
                self.assertEqual(block.conv_dw.kernel_size, (7, 7))
                self.assertEqual(block.conv_dw.groups, block.conv_dw.in_channels)
                self.assertEqual(block.mlp.fc1.out_features, 4 * block.conv_dw.in_channels)
                self.assertEqual(block.mlp.fc2.out_features, block.conv_dw.in_channels)
                self.assertIsInstance(block.norm, torch.nn.LayerNorm)
                torch.testing.assert_close(block.mlp.act(x), torch.nn.functional.gelu(x))
                self.assertIsNone(block.gamma)
                self.assertEqual(torch.count_nonzero(block.mlp.grn.weight), 0)
                self.assertEqual(torch.count_nonzero(block.mlp.grn.bias), 0)
        for height, width in ((224, 224), (224, 320)):
            images = torch.zeros(1, 3, height, width)
            features_map = model.encoder.stem(images)
            for i, stage in enumerate(stages):
                features_map = stage(features_map)
                self.assertEqual(features_map.shape, (1, 128 << i, height // (4 << i), width // (4 << i)))
            result = model.predict(images)
            logits, features = result["logits"], result["features"]
            self.assertEqual(logits.shape, (1, 1000))
            self.assertEqual(features.shape, (1, 1024))
            torch.testing.assert_close(result["knownness"], logits.amax(dim=1))
            torch.testing.assert_close(result["labels"], logits.argmax(dim=1))
            torch.testing.assert_close(features, model.head.norm(features_map.mean((2, 3), keepdim=True)).flatten(1))
            torch.testing.assert_close(logits, model.head.fc(features))
        images = torch.randn(1, 3, 64, 96)
        autoencoder = FCMAE(model.encoder).eval()
        self.assertEqual(autoencoder.mask_ratio, 0.60)
        self.assertEqual(autoencoder.projection.out_channels, 512)
        self.assertEqual(autoencoder.mask_token.shape, (1, 512, 1, 1))
        self.assertIsInstance(autoencoder.decoder, ConvNeXtBlock)
        output, hidden = autoencoder(images)
        self.assertEqual(output.shape, (1, 6, 3072))
        torch.testing.assert_close(masked_encode(model.encoder, images, torch.zeros_like(hidden)),
                                   model.encoder(images), atol=0, rtol=0)

    def test_grn_excludes_hidden_activations(self):
        block = ConvNeXtBlock(2, use_grn=True, ls_init_value=None).eval()
        block.mlp.grn.weight.data.fill_(0.5)
        block.mlp.grn.bias.data.fill_(0.2)
        block.mlp.fc1.bias.data.fill_(1)
        x = torch.randn(1, 2, 2, 3)
        hidden = torch.tensor([[[[False, True, True], [False, True, False]]]])
        shortcut = x.masked_fill(hidden, 0)
        convolved = block.conv_dw(shortcut).permute(0, 2, 3, 1)
        valid = ~hidden[:, 0]
        activated = block.mlp.act(block.mlp.fc1(block.norm(convolved[valid])))
        g = activated.square().sum(0).sqrt()
        relative = g / (g.mean() + 1e-6)
        expected = activated + 0.5 * relative * activated + 0.2
        actual = masked_block(block, x, hidden).permute(0, 2, 3, 1)
        torch.testing.assert_close(actual[valid], shortcut.permute(0, 2, 3, 1)[valid] + block.mlp.fc2(expected))
        self.assertEqual(actual[~valid].abs().sum().item(), 0)

    def test_rectangular_roundtrip_loss_and_no_target_leakage(self):
        for height, width in ((224, 224), (224, 320), (320, 224), (256, 384)):
            x = torch.randn(2, 3, height, width)
            grid = patch_grid(height, width)
            torch.testing.assert_close(x, unpatchify(patchify(x), grid), rtol=0, atol=0)
            eligible = torch.ones(2, *grid, dtype=torch.bool)
            masks = [random_mask(eligible, 0.6, generator=torch.Generator().manual_seed(42)) for _ in range(2)]
            self.assertTrue(torch.equal(*masks))
            self.assertTrue(torch.all(masks[0].sum((1, 2)) == grid[0] * grid[1] - int(grid[0] * grid[1] * 0.4)))
            self.assertFalse(torch.equal(masks[0][0], masks[0][1]))
        x = torch.randn(2, 3, 64, 96)
        model = FCMAE(small_classifier(3).encoder, decoder_dim=16).eval()
        for stage in model.encoder.stages:
            stage.blocks[0].mlp.grn.weight.data.fill_(0.25)
        prediction, mask = model(x, generator=torch.Generator().manual_seed(18))
        per_pixel = mask[:, None].repeat_interleave(32, -1).repeat_interleave(32, -2)
        changed = torch.where(per_pixel, x + 9, x)
        prediction2, _ = model(changed, hidden=mask)
        torch.testing.assert_close(prediction, prediction2, atol=0, rtol=0)
        torch.testing.assert_close(masked_encode(model.encoder, x, mask),
                                   masked_encode(model.encoder, changed, mask), atol=0, rtol=0)
        valid = torch.ones_like(per_pixel)
        loss, count = reconstruction_loss_terms(x, prediction, mask, valid, False)
        expected = (prediction - patchify(x)).square().mean(-1)[mask.flatten(1)].mean()
        torch.testing.assert_close(loss / count, expected)
        changed_loss, _ = reconstruction_loss_terms(changed, prediction2, mask, valid, False)
        self.assertGreater(float((changed_loss - loss).detach().abs()), 1)
        invisible = ~mask.flatten(1)
        alternate = prediction.detach() + invisible[..., None] * 20
        torch.testing.assert_close(reconstruction_loss_terms(x, alternate, mask, valid, False)[0], loss)
        black = torch.zeros_like(x)
        black_loss, count = reconstruction_loss_terms(black, model(black, hidden=mask)[0], mask, valid, True)
        self.assertTrue(black_loss.isfinite())
        normalized_loss, count = reconstruction_loss_terms(x, prediction, mask, valid, True)
        target = patchify(x)
        target = (target - target.mean(-1, keepdim=True)) / (target.var(-1, keepdim=True) + 1e-6).sqrt()
        torch.testing.assert_close(normalized_loss / count,
                                   (prediction - target).square().mean(-1)[mask.flatten(1)].mean())
        (normalized_loss / count).backward()
        for parameter in (model.encoder.stem[0].weight, model.projection.weight,
                          model.decoder.conv_dw.weight, model.prediction.weight, model.mask_token):
            self.assertTrue(parameter.grad.isfinite().all())
            self.assertGreater(parameter.grad.abs().sum().item(), 0)
        padded = torch.zeros(1, 1, 64, 96, dtype=torch.bool)
        padded[:, :, :32, :40] = True
        mostly_padded = torch.ones((1, 2, 3), dtype=torch.bool)
        total, units = reconstruction_loss_terms(black[:1], torch.ones_like(prediction[:1]),
                                                 mostly_padded, padded, True)
        self.assertEqual((total.item(), units.item()), (2, 2))

    @torch.no_grad()
    def test_strict_encoder_transfer(self):
        model = FCMAE(small_classifier(3).encoder, decoder_dim=16).eval()
        classifier = small_classifier(5).eval()
        head = classifier.head.fc.weight.clone()
        state = model.state_dict()
        audit = transfer_encoder(classifier, state)
        self.assertGreater(audit["transferred_tensors"], 0)
        self.assertEqual(audit["missing"], [])
        self.assertEqual(audit["unexpected"], [])
        torch.testing.assert_close(classifier.head.fc.weight, head, atol=0, rtol=0)
        for key, tensor in classifier.encoder.state_dict().items():
            self.assertTrue(torch.equal(tensor, state[f"encoder.{key}"]))
        x = torch.randn(1, 3, 96, 64)
        torch.testing.assert_close(classifier.encoder(x), model.encoder(x), atol=0, rtol=0)
        broken = dict(state)
        broken.pop("encoder.stem.0.weight")
        with self.assertRaisesRegex(ValueError, r"missing=.*stem.0.weight"):
            transfer_encoder(classifier, broken)
        with self.assertRaisesRegex(ValueError, r"unexpected=.*encoder.fake"):
            transfer_encoder(classifier, {**state, "encoder.fake": torch.zeros(1)})

    def test_packed_diagnostic_mask_geometry(self):
        mask = torch.zeros(6, 6, dtype=torch.bool)
        mask[2:4, 1:4] = True
        record = {**pack_mask(mask.numpy()), "crop_x0": 5, "crop_y0": 3, "crop_w": 6, "crop_h": 2,
                  "pad_left": 0, "pad_top": 2, "orig_width": 12, "orig_height": 9}
        original = native_diagnostic_mask(record, "original", (12, 9))
        self.assertEqual(original.sum(), 6)
        self.assertTrue(original[3:5, 6:9].all())
        self.assertTrue((native_diagnostic_mask(record, "foreground", (6, 6)) == mask.numpy()).all())

    def test_weighted_loss_and_prediction_gradients(self):
        images = torch.zeros(1, 3, 32, 64)
        valid = torch.zeros(1, 1, 32, 64, dtype=torch.bool)
        valid[..., 0, [0, 1, 32]] = True
        foreground = torch.zeros_like(valid)
        foreground[..., 0, [0, 2, 32]] = True
        hidden = torch.tensor([[[True, False]]])
        output = torch.zeros_like(images)
        output[..., 0, [0, 1, 2, 32]] = torch.tensor([2., 4., 8., 16.])
        predictions = patchify(output).requires_grad_()
        for weight, expected_num, expected_den in ((0., 4., 1.), (0.25, 8., 1.25)):
            num, den = weighted_reconstruction_terms(
                images, predictions, hidden, valid, foreground, True, background_weight=weight,
                target_normalization="foreground",
            )
            self.assertEqual((num.item(), den.item()), (expected_num, expected_den))
            if not weight:
                predictions.retain_grad()
                (num / den).backward()
                grad = unpatchify(predictions.grad, (1, 2))
                torch.testing.assert_close(grad[..., 0, 0], torch.full((1, 3), 4 / 3.))
                grad[..., 0, 0] = 0
                self.assertEqual(torch.count_nonzero(grad).item(), 0)
        both_hidden = torch.ones_like(hidden)
        num, den = weighted_reconstruction_terms(
            images, predictions, both_hidden, valid, valid, False,
            background_weight=0., target_normalization="valid",
        )
        self.assertEqual((num.item(), den.item()), (4 + 16 + 256, 3))
        base, patches = reconstruction_loss_terms(images, predictions, both_hidden, valid, False)
        self.assertNotEqual((num / den).item(), (base / patches).item())
        num, den = weighted_reconstruction_terms(
            images, predictions, hidden, valid, torch.zeros_like(valid), True,
            background_weight=0., target_normalization="foreground",
        )
        self.assertEqual((num.item(), den.item()), (0., 0.))

    def test_foreground_normalization_excludes_background(self):
        images = torch.randn(2, 3, 64, 96)
        valid = torch.ones_like(images[:, :1], dtype=torch.bool)
        valid[0, :, :32, :32] = False
        foreground = torch.zeros_like(valid)
        foreground[..., 1, 34] = True
        modified = torch.where(foreground, images, 500 * images + 10)
        before, selected, _, _ = patch_targets(images, valid, True, foreground=foreground)
        after, _, _, _ = patch_targets(modified, valid, True, foreground=foreground)
        torch.testing.assert_close(before, after, atol=0, rtol=0)
        self.assertEqual(int(selected.sum()), 6)
        for i in range(2):
            rgb = images[i, :, 1, 34]
            expected = (rgb - rgb.mean()) / (rgb.var() + 1e-6).sqrt()
            torch.testing.assert_close(before[i][selected[i]], expected)
        with_bg, defined, _, _ = patch_targets(modified, valid, True, foreground=foreground,
                                                normalize_background=True)
        torch.testing.assert_close(with_bg[selected], before[selected])
        self.assertTrue(with_bg.isfinite().all() and not defined[0, 0].any())

    def test_accumulation_uses_total_weight_and_rejects_empty_group(self):
        class Toy(torch.nn.Module):
            mask_ratio = 0.60
            norm_pix_loss = False

            def __init__(self):
                super().__init__()
                self.value = torch.nn.Parameter(torch.tensor(1.5))

            def forward(self, images, *, hidden, valid):
                return self.value * patchify(torch.ones_like(images)), hidden

        masks = torch.tensor([[[True, False]], [[True, False]], [[True, False]]])
        valid = torch.zeros(3, 1, 32, 64, dtype=torch.bool)
        valid[..., 0, :4] = True
        foreground = torch.zeros_like(valid)
        foreground[0, ..., 0, :1] = True
        foreground[2, ..., 0, :3] = True
        images = torch.tensor([0., 1., 3.])[:, None, None, None].expand(-1, 3, 32, 64)
        batches = [{"image": images[i:i+1], "valid": valid[i:i+1], "foreground_mask": foreground[i:i+1],
                    "has_segment": torch.tensor([True]), "instance_id": [str(i)]} for i in range(3)]
        device = torch.device("cpu")
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        for weight, expected in ((0., 4.), (0.25, 6.)):
            actual, reference = Toy(), Toy()
            optimizer = torch.optim.SGD(actual.parameters(), lr=0.1)
            ref_optimizer = torch.optim.SGD(reference.parameters(), lr=0.1)
            settings = {"reconstruction_loss": "foreground_weighted", "background_weight": weight,
                        "target_normalization": "valid"}
            prediction, _ = reference(images, hidden=masks, valid=valid)
            n, d = weighted_reconstruction_terms(images, prediction, masks, valid, foreground, False,
                                                background_weight=weight, target_normalization="valid")
            (n / d).backward()
            ref_optimizer.step()
            with patch("convnextv2.trainer.mask_batch", return_value=(masks[:1], 1)):
                loss, denominator = optimizer_update(actual, batches, optimizer, scaler, device, "pretrain",
                                                     None, 0., 0, objective=settings)
                self.assertEqual(denominator, expected)
                self.assertAlmostEqual(loss, (n / d).item())
                torch.testing.assert_close(actual.value, reference.value)
                if not weight:
                    before = actual.value.detach().clone()
                    with self.assertRaisesRegex(ValueError, "Zero effective reconstruction weight.*instances"):
                        optimizer_update(actual, batches[1:2], optimizer, scaler, device, "pretrain",
                                         None, 0., 0, objective=settings)
                    torch.testing.assert_close(actual.value, before, rtol=0, atol=0)

    def test_variable_buckets_and_shared_recipe(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            samples = []
            for i, size in enumerate(((80, 20), (20, 80))):
                path = directory / f"{i}.png"
                Image.new("RGB", size).save(path)
                samples.append(SimpleNamespace(
                    original=path, instance_id=str(i), source_id=str(i), source_split="train", box_idx=0,
                    wnid="n00000001", partition="known_train", difficulty="", label=0,
                ))
            cfg = load_config(DEFAULT.with_name("convnextv2.smoke.json"))
            runtime = {**cfg["runtime"], "micro_batch_size": 2, "accumulation": 1}
            dataset = BucketDataset(samples, {"known_train"}, "original", cfg["input"])
            groups = epoch_groups(dataset, runtime, 0, torch.Generator())
            self.assertEqual(len(groups), 1)
            self.assertEqual(len(groups[0]), 2)
            actual = {tuple(b["image"].shape[-2:]) for b in loader(
                dataset, groups[0], runtime, torch.device("cpu"))}
            self.assertEqual(actual, {(64, 96), (96, 64)})
            self.assertLess(int(dataset[0]["valid"].sum()), 64 * 96)
            identity = {"config_sha256": "A", "data": {}, "class_to_index": {}}
            bind_pair(directory, identity)
            bind_pair(directory, identity)
            with self.assertRaisesRegex(ValueError, "same config and data"):
                bind_pair(directory, {**identity, "config_sha256": "B"})

    def test_exif_letterbox_flip_and_indexed_mask_audit(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source, foreground_path, manifest = (root / name for name in ("orig.png", "fg.png", "mask.parquet"))
            mask = torch.zeros(8, 8, dtype=torch.bool)
            mask[2:4, 2:5] = True
            mask[3, 5] = True
            display = torch.zeros(30, 12, dtype=torch.uint8)
            display[7:11, 2:10] = mask[2:6].to(torch.uint8) * 255
            exif = Image.Exif()
            exif[274] = 6
            Image.fromarray(display.numpy()).convert("RGB").transpose(Image.Transpose.ROTATE_90).save(source, exif=exif)
            Image.fromarray(mask.to(torch.uint8).mul(255).numpy()).convert("RGB").save(foreground_path)
            row = SimpleNamespace(instance_id="instance", source_id="source", original=source,
                                  foreground=foreground_path, partition="known_train", source_split="train",
                                  box_idx=0, wnid="n00000001", difficulty="", label=0)
            record = {**pack_mask(mask.numpy()), "instance_id": row.instance_id, "crop_x0": 2, "crop_y0": 7,
                      "crop_w": 8, "crop_h": 4, "pad_left": 0, "pad_top": 2, "orig_width": 12, "orig_height": 30}
            pq.write_table(pa.Table.from_pylist([record]), manifest)
            index = PackedMaskIndex(manifest, [row])
            self.assertEqual(index.audit([row])["errors"], [])
            with patch("convnextv2.data.MASK_CACHE_BYTES", 0):
                self.assertEqual(index.get(row.instance_id)["mask_packed"], record["mask_packed"])
                self.assertIsNone(index.cached_table)
            settings = load_config(DEFAULT.with_name("convnextv2.smoke.json"))["input"]
            settings.update(flip_probability=1., mean=[0., 0., 0.], std=[1., 1., 1.])
            for condition in ("original", "foreground"):
                plain = BucketDataset([row], {"known_train"}, condition, settings, masks=index, require_masks=True)[0]
                flipped = BucketDataset([row], {"known_train"}, condition, settings, masks=index,
                                        require_masks=True, training=True)[0]
                for key in ("image", "valid", "foreground_mask"):
                    torch.testing.assert_close(flipped[key], plain[key].flip(-1))
                selected = plain["foreground_mask"]
                self.assertEqual(selected.dtype, torch.bool)
                self.assertFalse((selected & ~plain["valid"]).any())
                self.assertGreater(float(plain["image"][selected.expand_as(plain["image"])].mean()), 0.8)
            index.close()
            self.assertIsNone(index.file)
            for update, reason in (
                ({"mask_packed": None}, "Missing packed mask"),
                ({"mask_packed_sha256": "0" * 64}, "SHA-256"),
                ({"orig_width": 30}, "EXIF-transposed"),
                ({"foreground_pixel_count": 1}, "count"),
            ):
                pq.write_table(pa.Table.from_pylist([{**record, **update}]), manifest)
                error, = PackedMaskIndex(manifest, [row]).audit([row])["errors"]
                self.assertEqual((error["instance_id"], error["source_image_id"]), ("instance", "source"))
                self.assertIn(reason, error["reason"])

    def test_training_resume_evaluation_and_profiles(self):
        with (TemporaryDirectory() as tmp,
              patch("convnextv2.trainer.build_convnextv2_base", small_classifier),
              patch("convnextv2.cli.report"),
              patch("convnextv2.cli.authorize_training", side_effect=fixture_authorization)):
            root = Path(tmp)
            blocked = root / "blocked"
            blocked.mkdir()
            with self.assertRaisesRegex(ValueError, "non-known"):
                read_study(fixture(blocked, leak=True))
            study = root / "study"
            study.mkdir()
            data = fixture(study)
            manifest = study / "annotations" / "metadata.parquet"
            with_mask_geometry(manifest)
            config_path = root / "recipe.json"
            cfg = load_config(DEFAULT.with_name("convnextv2.smoke.json"))
            cfg["pretrain"]["drop_path"] = cfg["finetune"]["drop_path"] = 0.15
            config_path.write_text(json.dumps(cfg), encoding="utf-8")
            samples, _, _, _, _ = read_study(data)
            index = PackedMaskIndex(manifest, samples)
            index.get(samples[0].instance_id)
            dataset = BucketDataset(samples, {"known_train"}, "original", cfg["input"], training=True,
                                    masks=index, require_masks=True)
            batches = epoch_groups(dataset, cfg["runtime"], 0, torch.Generator())[0]
            workers = {**cfg["runtime"], "workers": 1}
            for batch in loader(dataset, batches, workers, torch.device("cpu")):
                self.assertEqual(tuple(batch["image"].shape[2:]), (64, 96))
                self.assertTrue(batch["foreground_mask"].any())
            index.close()

            def call(action, *args, profile="CNX-E01", runs="run"):
                main([action, "--profile", profile, "--data", str(data), "--run-dir", str(root / runs),
                      "--device", "cpu", "--config", str(config_path), *map(str, args)])

            run = root / "run" / "CNX-E01"
            resumable = root / "resumed" / "CNX-E01"
            for action in ("pretrain", "finetune"):
                call(action, "--authorize-training", *FIXTURE_EVIDENCE)
                def interrupt(value):
                    if value.get("optimizer_steps") == 1:
                        raise InterruptedError

                with patch("convnextv2.cli.report", interrupt), self.assertRaises(InterruptedError):
                    call(action, "--authorize-training", *FIXTURE_EVIDENCE, runs="resumed")
                call(action, "--authorize-training", *FIXTURE_EVIDENCE, "--resume", runs="resumed")
                expected = torch.load(latest(run / action)[0], weights_only=True, map_location="cpu")
                actual = torch.load(latest(resumable / action)[0], weights_only=True, map_location="cpu")
                for key, tensor in expected["model"].items():
                    torch.testing.assert_close(actual["model"][key], tensor, rtol=0, atol=0)
                self.assertEqual(expected["progress"], actual["progress"])
                self.assertEqual(expected["scheduler"], actual["scheduler"])
                self.assertEqual(actual["format"], "osr-convnextv2-v2")
            call("pretrain", "--authorize-training", *FIXTURE_EVIDENCE, profile="CNX-E02")
            call("finetune", "--authorize-training", *FIXTURE_EVIDENCE, profile="CNX-E02")
            for profile in ("CNX-E01", "CNX-E02"):
                for condition in ("original", "foreground"):
                    metrics = root / f"{profile}-{condition}.json"
                    logits = metrics.with_suffix(".parquet")
                    call("evaluate", "--condition", condition, "--output", metrics,
                         "--artifacts", logits, profile=profile)
                    report = json.loads(metrics.read_text())
                    self.assertIn("auroc", report["unknown_detection"])
                    self.assertIn("hard", report["by_difficulty"])
                    columns = pq.read_table(logits)
                    self.assertEqual(columns.num_rows, 3)
                    self.assertEqual(columns["features"].type.list_size, 32)
                    self.assertEqual(columns["logits"].type.list_size, 2)
                    self.assertEqual(columns["mls"].to_pylist(), [max(row) for row in columns["logits"].to_pylist()])
            for stage in ("pretrain", "finetune"):
                output = root / f"{stage}-features.parquet"
                call("features", "--stage", stage, "--partition", "known_validation", "--output", output)
                table = pq.read_table(output)
                self.assertEqual(table["features"].type.list_size, 32)
                self.assertEqual("logits" in table.column_names, stage == "finetune")
            from scripts.semantic_analysis import analyze

            gallery = root / "known-training.parquet"
            call("features", "--stage", "finetune", "--partition", "known_train", "--output", gallery)
            measured = analyze(gallery, {name: root / f"CNX-E01-{name}.parquet"
                                         for name in ("original", "foreground")})
            self.assertEqual(measured["representation_stability"]["count"], 3)
            gallery_contract = json.loads(pq.read_schema(gallery).metadata[b"osr"])["feature_contract"]
            for name in ("original", "foreground"):
                eval_contract = json.loads(
                    pq.read_schema(root / f"CNX-E01-{name}.parquet").metadata[b"osr"]
                )["feature_contract"]
                for key in ("code_revision", "clean_checkout", "software", "feature_transform_sha256"):
                    self.assertIn(key, eval_contract)
                    self.assertIsNotNone(eval_contract[key])
                    self.assertEqual(eval_contract[key], gallery_contract[key])
            diagnostic = root / "test-images.csv"
            probes = [f"{row.instance_id},study/{row.original.name}" for row in samples
                      if row.partition in {"known_test", "unknown_test"}]
            diagnostic.write_text("instance_id,image\n" + "\n".join(probes), encoding="utf-8")
            probe_metrics = root / "probe.json"
            call("evaluate", "--test-images", diagnostic, "--output", probe_metrics,
                 "--artifacts", probe_metrics.with_suffix(".parquet"))
            self.assertIn("diagnostic_images_sha256", json.loads(probe_metrics.read_text()))
            report_path = root / "reconstruction.json"
            call("reconstruct", "--output", report_path, "--grids", 1, "--grid-dir", root / "grids")
            recon = json.loads(report_path.read_text())
            self.assertIsNotNone(recon["results"]["foreground"]["target_space_mse"])
            self.assertIsNone(recon["results"]["background"]["target_space_mse"])
            self.assertEqual(recon["effective_reconstruction_denominator"],
                             recon["mask_coverage"]["masked_foreground_pixels"])
            self.assertIsNone(recon["masked_patch_objective_mse"])
            self.assertTrue((root / "grids" / "0000.png").is_file())
            cfg["fcmae"].update(STANDARD_LOSS)
            config_path.write_text(json.dumps(cfg), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "same config and data"):
                call("pretrain", "--authorize-training", *FIXTURE_EVIDENCE, "--resume")
            with self.assertRaisesRegex(ValueError, "Checkpoint condition"):
                identity = torch.load(latest(run / "pretrain")[0], weights_only=True)["identity"]
                read_checkpoint(run / "pretrain", identity)
            path, _ = latest(run / "pretrain")
            with path.open("ab") as stream:
                stream.write(b"x")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                latest(run / "pretrain")

    def test_legacy_recipe_and_mask_failure(self):
        with (TemporaryDirectory() as temp, patch("convnextv2.trainer.build_convnextv2_base", small_classifier),
              patch("convnextv2.cli.report"),
              patch("convnextv2.cli.authorize_training", side_effect=fixture_authorization)):
            root = Path(temp)
            data = fixture(root)  # Original fixture lacks crop and padding fields.
            manifest = root / "annotations" / "metadata.parquet"
            rows = pq.read_table(manifest).to_pylist()
            rows[0]["foreground_pixel_count"] = rows[0]["mask_packed"] = None
            pq.write_table(pa.Table.from_pylist(rows), manifest)
            config_path = root / "recipe.json"
            cfg = load_config(DEFAULT.with_name("convnextv2.smoke.json"))
            argv = ["pretrain", "--profile", "CNX-E01", "--data", str(data), "--run-dir", str(root / "run"),
                    "--config", str(config_path), "--device", "cpu", "--authorize-training", *FIXTURE_EVIDENCE]
            cfg["fcmae"]["background_weight"] = True
            config_path.write_text(json.dumps(cfg), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "background_weight must be numeric"):
                load_config(config_path)
            cfg["fcmae"].update(background_weight=0., norm_pix_loss=False)
            config_path.write_text(json.dumps(cfg), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "requires norm_pix_loss"):
                load_config(config_path)
            cfg["fcmae"]["norm_pix_loss"] = True
            config_path.write_text(json.dumps(cfg), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalid or missing target-instance masks"):
                main(argv)
            run = root / "run" / "CNX-E01"
            audit = json.loads((run / "mask-audit.json").read_text())
            self.assertGreater(audit["invalid_instances"], 0)
            self.assertIn("source_image_id", audit["errors"][0])
            self.assertFalse((run / "pretrain").exists())
            for key in STANDARD_LOSS:
                cfg["fcmae"].pop(key)
            config_path.write_text(json.dumps(cfg), encoding="utf-8")
            self.assertEqual(load_config(config_path), cfg)
            self.assertEqual(loss_settings(cfg), STANDARD_LOSS)
            main(argv)
            path, _ = latest(run / "pretrain")
            state = torch.load(path, weights_only=True)
            self.assertEqual(state["format"], "osr-convnextv2-v1")
            self.assertEqual(state["identity"]["recipe"], cfg)
            main([*argv, "--resume"])
