"""Exercise canonical evidence at the boundaries of the paired training CLIs."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import test_standard_vit as vit_fixtures

from convnextv2 import cli as convnext
from convnextv2.config import DEFAULT as CONVNEXT_DEFAULT
from dinov3 import cli as dinov3
from resnet50 import cli as resnet
from siglip2 import cli as siglip
from siglip2.pretrained import WEIGHTS_SHA256
from standard_vit.production import validate_inputs
from standard_vit.repro import digest, json_digest, write_json


class ProductionApprovalTests(unittest.TestCase):
    def test_all_stage_commands_require_current_canonical_researcher_evidence(self):
        fixture = vit_fixtures.PairedDataTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        spec, inventory, references, archives = fixture.production_fixture()
        spec_data = json.loads(spec.read_text(encoding="utf-8"))
        write_json(spec, {**spec_data, "sampling": "matched_instance_exposures", "selection_condition": "original"})
        receipt, approval, runs = (fixture.root / name for name in ("receipt.json", "approval.json", "runs"))
        commit = "1" * 40
        ssl = dinov3.load_config(dinov3.DEFAULT)
        cnn = convnext.load_config(CONVNEXT_DEFAULT.with_name("convnextv2.smoke.json"))
        resnet_recipe = resnet.load_config(resnet.DEFAULT)
        siglip_recipe = siglip.load_config(siglip.DEFAULT)
        pretrained = {"checkpoint": siglip_recipe["checkpoint"], "revision": siglip_recipe["revision"],
                      "weights_sha256": WEIGHTS_SHA256}
        stages = [
            (dinov3, ssl, ssl["model"]["model_id"], "DINOv3-E1", "ssl", "ssl", "scratch", []),
            (dinov3, ssl, ssl["model"]["model_id"], "DINOv3-E1", "gram", "gram", "completed_ssl", []),
            (dinov3, ssl, ssl["model"]["model_id"], "DINOv3-E1", "linear", "linear:gram",
             "frozen_ema_teacher:gram", ["--source-stage", "gram"]),
            (convnext, cnn, cnn["model"], "CNX-E01", "pretrain", "pretrain", "scratch", []),
            (convnext, cnn, cnn["model"], "CNX-E01", "finetune", "finetune", "completed_fcmae", []),
            (convnext, cnn, cnn["model"], "CNX-E01", "finetune", "supervised-only", "scratch", ["--supervised-only"]),
            (resnet, resnet_recipe, resnet_recipe["model"], "RESNET-ORIGINAL", "train", "train", "scratch", []),
            (siglip, siglip_recipe, siglip_recipe["model"], "SIGLIP2-E01", "train", "train", pretrained, []),
        ]
        recipe = fixture.root / "recipe.json"

        class GateReached(RuntimeError):
            pass

        with (patch("standard_vit.study.preflight", return_value=inventory),
              patch("standard_vit.evidence.ACQUISITION", references),
              patch("standard_vit.production.git_commit", return_value=commit)):
            data = validate_inputs(spec, receipt)["dataset"]
            for runner, options, model, profile, command, stage, initialization, flags in stages:
                with self.subTest(model=model, stage=stage):
                    write_json(recipe, options)
                    argv = [command, "--profile", profile, "--data", str(spec), "--config", str(recipe),
                            "--run-dir", str(runs), "--receipt", str(receipt), "--approval", str(approval), *flags]
                    last_boundary = "Pretrained" if runner is siglip else "select_device"
                    with patch.object(runner, last_boundary, side_effect=GateReached) as next_step:
                        write_json(approval, {"schema": 1})
                        with self.assertRaisesRegex(ValueError, "missing or stale"):
                            runner.main([*argv, "--authorize-training", "--approval-sha256", digest(approval)])
                        next_step.assert_not_called()
                        write_json(approval, {"schema": 1, "model": model, "stage": stage,
                                              "initialization": initialization, "repository_commit": commit,
                                              "recipe_sha256": json_digest(options), "dataset": data,
                                              "dataset_receipt_sha256": digest(receipt),
                                              "sampling": "matched_instance_exposures"})
                        authorized = [*argv, "--authorize-training", "--approval-sha256", digest(approval)]
                        with self.assertRaises(GateReached):
                            runner.main(authorized)
                        next_step.assert_called_once()
                        next_step.reset_mock()
                        train = Path(archives["train_archive"])
                        before = train.read_bytes()
                        try:
                            train.write_bytes(b"!" * len(before))
                            with self.assertRaisesRegex(ValueError, "digest mismatch for train_archive"):
                                runner.main(authorized)
                        finally:
                            train.write_bytes(before)
                        next_step.assert_not_called()
                        self.assertFalse(runs.exists())
