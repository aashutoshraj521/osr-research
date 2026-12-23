"""Exercise canonical evidence at the boundaries of the paired training CLIs."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import test_standard_vit as vit_fixtures

from convnextv2 import cli as convnext
from convnextv2.config import DEFAULT as CONVNEXT_DEFAULT
from dinov3 import cli as dinov3
from resnet50 import cli as resnet
from resnet50.config import ADAPTIVE_DEFAULT as RESNET_DEFAULT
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
        resnet_recipe = resnet.load_config(RESNET_DEFAULT)
        siglip_recipe = siglip.load_config(siglip.DEFAULT)
        pretrained = {"checkpoint": siglip_recipe["checkpoint"], "revision": siglip_recipe["revision"],
                      "weights_sha256": WEIGHTS_SHA256}
        stages = [
            (dinov3, ssl, ssl["model"]["model_id"], "DINOV3-E1", "ssl", "ssl", "scratch", []),
            (dinov3, ssl, ssl["model"]["model_id"], "DINOV3-E1", "gram", "gram", "completed_ssl", []),
            (dinov3, ssl, ssl["model"]["model_id"], "DINOV3-E1", "linear", "linear:gram",
             "frozen_ema_teacher:gram", ["--source-stage", "gram"]),
            (convnext, cnn, cnn["model"], "CONVNEXTV2-E1", "pretrain", "pretrain", "scratch", []),
            (convnext, cnn, cnn["model"], "CONVNEXTV2-E1", "finetune", "finetune", "completed_fcmae", []),
            (siglip, siglip_recipe, siglip_recipe["model"], "SIGLIP2-E1", "train", "train", pretrained, []),
        ]
        # Verify ResNet-50 canonical adaptive stage also gates authorization before device selection.
        bank_path = fixture.root / "bank.json"
        write_json(bank_path, {"stub": True})
        resnet_dyn = {**resnet_recipe, "dynamic": {
            "version": 2, "bucket_bank_sha256": digest(bank_path), "noise_atlas_sha256": "0" * 64,
        }}
        stages.append((resnet, resnet_dyn, resnet_dyn["model"], "RESNET-E1", "train", "train:RESNET-E1",
                       "scratch", ["--bucket-bank", str(bank_path)]))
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

    def test_validate_training_data_v12_and_v13_and_tampered_square_padding(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        repo_root = Path(__file__).resolve().parents[1]
        script = repo_root / "scripts" / "validate_training_data.py"

        def run_validate_cli(spec, receipt, inventory, references):
            env_file = spec.parent / "cli_patches.json"
            write_json(env_file, {
                "inventory": inventory,
                "references": {k: list(v) for k, v in references.items()},
            })
            bootstrap = (
                "import json, runpy, sys\n"
                "from pathlib import Path\n"
                "from unittest.mock import patch\n"
                "cfg = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))\n"
                "refs = {k: tuple(v) for k, v in cfg['references'].items()}\n"
                "sys.argv = sys.argv[2:]\n"
                "with patch('standard_vit.study.preflight', return_value=cfg['inventory']), "
                "patch('standard_vit.evidence.ACQUISITION', refs):\n"
                "    runpy.run_path(sys.argv[0], run_name='__main__')\n"
            )
            env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(repo_root / "src"), str(repo_root / "tests")])}
            return subprocess.run(
                [sys.executable, "-B", "-c", bootstrap, str(env_file), str(script),
                 "--data", str(spec), "--receipt", str(receipt)],
                cwd=repo_root,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )

        for fixture_kwargs in (
            {"schema_version": "1.2.0", "preprocessing_version": "1.2", "component_filtering_strategy": "C2"},
            {"schema_version": "1.3.0", "preprocessing_version": "1.2", "component_filtering_strategy": "C2"},
            {"schema_version": "1.3.0", "preprocessing_version": "1.3", "component_filtering_strategy": "C0"},
        ):
            with self.subTest(**fixture_kwargs):
                fixture = vit_fixtures.PairedDataTests()
                self.addCleanup(fixture.doCleanups)
                fixture.setUp()
                spec, inventory, references, _ = fixture.production_fixture(**fixture_kwargs)
                spec_data = json.loads(spec.read_text(encoding="utf-8"))
                write_json(spec, {**spec_data, "sampling": "matched_instance_exposures",
                                  "selection_condition": "original"})
                receipt_api = fixture.root / "receipt-api.json"
                receipt_cli = fixture.root / "receipt-cli.json"

                with (patch("standard_vit.study.preflight", return_value=inventory),
                      patch("standard_vit.evidence.ACQUISITION", references)):
                    report_api = validate_inputs(spec, receipt_api)
                self.assertTrue(report_api["verified"])
                self.assertTrue(receipt_api.is_file())
                self.assertEqual(json.loads(receipt_api.read_text(encoding="utf-8")), report_api)

                cli = run_validate_cli(spec, receipt_cli, inventory, references)
                self.assertEqual(cli.returncode, 0, cli.stderr)
                report_cli = json.loads(cli.stdout)
                self.assertTrue(report_cli["verified"])
                self.assertTrue(receipt_cli.is_file())
                self.assertEqual(json.loads(receipt_cli.read_text(encoding="utf-8")), report_api)

                # Direct script invocation refuses to overwrite an existing receipt.
                overwrite = subprocess.run(
                    [sys.executable, "-B", str(script), "--data", str(spec), "--receipt", str(receipt_cli)],
                    cwd=repo_root,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(overwrite.returncode, 2)
                self.assertIn("Specify a new receipt path", overwrite.stderr)

        # Tampered v1.3.0 square-padding fields must fail closed without creating a receipt.
        fixture = vit_fixtures.PairedDataTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        spec, inventory, references, _ = fixture.production_fixture(schema_version="1.3.0")
        spec_data = json.loads(spec.read_text(encoding="utf-8"))
        write_json(spec, {**spec_data, "sampling": "matched_instance_exposures",
                          "selection_condition": "original"})
        manifest = Path(spec_data["foreground_root"]) / "annotations" / "metadata.parquet"
        original_table = pq.read_table(manifest)
        original_rows = original_table.to_pylist()
        for field, value in (("canvas_size", 16), ("pad_top", 0), ("pad_bottom", 0),
                             ("pad_left", 0), ("pad_right", 0), ("dx", 0), ("dy", 0)):
            with self.subTest(tampered_field=field):
                rows = [dict(row) for row in original_rows]
                rows[0][field] = value
                pq.write_table(pa.Table.from_pylist(rows, schema=original_table.schema), manifest)

                bad_receipt_api = fixture.root / f"bad-receipt-{field}.json"
                with (patch("standard_vit.study.preflight", return_value=inventory),
                      patch("standard_vit.evidence.ACQUISITION", references)):
                    with self.assertRaisesRegex(ValueError, "square padding"):
                        validate_inputs(spec, bad_receipt_api)
                self.assertFalse(bad_receipt_api.exists())

                if field == "canvas_size":
                    bad_receipt_cli = fixture.root / "bad-receipt-cli.json"
                    cli_fail = run_validate_cli(spec, bad_receipt_cli, inventory, references)
                    self.assertNotEqual(cli_fail.returncode, 0)
                    self.assertIn("square padding", cli_fail.stderr)
                    self.assertFalse(bad_receipt_cli.exists())
