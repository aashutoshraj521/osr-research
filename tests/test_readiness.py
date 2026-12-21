import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import build  # noqa: E402
from readiness import preflight  # noqa: E402
from vision import DINO, HASH, SAM, SAM_HASH, sha as real_sha  # noqa: E402


CANONICAL_VAL_SHA256 = "c7e06a6c0baccf06d8dbeb6577d71efff84673a5dbdd50633ab44f8ea0456ae0"


class Gates(unittest.TestCase):
    def test_inventory(self):
        with self.assertRaises(ValueError):
            preflight({})
        with self.assertRaises(FileNotFoundError):
            preflight({"verified_inventory": "absent-fixture/no-inventory"})

    def test_archives(self):
        cfg = dict(verified_inventory="fixture", train_expected_xml=544546,
                   validation_expected_xml=50000, train_archive="train",
                   validation_archive="val", train_xml="tx", validation_xml="vx")
        record = dict(train_xml_count=544546, validation_xml_count=50000,
                      sha256={"validation_archive": "damaged"})
        with patch("readiness.json.loads", return_value=record), patch("readiness.Path") as path:
            file = path.return_value
            file.is_file.return_value = False
            with self.assertRaisesRegex(ValueError, "train_archive"):
                preflight(cfg)
            file.is_file.return_value = True
            file.stat.side_effect = [Mock(st_size=n) for n in (1,147897477120,6744924160,20861852,2221290)]
            with self.assertRaisesRegex(ValueError, "incomplete"):
                preflight(cfg)
            with self.assertRaisesRegex(ValueError, "Noncanonical"):
                preflight(cfg)

    def test_c0_methodology_validation_and_c2_rejection(self):
        base_cfg = dict(
            verified_inventory="fixture",
            train_expected_xml=544546,
            validation_expected_xml=50000,
            train_archive="train",
            validation_archive="val",
            train_xml="tx",
            validation_xml="vx",
        )
        record = dict(
            train_xml_count=544546,
            validation_xml_count=50000,
            sha256={"validation_archive": CANONICAL_VAL_SHA256},
        )
        sizes = (147897477120, 6744924160, 20861852, 2221290)

        with patch("readiness.json.loads", return_value=record), patch("readiness.Path") as path:
            file = path.return_value
            file.is_file.return_value = True
            file.stat.side_effect = [Mock(st_size=n) for n in sizes]
            c0_cfg = {
                **base_cfg,
                "schema_version": "1.3.0",
                "preprocessing_version": "1.3",
                "component_filtering_strategy": "C0",
                "boundary_expansion_strategy": "D_adapt",
            }
            self.assertEqual(preflight(c0_cfg), record)

        for bad_keys in (
            {"component_filtering_strategy": "C2", "preprocessing_version": "1.2", "schema_version": "1.3.0"},
            {"component_filtering_strategy": "C2"},
            {"preprocessing_version": "1.2"},
            {"component_filtering_strategy": "C0", "preprocessing_version": "1.2"},
            {"component_filtering_strategy": "C0", "preprocessing_version": "1.3", "boundary_expansion_strategy": "D0"},
            {"component_filtering_strategy": "C0", "preprocessing_version": "1.3", "schema_version": "1.2.0"},
        ):
            with self.assertRaisesRegex(ValueError, r"C0 \+ D_adapt"):
                preflight({**base_cfg, **bad_keys})

    def test_build_main_production_rejects_c2_config_and_c2_smoke_proofs(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            dest = tmp / "prod_dest"
            smoke_dir_name = "smoke-v1.3-c0"
            smoke_root = dest / smoke_dir_name
            smoke_root.mkdir(parents=True)

            weights_dir = tmp / "weights"
            weights_dir.mkdir()
            (weights_dir / SAM).write_bytes(b"sam-ckpt")

            inv_path = tmp / "verified.json"
            inv_path.write_text(
                json.dumps(
                    {
                        "train_xml_count": 544546,
                        "validation_xml_count": 50000,
                        "sha256": {"validation_archive": CANONICAL_VAL_SHA256},
                    }
                ),
                encoding="utf8",
            )

            base_cfg = {
                "destination": str(dest),
                "train_images": str(tmp / "train_imgs"),
                "train_xml": str(tmp / "train_xml.tar.gz"),
                "validation_images": str(tmp / "val_imgs"),
                "validation_xml": str(tmp / "val_xml.tgz"),
                "devkit": str(tmp / "devkit"),
                "weights": str(weights_dir),
                "repo": str(tmp / "hq_repo"),
                "smoke_images": str(tmp / "smoke_imgs"),
                "smoke_labels": str(tmp / "smoke_labels.csv"),
                "smoke_ids": ["ILSVRC2012_val_00000001"],
                "smoke_dir": smoke_dir_name,
                "schema_path": "configs/METADATA_SCHEMA.json",
                "schema_version": "1.3.0",
                "preprocessing_version": "1.3",
                "component_filtering_strategy": "C0",
                "boundary_expansion_strategy": "D_adapt",
                "parquet_compression": "zstd",
                "diagnostic_mode": False,
                "source_link_mode": "copy",
                "reproducibility": {"master_seed": 42},
                "verified_inventory": str(inv_path),
            }

            # 1) Production build.main() must fail closed on C2 config
            c2_cfg = {
                **base_cfg,
                "smoke_dir": "smoke-v1.3",
                "preprocessing_version": "1.2",
                "component_filtering_strategy": "C2",
            }
            c2_cfg_path = tmp / "c2_prod.yaml"
            c2_cfg_path.write_text(yaml.safe_dump(c2_cfg), encoding="utf8")
            with patch.object(sys, "argv", ["build.py", "--config", str(c2_cfg_path)]):
                with self.assertRaisesRegex(ValueError, r"Production runs require C0 \+ D_adapt"):
                    build.main()

            # 2) Production build.main() with C0 config must reject missing/C2 smoke proofs
            c0_cfg_path = tmp / "c0_prod.yaml"
            c0_cfg_path.write_text(yaml.safe_dump(base_cfg), encoding="utf8")
            hq_rev = "e696978d60352dc9a26b12631cd91781502c6546"

            def fake_git(_folder, *args):
                if args[:2] == ("rev-parse", "HEAD"):
                    return hq_rev
                if args[:1] == ("status",):
                    return ""
                raise AssertionError(f"Unexpected git args: {args}")

            def fake_sha(p):
                if Path(p).name == SAM:
                    return HASH[SAM]
                return real_sha(p)

            methodology = build.build_methodology("1.3.0", "1.3", "C0", "D_adapt")
            methodology_sha = build.methodology_digest(methodology)
            matching_proof = {
                "run_id": "run_smoke_c0_proof",
                "source": {str(p): real_sha(p) for p in sorted(Path("src").glob("*.py"))},
                "schema_sha256": real_sha(REPO_ROOT / "configs" / "METADATA_SCHEMA.json"),
                "config_sha256": real_sha(c0_cfg_path),
                "weights": SAM_HASH,
                "packages": {},
                "hq_revision": hq_rev,
                "preprocessing_version": "1.3",
                "component_filtering_strategy": "C0",
                "boundary_expansion_strategy": "D_adapt",
                "methodology_sha256": methodology_sha,
            }

            with (
                patch.object(sys, "argv", ["build.py", "--config", str(c0_cfg_path)]),
                patch("readiness.preflight", return_value={"sha256": {}}),
                patch.object(build, "initialize"),
                patch.object(build, "git", side_effect=fake_git),
                patch.object(build, "sha", side_effect=fake_sha),
                patch.object(build.metadata, "distributions", return_value=[]),
                patch.object(build.torch.cuda, "get_device_name", return_value="TestGPU"),
            ):
                # Missing passed.json
                with self.assertRaises(FileNotFoundError):
                    build.main()

                # C2 passed.json (C2 strategy, pv=1.2, or DINOv2 weight hash) rejected
                for bad_proof in (
                    {**matching_proof, "component_filtering_strategy": "C2", "preprocessing_version": "1.2"},
                    {**matching_proof, "weights": {**SAM_HASH, DINO: HASH[DINO]}},
                    {**matching_proof, "methodology_sha256": "0" * 64},
                ):
                    (smoke_root / "passed.json").write_text(json.dumps(bad_proof), encoding="utf8")
                    with self.assertRaisesRegex(ValueError, "Repeat smoke with current configuration"):
                        build.main()

                # Valid C0 passed.json, missing regression.json
                (smoke_root / "passed.json").write_text(json.dumps(matching_proof), encoding="utf8")
                with self.assertRaises(FileNotFoundError):
                    build.main()

                # Valid C0 passed.json paired with C2 / mismatched regression.json rejected
                for bad_reg in (
                    {
                        "matched": 7,
                        "component_filtering_strategy": "C2",
                        "preprocessing_version": "1.2",
                        "run_id": matching_proof["run_id"],
                    },
                    {
                        "matched": 7,
                        "component_filtering_strategy": "C0",
                        "preprocessing_version": "1.3",
                        "run_id": "run_other_smoke",
                    },
                    {
                        "matched": 6,
                        "component_filtering_strategy": "C0",
                        "preprocessing_version": "1.3",
                        "run_id": matching_proof["run_id"],
                    },
                ):
                    (smoke_root / "regression.json").write_text(json.dumps(bad_reg), encoding="utf8")
                    with self.assertRaisesRegex(ValueError, "Smoke regression required"):
                        build.main()
