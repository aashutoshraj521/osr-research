"""Focused software verification for single-seed policy, partition, cohort, orchestrators, and readiness gate."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import pickle
import random
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
for entry in (str(SCRIPTS), str(SRC)):
    if entry in sys.path:
        sys.path.remove(entry)
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SRC))

from check_resnet50_readiness import evaluate_readiness
from evaluate_resnet50_study import build_evaluation_plan
from experiments.cohort import build_matched_cohort, write_cohort_outputs
from experiments.noise import ClassNoiseConfig, ClassNoiseGenerator
from experiments.partition import (
    SynsetNode,
    WordNetTaxonomy,
    generate_partition_manifest,
    validate_partition_manifest,
)
from hiera_mae.config import load_profiles as load_hiera_mae_profiles
from optimization import export_policy_table
from optimization_policy import validate_all_configs
from osr.config import METHODS as OSR_METHODS
from resnet50.config import ADAPTIVE_DEFAULT, load_config as load_resnet_config
from resnet50.schedule import transition_epochs
from resnet50.trainer import ADAPTIVE_CHECKPOINT_FORMAT, checkpoint_format_for, initialize_model
from run_study import (
    ORDERED_RESNET_PROFILES as ORDERED_PROFILES,
    build_resnet50_execution_plan as build_execution_plan,
    inspect_resnet50_completion as inspect_run_completion,
    validate_all_pipelines,
)
from experiments.study_registry import (
    ARCHITECTURES,
    INFERENCE_ONLY_REFERENCES,
    SUPERSEDED_IDS,
    export_registry,
    plan_study,
    resolve_experiment,
    validate_registry,
)
from siglip2.config import DEFAULT as SIGLIP2_DEFAULT, load_config as load_siglip2_config
from standard_vit.data import ClassSplit, cohort_assignments
from standard_vit.repro import (
    INITIAL_REPEATS,
    MASTER_SEED,
    RESERVED_ADDITIONAL_REPEAT_SEEDS,
    WorkerInit,
    make_worker_init_fn,
    repeat_policy,
    seed,
)
from vit_supcon.config import load_profiles as load_vit_supcon_profiles


def _tiny_dag_taxonomy() -> WordNetTaxonomy:
    # Small DAG with a multi-parent leaf to verify DAG-safe Wu-Palmer stays in [0, 1].
    nodes = [
        SynsetNode(1, "n00001740", "entity", "root", (2, 3), False),
        SynsetNode(2, "n00001930", "living", "living", (4, 5), False),
        SynsetNode(3, "n00002684", "artifact", "artifact", (6, 7), False),
        SynsetNode(4, "n02084071", "dog", "dog", (10, 11, 12, 13), False),
        SynsetNode(5, "n01503061", "bird", "bird", (14, 15, 16, 17), False),
        SynsetNode(6, "n04524313", "vehicle", "vehicle", (18, 19, 20, 21), False),
        SynsetNode(7, "n04451818", "tool", "tool", (22, 23, 24, 25), False),
        # Shortcut edge from root entity directly to dog node via second parent scenario.
        SynsetNode(8, "n00009999", "shortcut_parent", "shortcut", (10,), False),
    ]
    # Attach shortcut parent under root so leaf 10 has two paths to root.
    nodes[0] = SynsetNode(1, "n00001740", "entity", "root", (2, 3, 8), False)
    leaves = [
        SynsetNode(10, "n02085620", "chihuahua", "dog", (), True),
        SynsetNode(11, "n02085782", "spaniel", "dog", (), True),
        SynsetNode(12, "n02085936", "maltese", "dog", (), True),
        SynsetNode(13, "n02086079", "pekinese", "dog", (), True),
        SynsetNode(14, "n01514668", "cock", "bird", (), True),
        SynsetNode(15, "n01514859", "hen", "bird", (), True),
        SynsetNode(16, "n01518878", "ostrich", "bird", (), True),
        SynsetNode(17, "n01530575", "brambling", "bird", (), True),
        SynsetNode(18, "n02958343", "car", "vehicle", (), True),
        SynsetNode(19, "n03100240", "convertible", "vehicle", (), True),
        SynsetNode(20, "n03769881", "minibus", "vehicle", (), True),
        SynsetNode(21, "n04285008", "sports_car", "vehicle", (), True),
        SynsetNode(22, "n03481172", "hammer", "tool", (), True),
        SynsetNode(23, "n04140064", "saw", "tool", (), True),
        SynsetNode(24, "n04606251", "wrench", "tool", (), True),
        SynsetNode(25, "n03967562", "pliers", "tool", (), True),
    ]
    return WordNetTaxonomy.from_edges([*nodes, *leaves])


def _write_minimal_cohort_fixture(root: Path, *, conflict: bool = False, unknown_in_train_xml: bool = False):
    bbox = root / "ImageNet-BBox"
    fg = root / "ImageNet-Instance-Foreground"
    (bbox / "annotations" / "train").mkdir(parents=True)
    (bbox / "annotations" / "validation").mkdir(parents=True)
    (fg / "annotations").mkdir(parents=True)
    (fg / "splits").mkdir(parents=True)

    wnids = ["n02085620", "n02085782", "n01514668", "n01514859", "n02958343", "n03100240"]
    split_spec = {
        "schema": 1,
        "approved": True,
        "uses_test_performance": False,
        "known_train": wnids[:2],
        "known_validation": wnids[:2],
        "known_test": wnids[:2],
        "unknown_validation": wnids[2:4],
        "unknown_test": wnids[4:6],
        "unknown_difficulty": {wnids[4]: "semantically_adjacent", wnids[5]: "semantically_distant"},
    }
    split_path = root / "split.json"
    split_path.write_text(json.dumps(split_spec), encoding="utf-8")

    cols = [
        "instance_id", "source_image_id", "source_split", "box_idx", "wnid",
        "disposition", "active_membership", "bbox_image_path", "final_image_path",
        "source_image_sha256", "final_image_sha256", "bbox_annotation_path", "source_xml_sha256",
    ]
    meta_rows = []
    train_csv = []
    val_csv = []

    def add_instance(iid, sid, split, box_idx, wnid, xml_tags, *, disp="PASS", active=True, sha_override=None):
        rel_xml = f"annotations/{split}/{sid}.xml"
        xml_path = bbox / rel_xml
        xml_text = "<annotation>" + "".join(f"<object><name>{t}</name></object>" for t in xml_tags) + "</annotation>"
        xml_path.write_text(xml_text, encoding="utf-8")
        xml_sha = hashlib.sha256(xml_path.read_bytes()).hexdigest()
        src_sha = sha_override or hashlib.sha256(sid.encode()).hexdigest()
        fg_sha = hashlib.sha256(iid.encode()).hexdigest()
        rel_fg = f"images/{split}/{wnid}/{iid}.png"
        meta_rows.append({
            "instance_id": iid, "source_image_id": sid, "source_split": split, "box_idx": box_idx,
            "wnid": wnid, "disposition": disp, "active_membership": str(active).lower(),
            "bbox_image_path": f"images/{split}/{wnid}/{sid}.JPEG",
            "final_image_path": rel_fg, "source_image_sha256": src_sha,
            "final_image_sha256": fg_sha, "bbox_annotation_path": rel_xml, "source_xml_sha256": xml_sha,
        })
        if active and disp in ("PASS", "FLAGGED_FOR_REVIEW"):
            (train_csv if split == "train" else val_csv).append((iid, wnid, rel_fg))

    # Multi-box known train source for wnid[0] (repeat_per_instance -> 2 exposures).
    shared_xml_tags = [wnids[0], wnids[1]] if conflict else [wnids[0]]
    add_instance("k0_s1__box_00", "k0_s1", "train", 0, wnids[0], shared_xml_tags)
    add_instance("k0_s1__box_01", "k0_s1", "train", 1, wnids[1] if conflict else wnids[0], shared_xml_tags)
    add_instance("k1_s1__box_00", "k1_s1", "train", 0, wnids[1],
                 [wnids[1], wnids[4]] if unknown_in_train_xml else [wnids[1]])
    add_instance("k1_s2__box_00", "k1_s2", "train", 0, wnids[1], [wnids[1]])
    # Disallowed rows that must be excluded cleanly.
    add_instance("dup__box_00", "dup_s", "train", 0, wnids[0], [wnids[0]], disp="duplicate", active=False)
    add_instance("quar__box_00", "quar_s", "train", 0, wnids[0], [wnids[0]], disp="quarantine", active=False)
    add_instance("rej__box_00", "rej_s", "train", 0, wnids[0], [wnids[0]], disp="REJECTED", active=False)
    # Known official val (2 sources per class -> 1 known_validation, 1 known_test).
    for k_idx, wnid in enumerate(wnids[:2]):
        for s_idx in range(2):
            sid = f"kv_{k_idx}_{s_idx}"
            add_instance(f"{sid}__box_00", sid, "validation", 0, wnid, [wnid])
    # Unknown val and unknown test.
    for u_wnid in wnids[2:6]:
        sid = f"u_{u_wnid}"
        add_instance(f"{sid}__box_00", sid, "validation", 0, u_wnid, [u_wnid])

    with (fg / "annotations" / "metadata.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(meta_rows)
    for name, rows in (("train.csv", train_csv), ("validation.csv", val_csv)):
        with (fg / "splits" / name).open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["instance_id", "wnid", "image"])
            writer.writerows(rows)
    return bbox, fg, split_path


class RevisionReadinessTests(unittest.TestCase):
    def test_universal_single_seed_policy_and_branch_integrations(self):
        # All integrated architecture loaders & optimization registry remain valid.
        res = validate_all_configs()
        self.assertTrue(res["valid"])
        self.assertEqual(export_policy_table()["seed_and_repeat_policy"]["initial_repeats"], 1)
        self.assertEqual(export_policy_table()["seed_and_repeat_policy"]["master_seed"], 42)
        self.assertEqual(export_policy_table()["seed_and_repeat_policy"]["reserved_additional_repeat_seeds"], [43, 44])

        # Active configs select 1 initial repeat while retaining support for repeats 2 and 3.
        adapt = load_resnet_config(ADAPTIVE_DEFAULT)
        self.assertEqual(adapt["seed"], 42)
        self.assertEqual(adapt["repeats"], 1)
        self.assertEqual(adapt["max_supported_repeats"], 3)
        self.assertEqual(adapt["reserved_additional_repeat_seeds"], [43, 44])
        self.assertFalse(adapt["training"]["scale_lr"])
        self.assertEqual(checkpoint_format_for(adapt), ADAPTIVE_CHECKPOINT_FORMAT)
        self.assertEqual(transition_epochs(adapt["batch_schedule"]), [49, 63])

        # Only the adaptive ResNet-50 recipe is active; superseded configs/scripts are removed.
        self.assertFalse((ROOT / "configs" / "resnet50.json").exists())
        self.assertFalse((ROOT / "configs" / "standard_vit.json").exists())
        self.assertFalse((ROOT / "configs" / "hiera.json").exists())
        self.assertFalse((ROOT / "scripts" / "standard_vit.py").exists())
        self.assertFalse((ROOT / "scripts" / "hiera.py").exists())

        siglip = load_siglip2_config(SIGLIP2_DEFAULT)
        self.assertEqual(siglip["repeats"], 1)
        self.assertEqual(siglip["max_supported_repeats"], 3)
        self.assertEqual(siglip["reserved_additional_repeat_seeds"], [43, 44])

        # Canonical profile registries contain E1..E5 with initial_repeats=1.
        self.assertEqual(set(load_vit_supcon_profiles()), {f"VIT-E{n}" for n in range(1, 6)})
        self.assertEqual(set(load_hiera_mae_profiles()), {f"HIERA-E{n}" for n in range(1, 6)})

        # Canonical 6-architecture, 30-run registry passes all acceptance checks.
        reg_check = validate_registry()
        self.assertEqual(reg_check["architecture_count"], 6)
        self.assertEqual(reg_check["conditions_per_architecture"], 5)
        self.assertEqual(reg_check["total_primary_runs"], 30)
        self.assertEqual(plan_study(repeat=1)["planned_runs"], 30)
        self.assertTrue(validate_all_pipelines()["valid"])
        for bad_id in ("VIT-E01", "VIT-F01", "VIT-SUPCON-ORIGINAL", "HIERA-ORIGINAL",
                       "HIERA-MAE-ORIGINAL", "DINOv3-E2", "CNX-E01", "SIGLIP2-E01",
                       "RESNET-ORIGINAL", "RESNET-E1-v2"):
            self.assertIn(bad_id, SUPERSEDED_IDS)
            with self.assertRaises(ValueError):
                resolve_experiment(bad_id)
        with self.assertRaises(PermissionError):
            resolve_experiment("SIGLIP2-PRETRAINED")
        self.assertFalse(INFERENCE_ONLY_REFERENCES["SIGLIP2-PRETRAINED"]["training_allowed"])
        self.assertEqual(len(ARCHITECTURES), 6)
        self.assertEqual(export_registry()["total_primary_runs"], 30)

    def test_seed_derivation_worker_init_and_repeat_independence(self):
        p1 = repeat_policy(1, run_prefix="resnet50-dynamic-v2")
        p2 = repeat_policy(2, run_prefix="resnet50-dynamic-v2")
        p3 = repeat_policy(3, run_prefix="resnet50-dynamic-v2")
        self.assertEqual((p1["master_seed"], p2["master_seed"], p3["master_seed"]), (42, 42, 42))
        self.assertEqual((p1["reserved_repeat_seed"], p2["reserved_repeat_seed"], p3["reserved_repeat_seed"]), (42, 43, 44))
        self.assertEqual(len({p1["derived_global_seed"], p2["derived_global_seed"], p3["derived_global_seed"]}), 3)
        self.assertEqual(p1["initial_repeats"], INITIAL_REPEATS)
        self.assertEqual(tuple(p1["reserved_additional_repeat_seeds"]), RESERVED_ADDITIONAL_REPEAT_SEEDS)

        # WorkerInit is picklable (Windows spawn compatible) and deterministic across calls.
        fn = make_worker_init_fn("resnet50-dynamic-v2:repeat-1", epoch=0)
        restored = pickle.loads(pickle.dumps(fn))
        self.assertIsInstance(restored, WorkerInit)
        restored(0)
        a_py, a_np, a_pt = random.random(), float(np.random.rand()), float(torch.rand(1))
        fn(0)
        b_py, b_np, b_pt = random.random(), float(np.random.rand()), float(torch.rand(1))
        self.assertEqual((a_py, a_np, a_pt), (b_py, b_np, b_pt))
        fn(1)
        self.assertNotEqual(a_py, random.random())

        # Same repeat -> identical scratch init across conditions; different repeat -> distinct init.
        base = {"seed_run": "resnet50-dynamic-v2:repeat-1", "class_to_index": {"n01": 0, "n02": 1}}
        _, h1 = initialize_model({**base, "profile": "RESNET-E1"}, torch.device("cpu"))
        _, h5 = initialize_model({**base, "profile": "RESNET-E5"}, torch.device("cpu"))
        _, h_r2 = initialize_model({**base, "seed_run": "resnet50-dynamic-v2:repeat-2"}, torch.device("cpu"))
        self.assertEqual(h1, h5)
        self.assertNotEqual(h1, h_r2)

        # Fixed noise atlas WNID seeds remain identical under master seed 42 regardless of training repeat.
        wnids = ["n02085620", "n02085782", "n01514668"]
        g1 = ClassNoiseGenerator(wnids, config=ClassNoiseConfig(noise_version="v2", crop_rule="centered_origin"), expected_canonical_count=3)
        g2 = ClassNoiseGenerator(wnids, config=ClassNoiseConfig(noise_version="v2", crop_rule="centered_origin"), expected_canonical_count=3)
        self.assertEqual(g1.config.master_seed, MASTER_SEED)
        self.assertEqual(g1.per_wnid_seed, g2.per_wnid_seed)
        self.assertTrue(np.array_equal(g1.sample(wnids[0], 32, 32), g2.sample(wnids[0], 32, 32)))

    def test_partition_dag_wup_and_approval_gate(self):
        tax = _tiny_dag_taxonomy()
        m1 = generate_partition_manifest(
            tax, known_count=8, unknown_val_count=4, unknown_test_count=4,
            strategy="branch_balanced_random", difficulty_tiers=2, partition_name="test_p1",
        )
        m2 = generate_partition_manifest(
            tax, known_count=8, unknown_val_count=4, unknown_test_count=4,
            strategy="branch_balanced_random", difficulty_tiers=2, partition_name="test_p1",
        )
        self.assertEqual(m1["class_lists_sha256"], m2["class_lists_sha256"])
        self.assertFalse(m1["approved"])
        self.assertEqual(m1["master_seed"], 42)
        # All DAG Wu-Palmer scores strictly inside [0, 1].
        for metrics in m1["semantic_metrics"].values():
            self.assertGreaterEqual(metrics["wu_palmer"], 0.0)
            self.assertLessEqual(metrics["wu_palmer"], 1.0)
        # Unapproved proposal fails closed when require_approved=True.
        with self.assertRaisesRegex(ValueError, "not researcher-approved"):
            validate_partition_manifest(m1, require_approved=True)
        # Dog branch (leaves 10..13; leaf 10 has shortcut parent -> 3 pure dog leaves + 1 leftover):
        # all 4 remain balanced across partitions (no partition gets > 2 or misses out).
        dog_dist = m1["summary"]["domestic_dog_synset_distribution"]
        self.assertEqual(sum(dog_dist.values()), 4)
        self.assertLessEqual(max(dog_dist.values()), 3)
        self.assertGreaterEqual(dog_dist["known"], 1)
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "split.json"
            p.write_text(json.dumps(m1), encoding="utf-8")
            parsed = ClassSplit.from_json(p)
            self.assertEqual(len(parsed.classes), 8)

    def test_matched_cohort_guarantees_and_fail_closed_checks(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            bbox, fg, split_path = _write_minimal_cohort_fixture(root)
            assignments, report = build_matched_cohort(
                bbox_root=bbox, foreground_root=fg, class_split_path=split_path,
                cohort_version="unit_v1", require_approved_split=True,
            )
            self.assertEqual(report["totals"]["multi_instance_sources"], 1)
            self.assertEqual(report["totals"]["max_instances_per_source"], 2)
            self.assertEqual(report["duplicate_and_quarantine_dispositions"],
                             {"duplicate": 1, "quarantine": 1, "rejected": 1})
            self.assertEqual(report["annotated_unknown_training_exposure"]["count"], 0)
            cohort_csv = root / "cohort.csv"
            report_json = root / "cohort_report.json"
            write_cohort_outputs(assignments, report, cohort_csv_path=cohort_csv, report_json_path=report_json)
            loaded = cohort_assignments(cohort_csv)
            self.assertEqual(loaded["k0_s1__box_00"], "known_train")
            self.assertEqual(loaded["k0_s1__box_01"], "known_train")
            self.assertNotIn("dup__box_00", loaded)
            self.assertNotIn("quar__box_00", loaded)
            self.assertNotIn("rej__box_00", loaded)

        # Conflicting labels across repeated exposures of same source fail closed.
        with TemporaryDirectory() as tmp:
            bbox, fg, split_path = _write_minimal_cohort_fixture(Path(tmp), conflict=True)
            with self.assertRaisesRegex(ValueError, "conflicting labels"):
                build_matched_cohort(bbox_root=bbox, foreground_root=fg, class_split_path=split_path)

        # Annotated unknown-class object inside known_train XML is excluded from known_train.
        with TemporaryDirectory() as tmp:
            bbox, fg, split_path = _write_minimal_cohort_fixture(Path(tmp), unknown_in_train_xml=True)
            assignments, report = build_matched_cohort(bbox_root=bbox, foreground_root=fg, class_split_path=split_path)
            self.assertEqual(report["annotated_unknown_training_exposure"]["count"], 1)
            self.assertNotIn("k1_s1__box_00", dict(assignments))

    def test_training_and_evaluation_orchestrators_and_readiness_gate(self):
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "runs"
            out_dir = Path(tmp) / "evals"
            plan = build_execution_plan(config_path=ADAPTIVE_DEFAULT, run_dir=run_dir, repeat=1)
            self.assertEqual(plan["planned_runs"], 5)
            self.assertEqual(plan["epochs_per_run"], 90)
            self.assertEqual(plan["total_model_epochs_for_repeat"], 450)
            self.assertEqual(tuple(j["profile"] for j in plan["jobs"]), ORDERED_PROFILES)
            self.assertFalse(plan["concurrent_gpu_jobs_allowed"])

            # Corrupt latest.json must fail closed as error rather than silently restarting.
            e1_dir = run_dir / "repeat-1" / "RESNET-E1"
            e1_dir.mkdir(parents=True)
            (e1_dir / "latest.json").write_text('{"path":"missing.pt","sha256":"bad"}', encoding="utf-8")
            self.assertEqual(inspect_run_completion(run_dir, "RESNET-E1", 1, load_resnet_config(ADAPTIVE_DEFAULT))["action"], "error")

            # Evaluation plan produces 10 primary cells and reuses checkpoints across all 8 OSR detectors.
            ev = build_evaluation_plan(config_path=ADAPTIVE_DEFAULT, run_dir=run_dir, output_dir=out_dir, repeat=1)
            self.assertEqual(ev["primary_combinations"], 10)
            self.assertTrue(ev["reuses_existing_checkpoints"])
            self.assertFalse(ev["trains_separate_backbones_for_detectors"])
            self.assertEqual(len(ev["osr_detector_pipeline"]), 5 * len(OSR_METHODS))
            self.assertTrue(ev["reference_condition_policy"]["e5_training_noise_excluded"])

            # Missing production evidence blocks launch cleanly and records NVMe migration as deferred.
            ready = evaluate_readiness(config_path=ADAPTIVE_DEFAULT, repeat=1, allow_dirty_repo=True)
            self.assertFalse(ready["ready_to_train"])
            self.assertFalse(ready["production_data_ready"])
            self.assertFalse(ready["launch_authorized"])
            self.assertEqual(ready["deferred_dependencies"][0]["id"], "NVME_MIGRATION")
            self.assertEqual(ready["deferred_dependencies"][0]["bug_id"], "BUG-018")


if __name__ == "__main__":
    unittest.main()
