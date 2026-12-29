"""Targeted CPU/synthetic validation suite for comprehensive OSR & semantic evaluation.

Covers all Section 12 verification checks using lightweight synthetic fixtures without
running GPU pilots, full-dataset fitting, or production training.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.special import logsumexp
from scipy.stats import weibull_min
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
for entry in (str(SCRIPTS), str(SRC)):
    if entry in sys.path:
        sys.path.remove(entry)
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SRC))

from evaluate_study import build_common_evaluation_plan, check_reusable_artifact, _write_artifact_provenance
from osr.artifacts import MODEL_FEATURES
from osr.cli import parse as parse_osr_cli
from osr.config import DEFAULT_CONFIG, METHODS, load_config
from osr.knn import (
    build_source_index,
    encode_source_digests,
    score_knn_batch,
    similarity_to_neg_l2,
)
from osr.openmax import fit_openmax, pair_distances, recalibrate_scores
from osr.ovr import calibrate_ovr, compute_pos_weight, evaluate_ovr, fit_ovr_head, load_ovr_head
from osr.serialization import read_package, write_package
from osr.summary import summarize_e1_e5_comparisons
from standard_vit.metrics import calibration_threshold, knownness
from standard_vit.representation import (
    attribution_metrics,
    dimensionality_and_diversity,
    extended_feature_geometry,
    fit_transform_pca,
    fit_transform_umap,
    plot_projection,
    render_attribution_overlay,
    retrieval_metrics,
    unknown_separability,
)
from standard_vit.semantic import feature_report


class _FakeUMAP:
    """Minimal deterministic UMAP stand-in tracking fit vs transform cohorts."""

    last_fit_shape: tuple[int, int] | None = None
    last_transform_shape: tuple[int, int] | None = None

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.mean_ = None
        self.proj_ = None

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        _FakeUMAP.last_fit_shape = X.shape
        self.mean_ = X.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(X - self.mean_, full_matrices=False)
        self.proj_ = vt[: self.kwargs["n_components"]].T
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        _FakeUMAP.last_transform_shape = X.shape
        return (X - self.mean_) @ self.proj_


class OSRComprehensiveTests(unittest.TestCase):
    def test_01_config_has_11_primary_detectors_and_secondary_ovr(self):
        cfg = load_config(DEFAULT_CONFIG)
        self.assertFalse(cfg["production_enabled"])
        self.assertEqual(len(METHODS), 11)
        self.assertEqual(
            METHODS,
            ("mls", "energy", "gaussian", "mahalanobis", "gmm", "costarr",
             "euclidean", "cosine", "msp", "openmax", "knn"),
        )
        self.assertEqual(tuple(cfg["methods"].keys()), METHODS)
        self.assertIn("secondary_ovr", cfg)
        self.assertEqual(cfg["methods"]["openmax"]["tail_size"], 20)
        self.assertEqual(cfg["methods"]["openmax"]["alpha"], 10)
        self.assertEqual(cfg["methods"]["knn"]["k"], 20)
        self.assertEqual(cfg["methods"]["knn"]["sensitivity_ks"], [5, 10, 50, 100])
        self.assertEqual(len(MODEL_FEATURES), 6)

    def test_02_msp_and_energy_numerical_stability(self):
        # Extreme shifted logits must remain finite and exact.
        logits = torch.tensor([[1000.0, 999.0, 998.0], [-1000.0, -1001.0, -1002.0]], dtype=torch.float32)
        msp = knownness(logits, mode="msp").numpy()
        shifted = logits.numpy().astype(np.float64)
        shifted = shifted - shifted.max(axis=1, keepdims=True)
        expected_msp = (np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)).max(axis=1)
        np.testing.assert_allclose(msp, expected_msp, atol=1e-6, rtol=1e-6)
        self.assertTrue(np.all((msp >= 0.0) & (msp <= 1.0)))

        for temp in (0.5, 1.0, 2.0):
            energy = knownness(logits, mode="energy", temperature=temp).numpy()
            expected_e = temp * logsumexp(logits.numpy().astype(np.float64) / temp, axis=1)
            np.testing.assert_allclose(energy, expected_e, atol=1e-4, rtol=1e-5)

    def test_03_openmax_fit_normalization_unknown_mass_and_failures(self):
        rng = np.random.default_rng(42)
        num_classes = 3
        n_per_class = 30
        logits_list, labels_list = [], []
        for cls in range(num_classes):
            base = np.full((n_per_class, num_classes), 0.5, dtype=np.float64)
            base[:, cls] = 8.0
            noise = rng.normal(0.0, 0.7, size=base.shape)
            logits_list.append(base + noise)
            labels_list.append(np.full(n_per_class, cls, dtype=np.int64))
        logits = np.concatenate(logits_list, axis=0)
        labels = np.concatenate(labels_list, axis=0)

        arrays, diag = fit_openmax(logits, labels, num_classes=num_classes, tail_size=10, alpha=2, distance_metric="eucos")
        self.assertTrue(bool(arrays))
        self.assertFalse(diag["libmr_exact_reproduction"])
        self.assertEqual(diag["evt_backend"], "scipy.stats.weibull_min(floc=0)")
        self.assertEqual(diag["effective_alpha"], 2)

        # Verify MAVs and Weibull fit match direct reference computation for class 0.
        corr0 = (labels == 0) & (logits.argmax(axis=1) == 0)
        ref_mav0 = logits[corr0].mean(axis=0)
        np.testing.assert_allclose(arrays["mavs"][0], ref_mav0, atol=1e-12)
        ref_dists0 = pair_distances(logits[corr0], ref_mav0, distance_metric="eucos", eucos_weight=0.005)
        ref_shape, ref_loc, ref_scale = weibull_min.fit(np.sort(ref_dists0)[-10:], floc=0.0)
        np.testing.assert_allclose(arrays["weibull_params"][0], [ref_shape, ref_loc, ref_scale], atol=1e-10)

        # Compare known vs far outlier activations.
        test_known = np.array([[8.0, 0.5, 0.5], [0.5, 8.0, 0.5]])
        test_far = np.array([[25.0, -5.0, 20.0], [50.0, 48.0, 47.0]])
        out_k = recalibrate_scores(test_known, arrays["mavs"], arrays["weibull_params"], alpha=2, distance_metric="eucos")
        out_u = recalibrate_scores(test_far, arrays["mavs"], arrays["weibull_params"], alpha=2, distance_metric="eucos")

        # Exact K+1 probability normalization and knownness = 1 - P_unknown.
        self.assertEqual(out_k["openmax_probs"].shape, (2, num_classes + 1))
        np.testing.assert_allclose(out_k["openmax_probs"].sum(axis=1), 1.0, atol=1e-12)
        np.testing.assert_allclose(out_u["openmax_probs"].sum(axis=1), 1.0, atol=1e-12)
        np.testing.assert_allclose(out_k["knownness"], 1.0 - out_k["unknown_prob"], atol=1e-12)
        self.assertGreater(float(out_k["knownness"].mean()), float(out_u["knownness"].mean()))

        # Insufficient class support fails explicitly.
        tiny_arrays, tiny_diag = fit_openmax(logits[:10], labels[:10], num_classes=num_classes, tail_size=20, alpha=2)
        self.assertEqual(tiny_arrays, {})
        self.assertEqual(len(tiny_diag["failed_classes"]), num_classes)

    def test_04_knn_brute_force_and_chunked_parity_with_source_exclusion(self):
        rng = np.random.default_rng(7)
        g_raw = rng.normal(size=(60, 16))
        g_norm = (g_raw / np.linalg.norm(g_raw, axis=1, keepdims=True)).astype(np.float64)
        g_sources = [f"src_{i // 2}" for i in range(60)]
        source_index = build_source_index(encode_source_digests(g_sources))

        q_raw = rng.normal(size=(12, 16))
        q_norm = q_raw / np.linalg.norm(q_raw, axis=1, keepdims=True)
        # First 3 queries intentionally share source IDs with gallery rows to test exclusion!
        q_sources = ["src_0", "src_1", "src_2"] + [f"qsrc_{i}" for i in range(9)]

        chunked_scores, chunked_sens, chunk_stats = score_knn_batch(
            q_norm, g_norm, k=5, sensitivity_ks=(1, 3, 10),
            query_source_ids=q_sources, source_index=source_index,
            exclude_same_source=True, query_chunk_rows=4, gallery_chunk_rows=11,
        )
        unchunked_scores, unchunked_sens, _ = score_knn_batch(
            q_norm, g_norm, k=5, sensitivity_ks=(1, 3, 10),
            query_source_ids=q_sources, source_index=source_index,
            exclude_same_source=True, query_chunk_rows=12, gallery_chunk_rows=60,
        )
        np.testing.assert_allclose(chunked_scores, unchunked_scores, atol=1e-12)
        for kv in ("1", "3", "10"):
            np.testing.assert_allclose(chunked_sens[kv], unchunked_sens[kv], atol=1e-12)
        self.assertEqual(chunk_stats["excluded_same_source_pairs"], 6)
        self.assertFalse(chunk_stats["approximate_search"])

        # Independent brute-force check.
        sims = q_norm @ g_norm.T
        for qi, qsid in enumerate(q_sources):
            for gi, gsid in enumerate(g_sources):
                if qsid == gsid:
                    sims[qi, gi] = -np.inf
        brute = similarity_to_neg_l2(np.sort(sims, axis=1)[:, -5])
        np.testing.assert_allclose(chunked_scores, brute, atol=1e-12)

    def test_05_ovr_frozen_features_imbalance_calibration_and_siglip2_note(self):
        rng = np.random.default_rng(123)
        k, d = 3, 8
        centers = np.eye(k, d) * 3.0
        x_tr = np.concatenate([centers[c] + rng.normal(0, 0.3, (40, d)) for c in range(k)])
        y_tr = np.concatenate([np.full(40, c) for c in range(k)])
        x_va = np.concatenate([centers[c] + rng.normal(0, 0.3, (20, d)) for c in range(k)])
        y_va = np.concatenate([np.full(20, c) for c in range(k)])
        x_te_k = np.concatenate([centers[c] + rng.normal(0, 0.3, (15, d)) for c in range(k)])
        y_te_k = np.concatenate([np.full(15, c) for c in range(k)])
        x_te_u = np.zeros((20, d))
        x_te_u[:, 3] = 3.0
        x_te_u += rng.normal(0, 0.3, (20, d))
        y_te_u = np.full(20, -1)

        # Ensure input feature arrays remain bit-identical (frozen backbone guarantee).
        x_tr_copy = x_tr.copy()
        pw = compute_pos_weight(y_tr, k, policy="class_balanced")
        np.testing.assert_allclose(pw, [2.0, 2.0, 2.0])

        head = fit_ovr_head(
            x_tr, y_tr, x_va, y_va, num_classes=k,
            identity={"model_id": "siglip2_base_patch16_224"},
            imbalance_policy="class_balanced", epochs=15, batch_size=32, learning_rate=0.1,
        )
        np.testing.assert_array_equal(x_tr, x_tr_copy)
        self.assertFalse(head.diagnostics["backbone_parameters_updated"])
        self.assertFalse(head.diagnostics["unknown_test_used_for_selection"])

        val_rows = [{"partition": "known_validation", "label": int(y)} for y in y_va]
        cal = calibrate_ovr(head, x_va, val_rows, target=0.95)
        self.assertGreaterEqual(cal["achieved"], 0.95)

        test_x = np.concatenate([x_te_k, x_te_u], axis=0)
        test_rows = [
            {"instance_id": f"i{i}", "source_image_id": f"s{i}",
             "partition": "known_test" if y >= 0 else "unknown_test",
             "label": int(y), "difficulty": "hard" if y < 0 else ""}
            for i, y in enumerate(np.concatenate([y_te_k, y_te_u]))
        ]
        ev = evaluate_ovr(head, test_x, test_rows, cal)
        self.assertEqual(ev["evaluator_role"], "secondary_frozen_feature_ovr")
        self.assertEqual(ev["primary_detector_count_impact"], 0)
        self.assertIn("distinct from SigLIP 2 native", ev["siglip2_note"])
        self.assertGreater(ev["ovr_classification"]["top1"], 0.9)
        self.assertGreater(ev["unknown_rejection_using_ovr_predictions"]["auroc"], 0.9)

        # Roundtrip save/load integrity.
        with TemporaryDirectory() as tmp:
            pkg = Path(tmp) / "ovr.zip"
            head.save(pkg)
            restored = load_ovr_head(pkg)
            np.testing.assert_allclose(restored.predict_proba(test_x), head.predict_proba(test_x), atol=1e-12)

        # Reject unknown_test in OvR calibration.
        with self.assertRaises(ValueError):
            calibrate_ovr(head, test_x, test_rows, target=0.95)

    def test_06_retrieval_geometry_rank_unknown_sep_and_projections(self):
        rng = np.random.default_rng(42)
        g_list, gl_list, gs_list = [], [], []
        for c in range(3):
            base = np.zeros((10, 6))
            base[:, c] = 4.0
            g_list.append(base + rng.normal(0, 0.25, (10, 6)))
            gl_list.append(np.full(10, c))
            gs_list.extend([f"tr_{c}_{i}" for i in range(10)])
        gallery = np.concatenate(g_list)
        g_labels = np.concatenate(gl_list)

        qk_list, qkl_list, qks_list = [], [], []
        for c in range(3):
            base = np.zeros((5, 6))
            base[:, c] = 4.0
            qk_list.append(base + rng.normal(0, 0.25, (5, 6)))
            qkl_list.append(np.full(5, c))
            qks_list.extend([f"te_{c}_{i}" for i in range(5)])
        q_known = np.concatenate(qk_list)
        qk_labels = np.concatenate(qkl_list)

        # Retrieval metrics distinguish Hit@k vs Precision@k vs kNN majority vote.
        ret = retrieval_metrics(q_known, gallery, qk_labels, g_labels, qks_list, gs_list, ks=(1, 5, 10), knn_k=5)
        self.assertEqual(ret["hit_at_1"], 1.0)
        self.assertEqual(ret["precision_at_5"], 1.0)
        self.assertEqual(ret["knn_majority_vote_accuracy"], 1.0)
        self.assertEqual(ret["knn_balanced_accuracy"], 1.0)
        self.assertEqual(ret["macro_hit_at_10"], 1.0)

        # Geometry + silhouette (exact and subset mode).
        geom = extended_feature_geometry(q_known, qk_labels, max_exact_silhouette=100)
        self.assertGreater(geom["aggregate"]["inter_to_intra_separation_ratio"], 2.0)
        self.assertTrue(geom["silhouette"]["available"])
        self.assertFalse(geom["silhouette"]["is_diagnostic_subset"])
        geom_sub = extended_feature_geometry(q_known, qk_labels, max_exact_silhouette=9)
        self.assertTrue(geom_sub["silhouette"]["is_diagnostic_subset"])

        # Effective rank & near-constant dimensions.
        const_col = np.zeros((len(gallery), 1))
        div = dimensionality_and_diversity(np.concatenate([gallery, const_col], axis=1))
        self.assertEqual(div["near_constant_dimensions"]["count"], 1)
        self.assertGreater(div["effective_rank_covariance"], 1.0)

        # Semantically adjacent unknown separability.
        q_hard = np.zeros((4, 6))
        q_hard[:, 0] = 3.0
        q_hard[:, 1] = 2.5
        q_easy = np.zeros((4, 6))
        q_easy[:, 5] = 4.0
        test_all = np.concatenate([q_known, q_hard, q_easy], axis=0)
        test_rows = [
            {"instance_id": f"k{i}", "source_image_id": qks_list[i], "wnid": f"n{int(qk_labels[i])}",
             "label": int(qk_labels[i]), "partition": "known_test", "difficulty": ""}
            for i in range(len(q_known))
        ] + [
            {"instance_id": f"uh{i}", "source_image_id": f"uhs{i}", "wnid": "n_hard",
             "label": -1, "partition": "unknown_test", "difficulty": "hard"}
            for i in range(4)
        ] + [
            {"instance_id": f"ue{i}", "source_image_id": f"ues{i}", "wnid": "n_easy",
             "label": -1, "partition": "unknown_test", "difficulty": "easy"}
            for i in range(4)
        ]
        sep = unknown_separability(
            gallery, g_labels, gs_list, test_all, test_rows,
            class_to_wnid={0: "n0", 1: "n1", 2: "n2"}, knn_k=5,
        )
        self.assertTrue(sep["available"])
        self.assertIn("hard", sep["by_difficulty"])
        self.assertIn("easy", sep["by_difficulty"])
        self.assertGreater(
            sep["by_difficulty"]["easy"]["nearest_centroid_eu_distance"]["mean"],
            sep["by_difficulty"]["hard"]["nearest_centroid_eu_distance"]["mean"],
        )

        # PCA & UMAP fit exclusively on known_train reference.
        pca_out = fit_transform_pca(gallery, test_all, test_rows)
        self.assertTrue(pca_out["available"])
        self.assertEqual(pca_out["fit_partition"], "known_train")
        self.assertEqual(pca_out["reference_count"], len(gallery))
        self.assertEqual(len(pca_out["points"]), len(test_rows))

        umap_out = fit_transform_umap(gallery, test_all, test_rows, umap_factory=_FakeUMAP)
        self.assertTrue(umap_out["available"])
        self.assertEqual(_FakeUMAP.last_fit_shape, gallery.shape)
        self.assertEqual(_FakeUMAP.last_transform_shape, test_all.shape)

        # Without umap-learn installed, real call must report unavailable honestly (never fake UMAP).
        umap_missing = fit_transform_umap(gallery, test_all, test_rows)
        if not umap_missing["available"]:
            self.assertIn("umap-learn", umap_missing["unavailable"])

        # Plot generation + attribution metrics + overlay rendering.
        with TemporaryDirectory() as tmp:
            p = plot_projection(pca_out, Path(tmp) / "pca.png", title="Test PCA")
            self.assertTrue(p.is_file())
            grad = np.zeros((10, 10), dtype=np.float32)
            grad[2:6, 2:6] = 3.0  # fg mass = 48
            grad[0:2, 0:2] = 1.0  # bg mass = 4
            grad[8:10, 8:10] = 2.0  # pad mass = 8
            fg = np.zeros((10, 10), dtype=bool)
            fg[2:6, 2:6] = True
            valid = np.ones((10, 10), dtype=bool)
            valid[8:10, :] = False
            am = attribution_metrics(grad, fg, valid)
            self.assertAlmostEqual(am["foreground_gradient_mass"], 48.0 / 60.0)
            self.assertAlmostEqual(am["background_gradient_mass"], 4.0 / 60.0)
            self.assertAlmostEqual(am["padding_gradient_mass"], 8.0 / 60.0)
            self.assertAlmostEqual(am["fg_to_bg_attribution_ratio"], 12.0)
            self.assertAlmostEqual(am["area_adjusted_fg_concentration"], (48.0 / 60.0) / 0.16)
            ov = render_attribution_overlay(np.zeros((10, 10, 3), dtype=np.uint8), grad, fg, Path(tmp) / "ov.png")
            self.assertTrue(ov.is_file())

    def test_07_threshold_ties_leakage_provenance_and_660_plan(self):
        # Inclusive tie handling at 95% acceptance target.
        rows = [{"partition": "known_validation", "label": 0, "score": float(s)} for s in ([1.0] * 10 + [2.0] * 10)]
        thr = calibration_threshold(rows, target=0.95)
        self.assertEqual(thr, 1.0)
        self.assertEqual(np.mean([r["score"] >= thr for r in rows]), 1.0)

        # Reject test partition leakage in threshold calibration.
        with self.assertRaises(ValueError):
            calibration_threshold([{"partition": "unknown_test", "label": -1, "score": 0.5}], target=0.95)

        # Provenance sidecar tamper rejection.
        with TemporaryDirectory() as tmp:
            art = Path(tmp) / "artifact.json"
            art.write_text('{"ok": true}\n', encoding="utf-8")
            meta = {"kind": "test", "version": 1}
            _write_artifact_provenance(art, meta)
            self.assertEqual(check_reusable_artifact(art, meta), "verified_reuse")
            art.write_text('{"ok": false}\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                check_reusable_artifact(art, meta)

        # CLI dry-parse for new primary detectors & OvR.
        parse_osr_cli(["validate-config"])
        parse_osr_cli([
            "fit", "--data", "d.json", "--receipt", "r.json", "--approval", "a.json",
            "--approval-sha256", "0" * 64, "--checkpoint", "c.pt", "--features", "f.parquet",
            "--view", "original", "--method", "openmax", "--output", "o.zip",
        ])
        parse_osr_cli([
            "fit", "--data", "d.json", "--receipt", "r.json", "--approval", "a.json",
            "--approval-sha256", "0" * 64, "--checkpoint", "c.pt", "--features", "f.parquet",
            "--view", "original", "--method", "knn", "--output", "k.zip",
        ])
        parse_osr_cli([
            "fit-ovr", "--data", "d.json", "--receipt", "r.json", "--approval", "a.json",
            "--approval-sha256", "0" * 64, "--checkpoint", "c.pt",
            "--train-features", "tr.parquet", "--val-features", "va.parquet",
            "--view", "original", "--head-output", "ovr.zip", "--calibration-output", "ovr-cal.json",
        ])
        parse_osr_cli([
            "evaluate-ovr", "--data", "d.json", "--receipt", "r.json", "--approval", "a.json",
            "--approval-sha256", "0" * 64, "--checkpoint", "c.pt",
            "--features", "kt.parquet", "ut.parquet", "--view", "original",
            "--head", "ovr.zip", "--calibration", "ovr-cal.json", "--output", "ovr.json",
        ])
        # Missing required provenance flags MUST be rejected by CLI parser.
        with self.assertRaises(SystemExit):
            parse_osr_cli(["evaluate-ovr", "--features", "te.parquet", "--output", "ovr.json"])

        # Exact 30-run / 60-model-view / 660-detector-combo / 180-feature-export plan.
        plan = build_common_evaluation_plan(repeat=1)
        self.assertEqual(plan["architecture_count"], 6)
        self.assertEqual(plan["checkpoint_count"], 30)
        self.assertEqual(plan["primary_combinations"], 60)
        self.assertEqual(plan["primary_detector_count"], 11)
        self.assertEqual(plan["primary_detector_combinations"], 660)
        self.assertEqual(plan["full_study_primary_detector_combinations"], 660)
        self.assertEqual(len(plan["osr_detector_pipeline"]), 60 * 11 // 2)  # 30 checkpoints x 11 detectors
        self.assertEqual(len(plan["feature_exports"]), 180)
        self.assertFalse(plan["secondary_ovr_counted_in_660"])
        self.assertEqual(len(plan["secondary_ovr_pipeline"]), 30)
        self.assertEqual(len(plan["semantic_analyses"]), 30)
        self.assertEqual(plan["paired_comparisons_protocol"]["primary_comparison"], "E3_vs_E4")

        # 6-comparison summary prioritizes E3_vs_E4 and labels single-seed.
        def _fake_eval(cond, score_offset):
            return {
                "schema": 1,
                "kind": "osr_evaluation",
                "method": "mls",
                "view": "foreground",
                "score_protocol_sha256": "abc",
                "threshold": 0.5,
                "identity": {
                    "model_id": "resnet50",
                    "training_condition": cond,
                    "experiment": f"RESNET-{cond}",
                    "seed_identity": 42,
                    "class_to_index": {"n0": 0, "n1": 1},
                },
                "metrics": {
                    "closed_set_top1": 0.5 + score_offset,
                    "auroc": 0.6 + score_offset,
                    "auoscr": 0.4 + score_offset,
                    "fpr_at_95_tpr": 0.3,
                    "tnr_at_95_tpr": 0.7,
                    "known_acceptance": 0.95,
                    "unknown_rejection": 0.7,
                    "unknown_false_acceptance": 0.3,
                    "known_correct_and_accepted": 0.45,
                },
                "rows": [
                    {"instance_id": "k1", "source_image_id": "sk1", "label": 0, "wnid": "n0",
                     "partition": "known_test", "difficulty": "", "condition": "foreground",
                     "prediction": 0, "score": 0.9 + score_offset},
                    {"instance_id": "u1", "source_image_id": "su1", "label": -1, "wnid": "nu",
                     "partition": "unknown_test", "difficulty": "hard", "condition": "foreground",
                     "prediction": 0, "score": 0.1},
                ],
            }

        comp = summarize_e1_e5_comparisons([_fake_eval("E3", 0.0), _fake_eval("E4", 0.1)], bootstrap=20)
        self.assertEqual(comp["primary_comparison"], "E3_vs_E4")
        self.assertEqual(comp["analysis_stage"], "preliminary_single_seed")
        e34 = next(c for c in comp["comparisons"] if c["comparison"] == "E3_vs_E4")
        self.assertEqual(e34["status"], "complete")
        self.assertEqual(e34["priority"], "primary_geometry_matched")
        self.assertAlmostEqual(e34["right_minus_left"]["auoscr"], 0.1)
        self.assertTrue(e34["coordinate_comparison_prohibited"])

    def test_08_siglip2_bug051_square_and_rectangular_forward_backward(self):
        from models.siglip2 import build_siglip2
        from transformers import SiglipVisionConfig, SiglipVisionModel

        torch.manual_seed(42)
        v_cfg = SiglipVisionConfig(
            hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=4, image_size=224, patch_size=16,
        )
        vis = SiglipVisionModel(v_cfg)
        txt = torch.nn.functional.normalize(torch.randn(3, 32), dim=-1)
        model = build_siglip2(
            3, vision=vis, text_embeddings=txt,
            logit_scale=torch.tensor(0.0), logit_bias=torch.tensor(0.0),
            allow_rectangular=True,
        )
        # Square input matches direct vision forward and propagates gradients.
        x_sq = torch.randn(1, 3, 224, 224, requires_grad=True)
        logits_sq, feats_sq = model.forward_with_features(x_sq)
        self.assertEqual((tuple(logits_sq.shape), tuple(feats_sq.shape)), ((1, 3), (1, 32)))
        logits_sq.sum().backward()
        self.assertIsNotNone(x_sq.grad)
        self.assertTrue(torch.isfinite(x_sq.grad).all())

        # Rectangular input succeeds with deterministic bicubic pos_embed interpolation + gradients.
        model.zero_grad(set_to_none=True)
        x_rect = torch.randn(1, 3, 192, 256, requires_grad=True)
        logits_r1, feats_r1 = model.forward_with_features(x_rect)
        self.assertEqual((tuple(logits_r1.shape), tuple(feats_r1.shape)), ((1, 3), (1, 32)))
        logits_r1.sum().backward()
        self.assertIsNotNone(x_rect.grad)
        self.assertTrue(torch.isfinite(x_rect.grad).all())
        pos_grad = vis.vision_model.embeddings.position_embedding.weight.grad
        self.assertIsNotNone(pos_grad)
        self.assertGreater(float(pos_grad.abs().sum()), 0.0)

        with torch.inference_mode():
            logits_r2, _ = model.eval().forward_with_features(x_rect.detach())
            logits_r3, _ = model.forward_with_features(x_rect.detach())
        torch.testing.assert_close(logits_r2, logits_r3, atol=0.0, rtol=0.0)

    def test_09_knn_sensitivity_independent_calibration_and_semantic_shard_combine(self):
        from types import SimpleNamespace
        from osr.detector import Detector
        from osr.evaluation import calibrate, evaluate
        from osr.knn import encode_source_digests
        from semantic_analysis import combine_test_shards, extract_scalar_representation_summary

        rng = np.random.default_rng(11)
        cfg = load_config(DEFAULT_CONFIG)
        cfg["methods"]["knn"]["k"] = 5
        cfg["methods"]["knn"]["sensitivity_ks"] = [3, 7]
        gallery = rng.normal(size=(20, 8))
        gallery = (gallery / np.linalg.norm(gallery, axis=1, keepdims=True)).astype(np.float32)
        g_sources = [f"tr_{i}" for i in range(20)]
        g_labels = np.array([i % 2 for i in range(20)], dtype=np.int64)
        det = Detector(
            method="knn", config=cfg,
            identity={"model_id": "resnet50", "checkpoint_sha256": "a" * 64, "training_condition": "E4", "reference_condition": "foreground"},
            training={"view": "foreground", "sha256": ["b" * 64]},
            arrays={
                "gallery_features": gallery,
                "gallery_labels": g_labels,
                "gallery_source_sha256": encode_source_digests(g_sources),
            },
            diagnostics={},
        )

        def _fake_artifact(rows, feats, logits, partitions, view):
            return SimpleNamespace(
                partitions=frozenset(partitions), view=view, reference_view="foreground",
                classes={"a": 0, "b": 1}, count=len(rows), fingerprints=["f" * 64],
                identity=det.identity, parameter_sha=None,
                width=lambda col: feats.shape[1],
                verify_unchanged=lambda: None,
                batches=lambda col, logits=False: iter([
                    SimpleNamespace(rows=rows, values=feats, logits=np.asarray(logits_mat))
                ]),
            )

        val_rows = [{"instance_id": f"v{i}", "source_image_id": f"sv{i}", "partition": "known_validation", "label": i % 2, "prediction": i % 2, "difficulty": ""} for i in range(10)]
        val_feats = rng.normal(size=(10, 8))
        logits_mat = np.tile(np.array([[2.0, -1.0]]), (10, 1))
        va_art = _fake_artifact(val_rows, val_feats, logits_mat, {"known_validation"}, "foreground")
        auth_cal = SimpleNamespace(detector=det, features=va_art, detector_sha256="d" * 64, approval_sha256="e" * 64)
        cal = calibrate(auth_cal)
        self.assertIn("sensitivity_calibrations", cal)
        self.assertEqual(set(cal["sensitivity_calibrations"].keys()), {"3", "7"})
        self.assertEqual(cal["primary_k"], 5)

        test_rows = [
            {"instance_id": f"k{i}", "source_image_id": f"sk{i}", "partition": "known_test", "label": i % 2, "prediction": i % 2, "difficulty": ""}
            for i in range(6)
        ] + [
            {"instance_id": f"u{i}", "source_image_id": f"su{i}", "partition": "unknown_test", "label": -1, "prediction": 0, "difficulty": "hard"}
            for i in range(4)
        ]
        te_feats = rng.normal(size=(10, 8))
        te_art = _fake_artifact(test_rows, te_feats, logits_mat, {"known_test", "unknown_test"}, "original")
        auth_ev = SimpleNamespace(detector=det, features=te_art, detector_sha256="d" * 64, approval_sha256="e" * 64, dataset_sha256="c" * 64)
        ev = evaluate(auth_ev, cal)
        self.assertIn("knn_sensitivity", ev["metrics"])
        self.assertEqual(ev["metrics"]["knn_sensitivity"]["primary_k"], 5)
        self.assertEqual(set(ev["metrics"]["knn_sensitivity"]["settings"].keys()), {"3", "7"})

        # Verify scalar representation summary extraction helper & shard combiner error handling.
        scalar = extract_scalar_representation_summary({
            "extended_retrieval": {"hit_at_1": 0.9, "hit_at_5": 0.95, "knn_balanced_accuracy": 0.88},
            "extended_feature_geometry": {"aggregate": {"inter_to_intra_separation_ratio": 2.1}, "silhouette": {"available": True, "value": 0.6}},
            "test_known_dimensionality_and_diversity": {"effective_rank_covariance": 12.3, "effective_rank_ratio": 0.5},
            "unknown_separability": {"separation_auroc_all": {"centroid_eu_distance": 0.85}, "by_difficulty": {"hard": {"separation_auroc_vs_known": {"centroid_eu_distance": 0.77}}}},
        })
        self.assertEqual(scalar["hit_at_1"], 0.9)
        self.assertEqual(scalar["unknown_hard_centroid_auroc"], 0.77)
        with self.assertRaises(ValueError):
            combine_test_shards([], "original")


if __name__ == "__main__":
    unittest.main()
