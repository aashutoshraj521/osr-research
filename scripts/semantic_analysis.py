"""Analyze compatible classifier feature exports using known training references.

Supports combining separate ``known_test`` and ``unknown_test`` Parquet shards for
each held-out view without duplicate feature extraction.
"""

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from standard_vit.features import read_features
from standard_vit.repro import digest, write_json
from standard_vit.semantic import feature_report, representation_stability


def combine_test_shards(paths, condition):
    """Load and concatenate one or more compatible test shards for a single view."""
    if not paths:
        raise ValueError(f"No test feature shards provided for condition {condition}")
    base_contract = None
    base_dim = None
    all_rows = []
    all_vecs = []
    seen_ids = set()
    digests = []
    for raw_path in paths:
        path = Path(raw_path)
        contract, payload = read_features(path, group="test")
        if base_contract is None:
            base_contract = contract
            base_dim = payload["feature_dimension"]
        elif contract != base_contract or payload["feature_dimension"] != base_dim:
            raise ValueError(
                f"Incompatible test shard provenance or feature dimension for {condition}: {path}"
            )
        if {row["condition"] for row in payload["rows"]} != {condition}:
            raise ValueError(f"Test shard {path} does not match expected condition {condition!r}")
        for row in payload["rows"]:
            iid = row["instance_id"]
            if iid in seen_ids:
                raise ValueError(f"Duplicate instance_id across {condition} test shards: {iid}")
            seen_ids.add(iid)
        all_rows.extend(payload["rows"])
        all_vecs.append(payload["cls"])
        digests.append(digest(path))
    if len(base_contract.get("class_to_index", {})) == 700:
        from osr.semantic import approved_manifest, group_indices

        group_indices(all_rows, 700, manifest=approved_manifest(), view=condition)
    combined = {
        "cls": torch.cat(all_vecs, dim=0) if len(all_vecs) > 1 else all_vecs[0],
        "rows": all_rows,
        "checkpoint_sha256": base_contract["checkpoint_sha256"],
        "feature_dimension": base_dim,
    }
    return base_contract, combined, digests


def extract_scalar_representation_summary(evaluation):
    """Extract scalar feature-quality metrics suitable for cross-condition comparisons."""
    ret = evaluation.get("extended_retrieval") or {}
    geom = (evaluation.get("extended_feature_geometry") or {}).get("aggregate") or {}
    sil = (evaluation.get("extended_feature_geometry") or {}).get("silhouette") or {}
    div = evaluation.get("test_known_dimensionality_and_diversity") or {}
    unk = evaluation.get("unknown_separability") or {}
    unk_all = unk.get("separation_auroc_all") or {}
    by_diff = unk.get("by_difficulty") or {}
    def tier_auroc(name, legacy):
        group = by_diff.get(name) or by_diff.get(legacy) or {}
        return (group.get("separation_auroc_vs_known") or {}).get("centroid_eu_distance")
    return {
        "hit_at_1": ret.get("hit_at_1"),
        "hit_at_5": ret.get("hit_at_5"),
        "hit_at_10": ret.get("hit_at_10"),
        "precision_at_1": ret.get("precision_at_1"),
        "precision_at_5": ret.get("precision_at_5"),
        "knn_majority_vote_accuracy": ret.get("knn_majority_vote_accuracy"),
        "knn_balanced_accuracy": ret.get("knn_balanced_accuracy"),
        "inter_to_intra_separation_ratio": geom.get("inter_to_intra_separation_ratio"),
        "mean_centroid_margin": geom.get("mean_centroid_margin"),
        "cosine_centroid_mean_similarity": geom.get("cosine_centroid_mean_similarity"),
        "silhouette_cosine": sil.get("value") if sil.get("available") else None,
        "effective_rank_covariance": div.get("effective_rank_covariance"),
        "effective_rank_ratio": div.get("effective_rank_ratio"),
        "unknown_centroid_auroc": unk_all.get("centroid_eu_distance"),
        "unknown_hard_centroid_auroc": tier_auroc("hard", "semantically_adjacent"),
        "unknown_easy_centroid_auroc": tier_auroc("easy", "semantically_distant"),
    }


def analyze(reference_path, tests, *, projection=None):
    """Run full semantic analysis; each ``tests[view]`` may be a path or list of shard paths."""
    contract, reference = read_features(reference_path, group="reference")
    if (not tests or not tests.keys() <= {"original", "foreground"}
            or {row["condition"] for row in reference["rows"]} != {contract["reference_condition"]}):
        raise ValueError("Reference features must use the checkpoint's approved training or reference view")
    if {row["label"] for row in reference["rows"]} != set(contract["class_to_index"].values()):
        raise ValueError("Semantic reference must cover every known class")
    result = {
        "feature_contract": contract,
        "reference_sha256": digest(reference_path),
        "evaluations": {},
        "scalar_representation_summary": {},
    }
    tested = {}
    for condition, raw in tests.items():
        shard_paths = list(raw) if isinstance(raw, (list, tuple)) else [raw]
        test_contract, query, shard_digests = combine_test_shards(shard_paths, condition)
        if test_contract != contract or reference["feature_dimension"] != query["feature_dimension"]:
            raise ValueError("Semantic analysis requires the same model, checkpoint, cohort and feature representation")
        ev = {
            "artifact_sha256": shard_digests[0] if len(shard_digests) == 1 else shard_digests,
            **feature_report(reference, query, projection=projection),
        }
        result["evaluations"][condition] = ev
        result["scalar_representation_summary"][condition] = extract_scalar_representation_summary(ev)
        tested[condition] = query
    if len(tested) == 2:
        result["representation_stability"] = representation_stability(tested["original"], tested["foreground"])
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--original", type=Path, nargs="+", help="One or more original test Parquet shards (or .pt bundle)")
    parser.add_argument("--foreground", type=Path, nargs="+", help="One or more foreground test Parquet shards (or .pt bundle)")
    parser.add_argument("--projection", choices=("pca", "umap", "both"))
    parser.add_argument("--plot-dir", type=Path, help="Optional directory to save labeled projection PNGs")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    if not (args.original or args.foreground) or args.output.exists() or args.output.suffix != ".json":
        parser.error("Provide at least one evaluation artifact and a new JSON output path")
    tests = {
        name: paths
        for name, paths in (("original", args.original), ("foreground", args.foreground))
        if paths
    }
    result = analyze(args.reference, tests, projection=args.projection)
    if args.plot_dir is not None and args.projection:
        from standard_vit.representation import plot_projection

        for view_name, eval_data in result["evaluations"].items():
            for proj_name, proj in eval_data.get("projections", {}).items():
                if proj.get("available"):
                    plot_projection(
                        proj,
                        args.plot_dir / f"{view_name}-{proj_name}.png",
                        title=f"{result['feature_contract'].get('experiment', 'model')} ({view_name}) — {proj_name.upper()}",
                    )
    write_json(args.output, result)


if __name__ == "__main__":
    main()
