"""Analyze compatible classifier feature exports using known training references."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from standard_vit.features import read_features
from standard_vit.repro import digest, write_json
from standard_vit.semantic import feature_report, representation_stability


def analyze(reference_path, tests, *, projection=None):
    contract, reference = read_features(reference_path, group="reference")
    if (not tests or not tests.keys() <= {"original", "foreground"}
            or {row["condition"] for row in reference["rows"]} != {contract["reference_condition"]}):
        raise ValueError("Reference features must use the checkpoint's approved training or reference view")
    if {row["label"] for row in reference["rows"]} != set(contract["class_to_index"].values()):
        raise ValueError("Semantic reference must cover every known class")
    result = {"feature_contract": contract, "reference_sha256": digest(reference_path), "evaluations": {}}
    tested = {}
    for condition, path in tests.items():
        test_contract, query = read_features(path, group="test")
        if (test_contract != contract or reference["feature_dimension"] != query["feature_dimension"]
                or {row["condition"] for row in query["rows"]} != {condition}):
            raise ValueError("Semantic analysis requires the same model, checkpoint, cohort and feature representation")
        result["evaluations"][condition] = {"artifact_sha256": digest(path),
                                            **feature_report(reference, query, projection=projection)}
        tested[condition] = query
    if len(tested) == 2:
        result["representation_stability"] = representation_stability(tested["original"], tested["foreground"])
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--original", type=Path)
    parser.add_argument("--foreground", type=Path)
    parser.add_argument("--projection", choices=("pca", "umap", "both"))
    parser.add_argument("--plot-dir", type=Path, help="Optional directory to save labeled projection PNGs")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    if not (args.original or args.foreground) or args.output.exists() or args.output.suffix != ".json":
        parser.error("Provide at least one evaluation artifact and a new JSON output path")
    tests = {name: path for name, path in (("original", args.original), ("foreground", args.foreground)) if path}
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
