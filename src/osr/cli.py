"""Windows-compatible OSR study entry point."""

import argparse
import json
from pathlib import Path
import subprocess
import time
import zipfile

from .config import DEFAULT_CONFIG, METHODS, load_config


def parse(argv=None):
    parser = argparse.ArgumentParser(description="Fit, calibrate and evaluate frozen-classifier OSR detectors.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="OSR configuration JSON")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("validate-config", help="Validate settings without loading models or data")
    summary = commands.add_parser("summarize", help="Aggregate matched completed evaluation reports")
    summary.add_argument("--results", type=Path, nargs="+", required=True)
    summary.add_argument("--bootstrap", type=int, default=0, help="Paired source-cluster draws per seed")
    summary.add_argument("--output", type=Path, required=True)
    fit_ovr = commands.add_parser(
        "fit-ovr",
        help="Fit and calibrate secondary frozen-feature OvR head with full provenance checks",
    )
    for field in ("data", "receipt", "approval", "checkpoint"):
        fit_ovr.add_argument(f"--{field}", type=Path, required=True)
    fit_ovr.add_argument("--approval-sha256", required=True)
    fit_ovr.add_argument("--recognition-approval", type=Path)
    fit_ovr.add_argument("--train-features", type=Path, nargs="+", required=True)
    fit_ovr.add_argument("--val-features", type=Path, nargs="+", required=True)
    fit_ovr.add_argument("--view", required=True, choices=("original", "foreground"))
    fit_ovr.add_argument("--head-output", type=Path, required=True)
    fit_ovr.add_argument("--calibration-output", type=Path, required=True)

    ovr = commands.add_parser(
        "evaluate-ovr",
        help="Evaluate a fitted frozen-feature OvR head with full provenance, cohort and split verification",
    )
    for field in ("data", "receipt", "approval", "checkpoint"):
        ovr.add_argument(f"--{field}", type=Path, required=True)
    ovr.add_argument("--approval-sha256", required=True)
    ovr.add_argument("--recognition-approval", type=Path)
    ovr.add_argument("--features", type=Path, nargs="+", required=True)
    ovr.add_argument("--view", required=True, choices=("original", "foreground"))
    ovr.add_argument("--head", type=Path, required=True)
    ovr.add_argument("--calibration", type=Path, required=True)
    ovr.add_argument("--output", type=Path, required=True)
    descriptions = {
        "inspect-artifacts": "Check authorized artifact provenance, coverage and numerical input integrity",
        "fit": "Fit one approved detector on known-training features",
        "calibrate": "Calibrate the frozen detector on independent known validation",
        "evaluate": "Score both held-out partitions with the frozen validation threshold",
        "verify-detector": "Verify a detector on the exact actual ImageNet fitting features",
    }
    for name, description in descriptions.items():
        sub = commands.add_parser(name, help=description, description=description)
        for field in ("data", "receipt", "approval", "checkpoint"):
            sub.add_argument(f"--{field}", type=Path, required=True)
        sub.add_argument("--approval-sha256", required=True, help="Trusted researcher-supplied operation digest")
        sub.add_argument("--recognition-approval", type=Path, help="Approved recognition stage JSON for a trained model")
        sub.add_argument("--features", type=Path, nargs="+", required=True)
        sub.add_argument("--view", required=True, choices=("original", "foreground"))
        if name == "inspect-artifacts":
            sub.add_argument("--partition", nargs="+", required=True,
                             choices=("known_train", "known_validation", "known_test", "unknown_test"))
            continue
        sub.add_argument("--method", choices=METHODS, required=True)
        sub.add_argument("--output", type=Path, required=True)
        if name != "fit":
            sub.add_argument("--detector", type=Path, required=True)
        if name in {"fit", "verify-detector"}:
            sub.add_argument("--classifier-parameters", type=Path, help="Checkpoint-keyed COSTARR numerical package")
        if name == "fit":
            sub.add_argument("--workspace", type=Path, help="Optional recoverable class-wise GMM workspace")
        if name == "evaluate":
            sub.add_argument("--calibration", type=Path, required=True)
            sub.add_argument("--verification", type=Path, help="Passing reconstruction report required for COSTARR")
        if name == "verify-detector":
            sub.add_argument("--refit", action="store_true", help="Repeat fitting to compare numerical arrays")
            sub.add_argument("--class-limit", type=int, default=3, help="Number of classes for direct reference checks")
    return parser, parser.parse_args(argv)


def peak_rss_bytes():
    import sys

    if sys.platform != "win32":
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak if sys.platform == "darwin" else peak * 1024
    import ctypes
    from ctypes import wintypes

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("page_fault_count", wintypes.DWORD),
                    *((field, ctypes.c_size_t) for field in (
                        "peak_working_set_size", "working_set_size", "quota_peak_paged_pool_usage",
                        "quota_paged_pool_usage", "quota_peak_non_paged_pool_usage", "quota_non_paged_pool_usage",
                        "pagefile_usage", "peak_pagefile_usage"))]

    get_process = ctypes.WinDLL("kernel32").GetCurrentProcess
    get_process.restype = wintypes.HANDLE
    read_memory = ctypes.WinDLL("psapi").GetProcessMemoryInfo
    read_memory.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessMemoryCounters), wintypes.DWORD]
    read_memory.restype = wintypes.BOOL
    counters = ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    if read_memory(get_process(), ctypes.byref(counters), counters.cb):
        return int(counters.peak_working_set_size)
    return None


def dispatch(args):
    config = load_config(args.config)
    if args.command == "validate-config":
        import hashlib

        payload = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return {"config_sha256": hashlib.sha256(payload.encode()).hexdigest(), "settings": config}
    if args.command != "summarize" and not config["production_enabled"]:
        raise PermissionError("OSR production is disabled. Obtain an approved enabled scoring configuration.")
    from standard_vit.config import read_json
    from standard_vit.repro import digest, exclusive_writer, write_json

    if args.command == "summarize":
        from .summary import summarize, summarize_e1_e5_comparisons

        reports = [read_json(path) for path in args.results]
        if any("semantic_protocol" in report.get("metrics", {}) for report in reports):
            result = summarize_e1_e5_comparisons(reports, bootstrap=args.bootstrap)
        else:
            result = summarize(reports, bootstrap=args.bootstrap)
        result["inputs_sha256"] = [digest(path) for path in args.results]
        with exclusive_writer(args.output.with_suffix(args.output.suffix + ".lock")):
            if args.output.exists():
                raise ValueError("Summary output already exists")
            write_json(args.output, result)
        return {"output": str(args.output), "groups": len(result.get("paired_effects", result.get("comparisons", [])))}
    if args.command in {"fit-ovr", "evaluate-ovr"}:
        import numpy as np
        from standard_vit.evidence import git_commit, validate_approval, verify_archives
        from standard_vit.study import check_receipt, load_cohort
        from .artifacts import Features, is_sha
        from .ovr import calibrate_ovr, evaluate_ovr, fit_ovr_head, load_ovr_head

        ovr_cfg = config["secondary_ovr"]
        if not ovr_cfg["enabled"]:
            raise PermissionError("Secondary frozen-feature OvR evaluator is disabled in config")
        if not is_sha(args.approval_sha256) or digest(args.approval) != args.approval_sha256:
            raise PermissionError("Provide the exact OSR approval SHA-256 from the researcher")
        approval = read_json(args.approval)
        if not isinstance(approval, dict) or not isinstance(approval.get("inputs"), dict):
            raise ValueError("Malformed OSR production approval or missing input evidence")
        spec = read_json(args.data)
        paired = "selection_condition" in spec or "sampling" in spec
        cohort = load_cohort(args.data, paired_options=paired)
        receipt_sha = digest(args.receipt)
        checkpoint_sha = digest(args.checkpoint)
        training_sha = digest(args.recognition_approval) if args.recognition_approval else None
        raw_paths = (
            [*args.train_features, *args.val_features]
            if args.command == "fit-ovr"
            else list(args.features)
        )
        paths = [Path(p).resolve() for p in raw_paths]
        hashes = approval["inputs"].get("features_sha256", [])
        if not isinstance(hashes, list) or len(paths) != len(hashes) or not all(map(is_sha, hashes)):
            raise ValueError("Approval must list one trusted SHA-256 per feature shard in argument order")
        head_sha = digest(args.head) if args.command == "evaluate-ovr" else None
        cal_sha = digest(args.calibration) if args.command == "evaluate-ovr" else None
        expected = {
            "schema": 1,
            "operation": args.command,
            "method": "secondary_ovr",
            "repository_commit": git_commit(require_clean=True),
            "scoring_config_sha256": json_digest(config),
            "dataset": cohort.identity,
            "dataset_receipt_sha256": receipt_sha,
            "partitions": (["known_train", "known_validation"] if args.command == "fit-ovr"
                           else ["known_test", "unknown_test"]),
            "view": args.view,
            "inputs": {
                "checkpoint_sha256": checkpoint_sha,
                "features_sha256": hashes,
                "ovr_head_sha256": head_sha,
                "ovr_calibration_sha256": cal_sha,
                "recognition_approval_sha256": training_sha,
            },
        }
        validate_approval(args.approval, args.approval_sha256, expected)
        check_receipt(cohort, args.receipt)
        verify_archives(cohort.archives, cohort.identity)

        def _load_matrix(artifact):
            vecs, rows = [], []
            for batch in artifact.batches("features", logits=False):
                vecs.append(batch.values)
                rows.extend(batch.rows)
            return np.concatenate(vecs, axis=0), rows

        if args.command == "fit-ovr":
            tr_paths = [Path(p).resolve() for p in args.train_features]
            va_paths = [Path(p).resolve() for p in args.val_features]
            n_tr = len(tr_paths)
            tr_art = Features(
                tr_paths, dict(zip(map(str, tr_paths), hashes[:n_tr], strict=True)),
                cohort, {"known_train"}, args.view, config["resources"]["batch_rows"],
            )
            va_art = Features(
                va_paths, dict(zip(map(str, va_paths), hashes[n_tr:], strict=True)),
                cohort, {"known_validation"}, args.view, config["resources"]["batch_rows"],
            )
            if (tr_art.identity != va_art.identity or tr_art.identity["checkpoint_sha256"] != checkpoint_sha
                    or tr_art.view != tr_art.reference_view or va_art.view != va_art.reference_view):
                raise ValueError("OvR train/val provenance or checkpoint digest mismatch")
            x_tr, tr_rows = _load_matrix(tr_art)
            x_va, va_rows = _load_matrix(va_art)
            head = fit_ovr_head(
                x_tr, np.asarray([r["label"] for r in tr_rows], dtype=np.int64),
                x_va, np.asarray([r["label"] for r in va_rows], dtype=np.int64),
                num_classes=len(tr_art.classes), identity=tr_art.identity,
                imbalance_policy=ovr_cfg["imbalance_policy"],
                l2_normalize=ovr_cfg["l2_normalize"],
                epochs=int(ovr_cfg["epochs"]), batch_size=int(ovr_cfg["batch_size"]),
                learning_rate=float(ovr_cfg["learning_rate"]),
                weight_decay=float(ovr_cfg["weight_decay"]),
                master_seed=int(config["seed"]),
            )
            cal = calibrate_ovr(
                head, x_va, va_rows,
                target=float(config["calibration"]["known_acceptance_target"]),
            )
            cal["identity"] = tr_art.identity
            cal["view"] = args.view
            cal["config_sha256"] = json_digest(config)
            cal["dataset_sha256"] = json_digest(cohort.identity)
            with exclusive_writer(args.head_output.with_suffix(args.head_output.suffix + ".lock")):
                if args.head_output.exists() or args.calibration_output.exists():
                    raise ValueError("OvR head or calibration output already exists")
                head.save(args.head_output)
                cal["ovr_head_sha256"] = digest(args.head_output)
                write_json(args.calibration_output, cal)
            tr_art.verify_unchanged()
            va_art.verify_unchanged()
            return {
                "head_output": str(args.head_output),
                "head_sha256": digest(args.head_output),
                "calibration_output": str(args.calibration_output),
                "calibration_sha256": digest(args.calibration_output),
            }

        te_art = Features(
            paths, dict(zip(map(str, paths), hashes, strict=True)),
            cohort, {"known_test", "unknown_test"}, args.view, config["resources"]["batch_rows"],
        )
        head = load_ovr_head(args.head)
        cal = read_json(args.calibration)
        if (head.identity != te_art.identity or head.identity.get("checkpoint_sha256") != checkpoint_sha
                or cal.get("identity") != te_art.identity
                or cal.get("view") != te_art.reference_view
                or cal.get("target") != config["calibration"]["known_acceptance_target"]
                or cal.get("ovr_head_sha256") != head_sha
                or cal.get("dataset_sha256") != json_digest(cohort.identity)
                or cal.get("config_sha256") != json_digest(config)):
            raise ValueError("OvR head or calibration provenance disagrees with test features or checkpoint")
        x_te, te_rows = _load_matrix(te_art)
        prim = np.asarray([int(r["prediction"]) for r in te_rows], dtype=np.int64)
        report = evaluate_ovr(head, x_te, te_rows, cal, primary_predictions=prim,
                              manifest=te_art.manifest, view=args.view, calibration_sha256=cal_sha)
        report["diagnostics"] = head.diagnostics
        report["identity"] = te_art.identity
        report["view"] = args.view
        report["dataset_sha256"] = json_digest(cohort.identity)
        report["approval_sha256"] = args.approval_sha256
        with exclusive_writer(args.output.with_suffix(args.output.suffix + ".lock")):
            if args.output.exists():
                raise ValueError("OvR output already exists")
            write_json(args.output, report)
        te_art.verify_unchanged()
        return {"output": str(args.output), "sha256": digest(args.output)}
    from .authorization import authorize
    from .detector import Detector, FitBlocked
    from .evaluation import calibrate, evaluate
    from .verification import verify

    partitions = {
        "inspect-artifacts": set(getattr(args, "partition", ())),
        "fit": {"known_train"}, "verify-detector": {"known_train"},
        "calibrate": {"known_validation"}, "evaluate": {"known_test", "unknown_test"},
    }[args.command]
    started = time.perf_counter()
    authorized = authorize(args, config, partitions)
    if args.command == "inspect-artifacts":
        return authorized.features.inspect()
    with exclusive_writer(args.output.with_suffix(args.output.suffix + ".lock")):
        if args.output.exists():
            raise ValueError("Output already exists. Use a separate output for each operation.")
        if args.command == "fit":
            try:
                detector = Detector.fit(args.method, config, authorized.features,
                                        classifier=args.classifier_parameters, workspace=args.workspace)
            except FitBlocked as exc:
                failure = args.output.with_suffix(args.output.suffix + ".blocked.json")
                write_json(failure, {"status": "blocked", "method": args.method, "failure": str(exc),
                                     "diagnostics": exc.diagnostics, "approval_sha256": args.approval_sha256})
                raise ValueError(f"{exc}. Diagnostics: {failure}") from exc
            detector.diagnostics.update(approval_sha256=args.approval_sha256,
                                        elapsed_seconds=time.perf_counter() - started, peak_rss_bytes=peak_rss_bytes())
            detector.save(args.output)
        else:
            if args.command == "calibrate":
                result = calibrate(authorized)
            elif args.command == "evaluate":
                result = evaluate(authorized, read_json(args.calibration),
                                  read_json(args.verification) if args.verification else None,
                                  calibration_sha256=digest(args.calibration))
            else:
                result = verify(authorized, classifier_path=args.classifier_parameters,
                                refit=args.refit, class_limit=args.class_limit)
            result.update(elapsed_seconds=time.perf_counter() - started, peak_rss_bytes=peak_rss_bytes())
            write_json(args.output, result)
    return {"output": str(args.output), "sha256": digest(args.output), "bytes": args.output.stat().st_size}


def main(argv=None):
    parser, args = parse(argv)
    try:
        print(json.dumps(dispatch(args), indent=2, allow_nan=False))
    except (ValueError, OSError, TypeError, KeyError, RuntimeError, MemoryError, OverflowError, ImportError,
            AssertionError, zipfile.BadZipFile, subprocess.SubprocessError) as exc:
        parser.exit(2, f"{exc}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Interrupted\n")
