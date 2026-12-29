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
    ovr = commands.add_parser(
        "evaluate-ovr",
        help="Run secondary frozen-feature One-vs-Rest logistic evaluator (not a primary detector)",
    )
    ovr.add_argument("--train-features", type=Path, required=True)
    ovr.add_argument("--val-features", type=Path, required=True)
    ovr.add_argument("--test-features", type=Path, nargs="+", required=True)
    ovr.add_argument("--output", type=Path, required=True)
    ovr.add_argument("--head-output", type=Path, help="Optional path to persist fitted OvR head package")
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
        from .summary import summarize

        reports = [read_json(path) for path in args.results]
        result = summarize(reports, bootstrap=args.bootstrap)
        result["inputs_sha256"] = [digest(path) for path in args.results]
        with exclusive_writer(args.output.with_suffix(args.output.suffix + ".lock")):
            if args.output.exists():
                raise ValueError("Summary output already exists")
            write_json(args.output, result)
        return {"output": str(args.output), "groups": len(result["paired_effects"])}
    if args.command == "evaluate-ovr":
        import numpy as np
        from standard_vit.features import read_features
        from .ovr import calibrate_ovr, evaluate_ovr, fit_ovr_head

        ovr_cfg = config["secondary_ovr"]
        if not ovr_cfg["enabled"]:
            raise PermissionError("Secondary frozen-feature OvR evaluator is disabled in config")
        tr_contract, tr = read_features(args.train_features, group="reference")
        va_contract, va = read_features(args.val_features, group="reference")
        if tr_contract != va_contract:
            raise ValueError("OvR train and validation features have mismatched contracts")
        if any(r["partition"] != "known_train" for r in tr["rows"]):
            raise ValueError("OvR training requires known_train rows only")
        if any(r["partition"] != "known_validation" for r in va["rows"]):
            raise ValueError("OvR validation requires known_validation rows only")
        te_rows, te_vecs = [], []
        for path in args.test_features:
            tc, te = read_features(path, group="test")
            if tc != tr_contract:
                raise ValueError("OvR test features have mismatched contract")
            te_rows.extend(te["rows"])
            te_vecs.append(te["cls"].numpy())
        num_classes = len(tr_contract["class_to_index"])
        head = fit_ovr_head(
            tr["cls"].numpy(),
            np.asarray([r["label"] for r in tr["rows"]], dtype=np.int64),
            va["cls"].numpy(),
            np.asarray([r["label"] for r in va["rows"]], dtype=np.int64),
            num_classes=num_classes,
            identity=tr_contract,
            imbalance_policy=ovr_cfg["imbalance_policy"],
            l2_normalize=ovr_cfg["l2_normalize"],
            epochs=int(ovr_cfg["epochs"]),
            batch_size=int(ovr_cfg["batch_size"]),
            learning_rate=float(ovr_cfg["learning_rate"]),
            weight_decay=float(ovr_cfg["weight_decay"]),
            master_seed=int(config["seed"]),
        )
        cal = calibrate_ovr(head, va["cls"].numpy(), va["rows"],
                            target=float(config["calibration"]["known_acceptance_target"]))
        report = evaluate_ovr(head, np.concatenate(te_vecs, axis=0), te_rows, cal)
        report["diagnostics"] = head.diagnostics
        with exclusive_writer(args.output.with_suffix(args.output.suffix + ".lock")):
            if args.output.exists():
                raise ValueError("OvR output already exists")
            write_json(args.output, report)
            if args.head_output is not None:
                head.save(args.head_output)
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
                                  read_json(args.verification) if args.verification else None)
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
