"""Black-box and unit tests for scripts/build_supervisor.py."""
from __future__ import annotations

import contextlib
import ctypes
from importlib import metadata
import io
import json
import os
from pathlib import Path
import random
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
SRC_DIR = REPO_ROOT / "src"
_src_norm = os.path.normcase(str(SRC_DIR.resolve()))
_scripts_norm = os.path.normcase(str(SCRIPTS_DIR.resolve()))
if not any(os.path.normcase(os.path.abspath(p)) == _src_norm for p in sys.path):
    sys.path.insert(0, str(SRC_DIR))
_src_idx = next(i for i, p in enumerate(sys.path) if os.path.normcase(os.path.abspath(p)) == _src_norm)
if any(i < _src_idx and os.path.normcase(os.path.abspath(p)) == _scripts_norm for i, p in enumerate(sys.path)):
    sys.path[:] = [p for p in sys.path if os.path.normcase(os.path.abspath(p)) != _scripts_norm]
if not any(os.path.normcase(os.path.abspath(p)) == _scripts_norm for p in sys.path):
    sys.path.append(str(SCRIPTS_DIR))

import build_supervisor  # noqa: E402


# Stub child script for mocked src/build.py executions.
# Driven by a JSON scenario file passed via OSR_TEST_SCENARIO_JSON.
_STUB_BUILD_SCRIPT = r"""
import contextlib
import json
import os
import sqlite3
import sys
import time
from pathlib import Path

def acquire_lock(lock_path: Path):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    f = lock_path.open("a+b")
    f.seek(0)
    if os.name == "nt":
        import msvcrt
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return f

def release_lock(f):
    if f is None:
        return
    with contextlib.suppress(OSError):
        f.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_UN)
    with contextlib.suppress(OSError):
        f.close()

def ensure_db(db_path: Path, signature: str):
    conn = sqlite3.connect(str(db_path))
    conn.execute("CREATE TABLE IF NOT EXISTS signature (value TEXT)")
    conn.execute("CREATE TABLE IF NOT EXISTS sources (id TEXT)")
    conn.execute("CREATE TABLE IF NOT EXISTS instances (id TEXT, sid TEXT)")
    conn.execute("CREATE TABLE IF NOT EXISTS errors (id TEXT, error TEXT)")
    if conn.execute("SELECT COUNT(*) FROM signature").fetchone()[0] == 0:
        conn.execute("INSERT INTO signature VALUES (?)", (signature,))
    conn.commit()
    return conn

def main():
    scenario_file = Path(os.environ["OSR_TEST_SCENARIO_JSON"])
    scenarios = json.loads(scenario_file.read_text(encoding="utf-8"))
    state_idx_file = scenario_file.with_suffix(".idx")
    idx = int(state_idx_file.read_text(encoding="utf-8")) if state_idx_file.is_file() else 0
    step = scenarios[min(idx, len(scenarios) - 1)]
    state_idx_file.write_text(str(idx + 1), encoding="utf-8")

    root = Path(step["root"])
    root.mkdir(parents=True, exist_ok=True)
    lock_h = None
    if step.get("hold_writer_lock", True):
        lock_h = acquire_lock(root / "writer.lock")
    try:
        db_path = root / "state.sqlite"
        conn = ensure_db(db_path, step.get("signature", "a" * 64))
        try:
            for line in step.get("stdout_lines", []):
                print(line, flush=True)
            for line in step.get("stderr_lines", []):
                print(line, file=sys.stderr, flush=True)

            if step.get("create_part_file"):
                part_p = root / "ImageNet-Instance-Foreground" / "annotations" / "metadata.parquet.part"
                part_p.parent.mkdir(parents=True, exist_ok=True)
                part_p.write_bytes(b"partial")

            if step.get("add_sources"):
                start_i = conn.execute("SELECT COUNT(*) FROM sources").fetchone()[0]
                for k in range(int(step["add_sources"])):
                    conn.execute("INSERT INTO sources VALUES (?)", (f"src_{start_i + k}",))
                conn.commit()

            if step.get("add_instances"):
                start_j = conn.execute("SELECT COUNT(*) FROM instances").fetchone()[0]
                for k in range(int(step["add_instances"])):
                    sid = f"src_{(start_j + k) // 2}"
                    conn.execute("INSERT INTO instances VALUES (?, ?)", (f"inst_{start_j + k}", sid))
                conn.commit()

            if step.get("add_sources_second_batch"):
                time.sleep(float(step.get("batch_delay", 0.2)))
                start_i = conn.execute("SELECT COUNT(*) FROM sources").fetchone()[0]
                for k in range(int(step["add_sources_second_batch"])):
                    conn.execute("INSERT INTO sources VALUES (?)", (f"src_{start_i + k}",))
                conn.commit()

            if step.get("add_instances_second_batch"):
                time.sleep(float(step.get("batch_delay", 0.2)))
                start_j = conn.execute("SELECT COUNT(*) FROM instances").fetchone()[0]
                for k in range(int(step["add_instances_second_batch"])):
                    sid = f"src_{(start_j + k) // 2}"
                    conn.execute("INSERT INTO instances VALUES (?, ?)", (f"inst_{start_j + k}", sid))
                conn.commit()

            if step.get("add_error"):
                conn.execute("INSERT INTO errors VALUES (?, ?)", ("err_src_1", str(step["add_error"])))
                conn.commit()

            if step.get("wait_for_stop_seconds"):
                deadline = time.monotonic() + float(step["wait_for_stop_seconds"])
                while time.monotonic() < deadline:
                    if not step.get("ignore_stop", False):
                        if (root / "STOP").exists() or (root / "SUPERVISOR_STOP").exists():
                            return 75
                    time.sleep(0.05)

            if step.get("complete_on_disk"):
                rep_dir = root / "ImageNet-Instance-Foreground" / "reports"
                rep_dir.mkdir(parents=True, exist_ok=True)
                (rep_dir / "REPRODUCIBILITY_MANIFEST.json").write_text(
                    json.dumps(
                        {
                            "run_id": step.get("run_id", f"run_prod_{step.get('signature', 'a'*64)[:12]}"),
                            "smoke": False,
                            "counts": {"failed": 0},
                        }
                    ),
                    encoding="utf-8",
                )
                (rep_dir / "DATASET_INTEGRITY_REPORT.md").write_text(
                    "# Production — checks passed\n", encoding="utf-8"
                )
                fg_ann = root / "ImageNet-Instance-Foreground" / "annotations"
                fg_ann.mkdir(parents=True, exist_ok=True)
                (fg_ann / "metadata.parquet").write_bytes(b"stub")
                (root / "construction_complete.json").write_text("stub construction receipt", encoding="utf8")
        finally:
            conn.close()
    finally:
        release_lock(lock_h)
    return int(step.get("exit_code", 0))

if __name__ == "__main__":
    sys.exit(main())
"""


_STUB_POST_SCRIPT = r"""
import hashlib
import json
import os
import sys
from pathlib import Path

def main():
    mode = sys.argv[1]
    cfg = json.loads(Path(os.environ["OSR_TEST_POST_JSON"]).read_text(encoding="utf-8"))
    if mode == "verify":
        out = Path(cfg["verify_out"])
        out.parent.mkdir(parents=True, exist_ok=True)
        if cfg.get("verify_write", True):
            root = Path(cfg["root"])
            repro = json.loads((root / "ImageNet-Instance-Foreground/reports/REPRODUCIBILITY_MANIFEST.json").read_text(encoding="utf8"))
            out.write_text(json.dumps({"passed": cfg.get("verify_passed", True), "smoke": False,
                "status": "PRODUCTION_COMPLETE_AND_VERIFIED", "run_id": repro["run_id"],
                "integrity_checks": {"mode": "full"},
                "construction_receipt_sha256": hashlib.sha256((root / "construction_complete.json").read_bytes()).hexdigest(),
                "verifier_sha256": hashlib.sha256(Path(cfg["verifier"]).read_bytes()).hexdigest()}), encoding="utf-8")
        return int(cfg.get("verify_rc", 0))
    if mode == "geometry":
        out_dir = Path(cfg["geom_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        if cfg.get("geom_write", True):
            (out_dir / "geometry_analysis_summary.json").write_text(
                json.dumps(
                    {
                        "overall_geometry": {
                            "optional_foreground_parquet": {
                                "final_buckets_fitted": cfg.get("final_buckets_fitted", False),
                                "class_noise_atlases_published": cfg.get("class_noise_atlases_published", False),
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
        return int(cfg.get("geom_rc", 0))
    return 1

if __name__ == "__main__":
    sys.exit(main())
"""


def _write_minimal_config(cfg_path: Path, root: Path, verified_path: Path | None = None) -> dict:
    cfg = {
        "schema_version": "1.3.0",
        "preprocessing_version": "1.3",
        "component_filtering_strategy": "C0",
        "boundary_expansion_strategy": "D_adapt",
        "parquet_compression": "zstd",
        "smoke_dir": "smoke-v1.3-c0",
        "source_link_mode": "copy",
        "schema_path": "configs/METADATA_SCHEMA.json",
        "destination": str(root),
        "train_expected_xml": 544546,
        "validation_expected_xml": 50000,
        "reproducibility": {"master_seed": 42},
    }
    if verified_path is not None:
        cfg["verified_inventory"] = str(verified_path)
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return cfg


def _write_canonical_audit_summary(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "splits": {
            "train": {"annotations": {"counts": {"policy_eligible_images": 527947, "policy_eligible_boxes": 615919}}},
            "validation": {"annotations": {"counts": {"policy_eligible_images": 45089, "policy_eligible_boxes": 56659}}},
        }
    }
    path.write_text(json.dumps(doc), encoding="utf-8")


def _write_smoke_proof_and_regression(
    cfg: dict,
    config_path: Path,
    root: Path,
    *,
    matched: int = 7,
    run_id: str = "run_smoke_test123",
) -> dict:
    smoke_root = root / str(cfg.get("smoke_dir", "smoke-v1.3-c0"))
    smoke_root.mkdir(parents=True, exist_ok=True)
    schema_p = REPO_ROOT / str(cfg.get("schema_path", "configs/METADATA_SCHEMA.json"))
    cur_source = {
        str(p.relative_to(REPO_ROOT)): build_supervisor._sha256_file(p)
        for p in sorted((REPO_ROOT / "src").glob("*.py"))
    }
    cur_pkgs = {d.name: d.version for d in metadata.distributions() if d.name}
    methodology, meth_sha = build_supervisor._expected_c0_methodology()
    proof = {
        "run_id": run_id,
        "smoke": True,
        "schema_version": "1.3.0",
        "preprocessing_version": "1.3",
        "component_filtering_strategy": "C0",
        "boundary_expansion_strategy": "D_adapt",
        "feature_extractor_architecture": "none",
        "feature_extractor_checkpoint": "none",
        "similarity_threshold": None,
        "methodology": methodology,
        "methodology_sha256": meth_sha,
        "parquet_compression": "zstd",
        "inventory_sha256": (
            build_supervisor._sha256_file(Path(cfg["verified_inventory"]))
            if cfg.get("verified_inventory") and Path(cfg["verified_inventory"]).is_file()
            else "inv_placeholder"
        ),
        "schema_sha256": build_supervisor._sha256_file(schema_p),
        "config_sha256": build_supervisor._sha256_file(config_path),
        "source": cur_source,
        "hq_revision": build_supervisor.EXPECTED_HQ_REVISION,
        "weights": dict(build_supervisor.EXPECTED_SAM_HASHES),
        "python": sys.version.split()[0],
        "gpu": "test-gpu",
        "cuda": "12.8",
        "packages": cur_pkgs,
        "master_seed": 42,
        "rng": "PCG64",
        "derived_seeds": {"smoke": 1},
        "seed_v1": True,
        "determinism": True,
        "decoder": "test",
        "peer_gt": True,
        "root": str(smoke_root),
    }
    (smoke_root / "passed.json").write_text(json.dumps(proof, indent=2), encoding="utf-8")
    (smoke_root / "regression.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "matched": matched,
                "component_filtering_strategy": "C0",
                "preprocessing_version": "1.3",
                "zero_dinov2": True,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return proof


class BuildSupervisorUnitTests(unittest.TestCase):
    def test_resolve_python_exe_and_lightweight_imports(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d).resolve()
            explicit = tmp / "custom_python.exe"
            explicit.write_bytes(b"")
            self.assertEqual(build_supervisor.resolve_python_exe(explicit), explicit.resolve())

            # pythonw.exe inside .venv/Scripts resolves to sibling python.exe
            venv_scripts = tmp / ".venv" / "Scripts"
            venv_scripts.mkdir(parents=True)
            pyw = venv_scripts / "pythonw.exe"
            py = venv_scripts / "python.exe"
            pyw.write_bytes(b"")
            py.write_bytes(b"")
            orig_exe = sys.executable
            orig_default = build_supervisor.DEFAULT_VENV_PYTHON
            try:
                sys.executable = str(pyw)
                self.assertEqual(build_supervisor.resolve_python_exe(), py.resolve())

                # Fallback to DEFAULT_VENV_PYTHON when sys.executable is outside .venv
                sys.executable = str(tmp / "other_python.exe")
                build_supervisor.DEFAULT_VENV_PYTHON = py
                self.assertEqual(build_supervisor.resolve_python_exe(), py.resolve())

                # Final fallback to sys.executable when DEFAULT_VENV_PYTHON is absent
                build_supervisor.DEFAULT_VENV_PYTHON = tmp / "missing" / "python.exe"
                self.assertEqual(build_supervisor.resolve_python_exe(), Path(sys.executable).resolve())
            finally:
                sys.executable = orig_exe
                build_supervisor.DEFAULT_VENV_PYTHON = orig_default

        # Lightweight imports: fresh interpreter importing build_supervisor must not pull torch/pyarrow/cv2
        probe = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                (
                    f"import sys; sys.path.insert(0, {str(SCRIPTS_DIR)!r}); "
                    "import build_supervisor; "
                    "heavy = [m for m in ('torch', 'pyarrow', 'cv2') if m in sys.modules]; "
                    "print(','.join(heavy))"
                ),
            ],
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(probe.returncode, 0, probe.stderr)
        self.assertEqual(probe.stdout.strip(), "")

    def test_cmd_matches_script_and_config(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            cfg_dir = tmp / "Long Folder Name"
            cfg_dir.mkdir(parents=True)
            cfg_real = (cfg_dir / "osr_v13.yaml").resolve()
            cfg_real.write_text("schema_version: '1.3.0'\n", encoding="utf-8")

            # Obtain Windows 8.3 short path when available, else use un-resolved Path
            cfg_short = cfg_dir / "osr_v13.yaml"
            if os.name == "nt":
                buf = ctypes.create_unicode_buffer(1024)
                n = ctypes.windll.kernel32.GetShortPathNameW(str(cfg_real), buf, len(buf))
                if n > 0:
                    cfg_short = Path(buf.value)

            self.assertTrue(
                build_supervisor.cmd_matches_script_and_config(
                    f'"C:\\venv\\python.exe" -B -u C:\\repo\\src\\build.py --config "{cfg_short}"',
                    "build.py",
                    cfg_real,
                )
            )
            self.assertTrue(
                build_supervisor.cmd_matches_script_and_config(
                    f'python.exe src\\build.py --config="{cfg_dir / "sub" / ".." / "osr_v13.yaml"}"',
                    "build.py",
                    cfg_real,
                )
            )
            # Relative path from REPO_ROOT
            prod_cfg = (REPO_ROOT / "configs" / "production.yaml").resolve()
            self.assertTrue(
                build_supervisor.cmd_matches_script_and_config(
                    'python.exe -B src\\build.py --config configs\\production.yaml',
                    "build.py",
                    prod_cfg,
                )
            )
            self.assertTrue(
                build_supervisor.cmd_matches_script_and_config(
                    f'pythonw.exe scripts\\build_supervisor.py run --config "{cfg_short}"',
                    "build_supervisor.py",
                    cfg_real,
                )
            )

            # Reject -c, -m, --smoke (by default), different config, and test script
            for bad_cmd in (
                f'python.exe -c "import build" --config "{cfg_real}"',
                f'python.exe -m unittest tests\\test_build_supervisor.py --config "{cfg_real}"',
                f'python.exe src\\build.py --config "{cfg_real}" --smoke',
                f'python.exe src\\build.py --config "{tmp / "other.yaml"}"',
                f'python.exe tests\\test_build_supervisor.py --config "{cfg_real}"',
            ):
                with self.subTest(bad_cmd=bad_cmd):
                    self.assertFalse(
                        build_supervisor.cmd_matches_script_and_config(bad_cmd, "build.py", cfg_real)
                    )
            self.assertTrue(
                build_supervisor.cmd_matches_script_and_config(
                    f'python.exe src\\build.py --config "{cfg_real}" --smoke',
                    "build.py",
                    cfg_real,
                    allow_smoke=True,
                )
            )

    def test_backoff_schedule_and_stall_exemptions(self):
        rng = random.Random(42)
        expected = [(1, 15.0), (2, 30.0), (3, 60.0), (4, 120.0), (5, 300.0), (9, 300.0)]
        for fails, base in expected:
            self.assertEqual(build_supervisor.compute_retry_delay(fails, jitter_fraction=0.0), base)

        jittered = build_supervisor.compute_retry_delay(5, jitter_fraction=0.15, rng=rng)
        self.assertGreaterEqual(jittered, 255.0)
        self.assertLessEqual(jittered, 300.0)
        self.assertEqual(build_supervisor.compute_retry_delay(1, retry_after_seconds=90, jitter_fraction=0.0), 90.0)
        self.assertEqual(build_supervisor.compute_retry_delay(1, retry_after_seconds=99999, jitter_fraction=0.0), 3600.0)

        # Stall exemption logic across phases & markers
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            totals = {
                "total_inventoried_sources": 594_546,
                "expected_eligible_sources": 573_036,
                "expected_eligible_instances": 672_578,
            }
            sq_ing = {"exists": True, "ingested_sources_total": 100, "extracted_instances_total": 0, "duplicate_bands_active": False, "pairs_count": 0}
            sq_ext = {"exists": True, "ingested_sources_total": 594_546, "extracted_instances_total": 50, "duplicate_bands_active": False, "pairs_count": 0}

            p, ex, r = build_supervisor._infer_phase_and_exemption(
                sq=sq_ing, totals=totals, markers={"last_marker": "IngestVerify"}, root=root, complete_on_disk=False
            )
            self.assertEqual((p, ex, r), (build_supervisor.PHASE_INGESTION, True, "IngestVerify"))

            p, ex, r = build_supervisor._infer_phase_and_exemption(
                sq=sq_ext, totals=totals, markers={"last_marker": "ExtractVerify"}, root=root, complete_on_disk=False
            )
            self.assertEqual((p, ex, r), (build_supervisor.PHASE_EXTRACTION, True, "ExtractVerify"))

            p, ex, r = build_supervisor._infer_phase_and_exemption(
                sq=sq_ext, totals=totals, markers={"last_marker": "Inferred", "inferred_seen": True}, root=root, complete_on_disk=False
            )
            self.assertEqual((p, ex, r), (build_supervisor.PHASE_EXTRACTION, True, "review_audit_or_parquet"))

            # Active .part file exempts extraction phase
            part = root / "ImageNet-Instance-Foreground" / "annotations" / "metadata.parquet.part"
            part.parent.mkdir(parents=True, exist_ok=True)
            part.write_bytes(b"part")
            p, ex, _ = build_supervisor._infer_phase_and_exemption(
                sq=sq_ext, totals=totals, markers={"last_marker": "Extract"}, root=root, complete_on_disk=False
            )
            self.assertEqual((p, ex), (build_supervisor.PHASE_EXTRACTION, True))
            part.unlink()

            # Active extract without exemption is NOT stall-exempt
            p, ex, _ = build_supervisor._infer_phase_and_exemption(
                sq=sq_ext, totals=totals, markers={"last_marker": "Extract"}, root=root, complete_on_disk=False
            )
            self.assertEqual((p, ex), (build_supervisor.PHASE_EXTRACTION, False))

            # Final dataset verification is exempt
            p, ex, r = build_supervisor._infer_phase_and_exemption(
                sq=sq_ext, totals=totals, markers={}, root=root, complete_on_disk=True
            )
            self.assertEqual((p, ex, r), (build_supervisor.PHASE_FINAL_VERIFICATION, True, "final_dataset_verification"))

    def test_c0_defaults_and_provenance_signature_parity_with_build(self):
        self.assertEqual(build_supervisor.DEFAULT_CONFIG, build_supervisor.REPO_ROOT / "configs" / "production.yaml")
        self.assertIsNone(build_supervisor.DEFAULT_ROOT)
        from workspace import DATASET_ROOT, build_destination
        with self.assertRaisesRegex(ValueError, "new build directory"):
            build_destination({"destination": str(DATASET_ROOT)})
        with self.assertRaisesRegex(ValueError, "explicit fresh"):
            build_supervisor._resolve_root_from_config(build_supervisor.DEFAULT_CONFIG)
        self.assertEqual(build_supervisor.DEFAULT_ANALYSIS_OUTPUT, Path("C:/OSR-Training/analysis/builds"))
        self.assertEqual(build_supervisor.DEFAULT_TASK_NAME, "OSR-ImageNet-Build-v13-C0-Supervisor")
        self.assertEqual(
            set(build_supervisor.EXPECTED_SAM_HASHES),
            {build_supervisor.EXPECTED_SAM_NAME},
        )
        self.assertNotIn(build_supervisor.EXPECTED_DINO_NAME, build_supervisor.EXPECTED_SAM_HASHES)

        import build as build_mod

        meth_sup, sha_sup = build_supervisor._expected_c0_methodology()
        meth_build = build_mod.build_methodology("1.3.0", "1.3", "C0", "D_adapt")
        self.assertEqual(meth_sup, meth_build)
        self.assertEqual(sha_sup, build_mod.methodology_digest(meth_build))

        for key in (
            "component_filtering_strategy",
            "boundary_expansion_strategy",
            "feature_extractor_architecture",
            "feature_extractor_checkpoint",
            "similarity_threshold",
            "methodology",
            "methodology_sha256",
            "weights",
        ):
            self.assertIn(key, build_supervisor.PROVENANCE_SIGNATURE_KEYS)


class BuildSupervisorIntegrationTests(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.base = Path(td.name).resolve()
        workspace = mock.patch("workspace.WORKSPACE", self.base)
        workspace.start()
        self.addCleanup(workspace.stop)
        self.root = self.base / "builds" / "fixture"
        self.root.mkdir(parents=True, exist_ok=True)
        self.analysis_dir = self.base / "analysis"
        self.v12_analysis_dir = self.base / "legacy-analysis"
        self.audit_summary = self.base / "dataset-audit" / "summary.json"
        _write_canonical_audit_summary(self.audit_summary)

        self.verified_path = self.base / "inventory" / "verified.json"
        self.verified_path.parent.mkdir(parents=True, exist_ok=True)
        self.verified_path.write_text(
            json.dumps(
                {
                    "train_xml_count": 544546,
                    "validation_xml_count": 50000,
                    "sha256": {
                        "validation_archive": "c7e06a6c0baccf06d8dbeb6577d71efff84673a5dbdd50633ab44f8ea0456ae0"
                    },
                }
            ),
            encoding="utf-8",
        )

        self.config_path = self.base / "osr_c0_v13.yaml"
        self.cfg = _write_minimal_config(self.config_path, self.root, self.verified_path)
        self.proof = _write_smoke_proof_and_regression(self.cfg, self.config_path, self.root)

        self.stub_build = self.base / "stub_build.py"
        self.stub_build.write_text(_STUB_BUILD_SCRIPT, encoding="utf-8")
        self.stub_post = self.base / "stub_post.py"
        self.stub_post.write_text(_STUB_POST_SCRIPT, encoding="utf-8")
        self.scenario_path = self.base / "scenario.json"
        self.post_cfg_path = self.base / "post_cfg.json"

        self.spawned_build_cmds: list[list[str]] = []
        self.spawned_post_cmds: list[list[str]] = []
        self.scheduler_calls: list[tuple[str, object]] = []
        self.task_registered = True
        self.task_enabled = True

        self._orig_popen = build_supervisor.subprocess.Popen
        self._orig_backoff = build_supervisor.BACKOFF_STEPS_SECONDS
        self._orig_query_task = build_supervisor.query_scheduled_task
        self._orig_set_task = build_supervisor.set_scheduled_task_enabled
        self._orig_start_task = build_supervisor.start_scheduled_task
        self._orig_complete = build_supervisor._is_build_complete_on_disk

        # This lifecycle suite simulates child processes. Receipt correctness is
        # independently tested against real temporary files in test_completion.
        def stub_complete(root, expected_signature=None, *, deep=True):
            receipt = root / "construction_complete.json"
            repro_path = root / "ImageNet-Instance-Foreground/reports/REPRODUCIBILITY_MANIFEST.json"
            if receipt.is_file() and repro_path.is_file() and not build_supervisor.is_lock_held(root / "writer.lock"):
                return True, json.loads(repro_path.read_text(encoding="utf8"))
            return False, {}
        build_supervisor._is_build_complete_on_disk = stub_complete

        build_supervisor.BACKOFF_STEPS_SECONDS = (0.05, 0.05, 0.05, 0.05, 0.05)

        def fake_query_task(name: str) -> dict:
            return {
                "name": name,
                "registered": self.task_registered,
                "state": "Ready" if self.task_enabled else "Disabled",
                "enabled": self.task_enabled,
                "last_run_time": None,
                "next_run_time": None,
                "last_task_result": 0,
            }

        def fake_set_task(name: str, enabled: bool) -> tuple[bool, str]:
            self.task_enabled = bool(enabled)
            self.scheduler_calls.append(("set_enabled", (name, enabled)))
            return True, ""

        def fake_start_task(name: str) -> tuple[bool, str]:
            self.scheduler_calls.append(("start", name))
            return True, ""

        build_supervisor.query_scheduled_task = fake_query_task
        build_supervisor.set_scheduled_task_enabled = fake_set_task
        build_supervisor.start_scheduled_task = fake_start_task

        self.addCleanup(self._restore_globals)

    def _restore_globals(self):
        build_supervisor.subprocess.Popen = self._orig_popen
        build_supervisor.BACKOFF_STEPS_SECONDS = self._orig_backoff
        build_supervisor.query_scheduled_task = self._orig_query_task
        build_supervisor.set_scheduled_task_enabled = self._orig_set_task
        build_supervisor.start_scheduled_task = self._orig_start_task
        build_supervisor._is_build_complete_on_disk = self._orig_complete
        os.environ.pop("OSR_TEST_SCENARIO_JSON", None)
        os.environ.pop("OSR_TEST_POST_JSON", None)

    def _install_stub_popen(self, scenarios: list[dict], post_cfg: dict | None = None):
        self.scenario_path.write_text(json.dumps(scenarios), encoding="utf-8")
        idx_p = self.scenario_path.with_suffix(".idx")
        idx_p.unlink(missing_ok=True)
        os.environ["OSR_TEST_SCENARIO_JSON"] = str(self.scenario_path)
        self.post_cfg_path.write_text(
            json.dumps(
                {**(post_cfg or {
                    "verify_out": str(self.analysis_dir / "post_build_verification.json"),
                    "geom_dir": str(self.analysis_dir),
                }), "root": str(self.root), "verifier": str(build_supervisor.REPO_ROOT / "scripts/verify_constructed_datasets.py")}
            ),
            encoding="utf-8",
        )
        os.environ["OSR_TEST_POST_JSON"] = str(self.post_cfg_path)

        orig_popen = self._orig_popen
        spawned_build = self.spawned_build_cmds
        spawned_post = self.spawned_post_cmds
        stub_build = self.stub_build
        stub_post = self.stub_post

        def fake_popen(cmd, *args, **kwargs):
            joined = " ".join(str(x) for x in cmd)
            if "build.py" in joined:
                spawned_build.append(list(cmd))
                new_cmd = [sys.executable, "-B", "-u", str(stub_build)]
                return orig_popen(new_cmd, *args, **kwargs)
            if "verify_constructed_datasets.py" in joined:
                spawned_post.append(list(cmd))
                return orig_popen([sys.executable, "-B", "-u", str(stub_post), "verify"], *args, **kwargs)
            if "analyze_geometry.py" in joined:
                spawned_post.append(list(cmd))
                return orig_popen([sys.executable, "-B", "-u", str(stub_post), "geometry"], *args, **kwargs)
            return orig_popen(cmd, *args, **kwargs)

        build_supervisor.subprocess.Popen = fake_popen

    def _make_sup(self, **overrides) -> build_supervisor.BuildSupervisor:
        ready_override = bool(overrides.pop("ready_override", False))
        kwargs = dict(
            config=self.config_path,
            root=self.root,
            python_exe=Path(sys.executable),
            analysis_output=self.analysis_dir,
            v12_analysis_dir=self.v12_analysis_dir,
            audit_summary_path=self.audit_summary,
            task_name="OSR-Test-Build-Supervisor",
            poll_seconds=0.1,
            stall_seconds=0.8,
            stop_timeout=1.5,
            max_consecutive_failures=5,
            min_free_reserve_bytes=1024,
            use_scheduler=False,
            skip_post_build=True,
            jitter_fraction=0.0,
        )
        kwargs.update(overrides)
        sup = build_supervisor.BuildSupervisor(**kwargs)
        if ready_override:
            return sup
        sup._run_readiness_preflight = lambda: (True, None, False)
        return sup

    def test_supervisor_lock_idempotent_and_writer_lock_adoption(self):
        # 1) supervisor.lock already held -> exit 0 without spawning build.py
        self._install_stub_popen([{"root": str(self.root), "exit_code": 0, "complete_on_disk": True}])
        sup_lock = build_supervisor._acquire_nonblocking_lock(self.root / "supervisor.lock")
        self.assertIsNotNone(sup_lock)
        try:
            sup = self._make_sup()
            rc = sup.run_forever()
            self.assertEqual(rc, 0)
            self.assertEqual(self.spawned_build_cmds, [])
        finally:
            build_supervisor._release_lock(sup_lock)

        # 2) External writer holding writer.lock -> supervisor adopts & monitors without spawning duplicate
        sig = "b" * 64
        ext_scenario = self.base / "ext_scenario.json"
        ext_scenario.write_text(
            json.dumps(
                [
                    {
                        "root": str(self.root),
                        "signature": sig,
                        "add_sources": 3,
                        "add_instances": 2,
                        "wait_for_stop_seconds": 0.45,
                        "ignore_stop": True,
                        "complete_on_disk": True,
                        "exit_code": 0,
                    }
                ]
            ),
            encoding="utf-8",
        )
        ext_env = dict(os.environ, OSR_TEST_SCENARIO_JSON=str(ext_scenario))
        ext_proc = self._orig_popen([sys.executable, "-B", "-u", str(self.stub_build)], env=ext_env)
        try:
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline and not build_supervisor.is_lock_held(self.root / "writer.lock"):
                time.sleep(0.05)
            self.assertTrue(build_supervisor.is_lock_held(self.root / "writer.lock"))
            ext_ct = build_supervisor.get_process_create_time(ext_proc.pid)

            orig_discover = build_supervisor.discover_matching_python_processes
            build_supervisor.discover_matching_python_processes = lambda script, cfg, **kw: (
                [{"pid": ext_proc.pid, "parent_pid": os.getpid(), "name": "python.exe", "create_time": ext_ct, "command_line": "build.py"}]
                if script == "build.py"
                else []
            )
            try:
                sup2 = self._make_sup(stall_seconds=10.0)
                rc2 = sup2.run_forever()
            finally:
                build_supervisor.discover_matching_python_processes = orig_discover

            self.assertEqual(rc2, 0)
            self.assertEqual(self.spawned_build_cmds, [])
            st = json.loads((self.root / "supervisor_state.json").read_text(encoding="utf-8"))
            self.assertEqual(st["status"], build_supervisor.STATE_COMPLETE)
        finally:
            if ext_proc.poll() is None:
                ext_proc.terminate()
                ext_proc.wait(timeout=5)

    def test_cooperative_stop_75_user_pause_external_stop_and_shutdown_cleanup(self):
        # 1) STOP_EXIT_CODE=75 without stop markers is cooperative pause -> retries without failure penalty
        self._install_stub_popen(
            [
                {"root": str(self.root), "add_sources": 2, "exit_code": 75},
                {"root": str(self.root), "add_sources": 2, "complete_on_disk": True, "exit_code": 0},
            ]
        )
        sup = self._make_sup(use_scheduler=True)
        self.assertEqual(sup.run_forever(), 0)
        self.assertEqual(len(self.spawned_build_cmds), 2)
        st = json.loads((self.root / "supervisor_state.json").read_text(encoding="utf-8"))
        self.assertEqual(st["consecutive_failures"], 0)
        self.assertEqual(st["supervisor_retry_count"], 0)
        self.assertEqual(st["status"], build_supervisor.STATE_COMPLETE)

        # Reset completion artifacts for pause/resume tests
        shutil.rmtree(self.root / "ImageNet-Instance-Foreground")

        # 2) build_supervisor.py stop CLI creates SUPERVISOR_STOP + STOP, disables task, sets USER_PAUSED; start refuses (exit 2)
        self._install_stub_popen([{"root": str(self.root), "complete_on_disk": True, "exit_code": 0}])
        rc_stop = build_supervisor.main(
            [
                "stop",
                "--config", str(self.config_path),
                "--root", str(self.root),
                "--audit-summary", str(self.audit_summary),
                "--task-name", "OSR-Test-Build-Supervisor",
                "--stop-timeout", "1.0",
            ]
        )
        self.assertEqual(rc_stop, 0)
        self.assertTrue((self.root / "SUPERVISOR_STOP").is_file())
        self.assertTrue((self.root / "STOP").is_file())
        self.assertFalse(self.task_enabled)
        st_stop = json.loads((self.root / "supervisor_state.json").read_text(encoding="utf-8"))
        self.assertEqual(st_stop["status"], build_supervisor.STATE_USER_PAUSED)

        # External STOP sentinel without SUPERVISOR_STOP also promotes to SUPERVISOR_STOP + USER_PAUSED + disables task
        (self.root / "SUPERVISOR_STOP").unlink()
        self.task_enabled = True
        sup_ext = self._make_sup(use_scheduler=True)
        self.assertEqual(sup_ext.run_forever(), 0)
        self.assertEqual(len(self.spawned_build_cmds), 2)  # did NOT spawn new build
        self.assertTrue((self.root / "SUPERVISOR_STOP").is_file())
        self.assertFalse(self.task_enabled)
        st_p = json.loads((self.root / "supervisor_state.json").read_text(encoding="utf-8"))
        self.assertEqual(st_p["status"], build_supervisor.STATE_USER_PAUSED)

        rc_start_refused = build_supervisor.main(
            [
                "start",
                "--config", str(self.config_path),
                "--root", str(self.root),
                "--audit-summary", str(self.audit_summary),
                "--task-name", "OSR-Test-Build-Supervisor",
            ]
        )
        self.assertEqual(rc_start_refused, 2)

        # 3) resume clears markers, resets counters, re-enables task
        rc_res = build_supervisor.main(
            [
                "resume",
                "--config", str(self.config_path),
                "--root", str(self.root),
                "--audit-summary", str(self.audit_summary),
                "--task-name", "OSR-Test-Build-Supervisor",
                "--no-launch",
            ]
        )
        self.assertEqual(rc_res, 0)
        self.assertFalse((self.root / "SUPERVISOR_STOP").exists())
        self.assertFalse((self.root / "STOP").exists())
        self.assertTrue(self.task_enabled)

        # 4) Internal shutdown signal (_shutdown_requested / SIGINT) creates transient STOP,
        # waits for child exit 75 + writer.lock release, DELETES STOP when SUPERVISOR_STOP absent,
        # and subsequent launch auto-resumes to COMPLETE without false USER_PAUSED.
        self._install_stub_popen(
            [
                {"root": str(self.root), "add_sources": 1, "wait_for_stop_seconds": 15.0, "exit_code": 0},
                {"root": str(self.root), "add_sources": 1, "complete_on_disk": True, "exit_code": 0},
            ]
        )
        sup_sig = self._make_sup(stall_seconds=20.0)

        def trigger_shutdown():
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                if build_supervisor.is_lock_held(self.root / "writer.lock"):
                    sup_sig._shutdown_requested = True
                    return
                time.sleep(0.05)

        t = threading.Thread(target=trigger_shutdown, daemon=True)
        t.start()
        rc_sig = sup_sig.run_forever()
        t.join(timeout=3.0)
        self.assertEqual(rc_sig, 0)
        self.assertFalse((self.root / "STOP").exists())
        self.assertFalse((self.root / "SUPERVISOR_STOP").exists())
        self.assertFalse(build_supervisor.is_lock_held(self.root / "writer.lock"))
        st_ret = json.loads((self.root / "supervisor_state.json").read_text(encoding="utf-8"))
        self.assertEqual(st_ret["status"], build_supervisor.STATE_RETRYING)
        self.assertFalse(st_ret["stop_requested"])

        # Auto-resume on next run without manual resume
        sup_auto = self._make_sup()
        self.assertEqual(sup_auto.run_forever(), 0)
        st_done = json.loads((self.root / "supervisor_state.json").read_text(encoding="utf-8"))
        self.assertEqual(st_done["status"], build_supervisor.STATE_COMPLETE)

    def test_retry_exhaustion_progress_reset_and_blockers(self):
        # 1) Progress during an attempt resets consecutive_failures, then 2 failures without progress > max=1 halts in FAILED
        self._install_stub_popen(
            [
                {"root": str(self.root), "exit_code": 1, "stderr_lines": ["transient err 1"]},
                {"root": str(self.root), "add_sources": 2, "exit_code": 1, "stderr_lines": ["transient err after progress"]},
                {"root": str(self.root), "exit_code": 1, "stderr_lines": ["transient err 2"]},
                {"root": str(self.root), "exit_code": 1, "stderr_lines": ["transient err 3"]},
            ]
        )
        sup = self._make_sup(max_consecutive_failures=1, use_scheduler=True)
        rc = sup.run_forever()
        self.assertEqual(rc, 2)
        # Attempt 1 fails (1/1); Attempt 2 advances sources (resets consecutive_failures->0) then fails (1/1); Attempt 3 hits 2>1 -> FAILED
        self.assertEqual(len(self.spawned_build_cmds), 3)
        self.assertFalse(self.task_enabled)
        st = json.loads((self.root / "supervisor_state.json").read_text(encoding="utf-8"))
        self.assertEqual(st["status"], build_supervisor.STATE_FAILED)
        self.assertEqual(st["blocker_kind"], "retries_exhausted")
        self.assertEqual(st["supervisor_retry_count"], 3)
        self.assertFalse(st["blocker_recoverable"])
        self.assertIn("transient err 2", st["last_error"])

        # start refuses (exit 2) while FAILED until explicit resume
        self.assertEqual(
            build_supervisor.main(
                ["start", "--config", str(self.config_path), "--root", str(self.root), "--audit-summary", str(self.audit_summary), "--no-scheduler"]
            ),
            2,
        )
        self.assertEqual(
            build_supervisor.main(
                ["resume", "--config", str(self.config_path), "--root", str(self.root), "--audit-summary", str(self.audit_summary), "--task-name", "OSR-Test-Build-Supervisor", "--no-launch"]
            ),
            0,
        )
        self.assertTrue(self.task_enabled)

        # 2) Permanent blocker halts immediately in BLOCKED without retrying
        self._install_stub_popen(
            [{"root": str(self.root), "exit_code": 1, "stderr_lines": ["RuntimeError: Checkpoint SHA-256 mismatch"]}]
        )
        sup_perm = self._make_sup(use_scheduler=True)
        self.assertEqual(sup_perm.run_forever(), 2)
        self.assertEqual(len(self.spawned_build_cmds), 4)  # only 1 additional attempt
        self.assertFalse(self.task_enabled)
        st_perm = json.loads((self.root / "supervisor_state.json").read_text(encoding="utf-8"))
        self.assertEqual(st_perm["status"], build_supervisor.STATE_BLOCKED)
        self.assertEqual(st_perm["blocker_kind"], "permanent_blocker")
        self.assertFalse(st_perm["blocker_recoverable"])

        # Clear state for recoverable storage blocker test
        (self.root / "supervisor_state.json").unlink()
        self.task_enabled = True

        # 3) Recoverable storage blocker (drive_inaccessible) rechecks after 60s without unsafe writes and recovers
        disk_calls = {"n": 0}
        offset = {"dt": 0.0}

        class FakeUsage:
            total = 10**12
            used = 10**9
            free = 5 * 10**11

        def flaky_disk_usage(_p):
            disk_calls["n"] += 1
            if disk_calls["n"] <= 2:
                raise OSError("Drive disconnected")
            return FakeUsage()

        def fast_sleep(s):
            if s >= 0.5:
                offset["dt"] += float(s)
            else:
                time.sleep(s)

        self._install_stub_popen([{"root": str(self.root), "complete_on_disk": True, "exit_code": 0}])
        sup_drv = self._make_sup(
            disk_usage_fn=flaky_disk_usage,
            sleep_fn=fast_sleep,
            now_mono_fn=lambda: time.monotonic() + offset["dt"],
        )
        self.assertEqual(sup_drv.run_forever(), 0)
        self.assertGreaterEqual(disk_calls["n"], 3)
        st_drv = json.loads((self.root / "supervisor_state.json").read_text(encoding="utf-8"))
        self.assertEqual(st_drv["status"], build_supervisor.STATE_COMPLETE)

    def test_stall_detection_cooperative_and_verified_termination_fallback(self):
        # 0) Exempt phase (Inferred + .part file) longer than stall_seconds does NOT trigger stall restart
        self._install_stub_popen(
            [
                {
                    "root": str(self.root),
                    "add_sources": 2,
                    "add_instances": 1,
                    "stdout_lines": ["Inferred 10/10"],
                    "create_part_file": True,
                    "wait_for_stop_seconds": 0.9,
                    "complete_on_disk": True,
                    "exit_code": 0,
                }
            ]
        )
        sup_ex = self._make_sup(stall_seconds=0.55, poll_seconds=0.1, stop_timeout=1.0)
        self.assertEqual(sup_ex.run_forever(), 0)
        st_ex = json.loads((self.root / "supervisor_state.json").read_text(encoding="utf-8"))
        self.assertEqual(st_ex["stall_restart_count"], 0)
        self.assertEqual(st_ex["status"], build_supervisor.STATE_COMPLETE)

        shutil.rmtree(self.root / "ImageNet-Instance-Foreground")
        (self.root / "supervisor_state.json").unlink()
        self.spawned_build_cmds.clear()

        # 1) Owned active extraction child stalls, honors cooperative STOP (75), increments stall_restart_count, retries to COMPLETE
        self._install_stub_popen(
            [
                {
                    "root": str(self.root),
                    "add_sources": 2,
                    "add_instances": 1,
                    "stdout_lines": ["Extract 1/10"],
                    "wait_for_stop_seconds": 15.0,
                    "ignore_stop": False,
                    "exit_code": 0,
                },
                {
                    "root": str(self.root),
                    "add_instances": 2,
                    "complete_on_disk": True,
                    "exit_code": 0,
                },
            ]
        )
        sup = self._make_sup(stall_seconds=0.6, poll_seconds=0.1, stop_timeout=1.5)
        self.assertEqual(sup.run_forever(), 0)
        self.assertEqual(len(self.spawned_build_cmds), 2)
        self.assertFalse((self.root / "STOP").exists())
        st = json.loads((self.root / "supervisor_state.json").read_text(encoding="utf-8"))
        self.assertEqual(st["status"], build_supervisor.STATE_COMPLETE)
        self.assertEqual(st["stall_restart_count"], 1)

        shutil.rmtree(self.root / "ImageNet-Instance-Foreground")

        # 2) Adopted external writer stalls and IGNORES STOP -> falls back to terminate_verified_process((pid, create_time))
        ext_scenario = self.base / "ext_stall_scenario.json"
        ext_scenario.write_text(
            json.dumps(
                [
                    {
                        "root": str(self.root),
                        "add_sources": 2,
                        "add_instances": 1,
                        "stdout_lines": ["Extract 1/10"],
                        "wait_for_stop_seconds": 30.0,
                        "ignore_stop": True,
                        "exit_code": 0,
                    }
                ]
            ),
            encoding="utf-8",
        )
        ext_proc = self._orig_popen(
            [sys.executable, "-B", "-u", str(self.stub_build)],
            env=dict(os.environ, OSR_TEST_SCENARIO_JSON=str(ext_scenario)),
        )
        try:
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline and not build_supervisor.is_lock_held(self.root / "writer.lock"):
                time.sleep(0.05)
            self.assertTrue(build_supervisor.is_lock_held(self.root / "writer.lock"))
            ext_ct = build_supervisor.get_process_create_time(ext_proc.pid)

            self._install_stub_popen(
                [{"root": str(self.root), "add_instances": 2, "complete_on_disk": True, "exit_code": 0}]
            )
            orig_discover = build_supervisor.discover_matching_python_processes
            build_supervisor.discover_matching_python_processes = lambda script, cfg, **kw: (
                [{"pid": ext_proc.pid, "parent_pid": os.getpid(), "name": "python.exe", "create_time": ext_ct, "command_line": "build.py"}]
                if script == "build.py" and ext_proc.poll() is None
                else []
            )
            try:
                sup2 = self._make_sup(stall_seconds=0.6, poll_seconds=0.1, stop_timeout=1.0)
                rc2 = sup2.run_forever()
            finally:
                build_supervisor.discover_matching_python_processes = orig_discover

            self.assertEqual(rc2, 0)
            self.assertIsNotNone(ext_proc.poll())  # verified termination killed the stalled external writer
            self.assertFalse((self.root / "STOP").exists())
            st2 = json.loads((self.root / "supervisor_state.json").read_text(encoding="utf-8"))
            self.assertGreaterEqual(st2["stall_restart_count"], 2)
            self.assertEqual(st2["status"], build_supervisor.STATE_COMPLETE)
        finally:
            if ext_proc.poll() is None:
                ext_proc.terminate()
                ext_proc.wait(timeout=5)

    def test_four_phases_progress_reporting_and_post_extraction_automation(self):
        sig = "c" * 64
        expected_run_id = f"run_prod_{sig[:12]}"
        observed_phases: list[str] = []
        observed_active_metrics: dict[str, list[dict]] = {"ingestion": [], "extraction": []}

        orig_save_json = build_supervisor._save_json_atomic

        def spy_save_json(path: Path, value: object):
            orig_save_json(path, value)
            if path.name == build_supervisor.BUILD_PROGRESS_NAME and isinstance(value, dict):
                ph = value.get("phase")
                if ph and (not observed_phases or observed_phases[-1] != ph):
                    observed_phases.append(ph)
                if ph == build_supervisor.PHASE_INGESTION and (value.get("throughput") or {}).get("images_per_hour"):
                    observed_active_metrics["ingestion"].append(value)
                if ph == build_supervisor.PHASE_EXTRACTION:
                    # Assert run_id derived from state.sqlite during active extraction
                    self.assertEqual(value.get("run_id"), expected_run_id)
                    if (value.get("throughput") or {}).get("instances_per_second"):
                        observed_active_metrics["extraction"].append(value)

        build_supervisor._save_json_atomic = spy_save_json
        self.addCleanup(setattr, build_supervisor, "_save_json_atomic", orig_save_json)

        # Phase 2 (ingestion, 2 batches) -> Phase 3 (extraction, 2 batches + sqlite error) -> Phase 4 (post-extraction pass)
        self._install_stub_popen(
            [
                {
                    "root": str(self.root),
                    "signature": sig,
                    "add_sources": 4,
                    "add_sources_second_batch": 6,
                    "batch_delay": 0.2,
                    "wait_for_stop_seconds": 0.2,
                    "exit_code": 75,
                },
                {
                    "root": str(self.root),
                    "signature": sig,
                    "add_instances": 4,
                    "add_instances_second_batch": 6,
                    "add_error": "sample decode warning",
                    "batch_delay": 0.2,
                    "wait_for_stop_seconds": 0.2,
                    "complete_on_disk": True,
                    "run_id": expected_run_id,
                    "exit_code": 0,
                },
            ]
        )
        sup = self._make_sup(skip_post_build=False, poll_seconds=0.06, stall_seconds=10.0)
        rc = sup.run_forever()
        self.assertEqual(rc, 0)
        self.assertTrue(observed_active_metrics["ingestion"])
        self.assertTrue(observed_active_metrics["extraction"])
        self.assertIsNotNone(observed_active_metrics["extraction"][-1]["estimated_remaining_seconds"])
        self.assertIsNotNone(observed_active_metrics["extraction"][-1]["eta_iso"])

        for expected_phase in (
            build_supervisor.PHASE_READINESS,
            build_supervisor.PHASE_INGESTION,
            build_supervisor.PHASE_EXTRACTION,
            build_supervisor.PHASE_FINAL_VERIFICATION,
        ):
            self.assertIn(expected_phase, observed_phases)

        self.assertEqual(len(self.spawned_post_cmds), 2)
        self.assertIn("verify_constructed_datasets.py", self.spawned_post_cmds[0][3])
        self.assertIn("--full-pixel-check", self.spawned_post_cmds[0])
        self.assertIn("analyze_geometry.py", self.spawned_post_cmds[1][3])
        self.assertIn("--reuse-cached-parquet", self.spawned_post_cmds[1])

        prog = json.loads((self.root / "build_progress.json").read_text(encoding="utf-8"))
        self.assertEqual(prog["run_id"], expected_run_id)
        self.assertEqual(prog["status"], build_supervisor.STATE_COMPLETE)
        self.assertEqual(prog["phase"], build_supervisor.PHASE_FINAL_VERIFICATION)
        self.assertEqual(prog["total_inventoried_sources"], 594_546)
        self.assertEqual(prog["expected_eligible_sources"], 573_036)
        self.assertEqual(prog["expected_eligible_instances"], 672_578)
        self.assertEqual(prog["ingested_sources_total"], 10)
        self.assertEqual(prog["extracted_instances_total"], 10)
        self.assertEqual(prog["failures_and_errors"]["sqlite_error_count"], 1)
        self.assertIn("throughput", prog)
        self.assertIn("estimated_remaining_seconds", prog)
        self.assertEqual(prog["latest_checkpoint"]["latest_source_id"], "src_9")
        self.assertEqual(prog["latest_checkpoint"]["latest_instance_id"], "inst_9")
        self.assertGreater(prog["latest_checkpoint"]["state_sqlite_bytes"], 0)
        self.assertEqual(prog["post_extraction"]["verify_status"], "complete")
        self.assertEqual(prog["post_extraction"]["geometry_analysis_status"], "complete")

        report_md = (self.root / "PROGRESS_REPORT.md").read_text(encoding="utf-8")
        self.assertIn(expected_run_id, report_md)
        self.assertIn("594,546", report_md)
        self.assertIn("573,036", report_md)
        self.assertIn("672,578", report_md)

        # Tampered final_buckets_fitted: true must fail closed into BLOCKED + disable task + exit 2
        self.task_enabled = True
        # Keep prior COMPLETE statuses; invalidating the durable receipt must
        # nevertheless force geometry to run again.
        (self.analysis_dir / "post_build_complete.json").unlink()
        self._install_stub_popen(
            [],
            post_cfg={
                "verify_out": str(self.analysis_dir / "post_build_verification.json"),
                "geom_dir": str(self.analysis_dir),
                "final_buckets_fitted": True,
                "class_noise_atlases_published": False,
            },
        )
        sup_bad_geom = self._make_sup(skip_post_build=False, use_scheduler=True)
        self.assertEqual(sup_bad_geom.run_forever(), 2)
        self.assertFalse(self.task_enabled)
        st_bad = json.loads((self.root / "supervisor_state.json").read_text(encoding="utf-8"))
        self.assertEqual(st_bad["status"], build_supervisor.STATE_BLOCKED)
        self.assertEqual(st_bad["blocker_kind"], "post_build_geometry_failed")

        # Failed verify_constructed_datasets.py must also block and disable task
        self.task_enabled = True
        (self.root / "supervisor_state.json").unlink()
        (self.analysis_dir / "post_build_verification.json").unlink()
        self._install_stub_popen(
            [],
            post_cfg={
                "verify_out": str(self.analysis_dir / "post_build_verification.json"),
                "geom_dir": str(self.analysis_dir),
                "verify_rc": 1,
                "verify_passed": False,
            },
        )
        sup_bad_ver = self._make_sup(skip_post_build=False, use_scheduler=True)
        self.assertEqual(sup_bad_ver.run_forever(), 2)
        self.assertFalse(self.task_enabled)
        st_ver = json.loads((self.root / "supervisor_state.json").read_text(encoding="utf-8"))
        self.assertEqual(st_ver["status"], build_supervisor.STATE_BLOCKED)
        self.assertEqual(st_ver["blocker_kind"], "post_build_verify_failed")

    def test_completed_destination_cannot_be_rebuilt(self):
        from workspace import build_destination
        (self.root / "construction_complete.json").write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(FileExistsError, "Completed dataset protected"):
            build_destination(self.cfg, writing=True)
        self.assertEqual(build_destination(self.cfg), self.root)

    def test_verify_cli_checks_and_never_autoclears_locks(self):
        import readiness
        import capacity

        orig_preflight = readiness.preflight
        orig_estimate = capacity.estimate_storage
        orig_discover = build_supervisor.discover_matching_python_processes
        try:
            readiness.preflight = lambda cfg: {"train_xml_count": 544546, "validation_xml_count": 50000}
            fake_est = {
                "fits_on_destination": True,
                "available_disk_bytes": 500 * 1024**3,
                "peak_simultaneous_disk_bytes": 300 * 1024**3,
            }
            capacity.estimate_storage = lambda *a, **kw: dict(fake_est)
            build_supervisor.discover_matching_python_processes = lambda *a, **kw: []

            def _run_verify(min_reserve=100 * 1024**3):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = build_supervisor.main(
                        [
                            "verify",
                            "--config", str(self.config_path),
                            "--root", str(self.root),
                            "--python", sys.executable,
                            "--min-free-reserve-bytes", str(min_reserve),
                            "--no-scheduler",
                        ]
                    )
                return rc, json.loads(buf.getvalue())

            # 1) Clean fresh state with >= 100 GiB reserve -> PASS
            rc_ok, rep_ok = _run_verify()
            self.assertEqual(rc_ok, 0, rep_ok)
            self.assertTrue(rep_ok["passed"])
            self.assertTrue(rep_ok["lock_consistent"])
            self.assertTrue(rep_ok["storage_ready"])

            # 2) Insufficient reserve (< 100 GiB) when fresh -> FAIL
            fake_est["available_disk_bytes"] = 350 * 1024**3  # 50 GiB reserve
            rc_low, rep_low = _run_verify()
            self.assertEqual(rc_low, 1)
            self.assertFalse(rep_low["storage_ready"])
            fake_est["available_disk_bytes"] = 500 * 1024**3

            # 3) Orphaned writer.lock without matching Win32_Process -> FAIL WITHOUT auto-clearing writer.lock
            wlock_path = self.root / "writer.lock"
            wlock_h = build_supervisor._acquire_nonblocking_lock(wlock_path)
            self.assertIsNotNone(wlock_h)
            try:
                rc_lock, rep_lock = _run_verify()
                self.assertEqual(rc_lock, 1)
                self.assertFalse(rep_lock["lock_consistent"])
                self.assertTrue(wlock_path.exists())
                self.assertTrue(build_supervisor.is_lock_held(wlock_path))
            finally:
                build_supervisor._release_lock(wlock_h)

            # 4) Existing state.sqlite signature mismatch -> FAIL; matching derived signature -> PASS
            expected_sig, _ = build_supervisor._derive_expected_signature_and_run_id(
                self.cfg, self.config_path, self.root
            )
            self.assertIsNotNone(expected_sig)
            db_p = self.root / "state.sqlite"
            conn = sqlite3.connect(str(db_p))
            conn.execute("CREATE TABLE signature (value TEXT)")
            conn.execute("INSERT INTO signature VALUES (?)", ("0" * 64,))
            conn.commit()
            conn.close()

            rc_sig_bad, rep_sig_bad = _run_verify()
            self.assertEqual(rc_sig_bad, 1)
            self.assertFalse(rep_sig_bad["signature_consistent"])

            conn = sqlite3.connect(str(db_p))
            conn.execute("UPDATE signature SET value = ?", (expected_sig,))
            conn.commit()
            conn.close()
            rc_sig_ok, rep_sig_ok = _run_verify()
            self.assertEqual(rc_sig_ok, 0, rep_sig_ok)
            self.assertTrue(rep_sig_ok["signature_consistent"])
            db_p.unlink()

            # 5) C2 smoke proof / C2 regression / C2 config rejected by BOTH _run_readiness_preflight() and _cmd_verify()
            smoke_root = self.root / "smoke-v1.3-c0"
            passed_path = smoke_root / "passed.json"
            reg_path = smoke_root / "regression.json"
            orig_passed = passed_path.read_text(encoding="utf-8")
            orig_reg = reg_path.read_text(encoding="utf-8")

            sup_preflight = self._make_sup(ready_override=True)
            fake_probe_ok = subprocess.CompletedProcess(
                args=[],
                returncode=0,
                stdout=json.dumps({"fits": True, "avail": 500 * 1024**3, "peak": 200 * 1024**3}) + "\n",
                stderr="",
            )
            orig_sub_run = build_supervisor.subprocess.run
            try:
                build_supervisor.subprocess.run = lambda *a, **kw: fake_probe_ok
                ok_pf, msg_pf, rec_pf = sup_preflight._run_readiness_preflight()
                self.assertTrue(ok_pf, msg_pf)
                self.assertIsNone(msg_pf)
                self.assertFalse(rec_pf)

                # Reject C2 passed.json variants
                for bad_proof in (
                    {**self.proof, "preprocessing_version": "1.2", "component_filtering_strategy": "C2"},
                    {**self.proof, "weights": dict(build_supervisor.EXPECTED_WEIGHT_HASHES)},
                    {**self.proof, "root": str(self.root / "smoke-v1.3")},
                    {**self.proof, "methodology_sha256": "0" * 64},
                ):
                    passed_path.write_text(json.dumps(bad_proof), encoding="utf-8")
                    ok_bad, msg_bad, rec_bad = sup_preflight._run_readiness_preflight()
                    self.assertFalse(ok_bad)
                    self.assertFalse(rec_bad)
                    self.assertTrue(msg_bad)
                    rc_bad, rep_bad = _run_verify()
                    self.assertEqual(rc_bad, 1)
                    self.assertFalse(rep_bad["smoke_valid"])
                passed_path.write_text(orig_passed, encoding="utf-8")

                # Reject C2 regression.json variants
                for bad_reg in (
                    {"run_id": self.proof["run_id"], "matched": 7, "component_filtering_strategy": "C2", "preprocessing_version": "1.2", "zero_dinov2": False},
                    {"run_id": self.proof["run_id"], "matched": 7, "component_filtering_strategy": "C0", "preprocessing_version": "1.3", "zero_dinov2": False},
                ):
                    reg_path.write_text(json.dumps(bad_reg), encoding="utf-8")
                    ok_reg, _, _ = sup_preflight._run_readiness_preflight()
                    self.assertFalse(ok_reg)
                    rc_reg, rep_reg = _run_verify()
                    self.assertEqual(rc_reg, 1)
                    self.assertFalse(rep_reg["smoke_valid"])
                reg_path.write_text(orig_reg, encoding="utf-8")

                # Reject C2 config in both _run_readiness_preflight() and _cmd_verify()
                c2_cfg_path = self.base / "osr_v13_c2.yaml"
                c2_cfg_path.write_text(
                    yaml.safe_dump(
                        {
                            **self.cfg,
                            "preprocessing_version": "1.2",
                            "component_filtering_strategy": "C2",
                            "smoke_dir": "smoke-v1.3",
                        },
                        sort_keys=False,
                    ),
                    encoding="utf-8",
                )
                sup_c2 = self._make_sup(config=c2_cfg_path, ready_override=True)
                ok_c2, msg_c2, rec_c2 = sup_c2._run_readiness_preflight()
                self.assertFalse(ok_c2)
                self.assertFalse(rec_c2)
                self.assertIn("C0 + D_adapt", msg_c2 or "")

                buf_c2 = io.StringIO()
                with contextlib.redirect_stdout(buf_c2):
                    rc_c2 = build_supervisor.main(
                        ["verify", "--config", str(c2_cfg_path), "--root", str(self.root), "--python", sys.executable, "--no-scheduler"]
                    )
                rep_c2 = json.loads(buf_c2.getvalue())
                self.assertEqual(rc_c2, 1)
                self.assertFalse(rep_c2["config_valid"])
                self.assertFalse(rep_c2["smoke_valid"])
            finally:
                build_supervisor.subprocess.run = orig_sub_run
        finally:
            readiness.preflight = orig_preflight
            capacity.estimate_storage = orig_estimate
            build_supervisor.discover_matching_python_processes = orig_discover


if __name__ == "__main__":
    unittest.main()
