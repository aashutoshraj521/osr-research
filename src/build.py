"""Run from repository root. One writer per destination."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from vision import ARCH, DINO, HASH, SAM, Models, expected_hashes, initialize, sha, torch  # Import before pyarrow on Windows.
from storage import source_sha, decode, estimate_storage, ingest, inventory, load_schema, parse, write
from instance import DEFAULT_SCHEMA_PATH, diagnose_instance, extract, review, verify
from reports import MaskRehydrator, audit
from workspace import build_destination, check_config_paths, live_path
from completion import CONSTRUCTION_RECEIPT, publish_construction, provenance_signature
import argparse
from contextlib import contextmanager
import hashlib
import json
import platform
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from importlib import metadata
from pathlib import Path
import yaml

if os.name == "nt":
    import msvcrt
else:
    import fcntl

_LOCK_GUARD = threading.Lock()
_ACTIVE_LOCKS: dict[str, list[object]] = {}
STOP_EXIT_CODE = 75


def _check_stop_requested(root: Path, db: sqlite3.Connection, sig_state: dict[str, bool], phase: str) -> None:
    if sig_state["requested"] or (root / "STOP").exists() or (root / "SUPERVISOR_STOP").exists():
        db.commit()
        print(f"Cooperative stop requested during {phase}; pausing cleanly after checkpoint", flush=True)
        raise SystemExit(STOP_EXIT_CODE)


@contextmanager
def _acquire_writer_lock(lock_path: Path):
    """Acquire a reentrant (same-process) non-blocking OS exclusive lock on writer.lock."""
    resolved = os.path.normcase(str(lock_path.resolve()))
    with _LOCK_GUARD:
        entry = _ACTIVE_LOCKS.get(resolved)
        if entry is not None:
            entry[0] = int(entry[0]) + 1
        else:
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            f = lock_path.open("a+b")
            try:
                if os.name == "nt":
                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                f.close()
                raise PermissionError(f"Another writer holds {lock_path}") from exc
            _ACTIVE_LOCKS[resolved] = [1, f]
    try:
        yield
    finally:
        with _LOCK_GUARD:
            entry = _ACTIVE_LOCKS.get(resolved)
            if entry is not None:
                entry[0] = int(entry[0]) - 1
                if int(entry[0]) <= 0:
                    _ACTIVE_LOCKS.pop(resolved, None)
                    f = entry[1]
                    try:
                        if os.name == "nt":
                            f.seek(0)
                            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
                        else:
                            fcntl.flock(f.fileno(), fcntl.LOCK_UN)
                    finally:
                        f.close()


def git(folder, *args):
    return subprocess.check_output(["git", "-C", str(folder), *args], text=True).strip()


def _ensure_db_schema(db: sqlite3.Connection) -> None:
    db.executescript(
        """
        CREATE TABLE IF NOT EXISTS signature(value text);
        CREATE TABLE IF NOT EXISTS sources(id text primary key, data text);
        CREATE TABLE IF NOT EXISTS instances(id text primary key, sid text, data text, mask_packed blob);
        CREATE INDEX IF NOT EXISTS source_instances ON instances(sid);
        CREATE TABLE IF NOT EXISTS errors(id text, error text);
        """
    )
    cols = {row[1] for row in db.execute("PRAGMA table_info(instances)")}
    if "mask_packed" not in cols:
        db.execute("ALTER TABLE instances ADD COLUMN mask_packed blob")
        db.commit()


def duplicate_index(db):
    # Five disjoint bands guarantee a shared band for any 64-bit pair at distance <=4.
    db.executescript("""
    DROP TABLE IF EXISTS bands;
    CREATE TABLE bands(k integer, id text, dh text, digest text, split text);
    CREATE INDEX lookup ON bands(k);
    CREATE TABLE IF NOT EXISTS pairs(a text,b text,d integer,exact integer,crossing integer);
    DELETE FROM pairs;
    """)
    for sid, blob in db.execute("SELECT id,data FROM sources ORDER BY id"):
        r = json.loads(blob)
        if r["error"]:
            continue
        h = int(r["dhash"], 16)
        keys = [(i << 13) | ((h >> (13 * i)) & 8191) for i in range(5)]
        for other, dh, digest, split in db.execute(
            "SELECT DISTINCT id,dh,digest,split FROM bands WHERE k IN (?,?,?,?,?)", keys
        ):
            d = (h ^ int(dh, 16)).bit_count()
            if d <= 4:
                exact = digest == r["sha"]
                db.execute("INSERT INTO pairs VALUES(?,?,?,?,?)", (sid, other, d, exact, exact and split != r["split"]))
        db.executemany("INSERT INTO bands VALUES(?,?,?,?,?)", [(k, sid, r["dhash"], r["sha"], r["split"]) for k in keys])
    db.execute("DROP TABLE bands")
    db.commit()


def resolve_methodology(cfg: dict) -> tuple[str, str, str, str]:
    schema_version = str(cfg.get("schema_version", "1.3.0"))
    preprocessing_version = str(
        cfg.get("preprocessing_version", "1.3" if schema_version == "1.3.0" else "1.2")
    )
    raw_strategy = cfg.get("component_filtering_strategy")
    if raw_strategy is None:
        filtering_strategy = "C0" if preprocessing_version == "1.3" else "C2"
    else:
        filtering_strategy = str(raw_strategy)
    expansion_strategy = str(cfg.get("boundary_expansion_strategy") or "D_adapt")
    return schema_version, preprocessing_version, filtering_strategy, expansion_strategy


def build_methodology(
    schema_version: str,
    preprocessing_version: str,
    filtering_strategy: str,
    expansion_strategy: str = "D_adapt",
) -> dict:
    if filtering_strategy not in ("C0", "C2"):
        raise ValueError(f"Unsupported component_filtering_strategy: {filtering_strategy!r}")
    if expansion_strategy != "D_adapt":
        raise ValueError(f"Unsupported boundary_expansion_strategy: {expansion_strategy!r}")
    if (filtering_strategy, preprocessing_version) not in (("C0", "1.3"), ("C2", "1.2")):
        raise ValueError(
            f"Incompatible component_filtering_strategy={filtering_strategy!r} "
            f"and preprocessing_version={preprocessing_version!r}"
        )
    return {
        "schema_version": str(schema_version),
        "preprocessing_version": str(preprocessing_version),
        "component_filtering_strategy": filtering_strategy,
        "boundary_expansion_strategy": expansion_strategy,
        "segmentation_model": SAM,
        "segmentation_checkpoint_sha256": HASH[SAM],
        "feature_extractor_architecture": "none" if filtering_strategy == "C0" else ARCH,
        "feature_extractor_checkpoint": "none" if filtering_strategy == "C0" else f"{DINO}:{HASH[DINO]}",
        "similarity_threshold": None if filtering_strategy == "C0" else 0.3,
    }


def methodology_digest(methodology: dict) -> str:
    return hashlib.sha256(
        json.dumps(methodology, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf8")
    ).hexdigest()


def run(cfg, smoke, root, a, b, db, provenance):
    start = time.monotonic()
    root = Path(root)
    a, b = Path(a), Path(b)
    with _acquire_writer_lock(root / "writer.lock"):
        build_destination(cfg, writing=True)
        if args.smoke and (root / "passed.json").exists():
            raise FileExistsError("Smoke dataset already verified. Select a fresh destination.")
        _ensure_db_schema(db)

        if "run_id" not in provenance or not provenance["run_id"]:
            sig_fallback = hashlib.sha256(
                json.dumps({k: v for k, v in provenance.items() if k != "git"}, sort_keys=True).encode("utf8")
            ).hexdigest()
            provenance["run_id"] = f"run_{'smoke' if smoke else 'prod'}_{sig_fallback[:12]}"
        schema_version, preprocessing_version, filtering_strategy, expansion_strategy = resolve_methodology(cfg)
        methodology = build_methodology(schema_version, preprocessing_version, filtering_strategy, expansion_strategy)
        methodology_sha = methodology_digest(methodology)
        provenance.setdefault("schema_version", schema_version)
        provenance.setdefault("preprocessing_version", preprocessing_version)
        provenance.setdefault("parquet_compression", str(cfg.get("parquet_compression", "zstd")))
        provenance.setdefault("component_filtering_strategy", filtering_strategy)
        provenance.setdefault("boundary_expansion_strategy", expansion_strategy)
        provenance.setdefault("feature_extractor_architecture", methodology["feature_extractor_architecture"])
        provenance.setdefault("feature_extractor_checkpoint", methodology["feature_extractor_checkpoint"])
        provenance.setdefault("similarity_threshold", methodology["similarity_threshold"])
        provenance.setdefault("methodology", methodology)
        provenance.setdefault("methodology_sha256", methodology_sha)
        provenance.setdefault("weights", expected_hashes(filtering_strategy))
        run_id = provenance["run_id"]
        source_link_mode = str(cfg.get("source_link_mode", "copy"))

        classes, items = inventory(cfg, smoke)
        print("Inventory", len(items), flush=True)
        sig_state = {"requested": False}
        prev_handlers: dict[int, object] = {}

        def _on_stop_signal(_signum, _frame):
            sig_state["requested"] = True

        if threading.current_thread() is threading.main_thread():
            for sig_name in ("SIGINT", "SIGTERM"):
                sig = getattr(signal, sig_name, None)
                if sig is not None:
                    prev_handlers[sig] = signal.signal(sig, _on_stop_signal)
        try:
            _check_stop_requested(root, db, sig_state, "inventory")
            for folder in (a / "metadata", b / "annotations"):
                write(folder / "class_mapping.json", json.dumps(classes, sort_keys=True).encode("utf8"))
            for i, item in enumerate(items, 1):
                _check_stop_requested(root, db, sig_state, "ingest")
                sid = item[0]
                old = db.execute("SELECT data FROM sources WHERE id=?", (sid,)).fetchone()
                if old:
                    row = json.loads(old[0])
                    if not row["error"]:
                        for path, key, digest in [(item[3], "image", "sha"), (item[4], "xml", "xml_sha")]:
                            if source_sha(path) != row[digest]:
                                raise ValueError(f"Input changed {path}")
                            if not (a / row[key]).exists() or sha(a / row[key]) != row[digest]:
                                write(a / row[key], path.read_bytes())
                    if not smoke and i % 10000 == 0:
                        print("IngestVerify", i, flush=True)
                    continue
                try:
                    row = ingest(item, classes, a, source_link_mode=source_link_mode)
                    db.execute("INSERT INTO sources VALUES(?,?)", (sid, json.dumps(row)))
                except Exception:
                    db.execute("INSERT INTO errors VALUES(?,?)", (sid, traceback.format_exc()))
                    db.commit()
                    raise
                if i % 1000 == 0:
                    db.commit()
                    print("Ingest", i, i / (time.monotonic() - start), "images/s", flush=True)
            db.commit()
            duplicate_index(db)
            _check_stop_requested(root, db, sig_state, "duplicate_index")

            models = None
            processed = reused = 0
            with MaskRehydrator(b / "annotations" / "metadata.parquet", root / "rehydrate_masks.sqlite", ignore_corrupt=True) as rehydrator:
                for i, (sid, blob) in enumerate(db.execute("SELECT id,data FROM sources ORDER BY id"), 1):
                    _check_stop_requested(root, db, sig_state, "extract")
                    row = json.loads(blob)
                    if row["error"]:
                        continue
                    pending = []
                    for box in row["boxes"]:
                        iid = box["instance_id"]
                        old = db.execute("SELECT data, mask_packed FROM instances WHERE id=?", (iid,)).fetchone()
                        if old:
                            try:
                                rec = json.loads(old[0])
                                mask_packed = bytes(old[1]) if old[1] is not None else None
                                if mask_packed is None and int(rec["meta"]["expanded_mask_area_px"]) > 0:
                                    mask_packed = rehydrator.get(iid)
                                verify(b, rec, mask_packed)
                                reused += 1
                                continue
                            except (OSError, ValueError, KeyError, json.JSONDecodeError):
                                db.execute("DELETE FROM instances WHERE id=?", (iid,))
                        pending.append(box)
                    if not pending:
                        if not smoke and i % 10000 == 0:
                            print("ExtractVerify", i, "reused", reused, flush=True)
                        continue
                    if models is None:
                        models = Models(
                            Path(cfg["repo"]).resolve(),
                            Path(cfg["weights"]),
                            filtering_strategy=filtering_strategy,
                        )
                    try:
                        rgb = decode((a / row["image"]).read_bytes())[0]
                        models.encode(rgb)
                    except Exception:
                        db.execute("INSERT INTO errors VALUES(?,?)", (sid, traceback.format_exc()))
                        db.commit()
                        continue
                    for box in pending:
                        iid = box["instance_id"]
                        try:
                            rec, mask_packed = extract(
                                models,
                                b,
                                rgb,
                                row,
                                box,
                                classes,
                                run_id=run_id,
                                schema_version=schema_version,
                                preprocessing_version=preprocessing_version,
                                filtering_strategy=filtering_strategy,
                            )
                            blob_val = sqlite3.Binary(mask_packed) if mask_packed is not None else None
                            db.execute(
                                "INSERT INTO instances(id, sid, data, mask_packed) VALUES(?,?,?,?)",
                                (iid, sid, json.dumps(rec, allow_nan=False), blob_val),
                            )
                            processed += 1
                        except Exception:
                            traceback.print_exc()
                            db.execute("INSERT INTO errors VALUES(?,?)", (iid, traceback.format_exc()))
                        db.commit()
                    if smoke or i % 100 == 0:
                        print(i, sid, processed, "new", reused, "reused", processed / (time.monotonic() - start), "objects/s", flush=True)
                    _check_stop_requested(root, db, sig_state, "extract")

                _check_stop_requested(root, db, sig_state, "review")
                near, quarantine = set(), set()
                for x, y, _d, _exact, cross in db.execute("SELECT a,b,d,exact,crossing FROM pairs"):
                    near.update((x, y))
                    if cross:
                        quarantine.update((x, y))
                for sid, blob in db.execute("SELECT id,data FROM sources ORDER BY id"):
                    row = json.loads(blob)
                    if row["error"]:
                        continue
                    source_rows = []
                    for box in row["boxes"]:
                        iid = box["instance_id"]
                        res = db.execute("SELECT data, mask_packed FROM instances WHERE id=?", (iid,)).fetchone()
                        if res is None:
                            continue
                        rec = json.loads(res[0])
                        mask_packed = bytes(res[1]) if res[1] is not None else None
                        if mask_packed is None and int(rec["meta"]["expanded_mask_area_px"]) > 0:
                            mask_packed = rehydrator.get(iid)
                        if int(rec["meta"]["expanded_mask_area_px"]) > 0 and mask_packed is None:
                            continue
                        source_rows.append((rec, mask_packed))
                    if source_rows:
                        review(source_rows, sid in near, sid in quarantine)
                        for rec, _ in source_rows:
                            db.execute(
                                "UPDATE instances SET data=? WHERE id=?",
                                (json.dumps(rec, allow_nan=False), rec["meta"]["instance_id"]),
                            )
                db.commit()

            _check_stop_requested(root, db, sig_state, "audit")
            print("Inferred", processed, "reused", reused, flush=True)
            audit(a, b, db, classes, provenance, start, len(items), cfg=cfg)
        finally:
            for sig, prev in prev_handlers.items():
                signal.signal(sig, prev)


def _run_diagnose_instance(cfg, args) -> None:
    if cfg["reproducibility"]["master_seed"] != 42:
        raise ValueError("Master seed")
    initialize()
    schema_version, preprocessing_version, filtering_strategy, expansion_strategy = resolve_methodology(cfg)
    build_methodology(schema_version, preprocessing_version, filtering_strategy, expansion_strategy)

    repo = Path(cfg["repo"]).resolve()
    revision = git(repo, "rev-parse", "HEAD")
    if revision != "e696978d60352dc9a26b12631cd91781502c6546" or git(repo, "status", "--porcelain", "-uno"):
        raise ValueError("HQ source mismatch")
    for name, digest in expected_hashes(filtering_strategy).items():
        if sha(Path(cfg["weights"]) / name) != digest:
            raise ValueError(name)

    default_smoke = (
        "smoke-v1.3-c0"
        if (schema_version == "1.3.0" and filtering_strategy == "C0")
        else ("smoke-v1.3" if schema_version == "1.3.0" else "smoke-v1.2")
    )
    if args.dataset_root is not None:
        ds_root = live_path(args.dataset_root)
    elif args.smoke:
        ds_root = (Path(cfg["destination"]).resolve() / str(cfg.get("smoke_dir", default_smoke))).resolve()
    else:
        raise ValueError("--diagnose-instance requires --dataset-root <DIR> or --smoke")

    if (ds_root / "ImageNet-BBox").is_dir():
        bbox_dir = (ds_root / "ImageNet-BBox").resolve()
        fg_dir = (ds_root / "ImageNet-Instance-Foreground").resolve()
        state_db_path = ds_root / "state.sqlite"
    elif ds_root.name == "ImageNet-BBox" and ds_root.is_dir():
        bbox_dir = ds_root
        fg_dir = (ds_root.parent / "ImageNet-Instance-Foreground").resolve()
        state_db_path = ds_root.parent / "state.sqlite"
    else:
        raise FileNotFoundError(f"Could not locate ImageNet-BBox under {ds_root}")

    out_dir = (
        args.diagnose_out.resolve()
        if args.diagnose_out is not None
        else Path(tempfile.mkdtemp(prefix="osr_diag_")).resolve()
    )
    if (
        out_dir.is_relative_to(bbox_dir)
        or out_dir.is_relative_to(fg_dir)
        or any(part in ("ImageNet-BBox", "ImageNet-Instance-Foreground") for part in out_dir.parts)
    ):
        raise ValueError(f"Refusing to write diagnostic outputs inside dataset directory: {out_dir}")

    instance_id = args.diagnose_instance
    if "__box_" not in instance_id:
        raise ValueError(f"Invalid instance_id: {instance_id!r}")
    sid = instance_id.rsplit("__box_", 1)[0]

    mapping_candidates = [
        bbox_dir / "metadata" / "class_mapping.json",
        fg_dir / "annotations" / "class_mapping.json",
    ]
    classes = None
    for mp in mapping_candidates:
        if mp.is_file():
            classes = json.loads(mp.read_text(encoding="utf8"))
            break
    if classes is None:
        classes, _ = inventory(cfg, args.smoke)

    source_row = None
    rgb = None
    if state_db_path.is_file():
        conn = sqlite3.connect(state_db_path)
        try:
            row = conn.execute("SELECT data FROM sources WHERE id=?", (sid,)).fetchone()
        finally:
            conn.close()
        if row is not None:
            source_row = json.loads(row[0])
            if source_row.get("error"):
                raise ValueError(f"Source {sid} has recorded error: {source_row['error']}")
            for key, digest in (("image", "sha"), ("xml", "xml_sha")):
                if sha(bbox_dir / source_row[key]) != source_row[digest]:
                    raise ValueError("Changed diagnostic source")
            rgb = decode((bbox_dir / source_row["image"]).read_bytes())[0]

    if source_row is None:
        xml_matches = [
            bbox_dir / "annotations" / sp / f"{sid}.xml"
            for sp in ("train", "validation")
            if (bbox_dir / "annotations" / sp / f"{sid}.xml").is_file()
        ]
        if not xml_matches:
            raise FileNotFoundError(f"XML annotation not found for {sid} in {bbox_dir / 'annotations'}")
        xml_path = xml_matches[0]
        split = xml_path.parent.name
        img_matches = list((bbox_dir / "images" / split).rglob(f"{sid}.JPEG"))
        if not img_matches:
            raise FileNotFoundError(f"Source JPEG not found for {sid} in {bbox_dir / 'images' / split}")
        img_path = img_matches[0]
        wnid = img_path.parent.name
        rgb, size, orientation, warning = decode(img_path.read_bytes())
        boxes, _ = parse(xml_path.read_bytes(), sid, wnid, size, orientation)
        source_row = {
            "source_image_id": sid,
            "split": split,
            "wnid": wnid,
            "boxes": boxes,
            "warning": warning,
        }

    matches = [b for b in source_row["boxes"] if b["instance_id"] == instance_id]
    if not matches:
        raise KeyError(f"Box {instance_id!r} not found in source {sid!r}")
    box = matches[0]

    models = Models(repo, Path(cfg["weights"]), filtering_strategy=filtering_strategy)
    models.encode(rgb)
    inst_dir = diagnose_instance(
        models,
        rgb,
        source_row,
        box,
        classes,
        out_dir,
        run_id="diagnostic",
        schema_version=schema_version,
        preprocessing_version=preprocessing_version,
        filtering_strategy=filtering_strategy,
    )
    print(inst_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/production.yaml"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--estimate-storage", action="store_true")
    parser.add_argument("--inventory", type=Path, default=None)
    parser.add_argument("--estimate-out", type=Path, default=None)
    parser.add_argument("--diagnose-instance", type=str, default=None)
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--diagnose-out", type=Path, default=None)
    args = parser.parse_args()

    args.config = live_path(args.config)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf8"))
    check_config_paths(cfg)
    if not args.diagnose_instance or args.dataset_root is None:
        build_destination(cfg, writing=not args.estimate_storage and not args.diagnose_instance)
    if args.diagnose_out:
        args.diagnose_out = live_path(args.diagnose_out)
    if args.estimate_out:
        args.estimate_out = live_path(args.estimate_out)
    if args.inventory:
        args.inventory = live_path(args.inventory)

    schema_version = str(cfg["schema_version"])
    preprocessing_version = str(cfg["preprocessing_version"])
    parquet_compression = str(cfg["parquet_compression"])
    smoke_dir_name = str(cfg["smoke_dir"])
    source_link_mode = str(cfg["source_link_mode"])
    filtering_strategy = str(
        cfg.get("component_filtering_strategy")
        or ("C0" if preprocessing_version == "1.3" else "C2")
    )
    expansion_strategy = str(cfg.get("boundary_expansion_strategy") or "D_adapt")
    active_tuple = (
        schema_version,
        preprocessing_version,
        parquet_compression,
        smoke_dir_name,
        source_link_mode,
        filtering_strategy,
        expansion_strategy,
    )
    if active_tuple not in {
        ("1.3.0", "1.3", "zstd", "smoke-v1.3-c0", "copy", "C0", "D_adapt"),
        ("1.3.0", "1.2", "zstd", "smoke-v1.3", "copy", "C2", "D_adapt"),
        ("1.2.0", "1.2", "zstd", "smoke-v1.2", "copy", "C2", "D_adapt"),
    }:
        raise ValueError(f"Unsupported storage configuration: {active_tuple!r}")
    if not args.smoke and not args.estimate_storage and not args.diagnose_instance:
        if active_tuple != ("1.3.0", "1.3", "zstd", "smoke-v1.3-c0", "copy", "C0", "D_adapt"):
            raise ValueError(
                "Production runs require C0 + D_adapt ('1.3.0', '1.3', 'zstd', 'smoke-v1.3-c0', 'copy', 'C0', 'D_adapt'); "
                f"got {active_tuple!r}"
            )
    schema_path = Path(cfg["schema_path"])
    if not schema_path.is_absolute():
        schema_path = Path(__file__).resolve().parents[1] / schema_path
    if schema_version == "1.3.0" and sha(schema_path) != sha(DEFAULT_SCHEMA_PATH):
        raise ValueError("Invalid schema path")
    load_schema(schema_path, schema_version=schema_version)

    if args.estimate_storage:
        inv_path = args.inventory
        if inv_path is None:
            inv_raw = cfg.get("candidate_inventory") or cfg.get("verified_inventory")
            inv_path = Path(inv_raw) if inv_raw else None
        counts = json.loads(Path(inv_path).read_text(encoding="utf8")) if inv_path is not None else None
        est = estimate_storage(cfg, smoke=bool(args.smoke), annotation_counts=counts)
        payload = json.dumps(est, indent=2)
        print(payload)
        if args.estimate_out is not None:
            write(args.estimate_out, (payload + "\n").encode("utf8"))
        return

    if args.diagnose_instance:
        _run_diagnose_instance(cfg, args)
        return

    if cfg["reproducibility"]["master_seed"] != 42:
        raise ValueError("Master seed")
    if not args.smoke:
        from readiness import preflight
        verified = preflight(cfg)
    initialize()
    base = build_destination(cfg)
    if base.is_relative_to(Path.cwd()) or any(
        base.is_relative_to(Path(cfg[k]).resolve())
        for k in ("train_images", "validation_images", "train_xml", "validation_xml", "weights", "repo")
    ):
        raise ValueError("Unsafe destination")
    smoke_root = base / smoke_dir_name
    root = smoke_root if args.smoke else base
    a, b = root / "ImageNet-BBox", root / "ImageNet-Instance-Foreground"
    repo = Path(cfg["repo"]).resolve()
    revision = git(repo, "rev-parse", "HEAD")
    if revision != "e696978d60352dc9a26b12631cd91781502c6546" or git(repo, "status", "--porcelain", "-uno"):
        raise ValueError("HQ source mismatch")
    active_weights = expected_hashes(filtering_strategy)
    for name, digest in active_weights.items():
        if sha(Path(cfg["weights"]) / name) != digest:
            raise ValueError(name)

    methodology = build_methodology(schema_version, preprocessing_version, filtering_strategy, expansion_strategy)
    methodology_sha = methodology_digest(methodology)
    provenance = dict(
        smoke=args.smoke,
        schema_version=schema_version,
        preprocessing_version=preprocessing_version,
        component_filtering_strategy=filtering_strategy,
        boundary_expansion_strategy=expansion_strategy,
        feature_extractor_architecture=methodology["feature_extractor_architecture"],
        feature_extractor_checkpoint=methodology["feature_extractor_checkpoint"],
        similarity_threshold=methodology["similarity_threshold"],
        methodology=methodology,
        methodology_sha256=methodology_sha,
        parquet_compression=parquet_compression,
        inventory_sha256=sha(cfg["verified_inventory"]) if cfg.get("verified_inventory") else None,
        schema_sha256=sha(schema_path),
        config_sha256=sha(args.config),
        git=git(".", "rev-parse", "HEAD"),
        source={str(p): sha(p) for p in sorted(Path("src").glob("*.py"))},
        hq_revision=revision,
        weights=active_weights,
        python=platform.python_version(),
        gpu=torch.cuda.get_device_name(),
        cuda=torch.version.cuda,
        packages={d.name: d.version for d in metadata.distributions() if d.name},
        master_seed=42,
        rng="Python MT19937, NumPy MT19937, torch CPU MT19937 / CUDA Philox",
        derived_seeds=[],
        seed_v1="SHA256 compact UTF8 JSON [42,operation,source,instance,run,epoch,stream], first 32 bits unsigned big endian",
        determinism="cuDNN deterministic, benchmark off, warn_only; see runtime log for kernel warnings",
        decoder="Pillow EXIF transpose RGB",
        peer_gt="unavailable",
        root=str(root),
    )
    signature = provenance_signature(provenance)
    provenance["run_id"] = f"run_{'smoke' if args.smoke else 'prod'}_{signature[:12]}"

    root.mkdir(parents=True, exist_ok=True)
    with _acquire_writer_lock(root / "writer.lock"):
        build_destination(cfg, writing=True)
        if args.smoke and (root / "passed.json").exists():
            raise FileExistsError("Smoke dataset already verified. Select a fresh destination.")
        if not args.smoke:
            proof_path = smoke_root / "passed.json"
            if not proof_path.is_file():
                raise FileNotFoundError(f"Smoke verification required before production: missing {proof_path}")
            proof = json.loads(proof_path.read_text(encoding="utf8"))
            if any(
                proof.get(k) != provenance.get(k)
                for k in (
                    "source",
                    "schema_sha256",
                    "config_sha256",
                    "weights",
                    "packages",
                    "hq_revision",
                    "preprocessing_version",
                    "component_filtering_strategy",
                    "boundary_expansion_strategy",
                    "methodology_sha256",
                )
            ):
                raise ValueError("Repeat smoke with current configuration")
            regression_path = smoke_root / "regression.json"
            if not regression_path.is_file():
                raise FileNotFoundError(f"Smoke regression required before production: missing {regression_path}")
            regression = json.loads(regression_path.read_text(encoding="utf8"))
            if (
                regression.get("matched") != 7
                or regression.get("component_filtering_strategy") != "C0"
                or regression.get("preprocessing_version") != "1.3"
                or regression.get("run_id") != proof.get("run_id")
            ):
                raise ValueError("Smoke regression required")
            for key in ("train_archive","validation_archive","train_xml","validation_xml"):
                if sha(cfg[key]) != verified["sha256"][key]:
                    raise ValueError(f"Input mismatch: {key}")
            for name in ("meta.mat","ILSVRC2012_validation_ground_truth.txt"):
                if sha(Path(cfg["devkit"])/name) != verified["sha256"][name]:
                    raise ValueError("Devkit mismatch")
            est = estimate_storage(cfg, smoke=False, destination=root, annotation_counts=verified)
            print(json.dumps(est, indent=2))
            if not (root / "state.sqlite").exists() and not est["fits_on_destination"]:
                raise OSError(
                    f"Insufficient projected space at {root}: "
                    f"peak_simultaneous_disk_bytes={est['peak_simultaneous_disk_bytes']} > "
                    f"available_disk_bytes={est['available_disk_bytes']}"
                )
        if not (root / "state.sqlite").exists() and (a.exists() or b.exists()):
            raise FileExistsError("Unmanaged dataset at destination")
        db = sqlite3.connect(root / "state.sqlite")
        try:
            _ensure_db_schema(db)
            if not db.execute("SELECT * FROM signature").fetchone():
                db.execute("INSERT INTO signature VALUES(?)", (signature,))
                db.commit()
            if db.execute("SELECT value FROM signature").fetchone()[0] != signature:
                raise ValueError("Run signature changed; use a fresh destination")
            if args.smoke:
                (root / "passed.json").unlink(missing_ok=True)
            else:
                (root / CONSTRUCTION_RECEIPT).unlink(missing_ok=True)
            write(b / "config.yaml", args.config.read_bytes())
            run(cfg, args.smoke, root, a, b, db, provenance)
        finally:
            db.close()
        if not args.smoke:
            publish_construction(root, signature, expected_counts=(573036, 672578))


if __name__ == "__main__":
    main()
