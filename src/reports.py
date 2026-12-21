"""Streaming materialization, v1.2/v1.3 verification, compact Parquet emission, and compaction."""
from instance import DEFAULT_SCHEMA_PATH, TABLES, META, review, verify  # Imports vision/torch before pyarrow
from vision import ARCH, DINO, HASH, SAM, crop, expected_hashes
from storage import (
    atomic,
    decode,
    estimate_storage,
    load_instance_rgb_and_mask,
    load_schema,
    np,
    png,
    reconstruct_native_mask,
    sha,
    unpack_mask,
    write,
)
from PIL import Image, ImageDraw
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
import csv
import gc
import hashlib
import io
import json
import shutil
import sqlite3
import time

import pyarrow as pa
import pyarrow.parquet as pq


def _stream_parquet_masks_to_sqlite(parquet_path: Path, conn: sqlite3.Connection) -> None:
    pf = pq.ParquetFile(parquet_path)
    try:
        for rg_idx in range(pf.metadata.num_row_groups):
            batch = pf.read_row_group(rg_idx, columns=["instance_id", "mask_packed"])
            ids = batch.column("instance_id").to_pylist()
            masks = batch.column("mask_packed").to_pylist()
            rows = [(iid, sqlite3.Binary(m)) for iid, m in zip(ids, masks) if m is not None]
            if rows:
                conn.executemany("INSERT OR REPLACE INTO masks VALUES(?, ?)", rows)
        conn.commit()
    finally:
        if hasattr(pf, "close"):
            pf.close()
        del pf
        gc.collect()


class MaskRehydrator:
    """Bounded-RAM, Windows-lock-safe Parquet mask re-hydration via transient indexed SQLite."""

    def __init__(self, parquet_path: Path, sqlite_path: Path, *, ignore_corrupt: bool = False):
        self.parquet_path = Path(parquet_path)
        self.sqlite_path = Path(sqlite_path)
        self.ignore_corrupt = ignore_corrupt
        self._conn: sqlite3.Connection | None = None
        self._built = False

    def prepare(self) -> None:
        if self._built:
            return
        self._built = True
        if not self.parquet_path.is_file():
            return
        self.sqlite_path.unlink(missing_ok=True)
        conn = sqlite3.connect(self.sqlite_path)
        try:
            conn.execute("PRAGMA journal_mode=OFF")
            conn.execute("PRAGMA synchronous=OFF")
            conn.execute("CREATE TABLE masks(id TEXT PRIMARY KEY, mask_packed BLOB)")
            _stream_parquet_masks_to_sqlite(self.parquet_path, conn)
        except Exception as exc:
            conn.close()
            self.sqlite_path.unlink(missing_ok=True)
            if self.ignore_corrupt and isinstance(exc, (OSError, ValueError, KeyError, pa.ArrowInvalid)):
                return
            raise
        self._conn = conn

    def get(self, instance_id: str) -> bytes | None:
        if not self._built:
            self.prepare()
        if self._conn is None:
            return None
        row = self._conn.execute("SELECT mask_packed FROM masks WHERE id = ?", (instance_id,)).fetchone()
        return bytes(row[0]) if row is not None and row[0] is not None else None

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None
        self.sqlite_path.unlink(missing_ok=True)

    def __enter__(self) -> "MaskRehydrator":
        return self

    def __exit__(self, *args) -> None:
        self.close()


def check_pixels(root, rgb, rec, mask_packed=None):
    m = rec["meta"]
    if mask_packed is None:
        if int(m["expanded_mask_area_px"]) != 0 or m.get("final_image_path") is not None:
            raise ValueError(f"Missing mask_packed for non-empty instance {m['instance_id']}")
        return

    im, stored_mask = load_instance_rgb_and_mask(root, {**m, "mask_packed": mask_packed}, verify_hashes=True)
    native_e = reconstruct_native_mask(
        stored_mask,
        int(m["orig_height"]),
        int(m["orig_width"]),
        int(m["crop_y0"]),
        int(m["crop_x0"]),
        int(m["crop_h"]),
        int(m["crop_w"]),
        m.get("pad_top"),
        m.get("pad_left"),
    )
    if not np.array_equal(im[stored_mask], rgb[native_e]):
        raise ValueError(f"Foreground RGB mismatch for {m['instance_id']}")
    if rgb.shape[:2] != native_e.shape or crop(rgb, native_e)[0] != m["crop_bbox_xyxy"]:
        raise ValueError("Native dimensions or tight bounds mismatch")
    if im[~stored_mask].any():
        raise ValueError(f"Non-zero background RGB pixels for {m['instance_id']}")

    cx0, cy0 = int(m["crop_x0"]), int(m["crop_y0"])
    cw, ch = int(m["crop_w"]), int(m["crop_h"])
    sv = str(m.get("schema_version", "1.2.0"))
    is_native_rect = (sv == "1.3.0") or (m.get("storage_layout") == "native_tight_rect_v1") or (m.get("canvas_size") is None)
    if is_native_rect:
        if sv == "1.3.0" and m.get("storage_layout") != "native_tight_rect_v1":
            raise ValueError(f"Invalid storage_layout for {m['instance_id']}: {m.get('storage_layout')!r}")
        if any(m.get(k) is not None for k in ("canvas_size", "pad_top", "pad_bottom", "pad_left", "pad_right", "dx", "dy")):
            raise ValueError(f"Unexpected non-null square fields for {m['instance_id']}")
        if (
            im.shape != (ch, cw, 3)
            or stored_mask.shape != (ch, cw)
            or not (stored_mask[0, :].any() and stored_mask[-1, :].any() and stored_mask[:, 0].any() and stored_mask[:, -1].any())
            or (m.get("stored_height") is not None and int(m["stored_height"]) != ch)
            or (m.get("stored_width") is not None and int(m["stored_width"]) != cw)
            or int(native_e.sum()) != int(m["expanded_mask_area_px"])
            or int(m["background_pixel_count"]) != ch * cw - int(m["foreground_pixel_count"])
            or list(m["crop_bbox_xyxy"]) != [cx0, cy0, cx0 + cw, cy0 + ch]
        ):
            raise ValueError(f"Invalid native rectangular geometry for {m['instance_id']}")
    else:
        s = int(m["canvas_size"])
        t, bot, l, r = int(m["pad_top"]), int(m["pad_bottom"]), int(m["pad_left"]), int(m["pad_right"])
        if (
            im.shape != (s, s, 3)
            or stored_mask.shape != (s, s)
            or max(ch, cw) != s
            or t + ch + bot != s
            or l + cw + r != s
            or not (0 <= bot - t <= 1)
            or not (0 <= r - l <= 1)
            or int(native_e.sum()) != int(m["expanded_mask_area_px"])
            or list(m["crop_bbox_xyxy"]) != [cx0, cy0, cx0 + cw, cy0 + ch]
            or int(m["dx"]) != l - cx0
            or int(m["dy"]) != t - cy0
        ):
            raise ValueError(f"Invalid crop/padding geometry for {m['instance_id']}")


def audit(a, b, db, classes, prov, start, total, cfg=None):
    a, b = Path(a), Path(b)
    rep = b / "reports"
    qc = b / "quality_control"
    ann = b / "annotations"
    compression = (cfg.get("parquet_compression") if cfg else None) or prov.get("parquet_compression", "zstd")
    schema_version = str((cfg.get("schema_version") if cfg else None) or prov.get("schema_version", "1.3.0"))
    if schema_version not in ("1.2.0", "1.3.0") or compression != "zstd":
        raise ValueError("Schema or codec mismatch")

    preprocessing_version = str(
        (cfg.get("preprocessing_version") if cfg else None)
        or prov.get("preprocessing_version", "1.3" if schema_version == "1.3.0" else "1.2")
    )
    raw_strategy = (cfg.get("component_filtering_strategy") if cfg else None) or prov.get("component_filtering_strategy")
    if raw_strategy is None:
        filtering_strategy = "C0" if preprocessing_version == "1.3" else "C2"
    else:
        filtering_strategy = str(raw_strategy)
    if filtering_strategy not in ("C0", "C2"):
        raise ValueError(f"Unsupported component_filtering_strategy: {filtering_strategy!r}")
    expansion_strategy = str(
        (cfg.get("boundary_expansion_strategy") if cfg else None)
        or prov.get("boundary_expansion_strategy", "D_adapt")
    )
    prov.setdefault("schema_version", schema_version)
    prov.setdefault("preprocessing_version", preprocessing_version)
    prov.setdefault("parquet_compression", compression)
    prov.setdefault("component_filtering_strategy", filtering_strategy)
    prov.setdefault("boundary_expansion_strategy", expansion_strategy)
    prov.setdefault("feature_extractor_architecture", "none" if filtering_strategy == "C0" else ARCH)
    prov.setdefault(
        "feature_extractor_checkpoint",
        "none" if filtering_strategy == "C0" else f"{DINO}:{HASH[DINO]}",
    )
    prov.setdefault("similarity_threshold", None if filtering_strategy == "C0" else 0.3)
    default_methodology = {
        "schema_version": schema_version,
        "preprocessing_version": preprocessing_version,
        "component_filtering_strategy": filtering_strategy,
        "boundary_expansion_strategy": expansion_strategy,
        "segmentation_model": SAM,
        "segmentation_checkpoint_sha256": HASH[SAM],
        "feature_extractor_architecture": prov["feature_extractor_architecture"],
        "feature_extractor_checkpoint": prov["feature_extractor_checkpoint"],
        "similarity_threshold": prov["similarity_threshold"],
    }
    prov.setdefault("methodology", default_methodology)
    prov.setdefault(
        "methodology_sha256",
        hashlib.sha256(
            json.dumps(prov["methodology"], sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf8")
        ).hexdigest(),
    )
    prov.setdefault("weights", expected_hashes(filtering_strategy))

    schema_src = Path(cfg["schema_path"]) if (cfg and cfg.get("schema_path")) else DEFAULT_SCHEMA_PATH
    if not schema_src.is_absolute():
        schema_src = Path(__file__).resolve().parents[1] / schema_src
    if schema_version == "1.3.0" and sha(schema_src) != sha(DEFAULT_SCHEMA_PATH):
        raise ValueError("Schema or codec mismatch")
    tables_for_run, schema_spec = load_schema(schema_src, schema_version=schema_version)
    meta_schema = tables_for_run["metadata"]

    contracts = {ann / "metadata.parquet": meta_schema,
                 a / "metadata/source_manifest.parquet": tables_for_run["bbox_source_manifest"],
                 a / "metadata/bounding_box_manifest.parquet": tables_for_run["bbox_bounding_box_manifest"]}
    counts = Counter()
    dist = defaultdict(Counter)
    near, quarantine = set(), set()
    sheet = Image.new("RGB", (800, 160 * 8), "#202020")
    shown = 0

    with MaskRehydrator(ann / "metadata.parquet", b.parent / "rehydrate_masks.sqlite", ignore_corrupt=False) as rehydrator:
        needs_rehydrate = any(
            int(json.loads(blob)["meta"]["expanded_mask_area_px"]) > 0
            for (blob,) in db.execute("SELECT data FROM instances WHERE mask_packed IS NULL")
        )
        if needs_rehydrate:
            # Stream existing metadata.parquet and close ParquetFile BEFORE opening any ParquetWriter.
            rehydrator.prepare()

        with ExitStack() as stack:
            def table(path, header):
                stream = stack.enter_context(atomic(path))
                text = io.TextIOWrapper(stream, encoding="utf8", newline="")
                stack.callback(text.detach)
                out = csv.writer(text)
                out.writerow(header.split())
                return out.writerow

            buffers, writers = {}, {}

            def emit(path, row=None, schema=None):
                buf = buffers.setdefault(path, [])
                if row is not None:
                    buf.append(row)
                    if len(buf) < 2048:
                        return
                if not buf and path in writers:
                    return
                if path in writers:
                    schema = writers[path].schema
                schema = contracts[path]
                data = pa.Table.from_pylist(buf, schema=schema)
                if any(data.column(field.name).null_count for field in schema if not field.nullable):
                    raise ValueError(f"Null in required column of {path}")
                if schema is meta_schema:
                    data.validate(full=True)
                if path not in writers:
                    comp = compression
                    writers[path] = stack.enter_context(
                        pq.ParquetWriter(stack.enter_context(atomic(path)), data.schema, compression=comp)
                    )
                writers[path].write_table(data)
                buf.clear()

            pair = table(qc / "source_pairs.csv", "first second distance exact quarantine")
            for x, y, d, exact, cross in db.execute("SELECT * FROM pairs"):
                near.update((x, y))
                if cross:
                    quarantine.update((x, y))
                pair([x, y, d, exact, cross])
                counts["exact_pairs" if exact else "near_pairs"] += 1

            excluded = table(rep / "EXCLUDED_IMAGES.csv", "id reason")
            rejected = table(a / "quality_control/rejected_annotations.csv", "id ordinal reason")
            failed = table(rep / "FAILED_INSTANCES.csv", "id reason")
            flagged = table(qc / "flagged_instances.csv", "id flags")
            errors = table(qc / "error_history.csv", "id traceback")
            for line in db.execute("SELECT * FROM errors"):
                errors(line)
            candidates = table(qc / "duplicate_candidates.csv", "first second iou containment mask_iou decision")
            components = table(
                b / "components/metadata/components.csv",
                "instance id label area inside box centroid peer distance score keep reason",
            )
            removed = table(qc / "rejected_components.csv", "instance component reason")
            changes = table(qc / "topology.csv", "instance before_components before_holes after_components after_holes")
            splits = {s: table(b / f"splits/{s}.csv", "instance_id wnid image") for s in ("train", "validation")}
            sources = table(ann / "source_manifest.csv", "source_image_id split wnid sha256 dhash")
            stats = table(
                rep / "INSTANCE_DATASET_STATISTICS.csv",
                "id split wnid radius width height canvas top bottom left right occupancy disposition",
            )
            centre_tbl = table(rep / "CENTRING_VERIFICATION.csv", "id size pixels exact_alignment")
            rect_tbl = table(
                rep / "RECTANGULAR_CROP_VERIFICATION.csv",
                "id crop_w crop_h stored_width stored_height pixels tight_bounds_exact",
            )
            source_stats = table(
                rep / "SOURCE_DATASET_STATISTICS.csv",
                "id split wnid valid_boxes invalid_or_mismatch exclusion",
            )
            class_stats = table(rep / "CLASS_DISTRIBUTION.csv", "wnid split eligible valid_boxes extracted active")
            summary = table(rep / "QUALITY_CONTROL_SUMMARY.csv", "metric count")

            for sid, blob in db.execute("SELECT id, data FROM sources ORDER BY id"):
                r = json.loads(blob)
                w, split = r["wnid"], r["split"]
                c = dist[w, split]
                counts["inventoried"] += 1
                source_stats([sid, split, w, len(r["boxes"]), len(r["issues"]), r["error"]])
                for ordinal, reason in r["issues"]:
                    rejected([sid, ordinal, reason])
                    counts["mismatch" if reason == "TARGET_MISMATCH" else "invalid_boxes"] += 1
                if r["error"]:
                    excluded([sid, r["error"]])
                    counts["excluded"] += 1
                    continue
                for k, key in [("image", "sha"), ("xml", "xml_sha")]:
                    if sha(a / r[k]) != r[key]:
                        raise ValueError(sid)
                counts["eligible"] += 1
                c["eligible"] += 1
                sources([sid, split, w, r["sha"], r["dhash"]])
                emit(a / "metadata/source_manifest.parquet", {k: v for k, v in r.items() if k not in ("boxes", "issues")})
                rgb = decode((a / r["image"]).read_bytes())[0]

                rows: list[tuple[dict, bytes | None]] = []
                for box in r["boxes"]:
                    counts["valid_boxes"] += 1
                    c["valid"] += 1
                    emit(a / "metadata/bounding_box_manifest.parquet", dict(box, split=split))
                    result = db.execute("SELECT data, mask_packed FROM instances WHERE id=?", (box["instance_id"],)).fetchone()
                    if result is None:
                        failed([box["instance_id"], "missing result; see error_history"])
                        counts["failed"] += 1
                        continue
                    rec = json.loads(result[0])
                    mask_packed = bytes(result[1]) if result[1] is not None else None
                    m = rec["meta"]
                    if int(m["expanded_mask_area_px"]) > 0 and mask_packed is None:
                        mask_packed = rehydrator.get(box["instance_id"])
                        if mask_packed is None:
                            raise ValueError(
                                f"Cannot re-hydrate mask_packed for non-empty instance {box['instance_id']} "
                                f"from SQLite or {ann / 'metadata.parquet'}"
                            )
                    verify(b, rec, mask_packed)
                    check_pixels(b, rgb, rec, mask_packed)
                    if (m["instance_id"], m["wnid"], m["source_split"], m["source_image_id"]) != (
                        box["instance_id"],
                        w,
                        split,
                        sid,
                    ):
                        raise ValueError("Identity mismatch")
                    if (m["source_image_sha256"], m["source_xml_sha256"], m["xml_ordinal"],
                        m["bbox_image_path"], m["bbox_annotation_path"], m["corrected_bbox_xyxy"]) != (
                        r["sha"], r["xml_sha"], box["ordinal"], r["image"], r["xml"], box["xy"]):
                        raise ValueError("Source provenance mismatch")
                    rows.append((rec, mask_packed))

                for line in review(rows, sid in near, sid in quarantine):
                    candidates(line)
                    counts[line[-1] + "_pairs"] += 1

                for rec, mask_packed in rows:
                    m = rec["meta"]
                    iid = m["instance_id"]
                    emit(ann / "metadata.parquet", {**m, "mask_packed": mask_packed}, meta_schema)
                    changes([iid, *rec["before"], *rec["after"]])
                    for part in rec["parts"]:
                        components([iid, *part.values()])
                        if not part["keep"]:
                            removed([iid, part["id"], part["reason"]])
                    if m["qc_flags"]:
                        flagged([iid, m["qc_flags"]])
                        counts.update(m["qc_flags"])
                    if int(m["expanded_mask_area_px"]) == 0:
                        failed([iid, "EMPTY_MASK"])
                        counts["empty"] += 1
                        continue
                    c["extracted"] += 1
                    counts["extracted"] += 1
                    counts[m["disposition"]] += 1
                    counts["radius_" + str(m["boundary_expansion_radius_px"])] += 1
                    if schema_version == "1.3.0" or m.get("storage_layout") == "native_tight_rect_v1":
                        occupancy = m["foreground_pixel_count"] / (m["crop_h"] * m["crop_w"])
                        stats(
                            [
                                iid,
                                split,
                                w,
                                m["boundary_expansion_radius_px"],
                                m["crop_w"],
                                m["crop_h"],
                                "",
                                "",
                                "",
                                "",
                                "",
                                occupancy,
                                m["disposition"],
                            ]
                        )
                        centre_tbl([iid, f"{m['crop_h']}x{m['crop_w']}", m["foreground_pixel_count"], True])
                        rect_tbl(
                            [
                                iid,
                                m["crop_w"],
                                m["crop_h"],
                                m["stored_width"],
                                m["stored_height"],
                                m["foreground_pixel_count"],
                                True,
                            ]
                        )
                    else:
                        stats(
                            [
                                iid,
                                split,
                                w,
                                m["boundary_expansion_radius_px"],
                                m["crop_w"],
                                m["crop_h"],
                                m["canvas_size"],
                                m["pad_top"],
                                m["pad_bottom"],
                                m["pad_left"],
                                m["pad_right"],
                                m["foreground_pixel_count"] / (m["canvas_size"] ** 2),
                                m["disposition"],
                            ]
                        )
                        centre_tbl([iid, m["canvas_size"], m["foreground_pixel_count"], True])
                        rect_tbl(
                            [
                                iid,
                                m["crop_w"],
                                m["crop_h"],
                                m["canvas_size"],
                                m["canvas_size"],
                                m["foreground_pixel_count"],
                                True,
                            ]
                        )
                    if m["disposition"] in ("PASS", "FLAGGED_FOR_REVIEW"):
                        splits[split]([iid, w, m["final_image_path"]])
                        counts["active_" + split] += 1
                        c["active"] += 1
                    if shown < 8:
                        original = Image.fromarray(rgb.copy())
                        ImageDraw.Draw(original).rectangle(m["corrected_bbox_xyxy"], outline="orange", width=3)
                        centred_mask = unpack_mask(
                            mask_packed,
                            int(m["mask_height"]),
                            int(m["mask_width"]),
                            expected_sha256=m["mask_packed_sha256"],
                            expected_fg_count=int(m["foreground_pixel_count"]),
                            bit_order=m["mask_bit_order"],
                            encoding_version=m["mask_encoding_version"],
                        )
                        native_e = reconstruct_native_mask(
                            centred_mask,
                            int(m["orig_height"]),
                            int(m["orig_width"]),
                            int(m["crop_y0"]),
                            int(m["crop_x0"]),
                            int(m["crop_h"]),
                            int(m["crop_w"]),
                            m.get("pad_top"),
                            m.get("pad_left"),
                        )
                        mask_im = Image.fromarray(native_e.astype(np.uint8) * 255, mode="L")
                        _, fg_rgba = crop(rgb, native_e)
                        fg_im = Image.fromarray(fg_rgba, mode="RGBA")
                        with Image.open(b / m["final_image_path"]) as final_im:
                            final_im.load()
                            for idx, tile in enumerate((original, mask_im, fg_im, final_im)):
                                tile.thumbnail((195, 155))
                                sheet.paste(tile, (idx * 200, shown * 160), tile if idx == 2 else None)
                        shown += 1

            for w in classes:
                for split in splits:
                    c = dist[w, split]
                    class_stats([w, split, *[c[k] for k in ("eligible", "valid", "extracted", "active")]])
            counts["represented_classes"] = sum(any(dist[w, s]["active"] for s in splits) for w in classes)
            for path in list(buffers):
                emit(path, schema=meta_schema if path.name == "metadata.parquet" else None)
            for k, v in counts.items():
                summary([k, v])

        rehydrator.close()

    if shown:
        png(rep / "contact.png", np.array(sheet.crop((0, 0, 800, shown * 160))))
    raw_schema_obj = json.loads(schema_src.read_text(encoding="utf8"))
    if raw_schema_obj.get("schema_version") == schema_version:
        write(ann / "metadata_schema.json", schema_src.read_bytes())
    else:
        write(ann / "metadata_schema.json", (json.dumps(schema_spec, indent=2) + "\n").encode("utf8"))

    for path, expected in [
        (ann / "metadata.parquet", counts["valid_boxes"] - counts["failed"]),
        (a / "metadata/source_manifest.parquet", counts["eligible"]),
        (a / "metadata/bounding_box_manifest.parquet", counts["valid_boxes"]),
    ]:
        if expected:
            pf_check = pq.ParquetFile(path)
            try:
                if pf_check.metadata.num_rows != expected:
                    raise ValueError(f"Row count mismatch in {path}: {pf_check.metadata.num_rows} != {expected}")
                if not pf_check.schema_arrow.equals(contracts[path]):
                    raise ValueError(f"Schema mismatch in {path}")
                if contracts[path] is meta_schema:
                    for batch in pf_check.iter_batches(batch_size=512):
                        for row in batch.to_pylist():
                            item = db.execute("SELECT data FROM instances WHERE id=?", (row["instance_id"],)).fetchone()
                            original = json.loads(item[0])
                            payload = row.pop("mask_packed")
                            verify(b, original, payload)
                            expected_row = pa.Table.from_pylist([original["meta"]], schema=meta_schema).to_pylist()[0]
                            expected_row.pop("mask_packed")
                            if row != expected_row:
                                raise ValueError("Parquet round trip mismatch")
            finally:
                if hasattr(pf_check, "close"):
                    pf_check.close()
                del pf_check

    ok = (
        counts["inventoried"] == total == counts["eligible"] + counts["excluded"]
        and counts["valid_boxes"] == counts["extracted"] + counts["empty"] + counts["failed"]
        and counts["extracted"]
        == counts["active_train"] + counts["active_validation"] + counts["duplicate"] + counts["quarantine"]
        and counts["valid_boxes"] > 0
        and not counts["failed"]
    )
    mode = "Smoke only" if prov["smoke"] else "Production"
    method_desc = (
        "C0 pass-through (raw HQ-SAM 2 mask retained intact, zero DINOv2) and guarded D_adapt dilation"
        if filtering_strategy == "C0"
        else "C2 and guarded dilation"
    )
    fg_card_text = (
        (
            f"Independent HQ-SAM 2 boxes, {method_desc}. Native tight rectangular uint8 RGB PNGs with "
            "aligned compact bit-packed lossless final masks in metadata.parquet (schema v1.3.0, "
            "storage_layout=native_tight_rect_v1). Use split CSVs for active samples. Flags need review. "
            "No ground-truth mask guarantee."
        )
        if schema_version == "1.3.0"
        else (
            f"Independent HQ-SAM 2 boxes, {method_desc}. Centred uint8 RGB PNGs with compact bit-packed "
            "lossless final masks in metadata.parquet (schema v1.2.0). Use split CSVs for active samples. "
            "Flags need review. No ground-truth mask guarantee."
        )
    )
    for folder in (a, b):
        card = f"# {folder.name} — {mode}\n\nILSVRC2012 CLS-LOC. Preserve official splits and original licensing. Local research only.\n\n"
        card += (
            "Physical copies of eligible JPEG and XML files. No links to source directories."
            if folder == a
            else fg_card_text
        )
        write(folder / "DATASET_CARD.md", card.encode("utf8"))
        write(folder / "README.md", card.encode("utf8"))

    est_cfg = dict(cfg) if cfg is not None else {}
    est_cfg.setdefault("destination", str(b.parent.parent if prov.get("smoke") else b.parent))
    annotation_counts = None
    if not prov.get("smoke", False) and est_cfg.get("verified_inventory"):
        inv_path = Path(est_cfg["verified_inventory"])
        if inv_path.is_file():
            annotation_counts = json.loads(inv_path.read_text(encoding="utf8"))
    storage_est = estimate_storage(
        est_cfg,
        smoke=bool(prov.get("smoke", False)),
        destination=b.parent,
        annotation_counts=annotation_counts,
    )
    write(rep / "STORAGE_ESTIMATE.json", json.dumps(storage_est, indent=2).encode("utf8"))

    dir_a_bytes = sum(p.stat().st_size for p in a.rglob("*") if p.is_file())
    dir_b_bytes = sum(p.stat().st_size for p in b.rglob("*") if p.is_file())
    sqlite_bytes = (b.parent / "state.sqlite").stat().st_size
    size = dir_a_bytes + dir_b_bytes + sqlite_bytes
    itemized_bytes = {
        "dataset_a_bytes": dir_a_bytes,
        "dataset_b_bytes": dir_b_bytes,
        "state_sqlite_bytes": sqlite_bytes,
        "dataset_a_images_bytes": sum(p.stat().st_size for p in (a / "images").rglob("*") if p.is_file())
        if (a / "images").is_dir()
        else 0,
        "dataset_a_annotations_bytes": sum(p.stat().st_size for p in (a / "annotations").rglob("*") if p.is_file())
        if (a / "annotations").is_dir()
        else 0,
        "dataset_b_images_bytes": sum(p.stat().st_size for p in (b / "images").rglob("*") if p.is_file())
        if (b / "images").is_dir()
        else 0,
        "metadata_parquet_bytes": (ann / "metadata.parquet").stat().st_size if (ann / "metadata.parquet").is_file() else 0,
    }
    prov.update(
        schema_version=schema_version,
        preprocessing_version=prov.get("preprocessing_version", preprocessing_version),
        parquet_compression=compression,
        component_filtering_strategy=prov.get("component_filtering_strategy", filtering_strategy),
        boundary_expansion_strategy=prov.get("boundary_expansion_strategy", expansion_strategy),
        seconds=time.monotonic() - start,
        bytes=size,
        bytes_per_source=size / max(1, total),
        itemized_bytes=itemized_bytes,
        counts=dict(counts),
    )
    report = (
        f"# {mode} — {'checks passed' if ok else 'INCOMPLETE'}\n\n"
        f"{b.parent}\n\n{size} bytes at audit, {prov['seconds']:.2f} seconds this invocation. Seed 42.\n\n"
    )
    report += "".join(f"- {k} = {v}\n" for k, v in sorted(counts.items()))
    for file in ("DATASET_GENERATION_REPORT.md", "DATASET_INTEGRITY_REPORT.md"):
        write(rep / file, report.encode("utf8"))
    for name in ("SOURCE_DATASET_STATISTICS.csv", "EXCLUDED_IMAGES.csv", "DATASET_INTEGRITY_REPORT.md"):
        with atomic(a / "reports" / name) as dest, open(rep / name, "rb") as src:
            shutil.copyfileobj(src, dest)
    write(rep / "REPRODUCIBILITY_MANIFEST.json", json.dumps(prov, indent=2).encode("utf8"))
    print(report)
    if not ok or prov["smoke"] and (counts["excluded"] or counts["empty"]):
        raise RuntimeError("Incomplete audit")

    # Post-commit compaction: purge transient packed-mask BLOBs from SQLite strictly after Parquet & reports succeed.
    db.execute("UPDATE instances SET mask_packed = NULL")
    db.commit()
    db.execute("VACUUM")
    if prov["smoke"]:
        write(b.parent / "passed.json", json.dumps(prov).encode("utf8"))
