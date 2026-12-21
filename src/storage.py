"""Source inventory, annotation validation, atomic files, compact masks, and schema loading."""
import copy
import csv
import errno
import hashlib
import io
import json
import os
import re
import tarfile
import warnings
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Collection, Iterable, Mapping
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import Any

from vision import np, sha
from source_geometry import decode, project as project_box
from PIL import Image, ImageOps
from scipy.io import loadmat

MASK_ENCODING_VERSION = "packbits_v1"
MASK_BITORDER = "big"
DEFAULT_SCHEMA_PATH = Path(__file__).resolve().parents[1] / "configs" / "METADATA_SCHEMA.json"

from capacity import estimate_storage

@contextmanager
def atomic(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    try:
        with tmp.open("wb") as f:
            yield f
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write(path, data):
    with atomic(path) as f:
        f.write(data)


def png(path, a):
    a = a.astype(np.uint8, copy=False)
    with atomic(path) as f:
        Image.fromarray(a).save(f, format="PNG")
    with Image.open(path) as im:
        if im.format != "PNG" or not np.array_equal(np.asarray(im), a):
            raise ValueError(f"PNG round trip {path}")


def project(b, size, xml, o):
    return project_box(b, size, xml, o)


def parse(data, sid, wnid, size, orientation):
    root = ET.fromstring(data)
    if Path(root.findtext("filename", sid)).stem != sid:
        raise ValueError("XML_ID_MISMATCH")
    dims = tuple(int(root.findtext("size/" + k, "0")) for k in ("width", "height"))
    if min(dims) <= 0:
        raise ValueError("INVALID_XML_DIMENSIONS")
    boxes, issues = [], []
    for ordinal, obj in enumerate(root.findall("object")):
        try:
            if obj.findtext("name") != wnid:
                raise ValueError("TARGET_MISMATCH")
            raw = [int(obj.findtext("bndbox/" + k, "")) for k in ("xmin", "ymin", "xmax", "ymax")]
            xy = project(raw, size, dims, orientation)
            boxes.append(dict(
                source_image_id=sid,
                wnid=wnid,
                ordinal=ordinal,
                raw=raw,
                xy=xy,
                corrected=dims != size,
                truncated=obj.findtext("truncated") == "1",
                instance_id=f"{sid}__box_{len(boxes):02d}",
                idx=len(boxes),
            ))
        except ValueError as e:
            issues.append([ordinal, str(e)])
    return boxes, issues


def load_schema(
    schema_path: Path | str | None = None,
    *,
    schema_version: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load configs/METADATA_SCHEMA.json and build PyArrow schemas for all tables."""
    import pyarrow as pa

    arrow_types: dict[str, pa.DataType] = {
        "string": pa.string(),
        "int32": pa.int32(),
        "int64": pa.int64(),
        "float32": pa.float32(),
        "bool": pa.bool_(),
        "binary": pa.binary(),
        "list<int32>": pa.list_(pa.int32()),
        "list<string>": pa.list_(pa.string()),
        "map<string, float32>": pa.map_(pa.string(), pa.float32()),
        "map<string, string>": pa.map_(pa.string(), pa.string()),
    }

    path = Path(schema_path) if schema_path is not None else DEFAULT_SCHEMA_PATH
    raw = json.loads(path.read_text(encoding="utf8"))
    file_version = raw.get("schema_version")
    if file_version not in ("1.2.0", "1.3.0"):
        raise ValueError(f"Unexpected schema_version: {file_version!r}")
    if raw.get("preprocessing_version") not in ("1.2", "1.3"):
        raise ValueError(f"Unexpected preprocessing_version: {raw.get('preprocessing_version')!r}")
    if raw.get("parquet_compression") != "zstd":
        raise ValueError(f"Unexpected parquet_compression: {raw.get('parquet_compression')!r}")

    if schema_version is not None:
        req_version = str(schema_version)
        if req_version not in ("1.2.0", "1.3.0"):
            raise ValueError(f"Unexpected schema_version: {req_version!r}")
        if req_version == "1.3.0" and file_version != "1.3.0":
            raise ValueError(f"Requested schema_version '1.3.0' but {path} has {file_version!r}")
        if req_version == "1.2.0" and file_version == "1.3.0":
            raw = copy.deepcopy(raw)
            raw["schema_version"] = "1.2.0"
            meta_spec = raw.get("tables", {}).get("metadata")
            if not isinstance(meta_spec, dict) or not isinstance(meta_spec.get("fields"), list):
                raise ValueError(f"Missing 'tables.metadata.fields' in {path}")
            meta_spec["fields"] = [
                field_def
                for field_def in meta_spec["fields"]
                if field_def.get("name") not in ("storage_layout", "stored_height", "stored_width")
            ]
            meta_spec["field_count"] = len(meta_spec["fields"])

    tables = raw.get("tables")
    if not isinstance(tables, dict):
        raise ValueError(f"Missing 'tables' mapping in {path}")

    schemas: dict[str, pa.Schema] = {}
    for table_name in ("metadata","bbox_source_manifest","bbox_bounding_box_manifest"):
        if table_name not in tables:
            raise ValueError(f"Missing table {table_name!r} in {path}")
        spec = tables[table_name]
        expected_count = spec["field_count"]
        fields_spec = spec.get("fields")
        if not isinstance(fields_spec, list) or len(fields_spec) != expected_count:
            actual = len(fields_spec) if isinstance(fields_spec, list) else None
            raise ValueError(f"Table {table_name!r} has {actual} fields, expected {expected_count}")
        if "field_count" in spec and int(spec["field_count"]) != expected_count:
            raise ValueError(f"Table {table_name!r} field_count={spec['field_count']} != {expected_count}")
        arrow_fields = []
        for field_def in fields_spec:
            name = field_def["name"]
            ptype = field_def["parquet_type"]
            if ptype not in arrow_types:
                raise ValueError(f"Unsupported parquet_type {ptype!r} for {table_name}.{name}")
            arrow_fields.append(pa.field(name, arrow_types[ptype], nullable=bool(field_def.get("nullable", False))))
        schemas[table_name] = pa.schema(arrow_fields)

    return schemas, raw


def pack_mask(mask: np.ndarray) -> dict[str, Any]:
    """Validate a 2D binary mask and pack with big-endian C-order np.packbits."""
    arr = np.asarray(mask)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(f"Mask must be a non-empty 2D array, got shape {arr.shape}")
    if arr.dtype != np.bool_:
        if not np.issubdtype(arr.dtype, np.number) or not bool(np.isin(arr, (0, 1)).all()):
            raise ValueError(f"Mask values must be bool or in {{0, 1}}, got dtype={arr.dtype}")
    u8 = arr.astype(np.uint8, copy=False)
    packed = np.packbits(u8.ravel(order="C"), bitorder=MASK_BITORDER).tobytes()
    digest = hashlib.sha256(packed).hexdigest()
    return dict(mask_packed=packed, mask_packed_sha256=digest, mask_height=arr.shape[0],
                mask_width=arr.shape[1], mask_encoding_version=MASK_ENCODING_VERSION,
                mask_bit_order=MASK_BITORDER, foreground_pixel_count=int(u8.sum()))


def unpack_mask(
    packed: bytes | bytearray | memoryview,
    height: int,
    width: int,
    *,
    bit_order: str = MASK_BITORDER,
    encoding_version: str = MASK_ENCODING_VERSION,
    expected_sha256: str | None = None,
    expected_fg_count: int | None = None,
) -> np.ndarray:
    """Unpack canonical bit-packed bytes into a (height, width) Boolean mask."""
    if (
        isinstance(height, bool)
        or isinstance(width, bool)
        or not isinstance(height, (int, np.integer))
        or not isinstance(width, (int, np.integer))
    ):
        raise ValueError(f"Invalid mask dimensions: ({height!r}, {width!r})")
    h, w = int(height), int(width)
    if h < 1 or w < 1:
        raise ValueError(f"Mask dimensions must be >= 1, got ({h}, {w})")
    bitorder = bit_order
    if encoding_version != MASK_ENCODING_VERSION:
        raise ValueError("Unknown mask encoding")
    if bitorder != MASK_BITORDER:
        raise ValueError(f"Unsupported bitorder: {bitorder!r}")
    if packed is None:
        raise ValueError("packed mask must not be None")

    packed_bytes = bytes(packed)
    total_bits = h * w
    expected_len = (total_bits + 7) // 8
    if len(packed_bytes) != expected_len:
        raise ValueError(f"Packed mask length {len(packed_bytes)} != expected {expected_len}")

    rem = total_bits % 8
    if rem:
        unused_mask = (1 << (8 - rem)) - 1
        if packed_bytes[-1] & unused_mask:
            raise ValueError("Corrupt trailing padding bits in packed mask")

    if expected_sha256 is not None and hashlib.sha256(packed_bytes).hexdigest() != expected_sha256:
        raise ValueError("Packed mask SHA-256 mismatch")

    flat = np.unpackbits(np.frombuffer(packed_bytes, dtype=np.uint8), bitorder=bitorder, count=total_bits)
    mask = flat.reshape((h, w), order="C").astype(bool)

    if expected_fg_count is not None:
        if isinstance(expected_fg_count, bool):
            raise ValueError("expected_fg_count must be an integer")
        if int(mask.sum()) != int(expected_fg_count):
            raise ValueError(f"Foreground pixel count mismatch: {int(mask.sum())} != {int(expected_fg_count)}")

    return mask


def reconstruct_expanded_mask(
    centred_mask: np.ndarray,
    orig_height: int,
    orig_width: int,
    crop_bbox_xyxy: list[int] | tuple[int, int, int, int],
    pad_top: int | None = 0,
    pad_left: int | None = 0,
) -> np.ndarray:
    """Reconstruct native-resolution (orig_height, orig_width) expanded mask from stored mask."""
    cm = np.asarray(centred_mask)
    if cm.ndim != 2 or cm.size == 0:
        raise ValueError(f"centred_mask must be a non-empty 2D array, got shape {cm.shape}")
    if cm.dtype != np.bool_:
        if not np.issubdtype(cm.dtype, np.number) or not bool(np.isin(cm, (0, 1)).all()):
            raise ValueError(f"centred_mask must be boolean or binary, got dtype={cm.dtype}")
    cm_bool = cm.astype(bool, copy=False)

    if isinstance(orig_height, bool) or isinstance(orig_width, bool) or orig_height < 1 or orig_width < 1:
        raise ValueError(f"Invalid native dimensions: ({orig_height}, {orig_width})")
    if len(crop_bbox_xyxy) != 4:
        raise ValueError(f"crop_bbox_xyxy must have length 4, got {len(crop_bbox_xyxy)}")
    cx1, cy1, cx2, cy2 = [int(v) for v in crop_bbox_xyxy]
    if not (0 <= cx1 < cx2 <= int(orig_width)) or not (0 <= cy1 < cy2 <= int(orig_height)):
        raise ValueError(f"Invalid crop_bbox_xyxy {crop_bbox_xyxy} for ({orig_height}, {orig_width})")
    cw = cx2 - cx1
    ch = cy2 - cy1

    if pad_top is None or pad_left is None:
        if (pad_top is not None and (isinstance(pad_top, bool) or int(pad_top) != 0)) or (
            pad_left is not None and (isinstance(pad_left, bool) or int(pad_left) != 0)
        ):
            raise ValueError(f"Mixed None and non-zero padding offsets: pad_top={pad_top!r}, pad_left={pad_left!r}")
        if cm_bool.shape != (ch, cw):
            raise ValueError(f"Native tight mask shape {cm_bool.shape} != crop shape ({ch}, {cw})")
        crop_mask = cm_bool
    else:
        if isinstance(pad_top, bool) or isinstance(pad_left, bool):
            raise ValueError(f"Padding must be integers, got pad_top={pad_top!r}, pad_left={pad_left!r}")
        pt, pl = int(pad_top), int(pad_left)
        if pt < 0 or pl < 0:
            raise ValueError(f"Padding must be non-negative, got pad_top={pt}, pad_left={pl}")
        if pt + ch > cm_bool.shape[0] or pl + cw > cm_bool.shape[1]:
            raise ValueError("Crop region + padding exceeds centred_mask dimensions")

        crop_mask = cm_bool[pt : pt + ch, pl : pl + cw]
        if int(crop_mask.sum()) != int(cm_bool.sum()):
            raise ValueError("Centred mask contains foreground pixels in padding border")

    expanded = np.zeros((int(orig_height), int(orig_width)), dtype=bool)
    expanded[cy1:cy2, cx1:cx2] = crop_mask
    return expanded


def reconstruct_native_mask(mask, height, width, y, x, h, w, top=0, left=0):
    return reconstruct_expanded_mask(mask, height, width, [x, y, x + w, y + h], top, left)


def load_instance_rgb_and_mask(root, record, *, verify_hashes=True):
    return load_final_sample(root, record=record, verify_hashes=verify_hashes)[:2]


def load_final_sample(
    dataset_root: Path | str,
    instance_id: str | None = None,
    *,
    record: Mapping[str, Any] | None = None,
    verify_hashes: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Load final centred RGB PNG (uint8 HxWx3), decoded Boolean mask, and manifest record."""
    root = Path(dataset_root)
    if record is None:
        if not instance_id:
            raise ValueError("instance_id is required when record is None")
        import pyarrow.compute as pc
        import pyarrow.parquet as pq

        manifest_path = root / "annotations" / "metadata.parquet"
        matches: list[dict[str, Any]] = []
        with pq.ParquetFile(manifest_path) as pf:
            for batch in pf.iter_batches(batch_size=4096):
                col = batch.column("instance_id")
                mask_filter = pc.equal(col, instance_id)
                if pc.any(mask_filter).as_py():
                    matches.extend(batch.filter(mask_filter).to_pylist())
        if not matches:
            raise KeyError(f"instance_id {instance_id!r} not found in {manifest_path}")
        if len(matches) > 1:
            raise ValueError(f"Duplicate instance_id {instance_id!r} in {manifest_path}")
        rec: dict[str, Any] = matches[0]
    else:
        rec = dict(record)

    if rec.get("mask_packed") is None or rec.get("final_image_path") is None:
        raise ValueError("Record missing mask_packed or final_image_path")
    if rec.get("mask_encoding_version") != MASK_ENCODING_VERSION:
        raise ValueError(f"Unsupported mask_encoding_version: {rec.get('mask_encoding_version')!r}")
    if rec.get("mask_bit_order") != MASK_BITORDER:
        raise ValueError(f"Unsupported mask_bit_order: {rec.get('mask_bit_order')!r}")

    img_path = root / str(rec["final_image_path"])
    if verify_hashes:
        expected_img_sha = rec.get("final_image_sha256")
        if not expected_img_sha or sha(img_path) != expected_img_sha:
            raise ValueError(f"Final image SHA-256 mismatch for {img_path}")

    with Image.open(img_path) as im:
        if im.format != "PNG" or im.mode != "RGB":
            raise ValueError(f"Expected lossless RGB PNG at {img_path}, got format={im.format} mode={im.mode}")
        rgb = np.asarray(im, dtype=np.uint8)

    mask = unpack_mask(
        rec["mask_packed"],
        int(rec["mask_height"]),
        int(rec["mask_width"]),
        bit_order=str(rec["mask_bit_order"]),
        expected_sha256=rec.get("mask_packed_sha256") if verify_hashes else None,
        expected_fg_count=int(rec["foreground_pixel_count"]),
    )

    storage_layout = rec.get("storage_layout")
    is_native_rect = (storage_layout == "native_tight_rect_v1") or (rec.get("canvas_size") is None)
    if is_native_rect:
        if storage_layout not in (None, "native_tight_rect_v1"):
            raise ValueError(f"Unsupported storage_layout: {storage_layout!r}")
        for sq_key in ("canvas_size", "pad_top", "pad_bottom", "pad_left", "pad_right", "dx", "dy"):
            if rec.get(sq_key) is not None:
                raise ValueError(f"Native tight rectangular record must have {sq_key}=None, got {rec.get(sq_key)!r}")
        if rec.get("crop_h") is None or rec.get("crop_w") is None:
            raise ValueError("Native tight rectangular record missing crop_h/crop_w")
        ch, cw = int(rec["crop_h"]), int(rec["crop_w"])
        if ch < 1 or cw < 1:
            raise ValueError(f"Invalid crop dimensions: ({ch}, {cw})")
        if rec.get("stored_height") is not None and int(rec["stored_height"]) != ch:
            raise ValueError(f"stored_height {rec['stored_height']} != crop_h {ch}")
        if rec.get("stored_width") is not None and int(rec["stored_width"]) != cw:
            raise ValueError(f"stored_width {rec['stored_width']} != crop_w {cw}")
        if rgb.shape != (ch, cw, 3) or mask.shape != (ch, cw):
            raise ValueError(f"Shape mismatch: rgb={rgb.shape}, mask={mask.shape}, crop=({ch}, {cw})")
        if not (mask[0, :].any() and mask[-1, :].any() and mask[:, 0].any() and mask[:, -1].any()):
            raise ValueError(f"Mask does not satisfy tight rectangular bounds for {rec.get('instance_id', img_path)}")
    else:
        if storage_layout not in (None, "centered_square_v1"):
            raise ValueError(f"Unsupported storage_layout: {storage_layout!r}")
        canvas_size = int(rec["canvas_size"])
        if rgb.shape != (canvas_size, canvas_size, 3) or mask.shape != rgb.shape[:2]:
            raise ValueError(f"Shape mismatch: rgb={rgb.shape}, mask={mask.shape}, canvas_size={canvas_size}")
    if rgb[~mask].any():
        raise ValueError(f"Non-zero background RGB pixel detected for {rec.get('instance_id', img_path)}")

    return rgb, mask, rec


def _iter_xml_sources(xml_source: Path) -> tuple[str, list[tuple[str, bytes]]]:
    """Read XML (stem, bytes) pairs from a directory or .tar/.tgz/.tar.gz without disk extraction."""
    if xml_source.is_dir():
        entries: list[tuple[str, bytes]] = []
        seen: set[str] = set()
        for p in sorted(xml_source.rglob("*.xml")):
            if p.stem in seen:
                raise ValueError(f"Duplicate XML stem {p.stem!r} in {xml_source}")
            seen.add(p.stem)
            entries.append((p.stem, p.read_bytes()))
        return "directory", entries
    if xml_source.is_file() and tarfile.is_tarfile(xml_source):
        entries = []
        seen = set()
        with tarfile.open(xml_source, "r:*") as tf:
            for member in tf:
                clean = member.name.replace("\\", "/")
                if not clean or clean.startswith("/") or ":" in clean or ".." in Path(clean).parts:
                    raise ValueError(f"Unsafe tar member path: {member.name!r}")
                if member.isdir():
                    continue
                if not member.isfile():
                    raise ValueError(f"Unsafe tar member type: {member.name!r}")
                fname = _safe_member_filename(member.name)
                if not fname.lower().endswith(".xml"):
                    continue
                stem = Path(fname).stem
                if stem in seen:
                    raise ValueError(f"Duplicate XML stem {stem!r} in {xml_source}")
                seen.add(stem)
                f = tf.extractfile(member)
                if f is None:
                    continue
                with f:
                    entries.append((stem, f.read()))
        entries.sort(key=lambda item: item[0])
        return "tar_archive", entries
    raise FileNotFoundError(f"XML source not found or unsupported: {xml_source}")


def inventory_annotations(
    xml_source: Path | str,
    classes: Collection[str] | Mapping[str, Any],
    split: str,
    expected_labels: Mapping[str, str] | None = None,
    *,
    expected_count: int | None = None,
) -> dict[str, Any]:
    """Perform annotation-first inventory on a complete XML directory or .tar/.tgz archive."""
    src = Path(xml_source)
    source_type, entries = _iter_xml_sources(src)
    total_xml = len(entries)
    if total_xml == 0:
        raise ValueError(f"No XML annotations found in {src}")
    if expected_count is not None and total_xml != int(expected_count):
        raise ValueError(
            f"{split} XML annotation count {total_xml} != expected {int(expected_count)} "
            f"(partial XML set rejected for {src})"
        )

    if expected_labels is not None:
        label_resolution = "expected_labels"
    elif split == "train":
        label_resolution = "train_filename_wnid"
    else:
        label_resolution = "xml_object_name_inferred"

    exclusion_reasons: Counter[str] = Counter()
    candidate_stems: list[str] = []
    candidate_wnid_counts: Counter[str] = Counter()
    candidate_wnid_box_counts: Counter[str] = Counter()
    candidate_valid_boxes = 0
    candidate_mismatched_label_objects = 0
    candidate_invalid_box_objects = 0
    candidate_excluded = 0

    for stem, raw_bytes in entries:
        try:
            root = ET.fromstring(raw_bytes)
        except ET.ParseError:
            candidate_excluded += 1
            exclusion_reasons["XML_PARSE_ERROR"] += 1
            continue

        if Path(root.findtext("filename", stem)).stem != stem:
            candidate_excluded += 1
            exclusion_reasons["XML_ID_MISMATCH"] += 1
            continue

        try:
            dims = tuple(int(root.findtext("size/" + k, "0")) for k in ("width", "height"))
        except (ValueError, TypeError):
            candidate_excluded += 1
            exclusion_reasons["INVALID_XML_DIMENSIONS"] += 1
            continue
        if min(dims) <= 0:
            candidate_excluded += 1
            exclusion_reasons["INVALID_XML_DIMENSIONS"] += 1
            continue

        if expected_labels is not None:
            wnid = expected_labels.get(stem)
            if not wnid:
                candidate_excluded += 1
                exclusion_reasons["MISSING_EXPECTED_LABEL"] += 1
                continue
        elif split == "train":
            wnid = stem.split("_")[0]
        else:
            obj_names = [obj.findtext("name", "") for obj in root.findall("object")]
            valid_names = [name for name in obj_names if name in classes]
            wnid = valid_names[0] if valid_names else ""

        if wnid not in classes:
            candidate_excluded += 1
            exclusion_reasons["INVALID_WNID"] += 1
            continue

        valid_for_image = 0
        for obj in root.findall("object"):
            if obj.findtext("name") != wnid:
                candidate_mismatched_label_objects += 1
                continue
            try:
                xmin, ymin, xmax, ymax = [
                    int((obj.findtext("bndbox/" + k) or "").strip())
                    for k in ("xmin", "ymin", "xmax", "ymax")
                ]
            except (ValueError, TypeError):
                candidate_invalid_box_objects += 1
                continue
            if xmax <= xmin or ymax <= ymin:
                candidate_invalid_box_objects += 1
                continue
            valid_for_image += 1

        if valid_for_image > 0:
            candidate_stems.append(stem)
            candidate_wnid_counts[wnid] += 1
            candidate_wnid_box_counts[wnid] += valid_for_image
            candidate_valid_boxes += valid_for_image
        else:
            candidate_excluded += 1
            exclusion_reasons["NO_VALID_TARGET"] += 1

    candidate_rejected_objects = candidate_mismatched_label_objects + candidate_invalid_box_objects

    return {
        "split": split,
        "xml_source": str(src),
        "source_type": source_type,
        "label_resolution": label_resolution,
        "total_xml_files": total_xml,
        "candidate_eligible_images": len(candidate_stems),
        "candidate_excluded_images": candidate_excluded,
        "candidate_valid_boxes": candidate_valid_boxes,
        "candidate_rejected_objects": candidate_rejected_objects,
        "candidate_mismatched_label_objects": candidate_mismatched_label_objects,
        "candidate_invalid_box_objects": candidate_invalid_box_objects,
        "exclusion_reasons": dict(exclusion_reasons),
        "candidate_stems": candidate_stems,
        "candidate_wnid_counts": dict(candidate_wnid_counts),
        "candidate_wnid_box_counts": dict(candidate_wnid_box_counts),
        "final_eligibility_verified": False,
        "notes": (
            "Candidate eligibility reflects XML syntax, WNID validity, and raw box ordering only. "
            "Final eligibility additionally requires JPEG decoding, EXIF frame validation, and coordinate projection."
        ),
    }


def _safe_member_filename(name: str) -> str:
    clean = name.replace("\\", "/")
    if clean.startswith("/") or ":" in clean or Path(clean).name in ("", ".", ".."):
        raise ValueError("Unsafe archive path")
    if not clean or ".." in Path(clean).parts:
        raise ValueError(f"Unsafe tar member path: {name!r}")
    return Path(clean).name


_VAL_JPEG_RE = re.compile(r"ILSVRC2012_val_(\d{8})\.JPEG")


def verify_validation_archive(
    archive_path: Path | str,
    *,
    expected_filename: str | None = "ILSVRC2012_img_val.tar",
    expected_bytes: int = 6744924160,
    expected_md5: str | None = "29b22e2961454d5413ddabcf34fc5622",
    expected_sha256: str | None = None,
    expected_count: int = 50000,
    strict_filename: bool = True,
) -> dict[str, Any]:
    """Stream-verify ILSVRC2012 validation TAR archive, hashes, IDs, and every JPEG decode."""
    archive = Path(archive_path)
    if not archive.is_file():
        raise FileNotFoundError(f"Validation archive not found: {archive}")
    if strict_filename and expected_filename and archive.name != expected_filename:
        raise ValueError(f"Unexpected validation archive filename {archive.name!r}, expected {expected_filename!r}")
    if isinstance(expected_count, bool) or int(expected_count) < 1:
        raise ValueError(f"expected_count must be >= 1, got {expected_count!r}")
    expected_count = int(expected_count)
    if isinstance(expected_bytes, bool) or int(expected_bytes) < 0:
        raise ValueError(f"expected_bytes must be >= 0, got {expected_bytes!r}")
    expected_bytes = int(expected_bytes)
    if expected_md5 is None and expected_sha256 is None:
        raise ValueError("At least one of expected_md5 or expected_sha256 must be provided")

    actual_bytes = archive.stat().st_size
    if actual_bytes != expected_bytes:
        raise ValueError(f"Validation archive size mismatch for {archive}: {actual_bytes} != {expected_bytes}")

    md5_hasher = hashlib.md5()
    sha256_hasher = hashlib.sha256()
    chunk_size = 4 * 1024 * 1024
    with archive.open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            md5_hasher.update(buf)
            sha256_hasher.update(buf)

    actual_md5 = md5_hasher.hexdigest()
    actual_sha256 = sha256_hasher.hexdigest()
    if expected_md5 is not None and actual_md5 != expected_md5.lower():
        raise ValueError(f"Validation archive MD5 mismatch for {archive}: {actual_md5} != {expected_md5.lower()}")
    if expected_sha256 is not None and actual_sha256 != expected_sha256.lower():
        raise ValueError(f"Validation archive SHA-256 mismatch for {archive}: {actual_sha256} != {expected_sha256.lower()}")

    tar_member_files = 0
    verified_jpeg_count = 0
    decoder_warning_count = 0
    seen_ids: set[str] = set()
    duplicate_ids: list[str] = []
    decode_failures: list[dict[str, str]] = []

    with tarfile.open(archive, "r:") as tf:
        while (member := tf.next()) is not None:
            clean = member.name.replace("\\", "/")
            posix = PurePosixPath(clean)
            if not clean or clean.startswith("/") or ":" in clean or ".." in posix.parts:
                raise ValueError(f"Unsafe tar member path: {member.name!r}")
            if member.isdir():
                tf.members.clear()
                continue
            if not member.isfile():
                raise ValueError(f"Unsafe tar member type: {member.name!r}")
            if len(posix.parts) != 1:
                raise ValueError(f"Expected flat archive layout, got nested member: {member.name!r}")

            fname = _safe_member_filename(member.name)
            match = _VAL_JPEG_RE.fullmatch(fname)
            if match is None:
                raise ValueError(f"Unexpected validation archive member filename: {member.name!r}")
            idx = int(match.group(1))
            if not (1 <= idx <= expected_count):
                raise ValueError(f"Validation image index out of range 1..{expected_count}: {member.name!r}")

            tar_member_files += 1
            stem = Path(fname).stem
            if stem in seen_ids:
                duplicate_ids.append(member.name)
            seen_ids.add(stem)

            stream = tf.extractfile(member)
            if stream is None:
                decode_failures.append({"member": member.name, "error": "extractfile returned None"})
                tf.members.clear()
                continue
            with stream:
                data = stream.read()
            if len(data) != member.size:
                decode_failures.append({
                    "member": member.name,
                    "error": f"Short tar member read: {len(data)} != {member.size}",
                })
                tf.members.clear()
                continue

            with warnings.catch_warnings(record=True) as ws:
                warnings.simplefilter("always")
                try:
                    with Image.open(io.BytesIO(data)) as im:
                        im.verify()
                    with Image.open(io.BytesIO(data)) as im:
                        if im.format != "JPEG" or im.size[0] <= 0 or im.size[1] <= 0:
                            raise ValueError(
                                f"Invalid JPEG metadata: format={im.format!r}, size={im.size!r}"
                            )
                        rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
                        if (
                            rgb.ndim != 3
                            or rgb.shape[2] != 3
                            or rgb.dtype != np.uint8
                            or rgb.shape[0] <= 0
                            or rgb.shape[1] <= 0
                        ):
                            raise ValueError(
                                f"Invalid decoded RGB array: shape={rgb.shape!r}, dtype={rgb.dtype!r}"
                            )
                except (
                    OSError,
                    EOFError,
                    SyntaxError,
                    ValueError,
                    Image.DecompressionBombError,
                    Image.UnidentifiedImageError,
                ) as exc:
                    decode_failures.append({"member": member.name, "error": repr(exc)})
                else:
                    verified_jpeg_count += 1
                finally:
                    if ws:
                        decoder_warning_count += len(ws)
            tf.members.clear()

    expected_ids = {f"ILSVRC2012_val_{i:08d}" for i in range(1, expected_count + 1)}
    missing_ids = sorted(expected_ids - seen_ids)
    extra_ids = sorted(seen_ids - expected_ids)

    if decode_failures or duplicate_ids or missing_ids or extra_ids or len(seen_ids) != expected_count:
        problems: list[str] = []
        if decode_failures:
            problems.append(f"decode_failures={len(decode_failures)} sample={decode_failures[:5]!r}")
        if duplicate_ids:
            problems.append(f"duplicate_ids={len(duplicate_ids)} sample={duplicate_ids[:5]!r}")
        if missing_ids:
            problems.append(f"missing_ids={len(missing_ids)} sample={missing_ids[:5]!r}")
        if extra_ids:
            problems.append(f"extra_ids={len(extra_ids)} sample={extra_ids[:5]!r}")
        if len(seen_ids) != expected_count:
            problems.append(f"unique_ids={len(seen_ids)} != expected_count={expected_count}")
        raise ValueError(f"Validation archive verification failed for {archive}: " + "; ".join(problems))

    return {
        "filename": archive.name,
        "bytes": actual_bytes,
        "md5": actual_md5,
        "sha256": actual_sha256,
        "tar_member_files": tar_member_files,
        "unique_ids": len(seen_ids),
        "verified_jpeg_count": verified_jpeg_count,
        "decoder_warning_count": decoder_warning_count,
        "decode_failures": [],
    }


def selective_extract_from_tar(
    tar_path: Path | str,
    stems: Iterable[str],
    dest_dir: Path | str,
    *,
    nested: bool | None = None,
) -> dict[str, Path]:
    """Selectively extract only requested image stems from flat or nested class tar archives."""
    archive = Path(tar_path)
    if not archive.is_file():
        raise FileNotFoundError(archive)
    target_stems = {str(s) for s in stems if str(s)}
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    if not target_stems:
        return {}

    wnid_prefixed = all(re.fullmatch(r"n\d{8}_.+", s) for s in target_stems)
    needed_wnids = {s.split("_")[0] for s in target_stems} if wnid_prefixed else set()

    extracted: dict[str, Path] = {}
    with tarfile.open(archive, "r:*") as outer:
        for member in outer:
            if not member.isfile():
                continue
            member_lower = member.name.lower()
            is_inner_tar = member_lower.endswith((".tar", ".tgz", ".tar.gz"))
            if nested is True and not is_inner_tar:
                continue
            if nested is False and is_inner_tar:
                continue

            if is_inner_tar:
                inner_stem = Path(_safe_member_filename(member.name)).stem
                if not re.fullmatch(r"n\d{8}(?:\.tar)?", inner_stem):
                    raise ValueError("Invalid class archive")
                if inner_stem.endswith(".tar"):
                    inner_stem = Path(inner_stem).stem
                if wnid_prefixed and re.fullmatch(r"n\d{8}", inner_stem) and inner_stem not in needed_wnids:
                    continue
                inner_stream = outer.extractfile(member)
                if inner_stream is None:
                    continue
                with inner_stream:
                    stream_mode = "r|gz" if member_lower.endswith((".tgz", ".tar.gz")) else "r|*"
                    with tarfile.open(fileobj=inner_stream, mode=stream_mode) as inner:
                        for sub in inner:
                            if not sub.isfile():
                                continue
                            fname = _safe_member_filename(sub.name)
                            stem = Path(fname).stem
                            if not re.fullmatch(inner_stem + r"_\d+\.JPEG", fname):
                                raise ValueError(fname)
                            if stem not in target_stems:
                                continue
                            sub_file = inner.extractfile(sub)
                            if sub_file is None:
                                continue
                            out_path = dest / inner_stem / fname
                            with sub_file:
                                write(out_path, sub_file.read())
                            extracted[stem] = out_path
                            if len(extracted) == len(target_stems):
                                return extracted
            else:
                fname = _safe_member_filename(member.name)
                stem = Path(fname).stem
                if not re.fullmatch(r"[A-Za-z0-9_]+\.JPEG", fname):
                    raise ValueError(fname)
                if stem not in target_stems:
                    continue
                f = outer.extractfile(member)
                if f is None:
                    continue
                out_path = dest / fname
                with f:
                    write(out_path, f.read())
                extracted[stem] = out_path
                if len(extracted) == len(target_stems):
                    return extracted
    return extracted


def _stage_xml_from_tar(tar_path: Path, stage_dir: Path, split: str, expected_count: int, exact: bool) -> dict[str, Path]:
    xml_map: dict[str, Path] = {}
    with tarfile.open(tar_path, "r:*") as tf:
        members = [m for m in tf if m.isfile() and m.name.lower().endswith(".xml")]
        stems = [Path(m.name).stem for m in members]
        if len(set(stems)) != len(stems):
            raise ValueError(f"Duplicate XML stems in {tar_path}")
        if exact and len(members) != expected_count:
            raise ValueError(f"Partial or invalid {split} XML archive: found {len(members)}, expected {expected_count}")
        if not exact and len(members) < expected_count:
            raise ValueError(f"Partial or invalid {split} XML archive: found {len(members)}, expected >= {expected_count}")
        stage_dir.mkdir(parents=True, exist_ok=True)
        for member in members:
            fname = _safe_member_filename(member.name)
            stem = Path(fname).stem
            out_path = stage_dir / fname
            if member.isfile():
                f = tf.extractfile(member)
                if f is not None:
                    with f:
                        data = f.read()
                        if not out_path.exists() or out_path.read_bytes() != data:
                            write(out_path, data)
            xml_map[stem] = out_path
    return xml_map


class ArchiveImage:
    """Byte slice of an uncompressed official train (nested) or val tar."""
    __slots__ = ("archive", "offset", "size", "name", "stem")

    def __init__(self, archive, offset, size, name):
        self.archive, self.offset, self.size = archive, offset, size
        self.name, self.stem = name, Path(name).stem

    def __str__(self):
        return f"{self.archive}#{self.offset}+{self.size}/{self.name}"

    def read_bytes(self):
        with self.archive.open("rb") as stream:
            stream.seek(self.offset)
            data = stream.read(self.size)
        if len(data) != self.size:
            raise IOError("Short tar member")
        return data


def tar_images(archive, split):
    """Enumerate original names without writing an extracted copy."""
    with tarfile.open(archive, "r:") as outer:
        for member in outer:
            if member.isdir():
                continue
            filename = _safe_member_filename(member.name)
            if not member.isfile():
                raise ValueError("Unexpected tar link or special file")
            if split == "validation":
                if not re.fullmatch(r"ILSVRC2012_val_\d{8}\.JPEG", filename):
                    raise ValueError(filename)
                yield ArchiveImage(archive, member.offset_data, member.size, filename)
            else:
                if not re.fullmatch(r"n\d{8}\.tar", filename):
                    raise ValueError(filename)
                with outer.extractfile(member) as stream, tarfile.open(fileobj=stream, mode="r:") as inner:
                    for sub in inner:
                        if sub.isdir():
                            continue
                        name = _safe_member_filename(sub.name)
                        if not sub.isfile() or not re.fullmatch(filename[:-4] + r"_\d+\.JPEG", name):
                            raise ValueError(name)
                        yield ArchiveImage(archive, member.offset_data + sub.offset_data, sub.size, name)


def source_sha(path):
    if isinstance(path, ArchiveImage):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    return sha(path)


def official_class_mapping(dev):
    dev = Path(dev)
    meta = loadmat(dev / "meta.mat", squeeze_me=True, struct_as_record=False)["synsets"]
    classes = {s.WNID: [int(s.ILSVRC2012_ID), s.words] for s in meta if s.num_children == 0}
    ids = {i: w for w, (i, _) in classes.items()}
    labels = (dev / "ILSVRC2012_validation_ground_truth.txt").read_text().split()
    if len(classes) != 1000 or set(ids) != set(range(1, 1001)) or len(labels) != 50000:
        raise ValueError("Incomplete devkit")
    return classes, [ids[int(label)] for label in labels]


def inventory(cfg, smoke):
    if smoke:
        import timm
        info = Path(timm.__file__).parent / "data/_info"
        names = dict(line.strip().split(maxsplit=1) for line in (info / "imagenet_synset_to_lemma.txt").read_text(encoding="utf8").splitlines())
        classes = {w: [i, names[w]] for i, w in enumerate((info / "imagenet_synsets.txt").read_text().split())}
        with open(cfg["smoke_labels"], newline="", encoding="utf8") as f:
            known = {r["image_id"]: r["wnid"] for r in csv.DictReader(f)}
        items = [(sid, "validation", known[sid], Path(cfg["smoke_images"]) / (sid + ".JPEG"),
                  Path(cfg.get("smoke_xml", cfg["validation_xml"])) / (sid + ".xml")) for sid in cfg["smoke_ids"]]
    else:
        classes, labels = official_class_mapping(cfg["devkit"])
        items = []
        split_specs = [
            ("train", int(cfg.get("train_expected_images", 1281167)), int(cfg.get("train_expected_xml", 544546)), False),
            ("validation", int(cfg.get("validation_expected_images", 50000)), int(cfg.get("validation_expected_xml", 50000)), True),
        ]
        for split, expected_images, expected_xml, exact_xml in split_specs:
            base, ann = [Path(cfg[split + "_" + k]) for k in ("images", "xml")]
            if cfg.get(split+"_archive") and (cfg.get("verified_inventory") or not base.is_dir()):
                base = Path(cfg[split+"_archive"])
            if not base.exists():
                raise FileNotFoundError((base, ann))
            if cfg.get("verified_inventory"):
                exact_xml = True
            if ann.is_dir():
                xml: dict[str, Path] = {}
                for p in ann.rglob("*.xml"):
                    if p.stem in xml:
                        raise ValueError(f"Duplicate XML {p}")
                    xml[p.stem] = p
                if not xml:
                    raise ValueError("Missing annotations")
                if exact_xml and len(xml) != expected_xml:
                    raise ValueError(f"Partial or invalid {split} XML directory: found {len(xml)}, expected {expected_xml}")
                if not exact_xml and len(xml) < expected_xml:
                    raise ValueError(f"Partial or invalid {split} XML directory: found {len(xml)}, expected >= {expected_xml}")
            elif ann.is_file() and tarfile.is_tarfile(ann):
                stage_base = Path(cfg.get("xml_staging_dir", Path(cfg.get("destination", ".")) / ".staging_xml"))
                xml = _stage_xml_from_tar(ann, stage_base / split, split, expected_xml, exact_xml)
            else:
                raise FileNotFoundError((base, ann))

            images = sorted(base.rglob("*.JPEG")) if base.is_dir() else list(tar_images(base, split))
            if len(images) != expected_images:
                raise ValueError(f"{split} inventory {len(images)} != {expected_images}")
            for p in images:
                sid = p.stem
                if split == "train":
                    w = sid.split("_")[0]
                    if not isinstance(p, ArchiveImage) and p.parent.name != w:
                        raise ValueError(f"Class mismatch {p}")
                else:
                    if not re.fullmatch(r"ILSVRC2012_val_\d{8}", sid) or not 1 <= int(sid[-8:]) <= expected_images:
                        raise ValueError(sid)
                    w = labels[int(sid[-8:]) - 1]
                items.append((sid, split, w, p, xml.pop(sid, None)))
            if xml:
                raise ValueError(f"Missing images for XML e.g. {next(iter(xml))}")
    if len(classes) != 1000 or any(not re.fullmatch(r"n\d{8}", w) for w in classes):
        raise ValueError("Invalid WNID mapping")
    if len({r[0] for r in items}) != len(items):
        raise ValueError("Duplicate source ID")
    return classes, items


def _materialize_source_file(src: Path, dst: Path, buf: bytes, digest: str, mode: str) -> str:
    """Copy or hardlink src -> dst atomically, verifying SHA-256 and falling back to copy on EXDEV/OSError."""
    if dst.exists() and sha(dst) == digest:
        if mode == "hardlink":
            try:
                if os.path.samefile(src, dst):
                    return "hardlink"
            except OSError:
                pass
        return "copy"
    if mode == "hardlink":
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            dst.unlink(missing_ok=True)
        try:
            os.link(src, dst)
            if sha(dst) != digest:
                raise IOError(dst)
            return "hardlink"
        except OSError as exc:
            if exc.errno not in (errno.EXDEV, errno.EACCES, errno.EPERM, errno.EEXIST, errno.EMLINK, None):
                pass
            dst.unlink(missing_ok=True)
    write(dst, buf)
    if sha(dst) != digest:
        raise IOError(dst)
    return "copy"


def ingest(item, classes, root, *, source_link_mode: str = "copy"):
    if source_link_mode not in ("copy", "hardlink"):
        raise ValueError(f"Invalid source_link_mode: {source_link_mode!r}")
    sid, split, w, path, xml = item
    if not isinstance(path, ArchiveImage):
        path = Path(path)
    xml_path = Path(xml) if xml is not None else None
    row = dict(
        source_image_id=sid,
        split=split,
        wnid=w,
        original=str(path),
        annotation=str(xml_path) if xml_path is not None else "",
        issues=[],
        boxes=[],
        error="",
        image="",
        xml="",
        sha="",
        xml_sha="",
        dhash="",
        corrected=False,
        warning=False,
        link_mode=source_link_mode,
    )
    if w not in classes:
        row["error"] = "INVALID_WNID"
        return row
    if not xml_path or not xml_path.exists():
        row["error"] = "NO_XML"
        return row
    data, anno = path.read_bytes(), xml_path.read_bytes()
    try:
        rgb, size, o, warning = decode(data)
        boxes, issues = parse(anno, sid, w, size, o)
    except (ValueError, OSError, ET.ParseError, Image.DecompressionBombError) as exc:
        row["error"] = repr(exc)
        return row
    row.update(issues=issues, boxes=boxes, corrected=o != 1, warning=warning)
    if not boxes:
        row["error"] = "NO_VALID_TARGET"
        return row
    g = np.asarray(Image.fromarray(rgb).convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    row.update(
        image=f"images/{split}/{w}/{path.name}",
        xml=f"annotations/{split}/{xml_path.name}",
        sha=hashlib.sha256(data).hexdigest(),
        xml_sha=hashlib.sha256(anno).hexdigest(),
        dhash=np.packbits(g[:, 1:] > g[:, :-1]).tobytes().hex(),
    )
    used_modes = []
    for key, src_file, buf, digest in [
        ("image", path, data, row["sha"]),
        ("xml", xml_path, anno, row["xml_sha"]),
    ]:
        used = _materialize_source_file(src_file, Path(root) / row[key], buf, digest, source_link_mode)
        used_modes.append(used)
    row["link_mode"] = "hardlink" if all(m == "hardlink" for m in used_modes) else "copy"
    return row
