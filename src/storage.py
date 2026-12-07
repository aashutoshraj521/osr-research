"""Source inventory, annotation validation and atomic files."""
import csv
import io
import os
import re
import warnings
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from pathlib import Path

from vision import np, sha
from PIL import Image, ImageOps
from scipy.io import loadmat


@contextmanager
def atomic(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    try:
        with tmp.open("wb") as f:
            yield f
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


def decode(data):
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        with Image.open(io.BytesIO(data)) as im:
            im.verify()
        with Image.open(io.BytesIO(data)) as im:
            size = im.size
            orientation = im.getexif().get(274, 1)
            rgb = np.array(ImageOps.exif_transpose(im).convert("RGB"))
    return rgb, size, orientation, bool(ws)


def project(b, size, xml, o):
    w, h = size
    if o not in range(1, 9) or (o >= 5 and w != h and xml == (h, w)):
        raise ValueError("EXIF_FRAME_AMBIGUOUS")
    x, y, u, v = [max(0, min(d-int(i < 2), round(a*(d/s))))
                  for i, (a, d, s) in enumerate(zip(b, size*2, xml*2))]
    if u <= x or v <= y:
        raise ValueError("INVALID_BOX")
    if o in (2, 3, 7, 8):
        x, u = w-u, w-x
    if o in (3, 4, 6, 7):
        y, v = h-v, h-y
    return [y, x, v, u] if o >= 5 else [x, y, u, v]


def parse(data, sid, wnid, size, orientation):
    root = ET.fromstring(data)
    if Path(root.findtext("filename", sid)).stem != sid:
        raise ValueError("XML_ID_MISMATCH")
    dims = tuple(int(root.findtext("size/"+k, "0")) for k in ("width", "height"))
    if min(dims) <= 0:
        raise ValueError("INVALID_XML_DIMENSIONS")
    boxes, issues = [], []
    for ordinal, obj in enumerate(root.findall("object")):
        try:
            if obj.findtext("name") != wnid:
                raise ValueError("TARGET_MISMATCH")
            raw = [int(obj.findtext("bndbox/"+k, "")) for k in ("xmin","ymin","xmax","ymax")]
            xy = project(raw, size, dims, orientation)
            boxes.append(dict(source_image_id=sid, wnid=wnid, ordinal=ordinal, raw=raw, xy=xy,
                              corrected=dims != size, truncated=obj.findtext("truncated") == "1",
                              instance_id=f"{sid}__box_{len(boxes):02d}", idx=len(boxes)))
        except ValueError as e:
            issues.append([ordinal, str(e)])
    return boxes, issues


def inventory(cfg, smoke):
    if smoke:
        import timm
        info = Path(timm.__file__).parent/"data/_info"
        names = dict(line.strip().split(maxsplit=1) for line in (info/"imagenet_synset_to_lemma.txt").read_text(encoding="utf8").splitlines())
        classes = {w: [i, names[w]] for i, w in enumerate((info/"imagenet_synsets.txt").read_text().split())}
        with open(cfg["smoke_labels"], newline="", encoding="utf8") as f:
            known = {r["image_id"]: r["wnid"] for r in csv.DictReader(f)}
        items = [(sid, "validation", known[sid], Path(cfg["smoke_images"])/(sid+".JPEG"),
                  Path(cfg["validation_xml"])/(sid+".xml")) for sid in cfg["smoke_ids"]]
    else:
        dev = Path(cfg["devkit"])
        meta = loadmat(dev/"meta.mat", squeeze_me=True, struct_as_record=False)["synsets"]
        classes = {s.WNID: [int(s.ILSVRC2012_ID), s.words] for s in meta if s.num_children == 0}
        ids = {i: w for w, (i, _) in classes.items()}
        labels = (dev/"ILSVRC2012_validation_ground_truth.txt").read_text().split()
        if len(labels) != 50000 or len(ids) != 1000:
            raise ValueError("Incomplete devkit")
        items = []
        for split, expected in [("train", 1281167), ("validation", 50000)]:
            base, ann = [Path(cfg[split+"_"+k]) for k in ("images", "xml")]
            if not ann.is_dir() or not base.is_dir():
                raise FileNotFoundError((base, ann))
            xml = {}
            for p in ann.rglob("*.xml"):
                if p.stem in xml:
                    raise ValueError(f"Duplicate XML {p}")
                xml[p.stem] = p
            if not xml:
                raise ValueError("Missing annotations")
            images = sorted(base.rglob("*.JPEG"))
            if len(images) != expected:
                raise ValueError(f"{split} inventory {len(images)} != {expected}")
            for p in images:
                sid = p.stem
                if split == "train":
                    w = sid.split("_")[0]
                    if p.parent.name != w:
                        raise ValueError(f"Class mismatch {p}")
                else:
                    if not re.fullmatch(r"ILSVRC2012_val_\d{8}", sid) or not 1 <= int(sid[-8:]) <= expected:
                        raise ValueError(sid)
                    w = ids[int(labels[int(sid[-8:])-1])]
                items.append((sid, split, w, p, xml.pop(sid, None)))
            if xml:
                raise ValueError(f"Missing images for XML e.g. {next(iter(xml))}")
    if len(classes) != 1000 or any(not re.fullmatch(r"n\d{8}", w) for w in classes):
        raise ValueError("Invalid WNID mapping")
    if len({r[0] for r in items}) != len(items):
        raise ValueError("Duplicate source ID")
    return classes, items


def ingest(item, classes, root):
    sid, split, w, path, xml = item
    row = dict(source_image_id=sid, split=split, wnid=w, original=str(path), annotation=str(xml),
               issues=[], boxes=[], error="", image="", xml="", sha="", xml_sha="", dhash="",
               corrected=False, warning=False)
    if w not in classes:
        row["error"] = "INVALID_WNID"
        return row
    if not xml or not xml.exists():
        row["error"] = "NO_XML"
        return row
    data, anno = path.read_bytes(), xml.read_bytes()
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
    g = np.asarray(Image.fromarray(rgb).convert("L").resize((9,8), Image.Resampling.LANCZOS))
    row.update(image=f"images/{split}/{w}/{path.name}", xml=f"annotations/{split}/{xml.name}",
               sha=sha(path), xml_sha=sha(xml), dhash=np.packbits(g[:,1:] > g[:,:-1]).tobytes().hex())
    for key, buf, digest in [("image", data, row["sha"]), ("xml", anno, row["xml_sha"])]:
        dst = root/row[key]
        if not dst.exists() or sha(dst) != digest:
            write(dst, buf)
        if sha(dst) != digest:
            raise IOError(dst)
    return row
