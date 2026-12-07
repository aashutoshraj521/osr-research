"""One independent prompt, all permanent layers and per-instance checks."""
from vision import (np, sha, SAM, DINO, HASH, ARCH, region, centre, crop,
                    filter_mask, expand, geometry)
from storage import atomic, png
from PIL import Image
import pyarrow as pa
import re
from pathlib import Path


def schema():
    doc = (Path(__file__).resolve().parents[1]/"docs/IMPLEMENTATION_RECORD.md").read_text(encoding="utf8")
    types = {"int32": pa.int32(), "int64": pa.int64(), "bool": pa.bool_(),
             "float32": pa.float32(), "string": pa.string()}
    for name in ("string", "int32"):
        types[f"list&lt;{name}>"] = pa.list_(types[name])
    for name in ("string", "float32"):
        types[f"map&lt;string, {name}>"] = pa.map_(pa.string(), types[name])
    fields = []
    for key, spec in re.findall(r"^\| (\w+) \| ([^|]+?) \|", doc, re.M):
        name = spec.split(" / ")[0]
        if name in types:
            fields.append(pa.field(key, types[name], spec.endswith(" / Y")))
    if len(fields) != 60:
        raise ValueError("Schema drift")
    return pa.schema(fields)


META = schema()


def verify(root, record):
    for path, digest in record["files"].items():
        if sha(root/path) != digest:
            raise IOError(path)
    m = record["meta"]
    if any(m[f.name] is None and not f.nullable for f in META):
        raise ValueError("Missing required field")
    pa.Table.from_pylist([m], schema=META).validate(full=True)


def extract(models, root, rgb, source, b, classes):
    sid, split, w = [source[k] for k in ("source_image_id", "split", "wnid")]
    iid, box = b["instance_id"], b["xy"]
    peers = [a["xy"] for a in source["boxes"] if a != b]
    raw, score, stability = models.predict(box)
    h, width = rgb.shape[:2]
    if raw.shape != (h, width) or not np.isfinite([score, stability]).all():
        raise ValueError("Invalid SAM output")
    flags = []
    if score < .70:
        flags.append("LOW_PRED_IOU")
    if source["warning"]:
        flags.append("CORRUPT_JPEG_DECODE")
    suffix = f"{w}/{iid}.png"
    paths, crops, files = [], [], {}
    raw_path = "masks/raw/"+suffix
    png(root/raw_path, raw)
    f, parts, vectors = filter_mask(rgb, raw, box, peers, iid, models.features, flags)
    e, radius = expand(f, raw & ~f)
    ep = None
    if vectors:
        ep = f"components/embeddings/{w}/{iid}.npz"
        with atomic(root/ep) as stream:
            np.savez_compressed(stream, **vectors)
        with np.load(root/ep) as z:
            if any(not np.array_equal(z[k], v) for k, v in vectors.items()):
                raise IOError(ep)
    final = None
    coords = cw = ch = None
    for name, m in zip(("raw","component_filtered","boundary_expanded"), (raw,f,e)):
        mp = f"masks/{name}/{suffix}"
        if mp != raw_path:
            png(root/mp, m)
        paths.append(mp)
        cp = None
        if m.any():
            coords, rgba = crop(rgb, m)
            cp = f"foregrounds/{name}/{suffix}"
            png(root/cp, rgba)
        crops.append(cp)
    if e.any():
        im, mask, (t, bot, l, right) = centre(rgba)
        s = len(mask)
        ch, cw = rgba.shape[:2]
        img = f"images/{split}/{suffix}"
        cm = f"masks/centred/{split}/{suffix}"
        png(root/img, im)
        png(root/cm, mask)
        if (mask.sum() != e.sum() or not np.array_equal(im[mask], rgb[e])
                or im[~mask].any() or not np.array_equal(mask[t:t+ch,l:l+cw], e[region(coords)])
                or max(ch,cw) != s or not 0 <= bot-t <= 1 or not 0 <= right-l <= 1):
            raise ValueError("Centring invariant")
        files.update({img:sha(root/img), cm:sha(root/cm)})
        final = dict(instance_id=iid, source_image_id=sid, source_split=split, wnid=w,
                     crop_bbox_xyxy=coords, crop_width=cw, crop_height=ch, canvas=s,
                     top=t, bottom=bot, left=l, right=right, dx=l-coords[0], dy=t-coords[1],
                     image=img, mask=cm, foreground=int(e.sum()), background=s*s-int(e.sum()),
                     image_sha256=files[img], mask_sha256=files[cm], version="1.1")
    for p in paths+crops+[ep]:
        if p:
            files[p] = sha(root/p)
    ids = [a["id"] for a in parts]
    accepted = [a["id"] for a in parts if a["keep"]]
    rejected = {a["id"]:a["reason"] for a in parts if not a["keep"]}
    area = parts[0]["area"] if parts else 0
    trunc = b["truncated"] or bool(e[[0,-1]].any() or e[:,[0,-1]].any())
    if trunc:
        flags.append("TRUNCATED")
    values = [iid,sid,split,source["sha"],source["dhash"],w,*classes[w],b["idx"],len(peers)+1,
              b["raw"],box,b["corrected"],source["corrected"],width,h,coords,cw,ch,
              int(raw.sum()),int(f.sum()),int(e.sum()),score,stability,"1px_8_connected",len(ids),
              ids[0] if ids else None,area,float(area/max(1,raw.sum())),ids[1:],
              {a["id"]:a["score"] for a in parts[1:]},.3 if vectors else None,accepted,
              list(rejected),rejected,"C2",ARCH,DINO+":"+HASH[DINO],"D_adapt",radius,
              int(e.sum()-f.sum()),int(e.sum()-e[region(box)].sum()),len(accepted)>1,trunc,
              False,[],False,source["warning"],"REJECTED" if not final else "FLAGGED_FOR_REVIEW" if flags else "PASS",
              sorted(set(flags)),"hq_sam2",SAM,HASH[SAM],*paths,*crops,ep]
    result = dict(meta=dict(zip(META.names,values,strict=True)), final=final, parts=parts,
                  files=files, before=geometry(f), after=geometry(e), peer_gt=None)
    verify(root, result)
    return result


def review(root, rows, near, quarantine):
    duplicates, pairs = set(), []
    for i, a in enumerate(rows):
        m = a["meta"]
        for b in rows[:i]:
            n = b["meta"]
            x,y,u,v = m["corrected_bbox_xyxy"]
            X,Y,U,V = n["corrected_bbox_xyxy"]
            inter = max(0,min(u,U)-max(x,X))*max(0,min(v,V)-max(y,Y))
            aa, ab = (u-x)*(v-y), (U-X)*(V-Y)
            iou, containment = inter/(aa+ab-inter), inter/min(aa,ab)
            if iou >= .05:
                m["is_occluded"] = n["is_occluded"] = True
            masks = []
            for rec in (m,n):
                with Image.open(root/rec["expanded_mask_path"]) as img:
                    masks.append(np.asarray(img, bool))
            p,q = masks
            mi = float((p&q).sum()/max(1,(p|q).sum()))
            if iou >= .5 or containment >= .9 or mi >= .7:
                same = (m["wnid"] == n["wnid"] and m["original_bbox_xyxy"] == n["original_bbox_xyxy"]
                        and iou == 1 and mi == 1)
                if same:
                    duplicates.add(m["instance_id"])
                pairs.append([m["instance_id"],n["instance_id"],iou,containment,mi,"confirmed" if same else "unresolved"])
                for r, other in ((m,n),(n,m)):
                    r["duplicate_peer_instance_ids"].append(other["instance_id"])
                    r["is_duplicate_candidate"] = True
    for a in rows:
        m = a["meta"]
        m["source_near_duplicate_flag"] = near
        for condition, flag in [(near,"SOURCE_DUPLICATE_CANDIDATE"),(m["is_occluded"],"POSSIBLE_OCCLUSION"),
                                (m["is_duplicate_candidate"],"DUPLICATE_BOX"),(quarantine,"QUARANTINE")]:
            if condition:
                m["qc_flags"].append(flag)
        if a["final"]:
            if m["qc_flags"]:
                m["qc_status"] = "FLAGGED_FOR_REVIEW"
            a["final"]["disposition"] = ("duplicate" if m["instance_id"] in duplicates else
                                         "quarantine" if quarantine else m["qc_status"])
    return pairs
