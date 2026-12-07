"""Streaming materialization from the resumable database."""
from instance import META, verify, review
from vision import crop, centre as centred, expand
from storage import atomic, write, decode, png, sha, np
from PIL import Image, ImageDraw
from collections import Counter, defaultdict
from contextlib import ExitStack
import pyarrow as pa
import pyarrow.parquet as pq
import csv
import json
import io
import time


def check_pixels(root, rgb, rec):
    m, f = rec["meta"], rec["final"]
    def read(path, mode):
        with Image.open(root/path) as im:
            if im.mode != mode or im.format != "PNG":
                raise ValueError(path)
            return np.array(im)

    layers = []
    for key in ("raw", "filtered", "expanded"):
        mask = read(m[key+"_mask_path"], "L")
        if mask.shape != rgb.shape[:2] or mask.max() > 1:
            raise ValueError("Invalid binary mask")
        layers.append(mask.astype(bool))
        if mask.any():
            coords, rgba = crop(rgb, layers[-1])
            np.testing.assert_array_equal(rgba, read(m[key+"_fg_path"], "RGBA"))
    raw, filtered, expanded = layers
    if (filtered & ~raw).any():
        raise ValueError("Filtered pixels outside raw mask")
    expected, radius = expand(filtered, raw & ~filtered)
    np.testing.assert_array_equal(expanded, expected)
    if radius != m["boundary_expansion_radius_px"] or bool(expanded.any()) != bool(f):
        raise ValueError("Invalid boundary metadata")
    if f:
        im, mask, pad = centred(rgba)
        np.testing.assert_array_equal(im, read(f["image"], "RGB"))
        np.testing.assert_array_equal(mask.astype(np.uint8), read(f["mask"], "L"))
        if (coords != f["crop_bbox_xyxy"] or f["foreground"] != int(mask.sum())
                or pad != tuple(f[k] for k in ("top","bottom","left","right"))):
            raise ValueError("Invalid final geometry")


def audit(a,b,db,classes,prov,start,total):
    rep = b/"reports"
    qc = b/"quality_control"
    ann = b/"annotations"
    counts = Counter()
    dist = defaultdict(Counter)
    near, quarantine = set(), set()
    sheet = Image.new("RGB",(800,160*8),"#202020")
    shown = 0
    with ExitStack() as stack:
        def table(path, header):
            stream = stack.enter_context(atomic(path))
            text = io.TextIOWrapper(stream,encoding="utf8",newline="")
            stack.callback(text.detach)
            out = csv.writer(text)
            out.writerow(header.split())
            return out.writerow

        buffers, writers = {}, {}
        def emit(path, row=None, schema=None):
            buf = buffers.setdefault(path,[])
            if row is not None:
                buf.append(row)
                if len(buf)<2048:
                    return
            if not buf and path in writers:
                return
            if path in writers:
                schema = writers[path].schema
            data = pa.Table.from_pylist(buf,schema=schema)
            if path not in writers:
                writers[path] = stack.enter_context(pq.ParquetWriter(stack.enter_context(atomic(path)),data.schema,compression="snappy"))
            writers[path].write_table(data)
            buf.clear()

        pair = table(qc/"source_pairs.csv","first second distance exact quarantine")
        for x,y,d,exact,cross in db.execute("SELECT * FROM pairs"):
            near.update((x,y))
            if cross:
                quarantine.update((x,y))
            pair([x,y,d,exact,cross])
            counts["exact_pairs" if exact else "near_pairs"] += 1
        excluded = table(rep/"EXCLUDED_IMAGES.csv","id reason")
        rejected = table(a/"quality_control/rejected_annotations.csv","id ordinal reason")
        failed = table(rep/"FAILED_INSTANCES.csv","id reason")
        flagged = table(qc/"flagged_instances.csv","id flags")
        errors = table(qc/"error_history.csv","id traceback")
        for line in db.execute("SELECT * FROM errors"):
            errors(line)
        candidates = table(qc/"duplicate_candidates.csv","first second iou containment mask_iou decision")
        components = table(b/"components/metadata/components.csv","instance id label area inside box centroid peer distance score keep reason")
        removed = table(qc/"rejected_components.csv","instance component reason")
        changes = table(qc/"topology.csv","instance before_components before_holes after_components after_holes")
        splits = {s:table(b/f"splits/{s}.csv","instance_id wnid image mask") for s in ("train","validation")}
        sources = table(ann/"source_manifest.csv","source_image_id split wnid sha256 dhash")
        stats = table(rep/"INSTANCE_DATASET_STATISTICS.csv","id split wnid radius width height canvas top bottom left right occupancy disposition")
        centre = table(rep/"CENTRING_VERIFICATION.csv","id size pixels exact_alignment")
        source_stats = table(rep/"SOURCE_DATASET_STATISTICS.csv","id split wnid valid_boxes invalid_or_mismatch exclusion")
        class_stats = table(rep/"CLASS_DISTRIBUTION.csv","wnid split eligible valid_boxes extracted active")
        summary = table(rep/"QUALITY_CONTROL_SUMMARY.csv","metric count")
        for sid, blob in db.execute("SELECT id,data FROM sources ORDER BY id"):
            r = json.loads(blob)
            w, split = r["wnid"], r["split"]
            c = dist[w,split]
            counts["inventoried"] += 1
            source_stats([sid,split,w,len(r["boxes"]),len(r["issues"]),r["error"]])
            for ordinal,reason in r["issues"]:
                rejected([sid,ordinal,reason])
                counts["mismatch" if reason=="TARGET_MISMATCH" else "invalid_boxes"] += 1
            if r["error"]:
                excluded([sid,r["error"]])
                counts["excluded"] += 1
                continue
            for k, key in [("image","sha"),("xml","xml_sha")]:
                if sha(a/r[k]) != r[key]:
                    raise ValueError(sid)
            counts["eligible"] += 1
            c["eligible"] += 1
            sources([sid,split,w,r["sha"],r["dhash"]])
            emit(a/"metadata/source_manifest.parquet",{k:v for k,v in r.items() if k not in ("boxes","issues")})
            rgb = decode((a/r["image"]).read_bytes())[0]
            rows = []
            for box in r["boxes"]:
                counts["valid_boxes"] += 1
                c["valid"] += 1
                emit(a/"metadata/bounding_box_manifest.parquet",dict(box,split=split))
                result = db.execute("SELECT data FROM instances WHERE id=?",(box["instance_id"],)).fetchone()
                if result is None:
                    failed([box["instance_id"],"missing result; see error_history"])
                    counts["failed"] += 1
                    continue
                rec = json.loads(result[0])
                verify(b,rec)
                check_pixels(b,rgb,rec)
                m = rec["meta"]
                if (m["instance_id"],m["wnid"],m["source_split"],m["source_image_id"]) != (box["instance_id"],w,split,sid):
                    raise ValueError("Identity mismatch")
                rows.append(rec)
            for line in review(b,rows,sid in near,sid in quarantine):
                candidates(line)
                counts[line[-1]+"_pairs"] += 1
            for rec in rows:
                m, f = rec["meta"], rec["final"]
                iid = m["instance_id"]
                emit(ann/"metadata.parquet",m,META)
                changes([iid,*rec["before"],*rec["after"]])
                for part in rec["parts"]:
                    components([iid,*part.values()])
                    if not part["keep"]:
                        removed([iid,part["id"],part["reason"]])
                if m["qc_flags"]:
                    flagged([iid,m["qc_flags"]])
                    counts.update(m["qc_flags"])
                if not f:
                    failed([iid,"EMPTY_MASK"])
                    counts["empty"] += 1
                    continue
                c["extracted"] += 1
                counts["extracted"] += 1
                counts[f["disposition"]] += 1
                counts["radius_"+str(m["boundary_expansion_radius_px"])] += 1
                emit(ann/"final_image_manifest.parquet",f)
                stats([iid,split,w,m["boundary_expansion_radius_px"],*[f[k] for k in
                       ("crop_width","crop_height","canvas","top","bottom","left","right")],
                       f["foreground"]/f["canvas"]**2,f["disposition"]])
                centre([iid,f["canvas"],f["foreground"],True])
                if f["disposition"] in ("PASS","FLAGGED_FOR_REVIEW"):
                    splits[split]([iid,w,f["image"],f["mask"]])
                    counts["active_"+split] += 1
                    c["active"] += 1
                if shown < 8:
                    original = Image.fromarray(decode((a/r["image"]).read_bytes())[0])
                    ImageDraw.Draw(original).rectangle(m["corrected_bbox_xyxy"],outline="orange",width=3)
                    with Image.open(b/m["expanded_mask_path"]) as mask, Image.open(b/m["expanded_fg_path"]) as fg, Image.open(b/f["image"]) as final:
                        for i,im in enumerate((original,mask.point(lambda x:x*255),fg,final)):
                            im.thumbnail((195,155))
                            sheet.paste(im,(i*200,shown*160),im if i==2 else None)
                    shown += 1
        for w in classes:
            for split in splits:
                c = dist[w,split]
                class_stats([w,split,*[c[k] for k in ("eligible","valid","extracted","active")]])
        counts["represented_classes"] = sum(any(dist[w,s]["active"] for s in splits) for w in classes)
        for path in buffers:
            emit(path,schema=META if path.name=="metadata.parquet" else None)
        for k,v in counts.items():
            summary([k,v])
    if shown:
        png(rep/"contact.png",np.array(sheet.crop((0,0,800,shown*160))))
    for path,expected in [(ann/"metadata.parquet",counts["valid_boxes"]-counts["failed"]),
                          (ann/"final_image_manifest.parquet",counts["extracted"]),
                          (a/"metadata/source_manifest.parquet",counts["eligible"]),
                          (a/"metadata/bounding_box_manifest.parquet",counts["valid_boxes"])]:
        if expected and pq.ParquetFile(path).metadata.num_rows != expected:
            raise ValueError(path)
    ok = (counts["inventoried"] == total == counts["eligible"]+counts["excluded"]
          and counts["valid_boxes"] == counts["extracted"]+counts["empty"]+counts["failed"]
          and counts["extracted"] == counts["active_train"]+counts["active_validation"]+counts["duplicate"]+counts["quarantine"]
          and counts["extracted"] and not counts["failed"])
    mode = "Smoke only" if prov["smoke"] else "Production"
    for folder in (a,b):
        card = f"# {folder.name} — {mode}\n\nILSVRC2012 CLS-LOC. Preserve official splits and original licensing. Local research only.\n\n"
        card += ("Physical copies of eligible JPEG and XML files. No links to source directories." if folder==a else
                 "Independent HQ-SAM 2 boxes, C2 and guarded dilation. Native RGBA masters and centred RGB. Use split CSVs for active samples. Flags need review. No ground-truth mask guarantee.")
        write(folder/"DATASET_CARD.md",card.encode())
        write(folder/"README.md",card.encode())
    size = sum(p.stat().st_size for folder in (a,b) for p in folder.rglob("*") if p.is_file())
    size += (b.parent/"state.sqlite").stat().st_size
    prov.update(seconds=time.monotonic()-start,bytes=size,bytes_per_source=size/total,counts=counts)
    report = f"# {mode} — {'checks passed' if ok else 'INCOMPLETE'}\n\n{b.parent}\n\n{size} bytes at audit, {prov['seconds']:.2f} seconds this invocation. Seed 42.\n\n"
    report += "".join(f"- {k} = {v}\n" for k,v in sorted(counts.items()))
    for file in ("DATASET_GENERATION_REPORT.md","DATASET_INTEGRITY_REPORT.md"):
        write(rep/file,report.encode())
    for name in ("SOURCE_DATASET_STATISTICS.csv","EXCLUDED_IMAGES.csv","DATASET_INTEGRITY_REPORT.md"):
        with atomic(a/"reports"/name) as dest, open(rep/name,"rb") as src:
            import shutil
            shutil.copyfileobj(src,dest)
    write(rep/"REPRODUCIBILITY_MANIFEST.json",json.dumps(prov,indent=2).encode())
    print(report)
    if not ok or prov["smoke"] and (counts["excluded"] or counts["empty"]):
        raise RuntimeError("Incomplete audit")
    if prov["smoke"]:
        write(b.parent/"passed.json",json.dumps(prov).encode())
