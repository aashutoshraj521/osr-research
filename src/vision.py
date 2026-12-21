"""Native geometry and frozen CUDA inference."""
import hashlib
import json
import random
import sys
from pathlib import Path

import torch
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, label, binary_fill_holes

SAM = "sam2.1_hq_hiera_large.pt"
DINO = "vit_giant_patch14_dinov2.safetensors"
ARCH = "vit_giant_patch14_dinov2.lvd142m"
HASH = {SAM: "03b8be4b4f282c3d7365715a033918d9ac67cbc597660ccc274448aa1c8cdb05",
        DINO: "949077749c7a414f3443a007cf021d085bc11deb0b08959a6e32e170b1e8e359"}
SAM_HASH = {SAM: HASH[SAM]}


def expected_hashes(filtering_strategy: str = "C0") -> dict[str, str]:
    strategy = str(filtering_strategy)
    if strategy == "C0":
        return dict(SAM_HASH)
    if strategy == "C2":
        return dict(HASH)
    raise ValueError(f"Unsupported filtering_strategy: {filtering_strategy!r}")


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def seed(operation, source="", instance="", run="", epoch=None, stream=""):
    key = json.dumps([42, operation, source, instance, run, epoch, stream],
                     ensure_ascii=False, separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "big")


def initialize():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def bounds(mask):
    y, x = np.nonzero(mask)
    if not len(x):
        raise ValueError("Empty foreground")
    return list(map(int, (x.min(), y.min(), x.max()+1, y.max()+1)))


def region(box):
    x, y, u, v = box
    return np.s_[y:v, x:u]


def crop(rgb, mask):
    box = bounds(mask)
    sl = region(box)
    m = mask[sl]
    rgba = np.zeros((*m.shape, 4), np.uint8)
    rgba[m, :3] = rgb[sl][m]
    rgba[m, 3] = 255
    return box, rgba


def centre(rgba):
    h, w = rgba.shape[:2]
    s = max(h, w)
    t, l = (s-h)//2, (s-w)//2
    canvas = np.zeros((s, s, 4), np.uint8)
    canvas[t:t+h, l:l+w] = rgba
    return canvas[:, :, :3], canvas[:, :, 3] > 0, (t, s-h-t, l, s-w-l)


def expand(f, rejected):
    a = int(f.sum())
    r = int(a >= 4096) + int(a >= 32768)
    e = (distance_transform_edt(~f) <= r if r else f.copy()) & ~rejected
    if (f & ~e).any() or (e & rejected).any():
        raise ValueError("Guard failure")
    return e, r


def geometry(m):
    holes = binary_fill_holes(m) & ~m
    return label(m, np.ones((3, 3)))[1], label(holes)[1]


def prepare(rgb, m):
    sl = region(bounds(m))
    m = m[sl]
    a = rgb[sl].astype(np.float32)/255
    a -= np.float32([.485, .456, .406])
    a /= np.float32([.229, .224, .225])
    a[~m] = 0
    h, w = m.shape
    scale = 518/max(h, w)
    w, h = [max(1, min(518, round(n*scale))) for n in (w, h)]
    t, l = (518-h)//2, (518-w)//2
    x = np.zeros((518, 518, 3), np.float32)
    mask = np.zeros((518, 518), np.float32)
    x[t:t+h, l:l+w] = cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    mask[t:t+h, l:l+w] = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_NEAREST)
    patches = mask.reshape(37, 14, 37, 14)
    weights = patches.mean((1, 3))
    if weights.sum() < 1e-6:
        weights = patches.max((1, 3))
    if weights.sum() < 1e-6:
        weights[18, 18] = 1
    return x.transpose(2, 0, 1), weights.ravel()


class Models:
    def __init__(self, repo, weights, *, filtering_strategy: str = "C0"):
        strategy = str(filtering_strategy)
        if strategy not in ("C0", "C2"):
            raise ValueError(f"Unsupported filtering_strategy: {filtering_strategy!r}")
        repo = Path(repo)
        weights = Path(weights)
        for name, digest in expected_hashes(strategy).items():
            if sha(weights/name) != digest:
                raise ValueError(name)
        sys.path.insert(0, str(repo))
        import sam2
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        if not Path(sam2.__file__).resolve().is_relative_to(repo.resolve()):
            raise ImportError("Wrong SAM package")
        self.filtering_strategy = strategy
        self.sam = SAM2ImagePredictor(build_sam2(
            "configs/sam2.1/sam2.1_hq_hiera_l.yaml", str(weights/SAM),
            device="cuda", mode="eval", apply_postprocessing=True))
        if strategy == "C0":
            self.net = None
        else:
            import timm
            self.net = timm.create_model(ARCH, pretrained=False, checkpoint_path=str(weights/DINO))
            self.net.eval().requires_grad_(False).cuda()

    @torch.inference_mode()
    def encode(self, rgb):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            self.sam.set_image(rgb)

    @torch.inference_mode()
    def predict(self, box):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            masks, scores, z = self.sam.predict(box=np.float32(box), multimask_output=False, hq_token_only=False)
        return masks.squeeze() > .5, float(scores.squeeze()), float((z > 1).sum()/max(1, (z > -1).sum()))

    @torch.inference_mode()
    def features(self, rgb, labels, order):
        if self.net is None or self.filtering_strategy == "C0":
            raise RuntimeError("DINOv2 feature extraction is disabled under C0")
        out = []
        for start in range(0, len(order), 32):
            batch = [prepare(rgb, labels == k) for k in order[start:start+32]]
            x, w = [torch.from_numpy(np.stack(a)).cuda() for a in zip(*batch)]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                tokens = self.net.forward_features(x).float()[:, 1:, :]
            w = w.unsqueeze(-1)
            pooled = (tokens*w).sum(1)/w.sum(1).clamp(min=1e-6)
            out.append(torch.nn.functional.normalize(pooled, dim=-1).cpu().numpy().astype(np.float16))
        return np.concatenate(out)


def filter_mask(rgb, raw, box, peers, iid, features, flags, *, filtering_strategy: str | None = None):
    if filtering_strategy is None:
        strategy = "C0" if features is None else "C2"
    else:
        strategy = str(filtering_strategy)
        if strategy not in ("C0", "C2"):
            raise ValueError(f"Unsupported filtering_strategy: {filtering_strategy!r}")
        if strategy == "C0" and features is not None:
            raise ValueError("DINOv2 feature extractor must be None under C0")

    n, lab, stats, centroids = cv2.connectedComponentsWithStats(raw.astype(np.uint8), connectivity=8)
    inside = np.bincount(lab[region(box)].ravel(), minlength=n)
    area = stats[:, 4]
    order = sorted(range(1, n), key=lambda i: (-area[i], -inside[i]))
    if not order:
        flags.append("EMPTY_MASK")
        return raw.copy(), [], {}
    ref = max(range(1, n), key=lambda i: (inside[i], area[i]))
    if ref != order[0]:
        flags.append("REF_DIFFERS_FROM_GLOBAL_LARGEST")
    order.remove(ref)
    if order and area[order[0]] >= .8*area[ref]:
        flags.append("NEAR_TIE_COMPONENT")
    order.insert(0, ref)
    peer = np.zeros_like(raw)
    for b in peers:
        peer[region(b)] = True
    peer[region(box)] = False
    if not inside[ref]:
        flags.append("ZERO_IN_BOX")
    if inside[ref] < .5*area[ref]:
        flags.append("LOW_REFERENCE_OVERLAP")
    if area[ref] < .5*raw.sum():
        flags.append("LOW_REFERENCE_FRACTION")
    rx = int(stats[ref, cv2.CC_STAT_LEFT])
    ry = int(stats[ref, cv2.CC_STAT_TOP])
    rw = int(stats[ref, cv2.CC_STAT_WIDTH])
    rh = int(stats[ref, cv2.CC_STAT_HEIGHT])
    ref_sl = np.s_[ry:ry + rh, rx:rx + rw]
    if (peer[ref_sl] & (lab[ref_sl] == ref)).sum() >= .25*area[ref]:
        flags.append("PEER_INTRUSION")

    distance_crop = None
    rx0 = ry0 = 0
    if n > 2:
        rx0 = int(stats[1:, cv2.CC_STAT_LEFT].min())
        ry0 = int(stats[1:, cv2.CC_STAT_TOP].min())
        rx1 = int((stats[1:, cv2.CC_STAT_LEFT] + stats[1:, cv2.CC_STAT_WIDTH]).max())
        ry1 = int((stats[1:, cv2.CC_STAT_TOP] + stats[1:, cv2.CC_STAT_HEIGHT]).max())
        distance_crop = distance_transform_edt(lab[ry0:ry1, rx0:rx1] != ref)

    if strategy == "C0":
        filtered = raw.copy()
        assert np.array_equal(filtered, raw)
        rejected = np.zeros_like(raw, dtype=bool)
        assert not rejected.any()
        rows = []
        for j, k in enumerate(order):
            cid = f"{iid}__comp_{j+1:03d}"
            x = int(stats[k, cv2.CC_STAT_LEFT])
            y = int(stats[k, cv2.CC_STAT_TOP])
            w = int(stats[k, cv2.CC_STAT_WIDTH])
            h = int(stats[k, cv2.CC_STAT_HEIGHT])
            sl = np.s_[y:y + h, x:x + w]
            comp_crop = lab[sl] == k
            if area[k] < 25:
                flags.append("SMALL_COMPONENT")
            dist_val = (
                float(distance_crop[y - ry0:y + h - ry0, x - rx0:x + w - rx0][comp_crop].min())
                if (j and distance_crop is not None) else 0.0
            )
            rows.append(dict(
                id=cid, label=k, area=int(area[k]), inside=int(inside[k]),
                box=[x, y, x + w, y + h], centroid=centroids[k].tolist(),
                peer=int((peer[sl] & comp_crop).sum()), distance=dist_val,
                score=None, keep=True, reason="PASS_C0_RAW_MASK_ALL_COMPONENTS",
            ))
        return filtered, rows, {}

    if n > 2 and features is None:
        raise ValueError("DINOv2 feature extractor is required under C2 when n > 2")
    vectors = features(rgb, lab, order) if n > 2 else None
    if vectors is not None:
        if vectors.shape != (n-1, 1536) or vectors.dtype != np.float16 or not np.isfinite(vectors).all():
            raise ValueError("Invalid DINO features")
        v = vectors.astype(np.float32)
    f = np.zeros_like(raw, dtype=bool)
    rows, archive = [], {}
    for j, k in enumerate(order):
        cid = f"{iid}__comp_{j+1:03d}"
        x = int(stats[k, cv2.CC_STAT_LEFT])
        y = int(stats[k, cv2.CC_STAT_TOP])
        w = int(stats[k, cv2.CC_STAT_WIDTH])
        h = int(stats[k, cv2.CC_STAT_HEIGHT])
        sl = np.s_[y:y + h, x:x + w]
        comp_crop = lab[sl] == k
        if vectors is not None:
            archive[cid] = vectors[j]
        score = None
        if j:
            score = float(np.dot(v[0], v[j])/max(1e-12, np.linalg.norm(v[0])*np.linalg.norm(v[j])))
            if .260 <= score < .340:
                flags.append("SIMILARITY_UNCERTAIN")
        if area[k] < 25:
            flags.append("SMALL_COMPONENT")
        keep = not j or score >= .300
        if keep:
            f[sl] |= comp_crop
        dist_val = (
            float(distance_crop[y - ry0:y + h - ry0, x - rx0:x + w - rx0][comp_crop].min())
            if (j and distance_crop is not None) else 0.0
        )
        rows.append(dict(
            id=cid, label=k, area=int(area[k]), inside=int(inside[k]),
            box=[x, y, x + w, y + h], centroid=centroids[k].tolist(),
            peer=int((peer[sl] & comp_crop).sum()), distance=dist_val,
            score=score, keep=keep,
            reason="ACCEPTED_REFERENCE" if not j else "ACCEPTED_SIMILARITY" if keep else "REJECTED_LOW_SIMILARITY",
        ))
    return f, rows, archive
