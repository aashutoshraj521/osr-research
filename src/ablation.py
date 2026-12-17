"""In-memory transforms only. Callers supply the resampling policy."""
import numpy as np
from PIL import Image


def fit(size, target):
    w, h = size
    W, H = target
    if any(type(n) is not int or n < 1 for n in (w, h, W, H)):
        raise ValueError("Expected positive integer dimensions")
    s = min(W / w, H / h)
    return max(1, min(W, round(w*s))), max(1, min(H, round(h*s)))


def letterbox(rgb, target, *, resample):
    W, H = target
    image = Image.fromarray(rgb)
    w, h = fit(image.size, target)
    out = Image.new(image.mode, target)
    out.paste(image.resize((w, h), resample), ((W-w)//2, (H-h)//2))
    return np.array(out)


def rectangle(canvas, record):
    w, h = record["crop_w"], record["crop_h"]
    if min(w, h) < 1:
        raise ValueError("Invalid native geometry")
    t, l = record.get("pad_top"), record.get("pad_left")
    if record.get("storage_layout") == "native_tight_rect_v1" or t is None or l is None:
        if t is not None or l is not None or record.get("canvas_size") is not None:
            raise ValueError("Invalid native geometry")
        if canvas.shape[:2] != (h, w):
            raise ValueError("Invalid native geometry")
        return canvas.copy()
    s = max(w, h)
    if canvas.shape[:2] != (s, s) or (t, l) != ((s - h) // 2, (s - w) // 2):
        raise ValueError("Invalid native geometry")
    return canvas[t:t+h, l:l+w].copy()


def composite(foreground, mask, background):
    if (foreground.shape != background.shape or foreground.shape != mask.shape + (3,)
            or mask.ndim != 2 or mask.dtype != np.bool_
            or foreground.dtype != np.uint8 or background.dtype != np.uint8):
        raise ValueError("Expected aligned uint8 RGB and boolean mask")
    return np.where(mask[..., None], foreground, background)


def matched(source, record, foreground, mask):
    """Source is EXIF-normalized RGB from storage.decode."""
    x, y = record["crop_x0"], record["crop_y0"]
    w, h = record["crop_w"], record["crop_h"]
    t, l = record.get("pad_top"), record.get("pad_left")
    if min(x, y) < 0 or x+w > source.shape[1] or y+h > source.shape[0]:
        raise ValueError("Crop outside source")
    rectangle(foreground, record)
    if t is None or l is None:
        if mask.shape != (h, w):
            raise ValueError("Invalid native geometry")
        natural = source[y:y+h, x:x+w].copy()
    else:
        natural = np.zeros_like(foreground)
        natural[t:t+h, l:l+w] = source[y:y+h, x:x+w]
    if not np.array_equal(composite(natural, mask, np.zeros_like(natural)), foreground):
        raise ValueError("Foreground or background mismatch")
    return natural


def exposure(records):
    groups, seen = {}, set()
    for r in records:
        iid = r["instance_id"]
        if iid in seen:
            raise ValueError("Duplicate instance")
        seen.add(iid)
        groups.setdefault((r["source_split"], r["source_image_id"]), []).append(iid)
    return groups
