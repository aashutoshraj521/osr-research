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
    s = max(w, h)
    t, l = record["pad_top"], record["pad_left"]
    if min(w, h) < 1 or canvas.shape[:2] != (s, s) or (t, l) != ((s-h)//2, (s-w)//2):
        raise ValueError("Invalid native geometry")
    return canvas[t:t+h, l:l+w].copy()
