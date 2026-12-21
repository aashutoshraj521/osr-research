"""CPU-only source decoding and annotation projection shared with the dataset audit."""

import io
import warnings

import numpy as np
from PIL import Image, ImageOps


def decode_evidence(data):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with Image.open(io.BytesIO(data)) as image:
            image.verify()
        with Image.open(io.BytesIO(data)) as image:
            size = image.size
            image_format = image.format
            orientation = image.getexif().get(274, 1)
            rgb = np.array(ImageOps.exif_transpose(image).convert("RGB"))
    return rgb, size, orientation, image_format, tuple(str(w.message) for w in caught)


def decode(data):
    rgb, size, orientation, _, warnings = decode_evidence(data)
    return rgb, size, orientation, bool(warnings)


def project(box, size, xml_size, orientation):
    width, height = size
    if box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError("NONPOSITIVE_BOX")
    if orientation not in range(1, 9) or (
        orientation >= 5 and width != height and xml_size == (height, width)
    ):
        raise ValueError("EXIF_FRAME_AMBIGUOUS")
    x, y, u, v = [
        max(0, min(dimension - int(index < 2), round(coordinate * (dimension / xml_dimension))))
        for index, (coordinate, dimension, xml_dimension) in enumerate(
            zip(box, size * 2, xml_size * 2)
        )
    ]
    if u <= x or v <= y:
        raise ValueError("INVALID_BOX")
    if orientation in (2, 3, 7, 8):
        x, u = width - u, width - x
    if orientation in (3, 4, 6, 7):
        y, v = height - v, height - y
    return [y, x, v, u] if orientation >= 5 else [x, y, u, v]
