"""Atomic, checksummed numerical packages. Loading never executes Python objects."""

import hashlib
import io
import json
import zipfile

import numpy as np

from standard_vit.repro import atomic_write


def write_package(path, metadata, arrays):
    def write(stream):
        manifest = {}
        with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_STORED) as archive:
            for key, array in sorted(arrays.items()):
                if not key.isidentifier():
                    raise ValueError(f"Invalid parameter name: {key}")
                value = np.asarray(array)
                if value.dtype.kind not in "fiu" or not np.isfinite(value).all():
                    raise ValueError(f"Nonfinite or unsupported parameter: {key}")
                payload = io.BytesIO()
                np.save(payload, value, allow_pickle=False)
                data = payload.getbuffer()
                manifest[key] = hashlib.sha256(data).hexdigest()
                archive.writestr(f"{key}.npy", data)
            archive.writestr("manifest.json", json.dumps(
                {"schema": 1, "metadata": metadata, "arrays": manifest}, sort_keys=True, allow_nan=False))

    atomic_write(path, write)


def read_package(path, *, max_bytes=512 * 1024**2):
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        names = {item.filename for item in entries}
        if (len(entries) != len(names) or sum(item.file_size for item in entries) > max_bytes
                or "manifest.json" not in names):
            raise ValueError("Invalid numerical package or uncompressed payload exceeds limit")
        manifest = json.loads(archive.read("manifest.json"))
        if manifest["schema"] != 1 or not isinstance(manifest["arrays"], dict):
            raise ValueError("Invalid numerical package schema")
        if names != {"manifest.json", *(f"{key}.npy" for key in manifest["arrays"])}:
            raise ValueError("Unexpected numerical package members")
        arrays = {}
        for key, expected in manifest["arrays"].items():
            if not key.isidentifier():
                raise ValueError(f"Invalid parameter name: {key}")
            data = archive.read(f"{key}.npy")
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Parameter checksum mismatch: {key}")
            stream = io.BytesIO(data)
            version = np.lib.format.read_magic(stream)
            if version != (1, 0):
                raise ValueError(f"Unsupported NumPy array format: {key}")
            shape, order, dtype = np.lib.format.read_array_header_1_0(stream)
            from math import prod

            if dtype.kind not in "fiu" or prod(shape) * dtype.itemsize != len(data) - stream.tell():
                raise ValueError(f"Invalid array shape or dtype: {key}")
            array = np.frombuffer(data, dtype=dtype, offset=stream.tell()).reshape(
                shape, order="F" if order else "C")
            if not np.isfinite(array).all():
                raise ValueError(f"Invalid numerical parameter: {key}")
            arrays[key] = array
    return manifest["metadata"], arrays
