from pathlib import Path
import io
import sys
import tarfile
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from storage import atomic, tar_images, _safe_member_filename


def archive(name, data):
    result = io.BytesIO()
    with tarfile.open(fileobj=result, mode="w") as tf:
        info = tarfile.TarInfo(name)
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    return result.getvalue()


class Archives(unittest.TestCase):
    def test_tar_slices(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"local.tar"
            data = b"unaltered bytes"
            path.write_bytes(archive("n12345678.tar",archive("n12345678_3.JPEG",data)))
            self.assertEqual(next(tar_images(path,"train")).read_bytes(),data)
            path.write_bytes(archive("ILSVRC2012_val_00000001.JPEG",data))
            self.assertEqual(next(tar_images(path,"validation")).read_bytes(),data)
            for name in ("../bad", "/bad", "x/../../bad", "C:/bad"):
                with self.assertRaises(ValueError):
                    _safe_member_filename(name)

    def test_interrupted_write(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"final.png"
            path.write_bytes(b"prior")
            with self.assertRaises(InterruptedError):
                with atomic(path) as f:
                    f.write(b"partial")
                    raise InterruptedError
            self.assertEqual(path.read_bytes(),b"prior")
            self.assertFalse(path.with_suffix(".png.part").exists())
