import unittest
import numpy as np
from ablation import fit, letterbox, rectangle


class Geometry(unittest.TestCase):
    def test_fit(self):
        for size, expected in [((1,1),(5,5)), ((1000,1),(5,1)), ((2,4),(2,5))]:
            self.assertEqual(fit(size, (5,5)), expected)
        with self.assertRaises(ValueError):
            fit((0,1), (5,5))
        rgb = np.ones((2,5,3), np.uint8)
        out = letterbox(rgb, (5,5), resample=0)
        np.testing.assert_equal(rectangle(out, dict(crop_w=5,crop_h=2,pad_top=1,pad_left=0)), rgb)
        self.assertEqual(out.sum(), 30)
