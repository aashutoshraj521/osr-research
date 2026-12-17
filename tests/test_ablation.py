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

    def test_views(self):
        from ablation import matched, composite, exposure
        r = dict(crop_x0=1,crop_y0=1,crop_w=3,crop_h=1,pad_top=1,pad_left=0,
                 source_split="train",source_image_id="a",instance_id="1")
        src = np.full((3,5,3), 17, np.uint8)
        src[1,1] = 0
        m = np.zeros((3,3), bool)
        m[1,::2] = True
        fg = np.zeros_like(src[:,:3])
        fg[1,2] = 17
        natural = matched(src,r,fg,m)
        np.testing.assert_equal(natural[1], src[1,1:4])
        noisy = composite(fg,m,np.full_like(fg,99))
        for view in (natural, noisy):
            np.testing.assert_equal(view[m],fg[m])
        self.assertTrue((noisy[~m]==99).all())
        for view in (natural, fg, noisy):
            np.testing.assert_equal(letterbox(view,(7,7),resample=0)[letterbox(m,(7,7),resample=0)],
                                    letterbox(fg,(7,7),resample=0)[letterbox(m,(7,7),resample=0)])
        with self.assertRaises(ValueError):
            composite(fg,m.astype(int),natural)
        self.assertEqual(exposure([r,dict(r,instance_id="2")])[("train","a")],["1","2"])

    def test_native_tight_rect_v13(self):
        from ablation import matched, composite
        src = np.full((6, 8, 3), 23, np.uint8)
        src[2, 3] = 0  # genuine black foreground pixel
        m = np.zeros((3, 4), dtype=bool)
        m[0, 1] = m[2, 3] = True
        m[1, 1:3] = True
        fg = np.where(m[..., None], src[1:4, 2:6], np.uint8(0))
        rec = dict(
            crop_x0=2, crop_y0=1, crop_w=4, crop_h=3,
            storage_layout="native_tight_rect_v1",
            canvas_size=None, pad_top=None, pad_left=None,
            source_split="train", source_image_id="s1", instance_id="s1__box_00",
        )
        np.testing.assert_equal(rectangle(fg, rec), fg)
        natural = matched(src, rec, fg, m)
        self.assertEqual(natural.shape, (3, 4, 3))
        np.testing.assert_equal(natural, src[1:4, 2:6])
        np.testing.assert_equal(composite(fg, m, natural), natural)
        self.assertTrue(m[1, 1])
        self.assertFalse(fg[1, 1].any())
        # Reject fake non-null square fields under native_tight_rect_v1
        with self.assertRaises(ValueError):
            rectangle(fg, {**rec, "canvas_size": 4})
        with self.assertRaises(ValueError):
            rectangle(fg, {**rec, "pad_top": 0})
        with self.assertRaises(ValueError):
            matched(src, rec, fg, np.zeros((4, 4), dtype=bool))
