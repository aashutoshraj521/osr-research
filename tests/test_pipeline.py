import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))

import unittest
import tempfile
import json
import sqlite3
from build import duplicate_index
from vision import np, seed, prepare, expand, filter_mask, crop, centre
from instance import extract, verify, review, META
from storage import parse, project, decode


class Fixture:
    def predict(self, box):
        mask = np.zeros((12,12), bool)
        mask[2:9,3:6] = True
        return mask,.8,.8

    def features(self,*args):
        raise AssertionError("single component must bypass DINO")


class Tests(unittest.TestCase):
    def test_padding_and_black(self):
        for h,w in ((9,4),(3,10),(5,5),(2,9),(1,1)):
            rgb = np.full((h+4,w+5,3),103,np.uint8)
            m = np.zeros(rgb.shape[:2],bool)
            m[1:1+h,2:2+w] = True
            rgb[1,2] = 0
            if min(h,w)>2:
                m[2,3] = False
            box, rgba = crop(rgb,m)
            self.assertEqual(box,[2,1,2+w,1+h])
            im,mask,(t,b,l,r) = centre(rgba)
            self.assertEqual(mask.shape,(max(h,w),)*2)
            self.assertEqual((t,l),((max(h,w)-h)//2,(max(h,w)-w)//2))
            self.assertIn(b-t,(0,1))
            self.assertIn(r-l,(0,1))
            self.assertTrue(mask[t,l])
            self.assertFalse(im[~mask].any())
            np.testing.assert_array_equal(im[mask],rgb[m])
            np.testing.assert_array_equal(mask[t:t+h,l:l+w],m[1:1+h,2:2+w])

    def test_dilation(self):
        for n,r in [(1,0),(4095,0),(4096,1),(32767,1),(32768,2)]:
            m = np.zeros((132,260),bool)
            m[2:130,2:258] = (np.arange(32768)<n).reshape(128,256)
            rejected = np.zeros_like(m)
            rejected[2,0] = True
            e, radius = expand(m,rejected)
            self.assertEqual(radius,r)
            self.assertFalse(e[2,0])
            self.assertFalse(e[0,0])
            self.assertEqual(e[1,1],r==2)
            self.assertTrue(e[m].all())

    def test_parts(self):
        m = np.zeros((10,12),bool)
        m[1,1] = m[2,2] = True
        m[5:9,5:9] = True
        m[0,10] = True
        def vectors(rgb,lab,order):
            v = np.zeros((3,1536),np.float16)
            v[0,0] = 1
            v[1,:2] = [.31,.9507]
            v[2,1] = 1
            return v
        rgb = np.zeros((*m.shape,3),np.uint8)
        flags = []
        f,rows,archive = filter_mask(rgb,m,[0,0,3,3],[],"id",vectors,flags)
        self.assertEqual([a["area"] for a in rows],[2,16,1])
        self.assertEqual(f.sum(),18)
        self.assertIn("SIMILARITY_UNCERTAIN",flags)
        self.assertEqual(len(archive),3)
        x,w = prepare(rgb,f)
        self.assertEqual(x.shape,(3,518,518))
        self.assertEqual(w.shape,(1369,))
        self.assertGreater(w.sum(),0)

    def test_xml(self):
        obj = "<object><name>n00000001</name><bndbox><xmin>1</xmin><ymin>2</ymin><xmax>4</xmax><ymax>5</ymax></bndbox></object>"
        xml = "<annotation><size><width>10</width><height>8</height></size>"+obj.replace("4","1")+obj+obj.replace("n0","n1")+"</annotation>"
        boxes,issues = parse(xml,"id","n00000001",(20,16),6)
        self.assertEqual(boxes[0]["xy"],[6,2,12,8])
        self.assertEqual(boxes[0]["ordinal"],1)
        self.assertEqual(len(issues),2)
        with self.assertRaises(ValueError):
            project([1,1,3,3],(5,7),(7,5),6)
        with self.assertRaises(OSError):
            decode(b"corrupt")

    def test_seed(self):
        def key(i):
            return seed("op",instance=str(i),run="a",epoch=5,stream="cpu")
        self.assertEqual(list(map(key,range(10))),list(map(key,reversed(range(10))))[::-1])
        self.assertNotEqual(seed("op",epoch=1),seed("op",epoch=2))

    def test_integrity_and_duplicates(self):
        self.assertEqual(len(META),60)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            boxes = [dict(instance_id=f"s__box_{i:02d}",idx=i,raw=[1,1,10,10],xy=[1,1,10,10],
                          corrected=False,truncated=False) for i in range(2)]
            src = dict(source_image_id="s",split="train",wnid="n00000001",boxes=boxes,sha="x",dhash="y",warning=False,corrected=False)
            rows = [extract(Fixture(),root,np.zeros((12,12,3),np.uint8),src,b,{"n00000001":[1,"test"]}) for b in boxes]
            review(root,rows,True,True)
            self.assertEqual([r["final"]["disposition"] for r in rows],["quarantine","duplicate"])
            verify(root,rows[0])
            (root/rows[0]["final"]["mask"]).write_bytes(b"invalid")
            with self.assertRaises(IOError):
                verify(root,rows[0])

    def test_hamming(self):
        db = sqlite3.connect(":memory:")
        db.execute("CREATE TABLE sources(id text,data text)")
        for i,h in enumerate((0,0,15,511)):
            db.execute("INSERT INTO sources VALUES(?,?)",(str(i),json.dumps(dict(error="",split="train" if i else "validation",sha=str(h),dhash=f"{h:016x}"))))
        duplicate_index(db)
        self.assertEqual(db.execute("SELECT count(*),sum(crossing) FROM pairs").fetchone(),(3,1))


if __name__ == "__main__":
    unittest.main()
