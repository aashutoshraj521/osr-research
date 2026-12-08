"""Loopback only. Exercise real process exits, retries and validator failures."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SCRIPT = Path(__file__).resolve().parents[1]/"scripts/download_imagenet.py"
DATA = bytes(range(256))*18000
CHUNK = 4*1024*1024


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_HEAD(self):
        self.send_response(200)
        self.send_header("Content-Length",str(len(DATA)))
        self.end_headers()

    def do_GET(self):
        start = int(self.headers["Range"].split("=")[1][:-1])
        self.server.calls.append((start,self.headers.get("If-Range")))
        mode = self.server.mode
        if mode=="pause":
            (self.server.root/"STOP").touch()
        if mode=="416":
            self.send_error(416)
            return
        if mode=="expire":
            self.send_error(403)
            return
        if mode=="ignore":
            start=0
        self.send_response(200 if mode=="ignore" else 206)
        self.send_header("ETag",'"changed"' if mode=="changed" else '"stable"')
        self.send_header("Content-Length",str(len(DATA)-start))
        if mode!="ignore":
            self.send_header("Content-Range",f"bytes {start+int(mode=='wrong')}-{len(DATA)-1}/{len(DATA)}")
        self.end_headers()
        body = DATA[start:]
        if mode in ("interrupt","retry"):
            body = DATA[:CHUNK]
            self.server.mode="normal"
        if mode=="corrupt":
            body = body[:-1]+b"X"
        try:
            self.wfile.write(body)
        except OSError:
            pass


class Recovery(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.server = ThreadingHTTPServer(("127.0.0.1",0), Handler)
        self.server.calls=[]
        self.server.root=self.root
        self.server.mode="normal"
        thread = threading.Thread(target=self.server.serve_forever,daemon=True)
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.plan = self.root/"plan.json"
        entry = dict(filename="fixture.bin",provider="127.0.0.1",expected_bytes=len(DATA),
                     sha256=hashlib.sha256(DATA).hexdigest(),url_env="OSR_TEST_URL")
        self.plan.write_text(json.dumps(dict(resources=[entry])))
        self.part = self.root/"partial/fixture.bin.part"
        self.final = self.root/"completed/fixture.bin"
        self.manifest = self.root/"download_manifest.json"

    def command(self, action="run", fail=False, retries=0):
        url=f"http://127.0.0.1:{self.server.server_port}/fixture?token=SECRET"
        result = subprocess.run([sys.executable,str(SCRIPT),action,"--root",str(self.root),
                                 "--approved","--plan",str(self.plan),"--retries",str(retries)],
                                env=dict(os.environ,OSR_TEST_URL=url),capture_output=True,timeout=45)
        self.assertEqual(result.returncode!=0,fail,result.stderr)
        self.assertNotIn("SECRET",self.manifest.read_text())
        self.assertNotIn(b"SECRET",result.stdout+result.stderr)

    def test_resume_across_processes(self):
        self.server.mode="interrupt"
        self.command(fail=True)
        self.assertEqual(self.part.read_bytes(),DATA[:CHUNK])
        self.assertFalse(self.final.exists())
        for mode in ("ignore","changed","wrong","416","expire"):
            self.server.mode=mode
            self.command(fail=True)
            self.assertEqual(self.part.read_bytes(),DATA[:CHUNK])
            self.assertFalse(self.final.exists())
        self.server.mode="normal"
        self.command()
        self.assertEqual(self.server.calls[-1],(CHUNK,'"stable"'))
        self.assertEqual(self.final.read_bytes(),DATA)
        self.assertFalse(self.part.exists())
        calls=len(self.server.calls)
        self.command()
        self.command("verify")
        self.command("status")
        self.assertEqual(len(self.server.calls),calls)
        self.final.write_bytes(b"broken")
        self.command("verify",fail=True)

    def test_discover_pause_resume(self):
        plan=json.loads(self.plan.read_text())
        entry=plan["resources"][0]
        entry["maximum_bytes"]=entry.pop("expected_bytes")
        self.plan.write_text(json.dumps(plan))
        self.server.mode="pause"
        self.command()
        state=json.loads(self.manifest.read_text())["fixture.bin"]
        self.assertEqual(state["status"],"paused")
        self.assertEqual(state["expected_bytes"],len(DATA))
        self.server.mode="normal"
        self.command()
        self.assertEqual(self.final.read_bytes(),DATA)

    def test_retry(self):
        self.server.mode="retry"
        self.command(retries=1)
        self.assertEqual(self.server.calls,[(0,None),(CHUNK,'"stable"')])
        self.assertEqual(self.final.read_bytes(),DATA)

    def test_corrupt(self):
        self.server.mode="corrupt"
        self.command(fail=True)
        self.assertTrue(self.part.exists())
        self.assertFalse(self.final.exists())

    def test_local_corruption(self):
        self.server.mode="interrupt"
        self.command(fail=True)
        self.part.write_bytes(b"z"*CHUNK)
        self.command(fail=True)
        self.assertEqual(len(self.server.calls),1)
        self.assertFalse(self.final.exists())


if __name__=="__main__":
    unittest.main()
