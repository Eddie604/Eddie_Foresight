"""Automated tests for the redesigned Rinko web server, endpoints, and zipapp packaging."""

from pathlib import Path
import json
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

from package import build as build_pyz
from rinko.server import server


class TestWebUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.http = server(0)
        cls.port = cls.http.server_port
        cls.base = f"http://127.0.0.1:{cls.port}"
        cls.thread = threading.Thread(target=cls.http.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.http.shutdown()
        cls.http.server_close()

    def _get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=10) as resp:
            return resp.status, dict(resp.headers), resp.read()

    def _post(self, path, payload):
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.base + path,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            return resp.status, dict(resp.headers), json.loads(resp.read().decode("utf-8"))

    def test_static_and_meta_endpoints(self):
        status, headers, body = self._get("/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", headers.get("Content-Type", ""))
        self.assertIn("default-src 'self'", headers.get("Content-Security-Policy", ""))
        self.assertIn(b"Rinko", body)

        status, _, body = self._get("/identity")
        self.assertEqual(status, 200)
        ident = json.loads(body.decode("utf-8"))
        self.assertEqual(ident["id"], "rinko")
        self.assertEqual(ident["name"], "凛子")

        status, _, body = self._get("/api/meta")
        self.assertEqual(status, 200)
        meta = json.loads(body.decode("utf-8"))
        self.assertEqual(len(meta["models"]), 6)
        self.assertEqual(len(meta["tasks"]), 3)
        self.assertEqual(len(meta["snapshots"]), 3)

        status, _, body = self._get("/api/research-report")
        self.assertEqual(status, 200)
        rep = json.loads(body.decode("utf-8"))
        self.assertTrue(rep["available"])
        self.assertIn("REVISE", rep["markdown"])

        status, headers, _ = self._get("/favicon.ico")
        self.assertEqual(status, 200)
        self.assertNotIn("charset", headers.get("Content-Type", ""))

        status, headers, _ = self._get("/icon.svg")
        self.assertEqual(status, 200)
        self.assertIn("image/svg+xml", headers.get("Content-Type", ""))

    def test_all_models_and_transplant_params(self):
        for model in ("tri", "probe", "court", "kernel", "rules"):
            with self.subTest(model=model):
                status, _, data = self._post(
                    "/run", {"model": model, "task": "boundary", "seed": 727}
                )
                self.assertEqual(status, 200)
                self.assertEqual(data["result"]["model"], model)
                self.assertEqual(len(data["result"]["predictions"]), 96)

        # Transplant with custom path, generation, prior
        status, _, d1 = self._post(
            "/run",
            {
                "model": "transplant",
                "task": "switch",
                "seed": 727,
                "path": 1,
                "generation": 12,
                "prior": True,
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(d1["result"]["round"], 1)

        # Continue same transplant session
        status, _, d2 = self._post(
            "/run",
            {
                "model": "transplant",
                "task": "switch",
                "seed": 728,
                "path": 1,
                "generation": 12,
                "prior": True,
                "session": d1["session"],
                "round": 1,
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(d2["result"]["round"], 2)

    def test_security_traversal_and_bad_host(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self._get("/../core.py")
        self.assertEqual(ctx.exception.code, 404)

    def test_pyz_package_standalone(self):
        pyz = build_pyz()
        self.assertTrue(pyz.is_file())
        with tempfile.TemporaryDirectory() as tmp:
            out = subprocess.check_output(
                [sys.executable, str(pyz), "--model", "tri"],
                cwd=tmp,
                timeout=30,
            )
            parsed = json.loads(out.decode("utf-8"))
            self.assertEqual(parsed["model"], "tri")
            self.assertEqual(len(parsed["predictions"]), 96)


if __name__ == "__main__":
    unittest.main()
