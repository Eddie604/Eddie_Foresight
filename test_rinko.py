"""Regression against the supplied reference distribution, plus core invariants."""

from pathlib import Path
import sys, subprocess, hashlib, json, unittest
from rinko.core import Rinko, MODELS, native


class TestRinko(unittest.TestCase):
    def test_reference(self):
        for model in MODELS:
            with self.subTest(model=model):
                old = json.loads(
                    subprocess.check_output(
                        [
                            sys.executable,
                            "research/Foresight-Triad.pyz",
                            "--model",
                            model,
                        ]
                    )
                )
                a = Rinko(model)
                got = json.loads(json.dumps(a.demo(), default=native))
                self.assertEqual(got["agent"]["name"], "凛子")
                self.assertEqual(got["agent"]["id"], "rinko")
                self.assertEqual({k: got[k] for k in old}, old)
                self.assertEqual(
                    got["credits"], sum(z["price"] for z in got["observations"])
                )
                self.assertTrue(
                    set(tuple(z["input"]) for z in got["observations"]).isdisjoint(
                        map(tuple, got["inputs"])
                    )
                )
                self.assertEqual(a.demo(728, "switch")["round"], 2)

    def test_isolated(self):
        a = Rinko()
        b = Rinko()
        a.demo()
        self.assertEqual(b.memory["terms"], [])
        self.assertEqual(a.round, 1)
        with self.assertRaises(ValueError):
            b.solve([0, 0], [], None, None)
        with self.assertRaises(ValueError):
            b.solve([0, 6], [[[0] * 8, 1]] * 16, None, None)
        self.assertEqual(b.round, 0)

    def test_provenance(self):
        folder = Path("research")
        for name in ("MANIFEST.sha256", "first.lock", "second.lock", "third.lock"):
            for line in (folder / name).read_text(encoding="utf8").splitlines():
                digest, f = line.split(None, 1)
                self.assertEqual(
                    hashlib.sha256((folder / f).read_bytes()).hexdigest(), digest, f
                )

    def test_lab(self):
        from rinko.server import Lab

        lab = Lab()
        opts = dict(model="tri", task="boundary", seed=727)
        r = json.loads(lab.run(opts))
        self.assertEqual(r["result"]["round"], 1)
        opts.update(session=r["session"], round=1, seed=728)
        step = json.loads(lab.run(opts))
        self.assertEqual(step["result"]["round"], 2)
        with self.assertRaises(ValueError):
            lab.run(opts)


if __name__ == "__main__":
    unittest.main()
