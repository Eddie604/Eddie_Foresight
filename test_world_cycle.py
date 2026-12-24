import json
import unittest
import numpy as np
from rinko.world_cycle import WorldCycle, MODES


class TestWorldCycle(unittest.TestCase):
    def test_budget(self):
        w = WorldCycle(budget=3)
        with self.assertRaises(RuntimeError):
            w.finish()
        for _ in range(3):
            k = w.ask()
            self.assertEqual(k, w.ask())
            self.assertEqual(k, w.question["action"])
            with self.assertRaises(ValueError):
                w.observe(k, float("nan"))
            with self.assertRaises(ValueError):
                w.observe(k + 1, 2.0)
            w.observe(k, 1.0)
        with self.assertRaises(RuntimeError):
            w.ask()
        a = w.finish()
        self.assertEqual(a["cost"]["queries"], 3)
        self.assertEqual(a, w.finish())
        json.dumps(a, allow_nan=False)

    def test_frozen_memory(self):
        for mode in MODES:
            a = WorldCycle(mode=mode)
            for _ in range(12):
                j = a.ask()
                a.observe(j, np.sin(j * 0.08))
            result = a.finish()
            source = json.dumps(result["memory"])
            b = WorldCycle(memory=result["memory"], mode=mode)
            c = WorldCycle(memory=json.loads(source), mode=mode)
            for _ in range(14):
                j = b.ask()
                self.assertEqual(j, c.ask())
                for w in [b, c]:
                    w.observe(j, np.cos(j * 0.13))
            np.testing.assert_allclose(b.predict(), c.predict())
            nxt = b.finish()
            if mode == "modify":
                self.assertEqual(nxt["committed_before"], result["decision"])
                self.assertEqual(
                    nxt["decision"]["previous"], result["decision"]["next"]
                )
            if mode == "cold":
                self.assertEqual(result["memory"], {})
            if mode in ("modify", "tools"):
                self.assertTrue(result["memory"]["coordinates"])
            self.assertEqual(json.dumps(result["memory"]), source)

    def test_abrupt_change(self):
        w = WorldCycle()
        for i in range(20):
            k = w.ask()
            w.observe(k, 1.0 if i < 10 else -1.0)
        self.assertTrue(w.finish()["trace"][10]["reset"])
        self.assertLess(np.median(w.predict()), -0.9)

    def test_trace_accounting(self):
        from studies.worlds import LOCK, fingerprint
        from pathlib import Path

        self.assertEqual(
            fingerprint(Path(__file__).parent / "rinko/world_cycle.py"), LOCK
        )
        data = json.loads((Path(__file__).parent / "studies/worlds.json").read_text())
        for mode in MODES:
            total = data["summary"][mode]["all"]["queries"]
            self.assertEqual(total, 24 * len(data["rows"]))
        for row in data["rows"]:
            for arm in row["arms"].values():
                self.assertEqual(len(set(arm["actions"])), 24)
                self.assertEqual(arm["cost"]["queries"], 24)
