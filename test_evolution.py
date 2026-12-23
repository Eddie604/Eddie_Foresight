import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from rinko import Rinko
from rinko.cognition import ResearchDesk
from rinko.evolution import MODES, fit, _gram, _run
from rinko.feedback import trial
from rinko.online import learn
from rinko.prior import kernels


class TestEvolution(unittest.TestCase):
    def setUp(self):
        self.x = np.linspace(-1.0, 1.0, 12)
        self.y = self.x**2 + 0.3 * self.x

    def test_gram_and_inference(self):
        raw = kernels(self.x, self.x)
        model = fit(self.x, self.y)
        k, scales = _gram(raw, model.programs)
        self.assertGreater(np.linalg.eigvalsh(k).min(), -1e-9)
        np.testing.assert_allclose(
            _gram(raw[:, :, :2], model.programs, scales)[0], k[:, :, :2]
        )
        for mode in MODES:
            f = fit(self.x, self.y, mode=mode)
            z = f.predict(self.x)
            self.assertTrue(np.isfinite(z).all())
            np.testing.assert_allclose(f.predict(self.x[:2]), z[:2], atol=1e-8)
            self.assertLessEqual(len(f.programs), 16)

    def test_historical_update_is_replayable(self):
        state = None
        for t in range(26):
            y = self.x ** (t % 4 + 1)
            a = learn(self.x, y, state)
            b = learn(self.x, y, json.loads(json.dumps(state)))
            np.testing.assert_allclose(a.predict(self.x), b.predict(self.x))
            state = a.state
        self.assertEqual(len(state["bank"]), 16)
        self.assertLessEqual(len(state["pop"]), 5)
        self.assertGreater(np.linalg.norm(state["pop"][0]["w"]), 0)
        self.assertNotEqual(_run(("mean", "a", "b"), dict(a=1, b=3)), 1)
        with self.assertRaises(ValueError):
            learn(self.x, y, state, policy="constant")

    def test_delay_and_no_aliasing(self):
        f = Rinko().trial(self.x, self.y)
        z = np.array([1.1, 1.2, 1.3])
        before = f.predict(z)
        s1, _ = f.observe(z, f.members(z)[0])
        s2, _ = f.observe(z, f.members(z)[2])
        self.assertNotEqual(s1["weights"], s2["weights"])
        prior = json.dumps(s1)
        trial(self.x, self.y, s1).observe(z, before)
        self.assertEqual(json.dumps(s1), prior)
        np.testing.assert_array_equal(f.predict(z), before)
        with self.assertRaises(ValueError):
            f.observe(z, [np.nan] * 3)

    def test_reuse(self):
        from rinko.reuse import refit

        deployed, state, check = refit(self.x[:9], self.y[:9], self.x[9:], self.y[9:])
        f = trial(self.x[:9], self.y[:9])
        self.assertEqual((state, check), f.observe(self.x[9:], self.y[9:]))
        full = trial(self.x, self.y)
        self.assertEqual(len(deployed.models[0].x), 12)
        np.testing.assert_allclose(
            deployed.predict([2]), np.array(state["weights"]) @ full.members([2])
        )

    def test_indistinguishable_twins(self):
        x = np.r_[self.x - 2, self.x + 2]
        f = trial(x, x)
        pred = f.predict([0])[0]
        # The same support is consistent with an unseen +1 or -1 excursion.
        self.assertGreaterEqual(max(abs(pred - 1), abs(pred + 1)), 1.0)
        for bad in ([0, 1], [0, 1, float("inf")]):
            with self.assertRaises(ValueError):
                trial(bad, bad)
        for mode in ("constant", "online", "base", "random", "single", "frozen"):
            np.testing.assert_allclose(
                learn(x, np.ones_like(x), policy=mode).predict(x), 1.0
            )

    def test_desktop_persistence_and_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.json"
            q = "预测 x=8 研究这些观测 (0,1) (1,4) (2,9) (3,16) (4,25) (5,36)"
            result = ResearchDesk(path).ask(q)
            self.assertIn("numeric_estimate", result["evidence"])
            desk = ResearchDesk(path)
            self.assertEqual(desk.bank["feedback"]["tick"], 1)
            rejected = desk.ask(q.replace("(5,36)", "(5,9999)"))
            self.assertIn("未通过", rejected["evidence"]["verification"])
            self.assertEqual(len(desk.bank["rows"]), 1)
            self.assertEqual(ResearchDesk(path).bank["feedback"]["tick"], 2)
