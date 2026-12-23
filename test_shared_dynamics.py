import copy
import json
import unittest
import numpy as np
from rinko.shared_dynamics import discover, simulate


class TestSharedDynamics(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(105) * 0.093
        low = np.sin(self.t)
        high = 0.4 * np.cos(1.97 * self.t)
        self.x = np.column_stack((low + high, low - high))

    def test_unseen_coupled_motion_and_edit(self):
        t, x = self.t, self.x
        model = discover(t[:74], x[:74], ["alpha", "beta"])
        model = json.loads(json.dumps(model, allow_nan=False))
        self.assertEqual(model["order"], 2)
        self.assertTrue(model["object"]["supported"])
        self.assertIn("u", model["object"]["expression"])
        self.assertLess(
            model["diagnostics"]["validation_rmse"],
            model["diagnostics"]["separate_rmse"],
        )
        for steps in (1, 8, 31):
            dt = np.diff(t[72 : 74 + steps])
            result = simulate(model, x[72:74], dt)
            self.assertEqual(result["status"], "complete")
            np.testing.assert_allclose(result["rows"], x[74 : 74 + steps], atol=5.0e-4)
        muted = copy.deepcopy(model)
        muted["object"]["coefficients"] = [0.0] * len(muted["basis"])
        trace = simulate(muted, x[72:74], dt)
        self.assertGreater(np.max(abs(np.asarray(trace["rows"]) - x[74:])), 0.03)

    def test_irregular_clock_and_independent_channels(self):
        t = np.cumsum(np.random.default_rng(33).uniform(0.05, 0.12, 100))
        x = np.column_stack((np.exp(-0.1 * t), 2 + np.exp(-0.65 * t)))
        model = discover(t[:80], x[:80], ["temperature", "pressure"])
        self.assertFalse(model["object"]["supported"])
        actual = simulate(model, x[78:80], np.diff(t[78:]))
        np.testing.assert_allclose(actual["rows"], x[80:], atol=1.0e-4)

    def test_noise_and_degeneracy(self):
        for x in (np.ones((56, 2)), np.random.default_rng(99).normal(size=(56, 2))):
            model = discover(self.t[:56], x, ["m", "n"])
            self.assertFalse(model["object"]["supported"])
            json.dumps(model, allow_nan=False)

    def test_failures_are_explicit(self):
        with self.assertRaises(ValueError):
            discover(self.t[::-1], self.x, ["a", "b"])
        model = discover(self.t[:50], self.x[:50], ["a", "b"])
        with self.assertRaises(ValueError):
            simulate(model, self.x[48:50], [0.093, 0.0])
        trace = simulate(model, self.x[48:50], [0.093, 0.093, 100.0])
        self.assertEqual(trace["status"], "stopped")
        self.assertEqual(len(trace["rows"]), 1)
        self.assertEqual(trace["diagnostics"]["stopped_at"], 2)
        self.assertTrue(trace["diagnostics"]["reason"])
