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

    def test_generated_state_velocity_feature_and_real_ablation(self):
        from scipy.integrate import solve_ivp

        def motion(t, state):
            x, y, v, w = state
            common = (0.4 * x - 0.2 * y) * w
            return [v, w, -x - 0.1 * v + common, -1.6 * y - 0.2 * w - common]

        t = np.arange(111) * 0.097
        x = (
            solve_ivp(
                motion,
                [0, t[-1]],
                [0.8, -1.0, 0.2, 0.4],
                t_eval=t,
                rtol=1e-10,
                atol=1e-11,
            )
            .y[:2]
            .T
        )
        model = discover(t[:93], x[:93], ["A", "B"])
        diag = model["diagnostics"]
        search = diag["residual_search"]
        self.assertTrue(search["retained"])
        self.assertTrue(model["object"]["supported"])
        self.assertIn("v2", model["object"]["expression"])
        self.assertLess(diag["validation_rmse"], diag["muted_validation_rmse"])
        self.assertLess(
            diag["validation_rmse"], search["attempts"][1]["linear_refit_rmse"]
        )
        self.assertGreater(diag["limits"]["blocks"], 0)
        self.assertIsNotNone(diag["limits"]["half_integration_step_delta"])
        p = simulate(
            json.loads(json.dumps(model, allow_nan=False)), x[91:93], np.diff(t[91:])
        )
        self.assertLess(np.sqrt(np.mean((p["rows"] - x[93:]) ** 2)), 1e-3)

    def test_unsupported_expansion_and_sparse_data(self):
        model = discover(self.t[:12], np.ones((12, 2)), ["A", "B"])
        limits = model["diagnostics"]["limits"]
        self.assertFalse(limits["full_column_rank"])
        self.assertFalse(model["diagnostics"]["residual_search"]["retained"])
        self.assertTrue(limits["suggestions"])
        self.assertIn("样本不足", model["summary"])
        self.assertIsNone(limits["coefficient_relative_change"])
        json.dumps(model, allow_nan=False)
