"""Field complexity, physical units and falsification regressions."""

import json
import unittest
import numpy as np

from rinko import canonical as ca, shared_dynamics as sd, simplification as sp
from rinko.goal_model import requirements


class FieldTests(unittest.TestCase):
    def test_physical_second_derivative_and_svd_cancellation(self):
        t = np.arange(42) * 0.025
        x = np.column_stack((50 + np.sin(t), np.cos(t) * 0.003))
        m = sd._candidate(t, x, ["p", "q"], [2, 2, True, "joint"])
        # Replace the fitted values with a known mixed polynomial, including v.
        w = np.zeros_like(m["remainder"])
        w[0] = [1.0, 0.0]
        w[4] = [0.0, -2.0]
        w[-1] = [1.0, 0.0]
        m["object"].update(coefficients=[1.0] * len(w), loadings=[1.0, 1.0])
        m["remainder"] = (w - 1.0).tolist()
        self.assertTrue(ca.equivalence(m, t, x)["passed"])
        field = ca.describe(m)
        self.assertEqual(field["normalized_nonzero"], 3)
        self.assertIn("d(q)/dt", field["equations"]["d²(p)/dt²"])
        keys, v = ca.signature(m)
        restored = sp._materialize(m, keys, v)
        np.testing.assert_allclose(ca.signature(restored)[1], v, rtol=1e-12)

    def test_ratio_needs_identifiability_and_units(self):
        A = np.random.default_rng(775).normal(size=(85, 2))
        w = np.array([[1.0, -2.0], [0.0, 0.0]])
        keys = [("product", (0,)), ("product", (1,))]
        log = []
        self.assertIsNone(sp._constrain(A, A @ w, w, keys, 1, ["m", "kg"], log))
        self.assertEqual(log[0]["status"], "量纲冲突")
        weights, k = sp._constrain(A, A @ w, w, keys, 1, ["m", "m"], [])
        self.assertEqual(k, 1)
        np.testing.assert_allclose(weights, w)
        with self.assertRaises(ValueError):
            sp._fit(np.ones((15, 2)), np.arange(15))

    def test_tiny_but_necessary_and_roll_back(self):
        # Unit scaling changes coefficients by 12 orders of magnitude.
        t = np.arange(220) * 0.03
        x = np.column_stack((np.cos(t) * 1.0e6, np.sin(t) * 1.0e-6))
        m = sd.discover(t, x, ["large", "small"])
        a = m["audit"]
        self.assertTrue(a["equivalence"]["passed"])
        self.assertTrue(a["before_equivalence"]["passed"])
        self.assertLess(a["after"]["cost"], a["before"]["cost"])
        # Both second- and first-order representations explain a single orbit.
        # Pin the first-order family here to test the real unit conversion.
        linear = sd._candidate(t, x, ["large", "small"], [1, 1, False, "joint"])
        keys, coef = ca.signature(linear)
        self.assertAlmostEqual(
            coef[keys.index(("product", (0,))), 1] * 1.0e12, 1.0, places=5
        )
        rebuilt = sp._materialize(linear, keys, coef)
        self.assertTrue(ca.equivalence(rebuilt, t, x)["passed"])
        h = 12

        def rollout(candidate):
            pred = sd.simulate(candidate, x[:2], np.diff(t[: 2 + h]))
            return np.linalg.norm((np.array(pred["rows"]) - x[2 : 2 + h]) / x.std(0))

        self.assertLess(rollout(rebuilt), 1e-5)
        coef[keys.index(("product", (0,))), 1] = 0
        self.assertGreater(rollout(sp._materialize(linear, keys, coef)), 0.1)
        original = sp.rollback(json.loads(json.dumps(m, allow_nan=False)))
        self.assertEqual(ca.describe(original), a["before"])
        self.assertNotIn("audit", original)
        self.assertEqual(
            sd.simulate(original, x[-2:], np.diff(t[-5:]))["status"], "complete"
        )

    def test_no_forecast_inheritance(self):
        p = requirements("比较简化前后的方程，报告自由参数", last_horizon=101)
        self.assertIsNone(p["horizon"])
        self.assertTrue(p["inspect_equations"])
        self.assertTrue(requirements("检查是否混沌")["trajectory"])
        self.assertEqual(
            requirements("推演17步并估计最大李雅普诺夫指数")["horizon"], 17
        )

    def test_complexity_tolerance(self):
        dense = dict(rmse=1.0, complexity={"parameters": 8, "cost": 28})
        sparse = dict(rmse=1.008, complexity={"parameters": 4, "cost": 17})
        self.assertIs(ca.prefer([dense, sparse]), sparse)
        sparse["rmse"] = 1.02
        self.assertIs(ca.prefer([dense, sparse]), dense)

    def test_cross_order_record_is_executable_and_acyclic(self):
        from studies.dynamics_blind import worlds

        for case, train, *_ in worlds(1217922489):
            if case not in ("small_force", "dense"):
                continue
            with self.subTest(case=case):
                x = np.asarray(train["x"])
                t = np.asarray(train["t"])
                m = sd.discover(t, x, list("abc")[: x.shape[1]])
                restored = json.loads(json.dumps(m, allow_nan=False))
                original = sp.rollback(restored)
                self.assertNotIn("audit", original)
                for obj in (restored, original):
                    self.assertEqual(
                        sd.simulate(obj, x[-2:], np.diff(t[-5:]))["status"], "complete"
                    )
                self.assertEqual(m["order"], 1)
                self.assertEqual(
                    m["audit"]["after"]["terms"], 5 if case == "small_force" else 30
                )
