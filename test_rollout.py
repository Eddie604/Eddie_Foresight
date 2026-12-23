"""Numerical regression tests on anonymous systems and explicit domain failures."""

import json
import unittest
import numpy as np

from rinko.discovery_table import _design, compete
from rinko.programs import OPS
from rinko.rollout import execute, predict


def rate(expr, inputs=("state", "slope")):
    return dict(
        version=1,
        mode="rate",
        inputs=list(inputs),
        bias=0.0,
        terms=[dict(expr=expr, weight=1.0)],
    )


class TestRollout(unittest.TestCase):
    def test_all_features_are_executable_after_roundtrip(self):
        x = np.random.default_rng(23).uniform(1.8, 3.1, (17, 3))
        names = ["(x)", "time", "角度,cos(x)"]
        a, keys, trees = _design(
            x,
            names,
            12,
            x[:, 0] * x[:, 2],
            [*OPS, "inc mul inv", "sq plus div", "dec sqrt"],
        )
        self.assertEqual(len(keys), len(trees))
        for i, expr in enumerate(trees):
            obj = json.loads(json.dumps(rate(expr, names)))
            got = [execute(obj, row) for row in x]
            np.testing.assert_allclose(
                got, a[:, i], rtol=1e-12, atol=1e-14, err_msg=keys[i]
            )

    def test_static_response_not_a_rate(self):
        x = np.linspace(-2.0, 2.0, 51)[:, None]
        y = 1.123456789123 * x[:, 0] ** 2 - 9.87654321098
        model = compete(x, ["signal"], y, np.zeros_like(y))
        prog = json.loads(json.dumps(model["program"]))
        self.assertEqual("value", prog["mode"])
        self.assertAlmostEqual(
            execute(prog, [0.34567]),
            1.123456789123 * 0.34567**2 - 9.87654321098,
            places=12,
        )
        with self.assertRaises(ValueError):
            predict([prog], [[0.0], [1.0]], [0.2, 0.2])

    def test_fresh_irregular_multi_step(self):
        # Observed rows are the prefix; the rest are never supplied to fitting.
        dt = np.random.default_rng(142).uniform(0.01, 0.07, 161)
        states = [np.array([1.5, -0.8])]
        for h in dt:
            a, b = states[-1]
            states.append(states[-1] + h * np.array([b, -a]))
        n = 82
        observed = np.stack(states[:n])
        x = np.column_stack(
            (observed[1:-1], np.diff(observed[:-1], axis=0) / dt[: n - 2, None])
        )
        models = [
            compete(
                x,
                ["a", "b", "da", "db"],
                observed[2:, i],
                observed[1:-1, i],
                step=dt[1 : n - 1],
                offset=observed[1:-1, i],
            )
            for i in range(2)
        ]
        progs = json.loads(json.dumps([m["program"] for m in models], allow_nan=False))
        before = json.dumps(progs)
        for h in (1, 9, 31, 73):
            p = predict(progs, observed[-2:], dt[n - 2 : n - 1 + h])
            self.assertEqual("complete", p["status"])
            self.assertEqual(h, p["diagnostics"]["completed"])
            np.testing.assert_allclose(
                p["rows"], states[n : n + h], rtol=1e-9, atol=1e-9
            )
        self.assertEqual(before, json.dumps(progs))

    def test_lag_uses_preceding_interval(self):
        p = predict([rate(["input", 1])], [[2], [3]], [0.25, 0.125, 0.75, 1.25])
        np.testing.assert_allclose(p["rows"], [[3.5], [6.5], [11.5]])

    def test_singularity_and_overflow(self):
        ratio = rate(["div", ["const", -1], ["input", 0]])
        p = predict([ratio], [[2], [1]], [1, 1, 1, 1])
        self.assertEqual(p["rows"], [[0.0]])
        self.assertEqual(p["status"], "stopped")
        self.assertEqual(p["diagnostics"]["stopped_at"], 2)
        self.assertEqual(p["diagnostics"]["min_abs_denominator"], 0.0)
        self.assertTrue(p["diagnostics"]["near_singular"])
        q = predict([ratio], [[1], [1.0e-10]], [1, 0.01])
        self.assertEqual(q["status"], "complete")
        self.assertTrue(q["diagnostics"]["near_singular"])
        for expr, initial in [
            (["sqrt", ["input", 0]], -2),
            (["sq", ["input", 0]], 5),
            (["mul", ["const", 1.0e308], ["input", 0]], 4),
        ]:
            q = predict([rate(expr)], [[1], [initial]], [1, 1], limit=10.0)
            self.assertEqual(q["status"], "stopped")
            self.assertEqual(q["rows"], [])
            self.assertTrue(q["diagnostics"]["reason"])
            json.dumps(q, allow_nan=False)

    def test_invalid_data_and_unknown_opcode(self):
        p = rate(["input", 0])
        for steps in ([], [1], [1, 0], [1, -1], [1, np.nan], [np.inf, 1]):
            with self.assertRaises(ValueError):
                predict([p], [[1], [1]], steps)
        with self.assertRaises(ValueError):
            predict([p], [[1], [1], [1]], [1, 1])
        with self.assertRaises(ValueError):
            execute(p, [1, np.nan])
        with self.assertRaises(ValueError):
            execute(rate(["arbitrary", ["input", 0]]), [1, 2])
        with self.assertRaises(ValueError):
            execute(rate(["input", -1]), [1, 2])
