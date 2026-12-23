"""Regression, held-out counterexample and adaptive-coordinate checks."""

import json
import unittest
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from rinko.shared_dynamics import discover, simulate


class ModalTests(unittest.TestCase):
    @staticmethod
    def public():
        source = Path(__file__).resolve().parent / "studies" / "public61.csv"
        data = np.loadtxt(source, skiprows=1, delimiter=",")
        return data[:, 0], data[:, 1:]

    def test_public_regression_renamed_and_mutable(self):
        t, x = self.public()
        m = discover(t, x, ["left", "right"])
        audit = m["diagnostics"]["modal_search"]
        self.assertTrue(audit["retained"])
        self.assertTrue(m["object"]["supported"])
        self.assertEqual(m["ridge"], {"op": "sin", "weights": [1.0, -1.0]})
        self.assertLess(m["diagnostics"]["validation_rmse"], 0.01)
        self.assertGreater(m["diagnostics"]["muted_validation_rmse"], 0.1)
        m = json.loads(json.dumps(m, allow_nan=False))
        path = simulate(m, x[-2:], np.full(21, 0.2))
        m["ridge"]["weights"][1] *= -1
        altered = simulate(m, x[-2:], np.full(21, 0.2))
        self.assertEqual(path["status"], "complete")
        self.assertGreater(
            np.max(np.abs(np.array(path["rows"]) - altered["rows"])), 0.1
        )

    def test_refine_beyond_grid(self):
        def field(t, state):
            x, y, v, w = state
            mode = np.tanh(1.25 * x + 0.75 * y)
            return (
                v,
                w,
                -1.2 * x - 0.1 * v - 0.5 * mode,
                -1.9 * y - 0.15 * w + 0.65 * mode,
            )

        t = np.arange(90) * 0.17
        x = (
            solve_ivp(
                field,
                (0, t[-1]),
                [1.5, -0.4, 0.7, 0.3],
                t_eval=t,
                rtol=1e-11,
                atol=1e-11,
            )
            .y[:2]
            .T
        )
        m = discover(t, x, ["p", "q"])
        self.assertEqual(m["ridge"]["op"], "tanh")
        np.testing.assert_allclose(m["ridge"]["weights"], [1.25, 0.75], atol=0.07)
        self.assertLess(m["diagnostics"]["validation_rmse"], 0.002)

    def test_changing_validation_only_rejects_same_proposals(self):
        t, x = self.public()

        def audit():
            m = discover(t, x, ["p", "q"], hints=["sin", "unsupported", "sin"])
            return m["diagnostics"]["modal_search"]

        base = audit()
        x[46:] *= -1
        failed = audit()
        self.assertTrue(base["retained"])
        self.assertFalse(failed["retained"])
        self.assertEqual(failed["hints"], ["sin"])

        def specs(report):
            return [
                (p["order"], p["local_ops"], p["ridge"]) for p in report["proposals"]
            ]

        self.assertEqual(specs(base), specs(failed))
