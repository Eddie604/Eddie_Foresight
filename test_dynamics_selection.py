"""Chronological competition, including a non-polynomial vector field."""

import json
import unittest

import numpy as np
from scipy.integrate import solve_ivp

from rinko import shared_dynamics as sd


class SelectionTests(unittest.TestCase):
    def test_alternative_solver_can_win_and_keeps_a_frozen_prefix(self):
        # A nonlinear system with distinct local and cross-channel responses.
        def field(t, y):
            a, b, c = y
            return [
                np.sin(b) - 0.208186 * a,
                np.sin(c) - 0.208186 * b,
                np.sin(a) - 0.208186 * c,
            ]

        t = np.arange(456) * 0.18
        x = solve_ivp(
            field,
            [0, t[-1]],
            [1.1, 1.1, -0.01],
            t_eval=t,
            method="DOP853",
            rtol=2e-12,
            atol=2e-14,
        ).y.T
        names = ["µ", "1", "t(x)"]
        final = {}
        m = sd.discover(t[:401], x[:401], names, finalists=final)
        audit = m["diagnostics"]["selection"]
        self.assertEqual(audit["selected"], "weak")
        self.assertGreater(audit["disagreement"]["rms"], 0.01)
        self.assertEqual(audit["origins"][0], m["diagnostics"]["fitted_rows"])
        self.assertIn("sin(", str(m["equations"]) + m["object"]["expression"])
        restored = json.loads(json.dumps(m, allow_nan=False))
        path = sd.simulate(restored, x[399:401], np.diff(t[399:]))
        self.assertEqual(path["status"], "complete")
        self.assertLess(np.sqrt(np.mean((np.array(path["rows"]) - x[401:]) ** 2)), 0.01)
        # Validation can change only the decision. No refit of weak support.
        changed = x[:401].copy()
        cut = audit["origins"][0]
        changed[cut:] *= -1
        pool = {}
        other = sd.discover(t[:401], changed, names, finalists=pool)
        for key in ("basis", "operators", "remainder"):
            self.assertEqual(final["weak"][key], pool["weak"][key])
        self.assertNotEqual(
            other["diagnostics"]["selection"]["candidates"]["weak"]["errors"],
            audit["candidates"]["weak"]["errors"],
        )
        restored["operators"][0] = "unknown"
        with self.assertRaises(ValueError):
            sd.simulate(restored, x[399:401], np.diff(t[399:]))

    def test_short_data_retains_incumbent(self):
        t = np.arange(30) * 0.05
        m = sd.discover(t, np.sin(t)[:, None], ["s"])
        self.assertEqual(m["diagnostics"]["selection"]["selected"], "legacy")
        self.assertNotEqual(m["kind"], "weak")
