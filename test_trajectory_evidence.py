import json
import unittest
import numpy as np
from scipy.integrate import solve_ivp
from rinko.trajectory_evidence import diagnose


def model(basis, coefficients, order=1, unit=1.0):
    d = len(coefficients[0])
    return dict(
        names=list("abc"[:d]),
        kind="joint",
        basis=basis,
        remainder=(np.array(coefficients) * unit**order).tolist(),
        order=order,
        time_unit=unit,
        location=[0.0] * d,
        scale=[1.0] * d,
        object={"coefficients": [0.0] * len(basis), "loadings": [0.0] * d},
    )


class TrajectoryEvidence(unittest.TestCase):
    def test_known_polynomial_flow_has_positive_finite_time_rate(self):
        def rhs(t, y):
            a, b, c = y
            return (10 * (b - a), a * (28 - c) - b, a * b - 8 * c / 3)

        t = np.arange(401) * 0.02
        x = solve_ivp(
            rhs,
            [0, t[-1]],
            [1, 1, 1],
            t_eval=t,
            method="DOP853",
            rtol=2e-12,
            atol=2e-14,
        ).y.T
        m = model(
            [[0], [1], [2], [0, 2], [0, 1]],
            [[-10, 28, 0], [10, -1, 0], [0, 0, -8 / 3], [0, -1, 0], [0, 0, 1]],
            unit=0.02,
        )
        r = diagnose(m, t, x)
        json.dumps(r, allow_nan=False)
        self.assertEqual(r["classification"], "positive_evidence", r)
        self.assertTrue(r["lyapunov"]["converged"])
        self.assertGreater(r["lyapunov"]["refined"]["estimate"], 0.4)
        self.assertFalse(r["evidence"]["future_truth"])
        self.assertFalse(r["evidence"]["independent_initial_condition"])
        self.assertLess(r["budget"]["model_evaluations"], 50000)

    def test_second_order_periodic_negative_control(self):
        t = np.arange(120) * 0.11
        r = diagnose(model([[0]], [[-1]], order=2), t, np.cos(t)[:, None])
        self.assertEqual(r["classification"], "no_positive_evidence", r)
        self.assertLess(abs(r["lyapunov"]["refined"]["estimate"]), 1e-5)
        self.assertTrue(r["attractor"]["active"])
        self.assertLess(r["sensitivity"]["quantile_distance"], 0.001)
        json.dumps(r, allow_nan=False)

    def test_decay_normalized_clock(self):
        t = np.arange(80) * 0.1
        r = diagnose(model([[0]], [[-0.5]], unit=0.1), t, np.exp(-0.5 * t)[:, None])
        self.assertEqual(r["classification"], "no_positive_evidence", r)
        self.assertAlmostEqual(r["lyapunov"]["refined"]["estimate"], -0.5, places=5)
        json.dumps(r, allow_nan=False)

    def test_unbounded_is_not_chaos_and_short_observations_stop(self):
        t = np.arange(60) * 0.2
        for clock in (t, t[:12]):
            r = diagnose(model([[0]], [[1]]), clock, np.ones((len(clock), 1)))
            self.assertEqual(r["status"], "stopped")
            self.assertEqual(r["classification"], "inconclusive")
            json.dumps(r, allow_nan=False)
