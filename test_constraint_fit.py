"""A matching decimal prefix is insufficient evidence of a parameter constraint."""

import json
import unittest
import numpy as np
from rinko.constraint_fit import propose
from rinko.math_options import switches


class ConstraintTests(unittest.TestCase):
    def setUp(self):
        self.A = np.random.default_rng(61343).normal(size=(192, 3))

    def test_original_units_survive_normalization_and_joint_refit(self):
        A = self.A * np.array([1e-6, 1e3, 3.0])
        w = np.diag([1.43, -2.86, 1.43])
        log = []
        result, k = propose(A, A @ w, w, None, log)
        self.assertEqual(k, 2)
        np.testing.assert_allclose(result, w, rtol=1e-12)
        self.assertEqual(result[1, 1], -2 * result[0, 0])
        self.assertEqual(result[2, 2], result[0, 0])
        JSON = json.loads(json.dumps(log, allow_nan=False))
        self.assertEqual(len([r for r in JSON if r["status"] == "候选"]), k)
        self.assertEqual({r["train"] for r in JSON[-1]["comparison"]}, {0, 1, 2})

    def test_near_equal_but_distinguishable(self):
        # The true coefficients differ by 0.04%, comfortably inside proposal range.
        w = np.array([[1.0, 0.0], [0.0, 1.0004], [0.0, 0.0]])
        log = []
        y = self.A @ w
        for noise in (0.0, 1e-6):
            log.clear()
            data = y + noise * np.random.default_rng(17).normal(size=y.shape)
            self.assertIsNone(propose(self.A, data, w, None, log))
            self.assertEqual(log[0]["status"], "约束偏差过大")

    def test_units_and_ablation(self):
        w = np.diag([1.0, 1.0, 0.0])
        dims = [["L", "M", "T"]] * 3
        log = []
        self.assertIsNone(propose(self.A, self.A @ w, w, dims, log))
        self.assertEqual(log[0]["status"], "量纲冲突")
        with switches(constraints=False):
            self.assertIsNone(propose(self.A, self.A @ w, w, None, []))
        self.assertIsNotNone(propose(self.A, self.A @ w, w, None, []))

    def test_disjoint_blocks_reject_hidden_drift_and_collinearity(self):
        w = np.array([[1.0], [1.0], [0.0]])
        x = self.A
        y = x @ w
        y[:96] += x[:96, :1] * 0.05
        y[96:] -= x[96:, :1] * 0.05
        log = []
        self.assertIsNone(propose(x, y, w, None, log))
        self.assertEqual(log[0]["status"], "分窗不稳")
        x[:96, 1] = x[:96, 0]
        log = []
        self.assertIsNone(propose(x, x @ w, w, None, log))
        self.assertEqual(log[0]["status"], "分窗不可辨识")

    def test_seed_sweep_near_matches(self):
        # Same inputs and realizations of measurement noise for each contrast.
        counts = []
        for sigma, delta in ((0.01, 0), (0.01, 0.004), (0.0001, 0.0004)):
            adopted = 0
            for seed in range(1000, 1024):
                rng = np.random.default_rng(seed)
                A = rng.normal(size=(240, 2))
                y = (
                    A @ np.array([[1.0], [1.0 + delta]])
                    + rng.normal(size=(240, 1)) * sigma
                )
                w = np.linalg.lstsq(A, y, rcond=None)[0]
                adopted += int(propose(A, y, w, None, []) is not None)
            counts.append(adopted)
        self.assertGreaterEqual(counts[0], 20)
        self.assertEqual(counts[1:], [0, 0])
