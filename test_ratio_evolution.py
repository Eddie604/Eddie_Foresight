"""Generalization and falsification tests for proportional coefficient induction."""

import json
import unittest
import numpy as np
from rinko.constraint_fit import propose
from rinko.math_options import switches


class RatioEvolutionTests(unittest.TestCase):
    def test_scale_and_novel_fraction(self):
        rng = np.random.default_rng(716)
        a = rng.normal(size=(320, 2)) * [1e-6, 1e5]
        for ratio in (-5 / 7, 11 / 6, 7 / 11):
            w = np.diag([0.713, 0.713 * ratio])
            log = []
            with switches(evolution=False):
                self.assertIsNone(propose(a, a @ w, w, None, log))
            tied, count = propose(a, a @ w, w, None, log)
            self.assertEqual(count, 1)
            np.testing.assert_allclose(tied, w, atol=1e-12)
            self.assertEqual(log[-1]["source"], "rational_reconstruction")
            self.assertGreater(log[-1]["description_bits"], 3)
            self.assertEqual(log[-1]["ratio"], ratio)
            self.assertEqual(len(set(log[-1]["window_fractions"])), 1)
            json.dumps(log, allow_nan=False)

    def test_noise_and_false_sharing(self):
        counts = []
        for true_ratio in (7 / 5, 7 / 5 + 0.002, np.sqrt(2)):
            count = 0
            for seed in range(24):
                rng = np.random.default_rng(5400 + seed)
                a = rng.normal(size=(260, 2))
                y = (
                    a @ np.array([[1.0], [true_ratio]])
                    + rng.normal(size=(260, 1)) * 0.001
                )
                w = np.linalg.lstsq(a, y, rcond=None)[0]
                count += int(propose(a, y, w, None, []) is not None)
            counts.append(count)
        self.assertGreaterEqual(counts[0], 21)
        self.assertEqual(counts[1:], [0, 0])

    def test_fixed_switch_and_dimension_guard(self):
        a = np.ones((90, 1))
        w = np.array([[0.13, -0.26]])
        log = []
        with switches(evolution=False):
            self.assertIsNotNone(propose(a, a @ w, w, None, log))
        self.assertEqual(log[-1]["source"], "fixed_table")
        w = np.array([[0.13, -0.13 * 4 / 5]])
        self.assertIsNone(propose(a, a @ w, w, [["s", "m"]], log))
        self.assertEqual(log[-1]["status"], "量纲冲突")

    def test_nearby_fractions_change_between_windows(self):
        a = np.ones((400, 1))
        y = np.ones((400, 2))
        y[:200, 1] = 13 / 14
        y[200:, 1] = 15 / 16
        log = []
        self.assertIsNone(propose(a, y, y.mean(0)[None, :], None, log))
        self.assertEqual(log[-1]["status"], "分窗比例不一致")
