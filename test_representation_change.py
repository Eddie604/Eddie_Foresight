import unittest
from fractions import Fraction
import numpy as np
from rinko import representation_change as rc
from studies.representation_change import contexts, execute


class Changes(unittest.TestCase):
    def test_permutation_clock_and_domains(self):
        w = {(1,): [1, 2], (0, 1): [0, -1]}
        m = {(0,): [1, Fraction(3, 4)], (0, 1): [Fraction(-1, 6), 0]}
        self.assertTrue(rc.equivalent(w, m, [2, 3], [1, 0], 2))
        self.assertFalse(rc.equivalent(w, m, [2, 3], [1, 0], 1))
        for scales, perm in [([0, 1], [0, 1]), ([1, 1], [0, 0])]:
            with self.assertRaises(ValueError):
                rc.chart(w, scales, perm)
        pairs = rc.invariants({(0,): [1, -2], (1,): [2, 1]}, 2)
        self.assertEqual(pairs["invariant_ratios"], [[0, 3]])
        self.assertEqual(pairs["invariant_products"], [[1, 2]])

    def test_joint(self):
        result = execute()
        self.assertTrue(result["restored"])
        self.assertEqual(len(result["before"]), len(result["after"]))
        self.assertLess(result["max_abs"], 1e-9)

    def test_rule_amendment(self):
        result = contexts()
        self.assertLess(result["prior"]["rmse"], result["empty"]["rmse"] / 10)
        self.assertFalse(result["counterexamples"]["trace"]["used"])

    def test_hidden_residual(self):
        x = np.random.default_rng(84).normal(size=(160, 3))
        w = np.array([[1.0], [-0.5], [0.01]])
        self.assertIsNone(rc.missing_structure(x, x @ w, w, x))
        self.assertTrue(rc.missing_structure(x, x @ w + (x[:, 0:1] * x[:, 2:3]), w, x))

    def test_stop_at_first_rejection_is_not_a_certificate(self):
        # Controlled oracle: best prefix candidate fails, second passes.
        x = np.eye(3)

        def refit(a, b, cols):
            return np.diag([float(i in cols) for i in range(3)])

        def validation(cols):
            return np.array([0.8 if cols == [0, 2] else 1.2])

        log = []
        kept = rc.select_support(
            x, x, [0, 1, 2], 3, np.ones(3), refit, validation, np.array([1.0]), log
        )
        self.assertEqual(kept, [0, 2])
        self.assertFalse(log[0]["eligible"])
        self.assertEqual(log[0]["counterexample"], [0])
