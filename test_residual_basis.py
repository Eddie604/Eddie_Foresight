"""Check executable composition, negative transfer and replay."""

import json
import unittest
import numpy as np
from rinko.residual_basis import fit, predict, render


class ResidualBasisTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(5127).uniform(-2, 2, (184, 2))

    def test_shared_and_transfer(self):
        a, b = self.x.T
        v = np.sin(a - b)
        y = np.column_stack((a + v, 2 * b - 3 * v))
        m = fit(self.x[:128], y[:128])
        self.assertEqual(len(m["recipe"]), 1)
        self.assertEqual(len(render(m, ["A", "B"])), 2)
        restored = json.loads(json.dumps(m, allow_nan=False))
        np.testing.assert_allclose(predict(restored, self.x[128:]), y[128:], atol=1e-9)
        changed = fit(self.x, 4 * y[:, 1:], prior=m["recipe"])
        self.assertEqual(changed["prior_reused"], 1)
        np.testing.assert_allclose(predict(changed, self.x), 4 * y[:, 1:], atol=1e-9)
        conflict = fit(self.x[:, 1:], y[:, 1:], prior=m["recipe"])
        self.assertEqual(conflict["prior_status"], "dimension_conflict")

    def test_budget_and_rejection(self):
        a, b = self.x.T
        y = (a * b)[:, None]
        base = fit(self.x, y, budget=0)
        self.assertFalse(base["recipe"])
        m = fit(self.x, y)
        np.testing.assert_allclose(predict(m, self.x), y, atol=1e-9)
        negative = fit(self.x, self.x, prior=m["recipe"])
        self.assertEqual(negative["prior_reused"], 0)
        self.assertEqual(negative["stop"], "resolved")
        with self.assertRaises(ValueError):
            predict(m, self.x[:, 1:])

    def test_no_eval_on_prior(self):
        m = fit(self.x, self.x, prior=[dict(dim=2, expr=["invalid"])])
        self.assertEqual(m["prior_status"], "invalid_recipe")
        self.assertEqual(len(m["recipe"]), 0)
