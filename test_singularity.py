"""Domain tests exercise the original AST as well as executable corrected models."""

import json
import unittest

import numpy as np

from rinko.singularity import inspect_divisions
from rinko.stress import audit


def program(*terms):
    return {
        "position": {
            "version": 1,
            "mode": "rate",
            "inputs": ["position", "lag"],
            "bias": 0.0,
            "terms": [{"expr": expr, "weight": w} for w, expr in terms],
        }
    }


class TestLimits(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(60) * 0.2
        self.x = np.cos(self.t)[:, None]
        self.inv = ["div", ["const", 1], ["input", 1]]

    def test_lag_pole_and_long_check(self):
        p = program((0.03, self.inv), (-0.01, ["input", 0]))
        before = json.dumps(p)
        r = audit(p, self.t, self.x, ["position"], 20)
        c = r["limits"]["cases"][0]
        self.assertEqual(c["input"], "lag")
        self.assertEqual(c["root"], 0)
        self.assertIsNone(c["rhs_at_root"])
        self.assertEqual(c["rhs_behavior"], "pole_like")
        self.assertLess(c["left"][-1]["term"], 0)
        self.assertGreater(c["right"][-1]["term"], 0)
        self.assertEqual(
            r["extended_tests"]["original"][0]["diagnostics"]["requested"], 128
        )
        self.assertIn("delete:position:0", r["validation"])
        self.assertEqual(json.dumps(p), before)
        json.dumps(r, allow_nan=False)

    def test_cancellation_preserves_hole(self):
        p = program((1, self.inv), (-1, self.inv))
        r = inspect_divisions(p, self.t, self.x)
        for case in r["cases"]:
            self.assertEqual(case["term_behavior"], "pole_like")
            self.assertEqual(case["rhs_behavior"], "finite_like")
            self.assertIsNone(case["rhs_at_root"])
        self.assertEqual(len(r["cases"]), 2)

    def test_double_root_and_nonzero_denominator(self):
        denominator = ["sq", ["sub", ["input", 0], ["const", 0.653]]]
        p = program((1, ["div", ["const", 1], denominator]))
        c = inspect_divisions(p, self.t, self.x)["cases"][0]
        self.assertAlmostEqual(c["root"], 0.653, places=8)
        self.assertEqual(c["rhs_behavior"], "pole_like")
        safe = program((1, ["div", ["const", 1], ["add", denominator, ["const", 1]]]))
        self.assertFalse(inspect_divisions(safe, self.t, self.x)["cases"])

    def test_finite_jump_and_real_pole_are_distinct(self):
        p = program((1, ["div", ["abs", ["input", 0]], ["input", 0]]))
        case = inspect_divisions(p, self.t, self.x)["cases"][0]
        self.assertEqual(case["rhs_behavior"], "jump_like")

    def test_true_inverse_can_survive_domain_counterexample(self):
        rows = [1.0]
        for h in np.diff(self.t):
            rows.append(rows[-1] + h / rows[-1])
        p = program((1, ["div", ["const", 1], ["input", 0]]))
        r = audit(p, self.t, np.array(rows)[:, None], ["position"], 10)
        self.assertEqual(r["status"], "unchanged")
        self.assertIsNone(r["candidate"])
        self.assertEqual(r["limits"]["cases"][0]["rhs_behavior"], "pole_like")
