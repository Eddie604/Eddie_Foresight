import json
import unittest
import numpy as np
from rinko.hypotheses import evaluate, investigate


class TestHypotheses(unittest.TestCase):
    def test_distinct_and_replayable(self):
        for f in (
            lambda x: 5,
            lambda x: (x + 1) ** 2,
            np.sqrt,
            lambda x: np.exp(-x),
            np.sin,
        ):
            points = [[x, float(f(x))] for x in range(1, 7)]
            ans = investigate(points, ["sin", "sqrt"], ["inc sq"])
            row = json.loads(json.dumps(ans, allow_nan=False))
            self.assertNotIn(row["query"], range(1, 7))
            self.assertGreater(row["disagreement"], 0)
            self.assertLess(row["candidates"][0]["error"], 1e-9)
            self.assertEqual(row["candidates"][-1]["source"], "contrast")
            np.testing.assert_allclose(
                row["predictions"],
                [evaluate(c, row["query"]) for c in row["candidates"]],
            )
            for x, y in points:
                self.assertAlmostEqual(evaluate(row["candidates"][-1], x), y)

    def test_active_counterexample(self):
        # Both laws fit the initial support exactly. Let new evidence defeat the first.
        points = [[x, x * x] for x in (0, 1, 2)]
        first = investigate(points, ["sq"], [])
        c = first["candidates"][0]
        self.assertEqual(c["code"], "sq")
        self.assertEqual(c["source"], "language")
        q = first["query"]

        def hidden(t):
            return t * t + t * (t - 1) * (t - 2)

        self.assertGreater(abs(evaluate(c, q) - hidden(q)), 0.01)
        second = investigate(points + [[q, hidden(q)]], ["sq"], [])
        new = second["candidates"][0]
        self.assertNotEqual(new["code"], c["code"])
        self.assertAlmostEqual(evaluate(new, 3.5), hidden(3.5), places=7)

    def test_remembered_structure_unchanged_parameters_refit(self):
        points = [[x, 3 * (x + 1) ** 2 - 7] for x in range(1, 6)]
        m = investigate(points, ["sq"], ["inc sq"])
        self.assertEqual(m["candidates"][0]["source"], "memory")
        self.assertAlmostEqual(evaluate(m["candidates"][0], 8), 236)
        self.assertEqual(m, investigate(points[::-1], ["sq"], ["inc sq"]))

    def test_reject_invalid(self):
        for p in ([], [[1, 2], [1, 3], [3, 4]], [[1, 2], [2, 3], [3, float("inf")]]):
            with self.assertRaises(ValueError):
                investigate(p, [], [])
        m = investigate([[1, 1], [2, 0.5], [4, 0.25]], ["bad instruction"], [])
        with self.assertRaises(ValueError):
            evaluate(m["candidates"][0], 0)
