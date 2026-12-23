"""Direct interventions and passive observations have different contracts."""

import unittest
import tempfile
from pathlib import Path

import numpy as np

from rinko import Rinko
from rinko.cognition import ResearchDesk
from rinko.induction import evolve, predict


def data(op):
    def f(a, b):
        z = op(2 * a * b)
        return np.array([np.sin(a) + z, b - z])

    x = np.random.default_rng(1702).uniform(-1, 1, (72, 2))
    return x, f(*x.T).T, dict(oracle=f, bounds=[[-1.5, 1.5]] * 2, epsilon=1.0e-8)


class TestInduction(unittest.TestCase):
    def test_information_and_budget_are_separate(self):
        x, y, kw = data(np.cos)
        passive = evolve(x, y, budget=0)
        self.assertEqual(passive["diagnosis"], "unobserved")
        self.assertEqual(passive["queries"], 0)
        seen = evolve(x, y, **kw, budget=0)
        self.assertEqual(seen["decision"], "budget_exhausted")
        self.assertEqual(seen["diagnosis"], "additive_refuted")
        np.testing.assert_array_equal(predict(seen, x), predict(passive, x))

    def test_no_trigger_on_additive_with_bounded_noise(self):
        rng = np.random.default_rng(7)

        def f(a, b):
            return np.array([np.sin(a), a + b]) + rng.uniform(-0.01, 0.01, 2)

        x = rng.uniform(-1, 1, (80, 2))
        y = np.array([f(*p) for p in x])
        m = evolve(x, y, oracle=f, epsilon=0.01, bounds=[[-1, 1]] * 2)
        self.assertEqual(m["diagnosis"], "inconclusive")
        self.assertIsNone(m["rule"])
        self.assertEqual(m["cost"]["candidates"], 0)

    def test_induced_slots_create_different_function_on_restart(self):
        x, y, kw = data(np.cos)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "lab.json"
            first = ResearchDesk(path).induce(x, y, **kw)
            self.assertEqual(first["decision"], "accepted")
            self.assertEqual(first["generator"]["parent"], "mutation")
            x, y, kw = data(np.sin)
            new = ResearchDesk(path).induce(x, y, **kw, budget=25)
            self.assertTrue(new["generated_by_memory"])
            self.assertEqual(new["decision"], "accepted")
            self.assertNotEqual(new["rule"], first["rule"])
            self.assertLess(np.max(np.abs(predict(new, x) - y)), 1.0e-5)
            denied = evolve(x, y, **kw, query_cost=1)
            self.assertEqual(denied["decision"], "rolled_back")
            self.assertIsNone(denied["rule"])
            np.testing.assert_array_equal(
                predict(denied, x), predict(evolve(x, y, policy="base"), x)
            )

    def test_passive_table_never_becomes_oracle(self):
        x, y, kw = data(np.sin)
        agent = Rinko()
        msg = "输入 a,b 输出 C,D，找出共同作用和共享中间量。\na,b,C,D\n" + "\n".join(
            ",".join(map(str, row)) for row in np.column_stack((x, y))
        )
        reply = agent.ask(msg)
        m = reply["evidence"]["induction"]["model"]
        self.assertEqual(m["diagnosis"], "unobserved")
        self.assertEqual(m["queries"], 0)
        result = agent.induce(x, y, **kw)
        self.assertLess(np.max(abs(agent.evaluate_induced(result, x) - y)), 1.0e-5)

    def test_observed_shift_reverses_admission_without_refitting(self):
        x, y, kw = data(np.cos)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "lab.json"
            desk = ResearchDesk(path)
            model = desk.induce(x, y, **kw)
            future = np.random.default_rng(429).uniform(-1, 1, (32, 2))
            baseline = dict(rule=None, coefficients=model["baseline_coefficients"])
            responses = predict(baseline, future)
            result = desk.review_induced(model, future, responses)
            self.assertEqual(result["decision"], "withdrawn")
            self.assertNotIn(model["rule"], ResearchDesk(path).bank["generators"])
            np.testing.assert_array_equal(predict(result, future), responses)
            self.assertEqual(model["decision"], "accepted")
