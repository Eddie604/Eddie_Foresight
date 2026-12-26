"""Cross-adapter checks, including state saved in a new process-compatible format."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import json
import numpy as np
from rinko import (
    horizon,
    kernel,
    math_graph as mg,
    math_transfer,
    shared_dynamics,
    simplification,
)
from rinko.workflow import _field_report
from studies.algebra_transfer import teach, trajectory, run


class MathGraphTests(TestCase):
    def test_canonical_exact_only(self):
        x, y = mg.var(0), mg.var(1)
        trees = [("mul", x, y), ("mul", y, x), ("square", x), ("mul", x, x)]
        g = mg.build(
            ["a", "b"], ["p", "q"], trees, [[2, 0], [-2, 0], [1, 1], [1e-8, 0]]
        )
        self.assertEqual(mg.describe(g)["terms"], 2)
        self.assertEqual(len(mg.describe(g)["definitions"]), 1)
        np.testing.assert_allclose(
            mg.evaluate(g, [[2, 3]]), [[4.00000004, 4]], rtol=1e-14
        )
        bad = ("div", x, x)
        cancelled = mg.build(["a"], ["q"], [bad, bad], [[1], [-1]])
        with self.assertRaises(ArithmeticError):
            mg.evaluate(cancelled, [0.0])

    def test_physical_slots_and_rollback(self):
        rng = np.random.default_rng(877)
        x = rng.normal(size=(200, 2)) * [1.0, 37.0] + [1.0, -21.0]
        y = x @ np.array([[0.57, -0.57], [0.113, 0.247]]) + [2.5, 7.3]
        policy = {"scope": "field:2", "units": ["m", "m"]}
        m = math_transfer.construct(x, y, 1, [], policy)
        m = json.loads(json.dumps(m, allow_nan=False))
        g = m["graph"]
        self.assertEqual(len(g["bindings"]), 1)
        self.assertEqual(len(g["values"]), 5)
        old = math_transfer.rollback(m)
        self.assertEqual(len(old["graph"]["values"]), 6)
        np.testing.assert_allclose(mg.evaluate(old["graph"], x), y, atol=1e-11)
        np.testing.assert_allclose(mg.evaluate(g, x), y, atol=1e-11)
        g["values"][next(s for i, j, s, _ in g["readout"] if i == 1 and j == 0)] += 1.0
        np.testing.assert_allclose(
            mg.evaluate(g, x) - y, np.column_stack([x[:, 0], -x[:, 0]]), atol=1e-11
        )
        other = math_transfer.construct(x, y, 1, [], dict(policy, units=["m", "kg"]))
        self.assertFalse(other["graph"]["bindings"])

    def test_cross_task_reuse_after_restart(self):
        with TemporaryDirectory() as tmp:
            desk = teach(Path(tmp) / "db.json")
            cold = run(desk, "nested", False, 1)
            warm = run(desk, "nested", True, 1)
            self.assertFalse(warm["trace"]["also_discovered_locally"])
            self.assertLess(warm["rmse"], cold["rmse"] * 0.01)
            self.assertEqual(run(desk, "logistic", True, 6)["trace"]["used"], [])
            t, x = trajectory()
            policy = kernel.setup(desk, dict(temporal=True, names=["v"]))
            field = shared_dynamics.discover(t[:-16], x[:-16], ["v"], policy=policy)
            self.assertEqual(field["kind"], "constructed")
            self.assertTrue(field["audit"]["transfer"]["accepted"])
            self.assertTrue(_field_report(field, True))
            restored = simplification.rollback(
                json.loads(json.dumps(field, allow_nan=False))
            )
            self.assertNotEqual(kernel.identity(restored), kernel.identity(field))
            self.assertEqual(
                shared_dynamics.simulate(restored, x[-18:-16], np.diff(t[-18:]))[
                    "status"
                ],
                "complete",
            )

    def test_ablation_preserves_weak_evidence_and_supports_undo(self):
        rng = np.random.default_rng(671)
        x = rng.normal(size=(240, 2))
        y = (0.6 + 0.37 * x[:, 0] ** 2 + 1e-6 * x[:, 1])[:, None]
        m = math_transfer.construct(x, y, 4, [], dict(scope="clock:1"))
        self.assertIn("untrimmed", m)
        restore = math_transfer.rollback(m, all_changes=True)
        self.assertEqual(len(m["graph"]["readout"]), 3)
        for model in [restore, m]:
            np.testing.assert_allclose(mg.evaluate(model["graph"], x), y, atol=1e-11)

    def test_relative_transition_and_no_hidden_refit(self):
        t = np.arange(120.0)
        x = np.column_stack((np.sin(t / 7), np.cos(t / 7)))
        m = horizon._fit("relative", t, x, ["p", "q"], ())
        result = horizon.replay(m, t, x, [1.0] * 18)
        m.pop("graph")
        ref = horizon.replay(m, t, x, [1.0] * 18)
        np.testing.assert_allclose(result["rows"], ref["rows"], atol=1e-11)
