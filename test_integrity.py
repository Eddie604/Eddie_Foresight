"""Adversarial checks for state publication and end-to-end search limits."""
import unittest
from unittest.mock import patch

import numpy as np

from rinko.science.ast_dsl import BinaryOp, Const, TypedEnumerator, Var
from rinko.science.library import LearnedConcept, ScienceLibrary
from rinko.science.math_engine import prove_algebraic_identity
from rinko.science.physics import discover_pareto_symbolic
from rinko.science.units import DIMLESS, VarSpec


class LibraryTransactions(unittest.TestCase):
    def setUp(self):
        self.lib = ScienceLibrary()
        self.x = Var(0, "x", DIMLESS)
        self.one = Const(1, DIMLESS)

    def admit(self, name, deps=()):
        x = np.arange(1.0, 12.0)
        return self.lib.admit_validated_law(
            name, self.x, X_ood=x[:, None], y_ood=x, noise_sigma=0.0,
            delta_mdl_bits=10.0, depends_on=deps,
        )

    def test_failed_law_admission_leaves_no_residue(self):
        old = self.lib.dump()
        for dep in ("law:missing", "law:proposed"):
            with self.assertRaises(ValueError):
                self.admit("proposed", (dep,))
            self.assertEqual(self.lib.dump(), old)
        self.admit("ok")
        old = self.lib.dump()
        with self.assertRaises(ValueError):
            self.admit("ok")
        self.assertEqual(self.lib.dump(), old)
        self.lib.assert_lifecycle_consistency()

    def test_failed_theorem_admission_is_atomic(self):
        x, one = self.x, self.one
        expr = BinaryOp("div", BinaryOp("sub", BinaryOp("mul", x, x), one),
                        BinaryOp("sub", x, one))
        cert = prove_algebraic_identity("(x**2-1)/(x-1)", "x+1")
        old = self.lib.dump()
        with self.assertRaises(ValueError):
            self.lib.admit_verified_theorem("child", expr, cert, depends_on=("law:absent",))
        self.assertEqual(self.lib.dump(), old)
        self.lib.admit_verified_theorem("child", expr, cert)

    def test_dangling_and_cyclic_imports_are_rejected(self):
        self.admit("a")
        self.admit("b", ("law:a",))
        data = self.lib.to_dict()
        ScienceLibrary.from_dict(data).assert_lifecycle_consistency()
        for dep in ("law:unknown", "law:b"):
            data["validated_laws"][0]["depends_on"] = [dep]
            with self.assertRaises(ValueError):
                ScienceLibrary.from_dict(data)


class SharedSearchLimits(unittest.TestCase):
    def setUp(self):
        self.x = np.arange(1.0, 11.0)
        self.var = Var(0, "x", DIMLESS)
        self.spec = VarSpec("x", DIMLESS, (1.0, 10.0))

    def run_search(self, **kw):
        return discover_pareto_symbolic(
            self.x[:, None], self.x**2 + self.x + 1, (self.spec,), DIMLESS,
            noise_std=1e-6, max_depth=2, **kw,
        )

    def test_dimensionless_search_shares_the_cap(self):
        for cap in (0, 1, 10, 150):
            result = self.run_search(max_evals=cap)
            self.assertLessEqual(result.extra["enumerator_evals"], cap)
        self.assertEqual(self.run_search(max_evals=0).status, "FAILED")
        self.assertEqual(self.run_search().status, "DISCOVERED")

    def test_probes_and_extra_proposals_share_the_cap(self):
        c = LearnedConcept(
            name="identity", body=self.var, arg_dims=(DIMLESS,), out_dim=DIMLESS,
            source_tasks=(), dl_bits=2.0, net_gain_bits=1.0,
        )
        for cap in (2, 5, 28):
            result = self.run_search(
                max_evals=cap, learned_concepts=[c], extra_candidates=[self.var] * 30,
            )
            self.assertEqual(result.extra["enumerator_evals"], cap)
            self.assertGreater(result.extra["selector_probe_evals"], 0)

    def test_expiry_during_preparation_suppresses_search_and_success(self):
        with patch("rinko.science.physics.perf_counter", side_effect=[1.0, 2.0, 2.1]):
            result = self.run_search(timeout_ms=10)
        self.assertEqual(result.status, "FAILED")
        self.assertTrue(result.extra["timed_out"])
        self.assertEqual(result.extra["enumerator_evals"], 0)

    def test_expired_enumerator_does_no_work(self):
        enum = TypedEnumerator([DIMLESS], ["x"])
        exprs, stats = enum.enumerate(self.x[:, None], deadline=0.0)
        self.assertEqual(exprs, [])
        self.assertEqual(stats.evaluated_count, 0)


if __name__ == "__main__":
    unittest.main()
