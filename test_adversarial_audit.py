"""Red-team adversarial falsification tests for epistemic integrity, TCCs, and transfer."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

import sympy as sp

from rinko import Rinko
from rinko.core import Rinko as CoreRinko
from rinko.science import ScienceLibrary
from rinko.science.ast_dsl import BinaryOp, Const, TypedEnumerator, Var
from rinko.science.math_engine import (
    Certificate,
    conjecture_recurrence,
    discover_and_prove_sequence,
    prove_algebraic_identity,
)
from rinko.science.units import DIMLESS, LENGTH, MASS, VarSpec
from rinko.server import server
from studies.discovery.reproduce import check_delivery


class TestAdversarialAudit(unittest.TestCase):
    def test_finite_sequence_never_proved(self):
        squares = [n * n for n in range(1, 11)]
        res = discover_and_prove_sequence(squares, start_n=1, name="sq(n)")
        cert = res["certificate"]
        self.assertEqual(cert["status"], "EMPIRICAL_FIT")
        self.assertFalse(cert["is_proved"])
        self.assertGreaterEqual(cert["dof"], 7)

        # Appending a non-square 122 must falsify n^2 as a degree-2 polynomial fit
        ambiguous = squares + [122]
        res2 = discover_and_prove_sequence(ambiguous, start_n=1, name="ambig(n)")
        self.assertNotEqual(res2["conjecture"], "n**2")
        self.assertFalse(res2["certificate"]["is_proved"])

    def test_recurrence_start_n_alignment_and_nonvanishing_leading_poly(self):
        # Factorial with start_n=1: a(1)=1, a(2)=2, a(3)=6, ... => a(n) - n*a(n-1) = 0
        fact_1 = [1, 2, 6, 24, 120, 720, 5040]
        rec1 = conjecture_recurrence(fact_1, start_n=1)
        self.assertIsNotNone(rec1)
        # Check P_0(2)*a(2) + P_1(2)*a(1) == 0 directly from returned coeffs
        order = rec1["order"]
        deg = rec1["degree"]
        coeffs = rec1["coeffs"]
        self.assertEqual(order, 1)
        n_test = 2
        val_at_2 = 0
        for i in range(order + 1):
            p_i_at_2 = sum(coeffs[i * (deg + 1) + k] * (n_test ** k) for k in range(deg + 1))
            val_at_2 += p_i_at_2 * fact_1[(n_test - 1) - i]
        self.assertEqual(val_at_2, 0)

        # Factorial with start_n=0: [1, 1, 2, 6, 24, 120] => a(n) - n*a(n-1) = 0
        fact_0 = [1, 1, 2, 6, 24, 120, 720]
        rec0 = conjecture_recurrence(fact_0, start_n=0)
        self.assertIsNotNone(rec0)
        self.assertEqual(rec0["order"], 1)

        # Sequence a(n) = n - 3 for n >= 1: [-2, -1, 0, 1, 2, 3, 4, 5, 6]
        # Order-1 (n-4)*a(n) - (n-3)*a(n-1) = 0 vanishes at n=4 >= 1+1, so MUST be rejected!
        shifted = [n - 3 for n in range(1, 10)]
        rec_s = conjecture_recurrence(shifted, start_n=1)
        self.assertIsNotNone(rec_s)
        n_sym = sp.Symbol("n", integer=True)
        d_s = rec_s["degree"]
        p0_expr = sum(rec_s["coeffs"][k] * (n_sym ** k) for k in range(d_s + 1))
        for n_chk in range(1 + rec_s["order"], 30):
            self.assertNotEqual(p0_expr.subs(n_sym, n_chk), 0)

    def test_pre_simplification_domain_tccs_and_singularities(self):
        x = sp.Symbol("x", real=True)
        c1 = prove_algebraic_identity((x**2 - 1) / (x - 1), x + 1, statement="(x^2-1)/(x-1) = x+1")
        self.assertEqual(c1.status, "PROVED_CONDITIONAL_DOMAIN")
        self.assertIn("x != 1", c1.precondition or "")
        self.assertTrue(any(s.get("x") == 1 for s in c1.singularities))

        c2 = prove_algebraic_identity("(x**2 - 1)/(x - 1)", "x + 1")
        self.assertEqual(c2.status, "PROVED_CONDITIONAL_DOMAIN")
        self.assertTrue(any(s.get("x") == 1 for s in c2.singularities))

        c3 = prove_algebraic_identity("(x - 1)/(x - 1)", "1")
        self.assertEqual(c3.status, "PROVED_CONDITIONAL_DOMAIN")
        self.assertTrue(any(s.get("x") == 1 for s in c3.singularities))

        c4 = prove_algebraic_identity("sqrt(x)**2", "x")
        self.assertEqual(c4.status, "PROVED_CONDITIONAL_DOMAIN")
        self.assertIn("x >= 0", c4.precondition or "")

        # Empty domain must NOT be proved vacuously
        c_empty = prove_algebraic_identity("sqrt(x - 2) + sqrt(1 - x)", "sqrt(x - 2) + sqrt(1 - x)")
        self.assertFalse(c_empty.is_proved)
        self.assertEqual(c_empty.status, "REFUTED")

        # Nowhere-singular identity over R
        c_ok = prove_algebraic_identity((x**4 - 1) / (x**2 + 1), x**2 - 1)
        self.assertEqual(c_ok.status, "PROVED_UNCONDITIONAL")
        self.assertEqual(c_ok.singularities, ())

    def test_strict_sequence_input_rejects_float_truncation(self):
        for bad in (
            [0.2, 1.1, 2.9, 4.8],
            ["0.2", "1.1", "2.0", "3.0"],
            [True, False, True, False],
            [1, 2, "nan", 4],
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    discover_and_prove_sequence(bad)

        # Exact rationals are accepted
        rat_res = discover_and_prove_sequence(["1/2", "3/2", "5/2", "7/2", "9/2"], start_n=1)
        self.assertEqual(rat_res["certificate"]["status"], "EMPIRICAL_FIT")

        with tempfile.TemporaryDirectory() as tmp:
            httpd = server(0, science_library_path=Path(tmp) / "lib.json")
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{httpd.server_port}"
            try:
                req = urllib.request.Request(
                    base + "/api/science/prove",
                    data=json.dumps({"sequence": [0.2, 1.1, 2.9, 4.8]}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(req, timeout=10)
                self.assertEqual(ctx.exception.code, 400)
            finally:
                httpd.shutdown()
                httpd.server_close()

    def test_epistemic_firewall_and_symmetric_library_import(self):
        import numpy as np

        lib = ScienceLibrary()
        bad_cert = Certificate(
            status="EMPIRICAL_FIT",
            statement="n^2",
            formula="n^2",
            engine="interpolation",
        )
        with self.assertRaises(ValueError):
            lib.admit_verified_theorem("bad_sq", Var(0, "n", DIMLESS), bad_cert)

        # Single-split noisy theorize must NOT pollute verified_theorems or validated_laws
        agent = Rinko()
        X = np.array([[1.0, 2.0], [2.0, 3.0], [3.0, 4.0], [4.0, 5.0], [5.0, 6.0], [6.0, 7.0]])
        y = X[:, 0] * X[:, 1]
        agent.theorize(X, y, (VarSpec("m", MASS), VarSpec("L", LENGTH)), MASS * LENGTH, task_name="mL")
        self.assertEqual(len(agent.science.library.verified_theorems), 0)
        self.assertEqual(len(agent.science.library.validated_laws), 0)

        # Symmetric GET -> POST import & malformed AST rejection
        with tempfile.TemporaryDirectory() as tmp:
            httpd = server(0, science_library_path=Path(tmp) / "lib.json")
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{httpd.server_port}"
            try:
                with urllib.request.urlopen(base + "/api/science/library", timeout=10) as r:
                    exported = json.loads(r.read().decode("utf-8"))
                req_ok = urllib.request.Request(
                    base + "/api/science/library/import",
                    data=json.dumps(exported).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_ok, timeout=10) as r:
                    reloaded = json.loads(r.read().decode("utf-8"))
                self.assertEqual(reloaded["schema"], exported["schema"])

                # Corrupt dimensional AST must return HTTP 400
                corrupt = dict(exported)
                corrupt["verified_theorems"] = [
                    {
                        "task": "corrupt",
                        "formula": "(m + L)",
                        "dl": 5.0,
                        "precondition": None,
                        "expr": BinaryOp("add", Var(0, "m", MASS), Var(0, "m", MASS)).to_dict(),
                    }
                ]
                corrupt["verified_theorems"][0]["expr"]["right"] = Var(1, "L", LENGTH).to_dict()
                req_bad = urllib.request.Request(
                    base + "/api/science/library/import",
                    data=json.dumps(corrupt).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(req_bad, timeout=10)
                self.assertEqual(ctx.exception.code, 400)
            finally:
                httpd.shutdown()
                httpd.server_close()

    def test_clean_transfer_audit_and_negative_controls(self):
        self.assertNotIn("stop_on_y", inspect.signature(TypedEnumerator.enumerate).parameters)
        from studies.science_audit import run_transfer_audit

        report = run_transfer_audit(seed=727)
        self.assertEqual(report["leakage_check"]["canonical_overlap_count"], 0)
        self.assertFalse(report["leakage_check"]["subtree_target_in_source"])
        self.assertTrue(report["controls"]["shuffled_y"]["passed"])
        self.assertTrue(report["controls"]["random_concepts"]["passed"])
        self.assertTrue(report["controls"]["alien_full_solve"]["passed"])
        self.assertIn(report["verdict"], ("PASS", "REVISE"))

        # Deliberate target leakage must trigger AssertionError
        from rinko.science.audit import _build_audit_suites

        s_tasks, t_tasks, _ = _build_audit_suites()
        with self.assertRaises(AssertionError):
            run_transfer_audit(source_tasks=[s_tasks[0], t_tasks[0]], target_tasks=t_tasks)

    def test_static_subclass_no_monkey_patch_and_locks(self):
        self.assertIn("theorize", Rinko.__dict__)
        self.assertNotIn("theorize", CoreRinko.__dict__)
        check_delivery()


if __name__ == "__main__":
    unittest.main()
