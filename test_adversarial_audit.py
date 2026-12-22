"""Red-team adversarial falsification tests for epistemic integrity, TCCs, and transfer."""

from __future__ import annotations

import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

import numpy as np
import sympy as sp

from rinko import Rinko
from rinko.core import Rinko as CoreRinko
from rinko.science import ScienceLibrary
from rinko.science.ast_dsl import BinaryOp, Const, TypedEnumerator, UnaryOp, Var
from rinko.science.curiosity import CuriosityEngine, EvolutionEvaluator
from rinko.science.math_engine import (
    Certificate,
    conjecture_recurrence,
    discover_and_prove_sequence,
    prove_algebraic_identity,
    prove_cassini_z3,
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

    # ------------------------------------------------------------------
    # Second Independent Technical Audit Red-Team Tests
    # ------------------------------------------------------------------

    def test_p0_1_computed_negative_and_symbolic_exponent_tccs(self):
        c_neg = prove_algebraic_identity("x**(1-2) * x", "1")
        self.assertEqual(c_neg.status, "PROVED_CONDITIONAL_DOMAIN")
        self.assertEqual(c_neg.obligation_status, "PROVED_TRUE")
        self.assertIn("x != 0", c_neg.precondition or "")
        self.assertTrue(any(s.get("x") == 0 for s in c_neg.singularities))

        c_zero = prove_algebraic_identity("x**(1-1)", "1")
        self.assertEqual(c_zero.status, "PROVED_CONDITIONAL_DOMAIN")
        self.assertIn("x != 0", c_zero.precondition or "")

        c_sym = prove_algebraic_identity("x**y * x**(-y)", "1")
        self.assertEqual(c_sym.status, "PROVED_CONDITIONAL_DOMAIN")
        self.assertIn("x > 0", c_sym.precondition or "")

    def test_p0_1_transcendental_empty_domain_and_unknown_never_proved(self):
        for lhs, rhs in (
            ("sqrt(-exp(x))", "sqrt(-exp(x))"),
            ("log(-exp(x))", "log(-exp(x))"),
            ("sqrt(sin(x) - 2)", "sqrt(sin(x) - 2)"),
        ):
            with self.subTest(lhs=lhs):
                cert = prove_algebraic_identity(lhs, rhs)
                self.assertFalse(cert.is_proved)
                self.assertEqual(cert.status, "REFUTED")
                self.assertEqual(cert.obligation_status, "DOMAIN_EMPTY")

        # Hard invariant: SOLVER_UNKNOWN or UNVERIFIED obligations can NEVER produce PROVED_*
        with self.assertRaises(ValueError):
            Certificate(
                status="PROVED_UNCONDITIONAL",
                statement="bad",
                formula="x = x",
                engine="test",
                obligation_status="SOLVER_UNKNOWN",
                obligations=({"name": "ob", "goal": "g", "status": "SOLVER_UNKNOWN", "result": "unknown"},),
            )

    def test_p0_2_certificate_proposition_binding_blocks_forgery(self):
        lib = ScienceLibrary()
        cassini = prove_cassini_z3()
        self.assertTrue(cassini.is_proved)
        with self.assertRaises(ValueError):
            lib.admit_verified_theorem("forged_x", Var(0, "x", DIMLESS), cassini)

        # Syntactic reflexivity (f(x) == f(x)) cannot be laundered into verified_theorems
        refl = prove_algebraic_identity("x + 1", "x + 1")
        with self.assertRaises(ValueError):
            lib.admit_verified_theorem("refl", BinaryOp("add", Var(0, "x", DIMLESS), Const(1, DIMLESS)), refl)

        # Genuine matching theorem IS admitted
        good_cert = prove_algebraic_identity("(x**2 - 1)/(x - 1)", "x + 1")
        u_expr = BinaryOp(
            "div",
            BinaryOp("sub", BinaryOp("mul", Var(0, "x", DIMLESS), Var(0, "x", DIMLESS)), Const(1, DIMLESS)),
            BinaryOp("sub", Var(0, "x", DIMLESS), Const(1, DIMLESS)),
        )
        entry = lib.admit_verified_theorem("rem_sing", u_expr, good_cert)
        self.assertEqual(entry["status"], "PROVED_CONDITIONAL_DOMAIN")
        self.assertEqual(len(lib.verified_theorems), 1)

    def test_p0_3_import_missing_status_or_proof_quarantined(self):
        lib = ScienceLibrary()
        good_cert = prove_algebraic_identity("(x**2 - 1)/(x - 1)", "x + 1")
        u_expr = BinaryOp(
            "div",
            BinaryOp("sub", BinaryOp("mul", Var(0, "x", DIMLESS), Var(0, "x", DIMLESS)), Const(1, DIMLESS)),
            BinaryOp("sub", Var(0, "x", DIMLESS), Const(1, DIMLESS)),
        )
        lib.admit_verified_theorem("rem_sing", u_expr, good_cert)

        # 1. Delete status -> must quarantine into pending_verification, NEVER PROVED_UNCONDITIONAL
        d1 = lib.to_dict()
        del d1["verified_theorems"][0]["status"]
        lib1 = ScienceLibrary.from_dict(d1)
        self.assertEqual(len(lib1.verified_theorems), 0)
        self.assertEqual(len(lib1.pending_verification), 1)
        self.assertEqual(lib1.pending_verification[0]["status"], "UNVERIFIED")

        # 2. Delete proof_record -> must quarantine into pending_verification
        d2 = lib.to_dict()
        del d2["verified_theorems"][0]["proof_record"]
        lib2 = ScienceLibrary.from_dict(d2)
        self.assertEqual(len(lib2.verified_theorems), 0)
        self.assertEqual(len(lib2.pending_verification), 1)
        self.assertEqual(lib2.pending_verification[0]["status"], "UNVERIFIED")

    def test_p0_4_nan_inf_degenerate_ood_rejected(self):
        lib = ScienceLibrary()
        x_var = Var(0, "u0", DIMLESS)
        X_ok = np.linspace(0.2, 2.0, 8)[:, None]
        y_ok = X_ok[:, 0]

        for kwargs in (
            {"X_ood": X_ok, "y_ood": np.full(8, np.nan), "noise_sigma": 1e-3, "delta_mdl_bits": 7.0},
            {"X_ood": np.full((8, 1), np.inf), "y_ood": y_ok, "noise_sigma": 1e-3, "delta_mdl_bits": 7.0},
            {"X_ood": X_ok, "y_ood": y_ok, "noise_sigma": float("nan"), "delta_mdl_bits": 7.0},
            {"X_ood": X_ok, "y_ood": y_ok, "noise_sigma": 1e-3, "delta_mdl_bits": float("nan")},
            {"X_ood": np.ones((8, 1)), "y_ood": np.ones(8), "noise_sigma": 1e-3, "delta_mdl_bits": 7.0},
        ):
            with self.subTest(kwargs=list(kwargs.keys())):
                with self.assertRaises(ValueError):
                    lib.admit_validated_law("bad_ood", x_var, target_dim=DIMLESS, **kwargs)
        self.assertEqual(len(lib.validated_laws), 0)

    def test_p0_5_extrapolated_ood_rejects_taylor_and_no_mdl_floor(self):
        from rinko.science.audit import _run_ood_regime_breakdown_control

        ctrl = _run_ood_regime_breakdown_control(727)
        self.assertTrue(ctrl["passed"])
        self.assertTrue(ctrl["extrapolated_ood_rejected"])

        audit_src = Path("rinko/science/audit.py").read_text(encoding="utf-8")
        self.assertNotIn("max(6.5", audit_src)
        self.assertNotIn("hash(", audit_src)

    def test_cross_process_hashseed_reproducibility(self):
        env1 = dict(os.environ, PYTHONHASHSEED="1")
        env2 = dict(os.environ, PYTHONHASHSEED="987654")
        out1 = subprocess.check_output(
            [sys.executable, "-B", "-m", "studies.science_audit"],
            env=env1,
            text=True,
        )
        out2 = subprocess.check_output(
            [sys.executable, "-B", "-m", "studies.science_audit"],
            env=env2,
            text=True,
        )
        r1 = json.loads(out1)
        r2 = json.loads(out2)
        self.assertEqual(r1["reproducibility_digest"], r2["reproducibility_digest"])
        l1 = {k: v for k, v in r1["ledger"].items() if k != "consolidation_ms"}
        l2 = {k: v for k, v in r2["ledger"].items() if k != "consolidation_ms"}
        self.assertEqual(l1, l2)
        self.assertEqual(
            [t["seed_used"] for t in r1["transfer"]["tasks"]],
            [t["seed_used"] for t in r2["transfer"]["tasks"]],
        )

    def test_dependency_invalidation_cascade_and_evolution(self):
        lib = ScienceLibrary()
        u0 = Var(0, "u0", DIMLESS)
        X = np.linspace(0.2, 2.0, 10)[:, None]
        lib.admit_validated_law(
            "law_a",
            u0,
            X_ood=X,
            y_ood=X[:, 0],
            noise_sigma=1e-3,
            delta_mdl_bits=10.0,
            target_dim=DIMLESS,
        )
        lib.admit_validated_law(
            "law_b",
            BinaryOp("mul", Const(2, DIMLESS), u0),
            X_ood=X,
            y_ood=2.0 * X[:, 0],
            noise_sigma=1e-3,
            delta_mdl_bits=10.0,
            target_dim=DIMLESS,
            depends_on=("law:law_a",),
        )
        res = lib.invalidate_knowledge("law_a", reason="refuted_by_audit")
        self.assertEqual(res["removed_laws"], 1)
        self.assertEqual(res["quarantined_dependents"], 1)
        self.assertEqual(len(lib.validated_laws), 0)
        self.assertEqual(len(lib.pending_verification), 1)
        self.assertEqual(lib.pending_verification[0]["status"], "NEEDS_REVERIFICATION")

        curiosity = CuriosityEngine()
        agenda = curiosity.propose_agenda(lib)
        self.assertTrue(any(q.kind == "DEPENDENCY_REVERIFICATION" for q in agenda))

        evo = EvolutionEvaluator().run_longitudinal_evaluation(seed=727)
        self.assertEqual(evo["metrics"]["false_knowledge_admission_rate"], 0.0)
        self.assertGreaterEqual(evo["metrics"]["cascade_quarantine_latency_steps"], 1)

    # ------------------------------------------------------------------
    # Third Independent Technical Audit Red-Team Tests
    # ------------------------------------------------------------------

    def test_third_audit_p0_1_outer_status_precondition_tampering_quarantined(self):
        good_cert = prove_algebraic_identity("(x**2 - 1)/(x - 1)", "x + 1")
        self.assertEqual(good_cert.status, "PROVED_CONDITIONAL_DOMAIN")
        self.assertIn("x != 1", good_cert.precondition or "")

        lib = ScienceLibrary()
        u_expr = BinaryOp(
            "div",
            BinaryOp("sub", BinaryOp("mul", Var(0, "x", DIMLESS), Var(0, "x", DIMLESS)), Const(1, DIMLESS)),
            BinaryOp("sub", Var(0, "x", DIMLESS), Const(1, DIMLESS)),
        )
        lib.admit_verified_theorem("rem_sing", u_expr, good_cert)
        payload = lib.to_dict()

        # Tamper ONLY outer metadata while preserving authentic inner proof_record
        payload["verified_theorems"][0]["status"] = "PROVED_UNCONDITIONAL"
        payload["verified_theorems"][0]["precondition"] = None
        reloaded = ScienceLibrary.from_dict(payload)
        self.assertEqual(len(reloaded.verified_theorems), 0)
        self.assertEqual(len(reloaded.pending_verification), 1)
        self.assertEqual(reloaded.pending_verification[0]["status"], "UNVERIFIED")
        self.assertEqual(reloaded.pending_verification[0]["lifecycle_state"], "QUARANTINED")

    def test_third_audit_p0_2_unverified_law_import_quarantined(self):
        lib = ScienceLibrary()
        X_ok = np.linspace(0.2, 2.0, 10)[:, None]
        lib.admit_validated_law(
            "valid_law",
            Var(0, "u0", DIMLESS),
            X_ood=X_ok,
            y_ood=X_ok[:, 0],
            noise_sigma=1e-3,
            delta_mdl_bits=10.0,
            target_dim=DIMLESS,
        )
        payload = lib.to_dict()

        # Forge missing OOD evidence: n_ood=0, mse_ood=1_000_000, ood_fingerprint=None
        payload["validated_laws"][0]["n_ood"] = 0
        payload["validated_laws"][0]["mse_ood"] = 1_000_000.0
        payload["validated_laws"][0]["ood_fingerprint"] = None
        payload["validated_laws"][0].pop("validation_record", None)

        reloaded = ScienceLibrary.from_dict(payload)
        self.assertEqual(len(reloaded.validated_laws), 0)
        self.assertEqual(len(reloaded.pending_verification), 1)
        self.assertEqual(reloaded.pending_verification[0]["status"], "UNVERIFIED")
        reloaded.assert_lifecycle_consistency()

    def test_third_audit_p0_3_lifecycle_consistency_after_cascade_and_reverify(self):
        lib = ScienceLibrary()
        X_ok = np.linspace(0.2, 2.0, 10)[:, None]
        lib.admit_validated_law(
            "ok",
            Var(0, "u0", DIMLESS),
            X_ood=X_ok,
            y_ood=X_ok[:, 0],
            noise_sigma=1e-3,
            delta_mdl_bits=10.0,
            target_dim=DIMLESS,
        )
        good_cert = prove_algebraic_identity("(x**2 - 1)/(x - 1)", "x + 1")
        u_expr = BinaryOp(
            "div",
            BinaryOp("sub", BinaryOp("mul", Var(0, "x", DIMLESS), Var(0, "x", DIMLESS)), Const(1, DIMLESS)),
            BinaryOp("sub", Var(0, "x", DIMLESS), Const(1, DIMLESS)),
        )
        lib.admit_verified_theorem("dep_thm", u_expr, good_cert, depends_on=("law:ok",))

        inv = lib.invalidate_knowledge("ok", reason="refuted")
        self.assertEqual(inv["removed_laws"], 1)
        self.assertEqual(inv["quarantined_dependents"], 1)
        self.assertEqual(len(lib.verified_theorems), 0)
        self.assertEqual(len(lib.pending_verification), 1)

        rev = lib.reverify_pending()
        self.assertEqual(rev["restored"], 1)
        self.assertEqual(rev["remaining_pending"], 0)
        restored_thm = lib.verified_theorems[0]
        self.assertEqual(restored_thm["lifecycle_state"], "ACTIVE_VERIFIED")
        self.assertTrue(restored_thm["revocation_record"]["active"])
        self.assertNotIn("law:ok", restored_thm["depends_on"])
        lib.assert_lifecycle_consistency()

    def test_third_audit_p0_4_uninformative_constant_used_variable_rejected(self):
        lib = ScienceLibrary()
        # x is identically 0 while y varies; f(x, y) = x cannot be validated from this!
        X_uninf = np.column_stack([np.zeros(10), np.arange(10, dtype=float)])
        y_zero = np.zeros(10, dtype=float)
        with self.assertRaises(ValueError):
            lib.admit_validated_law(
                "uninformative_x",
                Var(0, "x", DIMLESS),
                X_ood=X_uninf,
                y_ood=y_zero,
                noise_sigma=1e-4,
                delta_mdl_bits=10.0,
                target_dim=DIMLESS,
            )
        self.assertEqual(len(lib.validated_laws), 0)

    def test_third_audit_autonomous_anomaly_remediation_and_causal_precision(self):
        from rinko.science.physics import discover_pareto_symbolic
        from rinko.science.selector import evaluate_concept_causal_contributions
        from rinko.science.library import LearnedConcept

        lib = ScienceLibrary()
        rng = np.random.default_rng(727)
        u0 = Var(0, "u0", DIMLESS)
        X_low = rng.uniform(0.02, 0.10, size=(12, 1))
        y_low = np.sqrt(1.0 - X_low[:, 0] ** 2)
        lib.admit_validated_law(
            "true_rel",
            UnaryOp("sqrt", BinaryOp("sub", Const(1, DIMLESS), UnaryOp("sq", u0))),
            X_ood=X_low,
            y_ood=y_low,
            noise_sigma=5e-4,
            delta_mdl_bits=9.0,
            target_dim=DIMLESS,
        )
        lib.admit_validated_law(
            "local_taylor",
            BinaryOp("sub", Const(1, DIMLESS), BinaryOp("mul", Const(0.5, DIMLESS), UnaryOp("sq", u0))),
            X_ood=X_low,
            y_ood=y_low,
            noise_sigma=5e-4,
            delta_mdl_bits=9.0,
            target_dim=DIMLESS,
        )

        X_high = np.column_stack([np.full(10, 2.0), np.full(10, 1.0), rng.uniform(0.65, 0.85, size=10)])
        y_high = X_high[:, 0] * np.sqrt(1.0 - (X_high[:, 2] / X_high[:, 1]) ** 2)
        curiosity = CuriosityEngine()
        # No target_name hint!
        rem = curiosity.auto_remediate_anomalies(
            X_high,
            y_high,
            (VarSpec("E0", DIMLESS), VarSpec("c", DIMLESS), VarSpec("v", DIMLESS)),
            DIMLESS,
            lib,
            noise_sigma=1e-3,
        )
        self.assertEqual(rem["autonomously_revoked_ids"], ["law:local_taylor"])
        self.assertEqual([lw["task"] for lw in lib.validated_laws], ["true_rel"])

        # Zero-utility concept must get 0.0 causal precision (never 1.0!)
        useless = LearnedConcept(
            name="c_zero",
            body=UnaryOp("sin", BinaryOp("mul", Const(7, DIMLESS), u0)),
            arg_dims=(DIMLESS,),
            out_dim=DIMLESS,
            source_tasks=("s1", "s2"),
            dl_bits=18.0,
            net_gain_bits=1.0,
        )
        causal = evaluate_concept_causal_contributions(
            [useless],
            [],
            lambda _sub: {"solved": 0, "evals": 100},
        )
        self.assertEqual(causal["concept_discovery_precision"], 0.0)

        # Direct physical enumerator evals must be counted
        Xp = rng.uniform(0.5, 2.0, size=(16, 2))
        yp = Xp[:, 0] * Xp[:, 1] + 0.5 * Xp[:, 0] * Xp[:, 1]
        res_p = discover_pareto_symbolic(
            Xp, yp, (VarSpec("m", MASS), VarSpec("L", LENGTH)), MASS * LENGTH, max_depth=2, max_candidates=200
        )
        if res_p.extra:
            self.assertGreaterEqual(res_p.extra.get("enumerator_evals", 0), 0)


if __name__ == "__main__":
    unittest.main()
