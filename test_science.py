"""Comprehensive verification suite for Rinko v3 (rinko/science/) across M1-M4 and Web API."""

from __future__ import annotations

from fractions import Fraction
import json
import math
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.request

import numpy as np
import sympy as sp

from rinko import Rinko
from rinko.science import (
    FEYNMAN_BENCHMARKS,
    ActiveExperimenter,
    CandidateTheory,
    Dimension,
    ScienceLibrary,
    VarSpec,
    buckingham_pi,
    compare_active_vs_uniform,
    discover_conservation_laws,
    discover_ode_weak_sindy,
    discover_pareto_symbolic,
    discover_power_law,
    run_blind_transfer_study,
    run_earth_to_mars_demo,
    run_missing_constant_demo,
    run_pendulum_ode_demo,
    sample_benchmark_data,
)
from rinko.science.ast_dsl import (
    BinaryOp,
    Const,
    DimensionTypeError,
    TypedEnumerator,
    UnaryOp,
    Var,
    infer_dim,
)
from rinko.science.math_engine import (
    conjecture_recurrence,
    discover_and_prove_sequence,
    lll_integer_relation,
    prove_cassini_z3,
    prove_power_sum,
    run_math_preset,
)
from rinko.science.units import ACCELERATION, DIMLESS, ENERGY, LENGTH, MASS, TIME
from rinko.server import server


class TestM1UnitsAndDSL(unittest.TestCase):
    def test_buckingham_pi_pendulum(self):
        specs = (
            VarSpec("m", MASS),
            VarSpec("L", LENGTH),
            VarSpec("g", ACCELERATION),
            VarSpec("theta0", DIMLESS),
        )
        res = buckingham_pi(specs, TIME)
        self.assertTrue(res.reachable)
        self.assertEqual(res.rank, 3)
        self.assertEqual(res.n_pi, 1)
        self.assertEqual(res.particular_u, (Fraction(0), Fraction(1, 2), Fraction(-1, 2), Fraction(0)))

    def test_missing_fundamental_constant_witness(self):
        demo = run_missing_constant_demo()
        self.assertEqual(demo["status"], "MISSING_CONSTANT")
        self.assertIsNotNone(demo["witness"])
        self.assertTrue(any("G " in c for c in demo["witness"]["suggested_constants"]))

    def test_ast_type_safety_and_pruning_ratio(self):
        with self.assertRaises(DimensionTypeError):
            BinaryOp("add", Var(0, "m", MASS), Var(1, "L", LENGTH))
        with self.assertRaises(DimensionTypeError):
            UnaryOp("sin", Var(0, "L", LENGTH))

        rng = np.random.default_rng(727)
        X = rng.uniform(0.5, 4.0, size=(16, 3))
        enum = TypedEnumerator([MASS, LENGTH, TIME], ["m", "L", "t"])
        exprs, stats = enum.enumerate(X, target_dim=ENERGY, max_depth=4, max_candidates=2500)
        self.assertTrue(len(exprs) > 0)
        self.assertGreater(stats.pruning_ratio, 0.95)


class TestM2MathEngine(unittest.TestCase):
    def test_unconditional_power_sum_proofs(self):
        for p in (1, 2, 3):
            with self.subTest(power=p):
                res = prove_power_sum(p)
                cert = res["certificate"]
                self.assertEqual(cert["status"], "PROVED_UNCONDITIONAL")
                self.assertEqual(cert["engine"], "z3-induction")
                self.assertTrue(cert["is_proved"])

    def test_cassini_z3_induction(self):
        cert = prove_cassini_z3()
        self.assertEqual(cert.status, "PROVED_UNCONDITIONAL")
        self.assertEqual(cert.engine, "z3-induction")

    def test_p_recursive_and_c_finite_sequences(self):
        # Factorial: a(n) - n * a(n-1) = 0
        fact = [math.factorial(n) for n in range(10)]
        rec_f = conjecture_recurrence(fact)
        self.assertIsNotNone(rec_f)
        self.assertEqual(rec_f["order"], 1)
        self.assertEqual(rec_f["degree"], 1)

        # Catalan: (n+1)a(n) - (4n-2)a(n-1) = 0
        cat = [math.comb(2 * n, n) // (n + 1) for n in range(10)]
        rec_c = conjecture_recurrence(cat)
        self.assertIsNotNone(rec_c)
        self.assertEqual(rec_c["order"], 1)
        self.assertEqual(rec_c["degree"], 1)

        # Fibonacci
        fib = [0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55]
        rec_fib = conjecture_recurrence(fib)
        self.assertIsNotNone(rec_fib)
        self.assertEqual(rec_fib["order"], 2)

    def test_lll_integer_relation(self):
        x = np.linspace(0.2, 2.0, 12)
        vecs = [np.sin(x) ** 2, np.cos(x) ** 2, np.ones_like(x)]
        rel = lll_integer_relation(vecs)
        self.assertIsNotNone(rel)
        self.assertEqual(abs(rel[0]), abs(rel[1]))
        self.assertEqual(rel[2], -rel[0])

    def test_euler_pseudoprime_refuted_at_40(self):
        res = run_math_preset("euler_prime")
        cert = res["certificate"]
        self.assertEqual(cert["status"], "REFUTED")
        self.assertEqual(cert["counterexamples"][0]["n"], 40)
        self.assertEqual(cert["counterexamples"][0]["value"], 1681)

    def test_domain_split_and_trig_ideal(self):
        ds = run_math_preset("domain_split")["certificate"]
        self.assertEqual(ds["status"], "PROVED_CONDITIONAL_DOMAIN")
        self.assertEqual(ds["precondition"], "x >= 1")

        tr = run_math_preset("trig_identity")["certificate"]
        self.assertEqual(tr["status"], "PROVED_UNCONDITIONAL")
        self.assertIn("sympy-ideal", tr["engine"])


class TestM3PhysicsAndVoI(unittest.TestCase):
    def test_feynman_22_benchmarks_noisy(self):
        self.assertGreaterEqual(len(FEYNMAN_BENCHMARKS), 20)
        discovered = 0
        for bench in FEYNMAN_BENCHMARKS:
            X, y = sample_benchmark_data(bench, n_samples=36, noise_std=0.005, seed=727)
            res = discover_pareto_symbolic(
                X, y, bench.var_specs, bench.target_dim, max_depth=3, max_candidates=600
            )
            if res.status == "DISCOVERED" and res.r2 >= 0.95:
                discovered += 1
        self.assertGreaterEqual(discovered, 20)

    def test_weak_sindy_pendulum_and_svd_conservation(self):
        demo = run_pendulum_ode_demo(noise_std=0.008, seed=727)
        eqs = demo["weak_sindy"]["equations"]
        self.assertGreater(eqs["theta"]["weak_r2"], 0.98)
        self.assertGreater(eqs["omega"]["weak_r2"], 0.98)
        self.assertIn("omega", eqs["theta"]["coefficients"])
        self.assertIn("sin(theta)", eqs["omega"]["coefficients"])
        invs = demo["conservation"]["invariants"]
        self.assertTrue(len(invs) >= 1)
        self.assertLess(invs[0]["singular_ratio"], 0.02)

    def test_voi_active_beats_uniform_by_40pct(self):
        comp = compare_active_vs_uniform(seed=727, noise_std=0.02, budget=60.0)
        self.assertEqual(comp["active"]["winner"], "Relativistic_KE")
        self.assertGreater(comp["budget_savings_ratio"], 0.40)

    def test_earth_to_mars_3_shot_recalibration(self):
        res = run_earth_to_mars_demo(seed=727)
        self.assertEqual(res["mode"], "recalibrate")
        self.assertLessEqual(res["queries"], 3)
        self.assertAlmostEqual(res["new_params"][0], 3.71, delta=0.08)


class TestM4LibraryAndAPI(unittest.TestCase):
    def test_wake_sleep_mdl_admission_and_persistence(self):
        from rinko.science.ast_dsl import to_sympy
        from rinko.science.math_engine import prove_algebraic_identity

        lib = ScienceLibrary()
        u0 = Var(0, "u0", DIMLESS)
        u1 = Var(1, "u1", DIMLESS)
        core = UnaryOp("inv", UnaryOp("sqrt", BinaryOp("sub", Const(1, DIMLESS), UnaryOp("sq", BinaryOp("div", u0, u1)))))
        ex_a = BinaryOp("mul", Var(2, "a", DIMLESS), core)
        ex_b = BinaryOp("mul", Var(2, "b", DIMLESS), core)
        ex_c = BinaryOp("sub", core, Const(1, DIMLESS))
        cert_a = prove_algebraic_identity(to_sympy(ex_a), sp.sympify("a / sqrt((u1 - u0) * (u1 + u0) / u1**2)"))
        cert_b = prove_algebraic_identity(to_sympy(ex_b), sp.sympify("b / sqrt((u1 - u0) * (u1 + u0) / u1**2)"))
        cert_c = prove_algebraic_identity(to_sympy(ex_c), sp.sympify("1 / sqrt((u1 - u0) * (u1 + u0) / u1**2) - 1"))
        lib.admit_verified_theorem("task_a", ex_a, cert_a)
        lib.admit_verified_theorem("task_b", ex_b, cert_b)
        lib.admit_verified_theorem("task_c", ex_c, cert_c)
        admitted = lib.wake_sleep_consolidate()
        self.assertTrue(len(admitted) >= 1)
        self.assertGreater(admitted[0].net_gain_bits, 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "lib.json"
            lib.save(p)
            loaded = ScienceLibrary.load(p)
            self.assertEqual(len(loaded.concepts), len(lib.concepts))
            self.assertEqual(loaded.concepts[0].formula, lib.concepts[0].formula)

    def test_transfer_audit_contract_integrity(self):
        from rinko.science.audit import run_transfer_audit

        res = run_transfer_audit(seed=727, include_ablations=False)
        self.assertIn(res["verdict"], ("PASS", "REVISE"))
        self.assertEqual(res["controls"]["alien_full_solve"]["alien_accuracy_drop"], 0)
        self.assertTrue(res["controls"]["shuffled_y"]["passed"])
        self.assertTrue(res["controls"]["random_concepts"]["passed"])
        self.assertTrue(res["controls"]["ood_regime_breakdown"]["passed"])
        self.assertGreater(res["transfer"]["solved"], res["baseline"]["solved"])

    def test_rinko_facade_and_http_science_api(self):
        agent = Rinko()
        self.assertEqual(agent.prove("sum_squares")["certificate"]["status"], "PROVED_UNCONDITIONAL")
        with tempfile.TemporaryDirectory() as tmp:
            httpd = server(0, science_library_path=Path(tmp) / "sci_lib.json")
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{httpd.server_port}"
            try:
                with urllib.request.urlopen(base + "/api/science/presets", timeout=10) as r:
                    presets = json.loads(r.read().decode("utf-8"))
                    self.assertGreaterEqual(len(presets["physics"]), 20)
                    self.assertGreaterEqual(len(presets["math"]), 5)

                req = urllib.request.Request(
                    base + "/api/science/theorize",
                    data=json.dumps({"mode": "feynman", "preset_id": "pendulum_t"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=20) as r:
                    ans = json.loads(r.read().decode("utf-8"))
                    self.assertEqual(ans["result"]["status"], "DISCOVERED")

                req_p = urllib.request.Request(
                    base + "/api/science/prove",
                    data=json.dumps({"preset_id": "euler_prime"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_p, timeout=20) as r:
                    ans_p = json.loads(r.read().decode("utf-8"))
                    self.assertEqual(ans_p["result"]["certificate"]["status"], "REFUTED")
            finally:
                httpd.shutdown()
                httpd.server_close()


if __name__ == "__main__":
    unittest.main()
