"""Tier 3 & Tier 4 Scientific Acceptance Suite: multi-family transfer, ablations, multi-seed & external blind."""

from __future__ import annotations

import unittest

from rinko.science.audit import run_external_blind_benchmark, run_transfer_audit
from rinko.science.curiosity import EvolutionEvaluator


class TestScientificAcceptance(unittest.TestCase):
    def test_multi_family_and_compositional_transfer_strict_pass(self):
        report = run_transfer_audit(seed=727, include_ablations=True)
        self.assertEqual(report["verdict"], "PASS", msg=f"Audit verdict was {report['verdict']}: {report['ledger']}")
        self.assertEqual(report["leakage_check"]["canonical_overlap_count"], 0)
        self.assertFalse(report["leakage_check"]["subtree_target_in_source"])

        # All 4 negative controls must pass
        for cname, cdata in report["controls"].items():
            self.assertTrue(cdata["passed"], msg=f"Negative control {cname} failed: {cdata}")

        # Genuine search compression (transfer evals < baseline evals) & positive net savings under BOTH schedules
        self.assertLess(report["transfer"]["evals"], report["baseline"]["evals"])
        self.assertGreater(report["unified_ledger"]["pricing_schedules"]["balanced_scientific"]["net_savings"], 0.0)
        self.assertGreater(report["unified_ledger"]["pricing_schedules"]["compute_dominant"]["net_savings"], 0.0)

        # Multi-family & cross-family coverage
        by_family: dict[str, int] = {}
        for t in report["transfer"]["tasks"]:
            if t["solved"]:
                by_family[t["family"]] = by_family.get(t["family"], 0) + 1
        self.assertGreaterEqual(by_family.get("lorentz_metric", 0), 4)
        self.assertGreaterEqual(by_family.get("harmonic_saturation", 0), 4)
        self.assertGreaterEqual(by_family.get("cross_family_composition", 0), 1)

        # Expanded no-knowledge baseline & causal attribution
        ab = report["ablations_and_equal_budget"]
        self.assertGreater(ab["equal_evals_budget"]["transfer_solved"], ab["equal_evals_budget"]["baseline_solved"])
        self.assertGreater(ab["equal_time_budget"]["transfer_solved"], ab["equal_time_budget"]["baseline_solved"])
        causal = ab["causal_concept_attribution"]
        self.assertEqual(causal["concept_discovery_precision"], 1.0)

    def test_multi_seed_stability_and_external_blind_suite(self):
        for s in (727, 1024):
            with self.subTest(seed=s):
                rep = run_transfer_audit(seed=s, include_ablations=False)
                self.assertEqual(rep["verdict"], "PASS")
                self.assertLess(rep["transfer"]["evals"], rep["baseline"]["evals"])

        ext = run_external_blind_benchmark(seed=1024)
        self.assertGreaterEqual(ext["physics_solved"], 3)
        self.assertEqual(ext["math_tcc_status"], "PROVED_CONDITIONAL_DOMAIN")
        self.assertIn("x != 2", ext["math_tcc_precondition"] or "")

    def test_autonomous_longitudinal_evolution(self):
        evo = EvolutionEvaluator().run_longitudinal_evaluation(seed=727)
        m = evo["metrics"]
        self.assertEqual(m["false_knowledge_admission_rate"], 0.0)
        self.assertGreaterEqual(m["cascade_quarantine_latency_steps"], 1)
        self.assertGreater(m["cumulative_reuse_net_gain"], 0.0)
        self.assertLess(m["target_eval_compression_ratio"], 1.0)
        self.assertEqual(m["concept_discovery_precision"], 1.0)
        self.assertLess(evo["metrics"]["concept_precision_before_self_mod"], 1.0)


if __name__ == "__main__":
    unittest.main()
