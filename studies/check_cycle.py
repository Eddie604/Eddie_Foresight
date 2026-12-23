"""Run all short tests. Keep the seven long transfer/evolution runs explicit."""
import unittest

LONG = {
    "test_clean_transfer_audit_and_negative_controls",
    "test_cross_process_hashseed_reproducibility",
    "test_dependency_invalidation_cascade_and_evolution",
    "test_transfer_audit_contract_integrity",
    "test_multi_family_and_compositional_transfer_strict_pass",
    "test_multi_seed_stability_and_external_blind_suite",
    "test_autonomous_longitudinal_evolution",
}


def cases(suite):
    for test in suite:
        if isinstance(test, unittest.TestSuite):
            yield from cases(test)
        else:
            yield test


if __name__ == "__main__":
    all_cases = list(cases(unittest.defaultTestLoader.discover(".")))
    selected = unittest.TestSuite()
    for test in all_cases:
        if test.id().rsplit(".", 1)[-1] in LONG:
            print("Deferred", test.id(), flush=True)
        else:
            selected.addTest(test)
    result = unittest.TextTestRunner(verbosity=2).run(selected)
    raise SystemExit(int(not result.wasSuccessful()))
