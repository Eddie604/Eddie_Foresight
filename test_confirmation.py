import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from rinko import Rinko
from rinko.science import DIMLESS, VarSpec, ScienceEngine
from rinko.science.confirmation import partition
from rinko.server import server


class ConfirmationTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(4119)
        self.x = rng.uniform(0.2, 3, (90, 2))
        self.y = self.x[:, 0] * self.x[:, 1]
        self.specs = [VarSpec(name, DIMLESS, (0.2, 3.0), True) for name in ("x", "y")]

    def test_holdout_cannot_steer_formula(self):
        _, _, train, held = partition(self.x, self.y, "iid")
        self.assertFalse(set(train) & set(held))
        other = self.y.copy()
        other[held] = self.y[held[::-1]]
        good, bad = [
            Rinko().theorize(self.x, values, self.specs, DIMLESS)
            for values in (self.y, other)
        ]
        self.assertEqual(good.formula, bad.formula)
        self.assertEqual(good.r2, bad.r2)
        self.assertTrue(good.evidence["validated"])
        self.assertEqual(bad.status, "INCONCLUSIVE")
        self.assertTrue(bad.evidence["candidate"])
        self.assertFalse(bad.evidence["validated"])

    def test_replicates_and_small_samples(self):
        x = np.tile(self.x[:6], (20, 1))
        y = np.tile(self.y[:6], 20)
        result = Rinko().theorize(x, y, self.specs, DIMLESS)
        self.assertEqual(result.status, "INCONCLUSIVE")
        self.assertEqual(result.evidence["test_units"], 2)
        self.assertFalse(result.evidence["validated"])

    def test_library_rejects_reused_and_unconfirmed_data(self):
        agent = Rinko()
        result = agent.theorize(
            self.x,
            self.y,
            self.specs,
            DIMLESS,
            task_name="known",
            record_to_library=True,
            X_ood=self.x,
            y_ood=self.y,
        )
        self.assertTrue(result.evidence["validated"])
        self.assertFalse(result.evidence["admitted"])
        self.assertFalse(agent.science.library.validated_laws)
        null = agent.theorize(
            self.x,
            np.ones(len(self.x)),
            self.specs,
            DIMLESS,
            task_name="constant",
            record_to_library=True,
        )
        self.assertFalse(null.evidence["validated"])
        self.assertFalse(agent.science.library.validated_laws)

    def test_persistence_requires_fresh_audit(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "test.json"
            with server(0, science_library_path=path) as http:
                run = http.science_lab.theorize
                e = json.loads(
                    run(dict(preset_id="pendulum_t", record_to_library=True))
                )["result"]["evidence"]
                self.assertTrue(e["persisted"], e)
            self.assertEqual(len(ScienceEngine(path).library.validated_laws), 1)
