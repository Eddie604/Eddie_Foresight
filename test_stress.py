import json
import unittest

import numpy as np

from rinko.stress import audit
from rinko.rollout import predict


class TestStress(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(60, dtype=float)
        self.x = (0.98**self.t)[:, None]
        self.p = {
            "A": dict(
                mode="rate",
                version=1,
                inputs=["A", "slope"],
                bias=0.0,
                terms=[
                    dict(expr=["input", 0], label="A", weight=-0.02),
                    dict(
                        expr=["div", ["const", 1], ["input", 0]],
                        label="1/A",
                        weight=1e-7,
                    ),
                ],
            )
        }

    def test_ablation_does_not_change_original(self):
        old = json.dumps(self.p)
        r = audit(self.p, self.t, self.x, ["A"], 13)
        self.assertEqual(json.dumps(self.p), old)
        self.assertEqual(r["status"], "adopted")
        self.assertEqual(r["selected"], "delete:A:1")
        self.assertEqual(len(r["candidate"]["A"]["terms"]), 1)
        self.assertEqual(r["holdout"][r["selected"]]["stress_failures"], 0)
        cases = {v["name"]: v for v in r["tests"]}
        self.assertTrue(cases["zero"]["diagnostics"]["near_singular"])
        self.assertEqual(cases["zero"]["status"], "stopped")
        self.assertIn("final_amplification", cases["perturb"])
        self.assertEqual(cases["reference"]["diagnostics"]["completed"], 13)
        self.assertIn("cross_zero", cases)
        json.dumps(r, allow_nan=False)

    def test_suffix_can_veto_but_not_select(self):
        r = audit(self.p, self.t, self.x, ["A"], 7)
        changed = self.x.copy()
        future = predict(list(self.p.values()), changed[46:48], np.ones(13))
        changed[48:] = future["rows"]
        check = audit(self.p, self.t, changed, ["A"], 7)
        self.assertEqual(check["validation"], r["validation"])
        self.assertEqual(check["tests"], r["tests"])
        self.assertEqual(check["selected"], r["selected"])
        self.assertEqual(check["status"], "rolled_back")
        self.assertIsNone(check["candidate"])

    def test_off_origin_denominator(self):
        self.p["A"]["terms"][1]["expr"][-1] = ["sub", ["input", 0], ["const", 1.25]]
        r = audit(self.p, self.t, self.x, ["A"], 11)
        bad = next(v for v in r["tests"] if v["name"] == "boundary[0]=1.25")
        self.assertEqual(bad["diagnostics"]["min_abs_denominator"], 0)
        self.assertEqual(bad["diagnostics"]["stopped_at"], 1)

    def test_short_and_stable_inputs(self):
        self.assertEqual(
            audit(self.p, self.t[:7], self.x[:7], ["A"], 3)["status"], "insufficient"
        )
        self.p["A"]["terms"].pop()
        r = audit(self.p, self.t, self.x, ["A"], 8)
        self.assertEqual(r["status"], "unchanged")
        self.assertIsNone(r["candidate"])
