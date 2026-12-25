"""Rolling validation, negative controls and frozen model reuse."""

import json
import unittest
import numpy as np
from rinko import horizon, projection
from rinko.records import fingerprint


def run_case(t, x, h):
    names = ["alpha", "Q", "D"][: x.shape[1]]
    state = dict(
        names=names, programs=dict(zip(names, projection.fit_discrete(t, x, names, ())))
    )
    dt = [float(t[-1] - t[-2])] * (h + 1)
    original = projection.project(state, x[-2:], dt, t[-1])
    result = horizon.evaluate(t, x, state, dt, original)
    assert original is result["original"]
    return result, dt


class TestHorizon(unittest.TestCase):
    def test_joint_harmonic_and_replay(self):
        t = np.arange(170) * 0.07
        a = 2 * np.pi * t / 1.337
        x = np.column_stack((0.5 + np.cos(a * 2), 1.2 * np.sin(a - 0.78)))
        x += np.random.default_rng(714).normal(size=x.shape) * 0.01
        r, dt = run_case(t, x, 33)
        self.assertEqual(r["selected"], "phase")
        self.assertAlmostEqual(1 / r["model"]["frequency"], 1.337, places=2)
        self.assertEqual(r["trials"]["original"]["folds"][-1]["cut"], len(t) - 33)
        self.assertEqual(r["forecast"]["model_id"], fingerprint(r["model"]))
        model = json.loads(json.dumps(r["model"], allow_nan=False))
        self.assertEqual(r["forecast"], horizon.replay(model, t, x, dt))
        more = horizon.replay(model, t, x, dt + [dt[0]] * 8)
        np.testing.assert_allclose(r["forecast"]["rows"], more["rows"][:33])

    def test_noise_not_periodic(self):
        t = np.arange(121) * 0.25
        x = np.random.default_rng(123).normal(size=(121, 2))
        r, _ = run_case(t, x, 40)
        self.assertNotIn(r["selected"], ("lag", "phase"))
        self.assertEqual(len(r["forecast"]["rows"]), 40)
        self.assertIn("failure", r["trials"]["phase"])

    def test_changing_sampling(self):
        t = np.arange(90.0) / 10
        x = np.cos(t[:, None] * 4)
        t[-1] += 0.02
        r, _ = run_case(t, x, 33)
        self.assertIn("failure", r["trials"]["lag"])
        self.assertIn("failure", r["trials"]["linear_ar2"])
        self.assertLess(r["validated_steps"], 33)

    def test_first_validation_origin_does_not_learn_the_future(self):
        t = np.arange(96.0) * 0.1
        x = np.sin(t[:, None] * 3.4)
        r, _ = run_case(t, x, 12)
        x[63:] *= -1
        other, _ = run_case(t, x, 12)
        for k, trial in r["trials"].items():
            self.assertEqual(trial["folds"][:1], other["trials"][k]["folds"][:1])
