"""Scale correction and independent binding checks."""

import unittest
import numpy as np
from studies.algebra_holdout import observed_coefficients, relations, extract_links


class ScaleTests(unittest.TestCase):
    def test_chain_rule_including_repeats_and_bias(self):
        c = {(): [1.0, 2.0], (0,): [-2.0, 0.7], (1, 1, 0): [0.6, -0.3]}
        s = np.array([0.01, 27.0])
        x = np.array([2.5, 0.27])

        def evaluate(c, x):
            return sum(np.asarray(v) * np.prod(x[list(k)]) for k, v in c.items())

        np.testing.assert_allclose(
            evaluate(observed_coefficients(c, s), s * x), s * evaluate(c, x), rtol=1e-12
        )
        with self.assertRaises(ValueError):
            observed_coefficients(c, [1.0, 0.0])

    def test_compact_indices_and_roles(self):
        train = dict(names=["a", "b"], units=["1", "1"])
        c = {(0,): [1.0, -4.0], (1,): [-2.0, 1.0]}
        link = dict(dependent=[2, 1], base=[2, 0], ratio=-4.0)
        row = dict(
            order=1,
            features=["1", "b", "a"],
            after=dict(features=["a", "b"], coefficients=list(c.values())),
            bindings=[
                link,
                dict(link, status="rejected"),
                dict(link, ratio=3.0),
                dict(link, base=[-1, 0]),
            ],
        )
        report = relations(row, train, c)
        self.assertEqual(report["outside_hits"], 1)
        self.assertEqual(report["direct_hits"], 0)
        self.assertEqual(report["filtered"], 1)
        self.assertEqual(report["incomparable"], 2)
        source = extract_links(
            dict(bindings=[], features=["a", "b"]), {}, dict(ties=1, constraints=[link])
        )
        self.assertEqual(source[1], [])

    def test_distinct_scale_changes_numeric_pairs(self):
        c = {(0,): [-0.17, 1.23], (1,): [-1.23, -0.17], (0, 1): [0.073, -0.073]}
        train = dict(names=["a", "b"], units=["m", "m"])
        self.assertEqual(relations({}, train, c)["true_numeric_pairs"], 3)
        self.assertEqual(
            relations({}, train, observed_coefficients(c, [0.01, 27.0]))[
                "true_numeric_pairs"
            ],
            1,
        )
