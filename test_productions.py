"""Structural induction consumes observed gains, never test labels."""

import json
import unittest

from rinko.productions import proposals, summary, update


def row(expr, parent=None, reward=0.3, key=None):
    return dict(expr=expr, parent=parent, reward=reward, id=key)


def repair(x):
    parent = ["square", x]
    return row(["cos", parent], parent)


class ProductionTests(unittest.TestCase):
    def test_distinct_support_and_conditional_edit(self):
        one = update({}, [repair(0), repair(0)])
        self.assertEqual(summary(one)["active"], 0)
        two = update(one, [repair(1)])
        self.assertEqual(summary(one)["active"], 0)
        rule = two["rules"][0]
        self.assertEqual(rule["lhs"], ["square", "$0"])
        self.assertEqual(rule["rhs"], ["cos", ["square", "$0"]])
        self.assertEqual(rule["support"], 2)
        self.assertFalse(proposals(two, [0, 1, ["sin", 1]]))
        novel = ["square", ["sub", 1, 0]]
        self.assertEqual(
            proposals(two, [novel], 1),
            [dict(expr=["cos", novel], parent=novel, id=rule["id"])],
        )

    def test_commuted_aliases_and_primitives_cannot_create_templates(self):
        examples = [row(["sin", ["mul", 0, 1]]), row(["sin", ["mul", 1, 0]])]
        self.assertFalse(update({}, examples)["rules"])
        self.assertFalse(update({}, [row(["sin", 0]), row(["sin", 1])])["rules"])

    def test_repeated_slot_recursion_and_subtree(self):
        m = update({}, [row(["mul", i, i]) for i in (0, 1)])
        self.assertEqual(m["rules"][0]["rhs"], ["mul", "$0", "$0"])
        p = ["sin", 1]
        f = ["mul", p, p]
        options = [r["expr"] for r in proposals(m, [p])]
        self.assertIn(f, options)
        self.assertIn(["sin", ["mul", 1, 1]], options)
        self.assertIn(["mul", f, f], options)
        self.assertNotIn(["mul", 1, p], options)
        self.assertEqual(proposals(m, [p], 0), [])

    def test_prospective_batch_veto_recovery_and_revision(self):
        start = update({}, [repair(0), repair(1)])
        key = start["rules"][0]["id"]
        x = proposals(start, [["square", ["sub", 0, 1]]], 1)[0]
        hit = update(start, [row(x["expr"], key=key)] * 7)
        self.assertEqual(summary(hit)["hits"], 1)
        fail = update(hit, [row(x["expr"], reward=-0.8, key=key)])
        self.assertEqual(summary(fail)["vetoes"], 1)
        self.assertFalse(proposals(fail, [["square", ["add", 0, 1]]]))
        other = update(fail, [row(["sin", ["abs", i]]) for i in (0, 1)])
        self.assertEqual(summary(other)["active"], 1)
        self.assertNotEqual(other["rules"][0]["id"], key)
        one = update(other, [repair(0)])
        self.assertFalse(next(r for r in one["rules"] if r["id"] == key)["active"])
        both = update(one, [repair(1)])
        self.assertTrue(next(r for r in both["rules"] if r["id"] == key)["active"])
        restored = json.loads(json.dumps(both, allow_nan=False))
        self.assertEqual(
            proposals(restored, [["square", ["add", 0, 1]]]),
            proposals(both, [["square", ["add", 0, 1]]]),
        )

    def test_validation_and_window(self):
        m = update({}, [repair(0), repair(1)])
        for _ in range(8):
            m = update(m, [])
        self.assertFalse(m["evidence"])
        self.assertFalse(proposals(m, [["square", ["add", 0, 1]]]))
        for x in (
            True,
            2,
            ["eval", 0],
            ["mul", 1],
            ["sin", ["sin", ["sin", ["sin", ["sin", ["cos", 0]]]]]],
        ):
            with self.assertRaises(ValueError):
                update({}, [row(x)])
        with self.assertRaises(ValueError):
            update({}, [row(1, reward=float("nan"))])
