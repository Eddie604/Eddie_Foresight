"""Tests of the discovery interface, independent of the browser and Triad results."""

from fractions import Fraction
import json
import unittest
from itertools import product

from rinko import Rinko
from rinko.discovery import Tool, Workshop, distinguishing, factors, combine
from rinko.linear import LinearTool, separate
from rinko.continual import Researcher, discriminate


class DiscoveryTests(unittest.TestCase):
    def test_state_obstructions(self):
        def f(w):
            return w[-3:] == (0, 0, 1)

        a = Rinko()
        r = a.discover(2, f, extra=[(0, 0, 1)])
        self.assertTrue(r.splits)
        for t in r.splits:
            p, q = t["prefix"]
            self.assertTrue(all(f(p + e) == f(q + e) for e in t["tests"]))
            self.assertNotEqual(f(p + t["suffix"]), f(q + t["suffix"]))
        for n in range(10):
            for w in product(range(2), repeat=n):
                self.assertEqual(r.tool(w), f(w))
        self.assertEqual(r.tool((0,) * 2000 + (1,)), True)

    def test_product_and_reload(self):
        a = Rinko()
        u = a.discover(2, lambda w: w.count(0) % 2)
        v = a.discover(2, lambda w: w.count(1) % 3)
        snapshot = a.workshop.dump()
        a = Rinko()
        a.restore_workshop(snapshot)
        r = a.discover(2, lambda w: 3 * (w.count(0) % 2) + w.count(1) % 3)
        self.assertEqual(r.origin, "product")
        self.assertEqual(len(r.tool.rows), 6)
        self.assertEqual(
            set(factors(r.tool.rows)).issuperset([u.tool.rows, v.tool.rows]), True
        )
        self.assertEqual(combine(u.tool.rows, v.tool.rows), r.tool.rows)
        self.assertIsNone(
            distinguishing(r.tool, Tool.load(json.loads(json.dumps(r.tool.dump()))))
        )
        self.assertIsNotNone(r.question)

    def test_exact_integer(self):
        def fn(w):
            return sum(x + 2 for x in w) ** 2

        r = Rinko().discover(3, fn)
        self.assertIsInstance(r.tool, LinearTool)
        self.assertEqual(r.tool((0, 1, 2) * 200), 1800**2)
        self.assertEqual(len(r.tool.axes), 3)
        self.assertTrue(any("rank" in t for t in r.splits))
        restored = LinearTool.load(json.loads(json.dumps(r.tool.dump())))
        self.assertIsNone(separate(r.tool, restored))
        z = LinearTool((1,), (((2,),), ((3,),), ((4,),)), ((),), ((),))
        self.assertEqual(separate(r.tool, z), ())
        self.assertEqual(z((0,) * 500), 2**500)

    def test_nontrivial_equivalence(self):
        a = LinearTool((1,), (((2,),),), ((),), ((),))
        b = LinearTool((1, 0), (((2, 1), (0, 3)),), ((), (0,)), ((), (0,)))
        self.assertIsNone(separate(a, b))
        c = LinearTool((1, 0), (((2, 1), (1, 3)),), ((), (0,)), ((), (0,)))
        self.assertEqual(separate(a, c), (0, 0))
        d = LinearTool((1,), (((Fraction(1, 2),),),), ((),), ((),))
        self.assertEqual(d((0,) * 4), Fraction(1, 16))

    def test_rejection_and_budget(self):
        asked = []

        def f(w):
            self.assertNotIn(w, asked)
            asked.append(w)
            return int(len(w) > 15)

        a = Rinko()
        r = a.discover(3, f, budget=7)
        self.assertIsNone(r.tool)
        self.assertLessEqual(r.cost, 7)
        self.assertEqual(len(a.workshop.library), 0)
        with self.assertRaises(ValueError):
            a.discover(2, f, extra=[(2,)])

    def test_investigator(self):
        a = Rinko()
        f = lambda w: len(w) % 2
        g = lambda w: int(len(w) % 3 == 0)
        a.investigate(2, f)
        a.investigate(2, g)
        b = Rinko()
        b.restore_investigator(a.investigator.dump())
        r = b.investigate(2, f)
        self.assertEqual(r.origin, "reuse")
        self.assertTrue(any(reason == "separate" for _, _, reason in r.record))
        self.assertEqual(r.tool((0, 1, 0)), 1)
        self.assertEqual(len(r.record), len(set(w for w, _, _ in r.record)))
        self.assertAlmostEqual(r.cost, sum(1 + 0.05 * len(w) for w, _, _ in r.record))
        self.assertEqual(b.round, 0)
        self.assertTrue(json.dumps(r.dump()))

    def test_research_exhaustion(self):
        m = Researcher()
        m.investigate(2, lambda w: False)
        r = m.investigate(2, lambda w: True, budget=1, extra=[(1,) * 30])
        self.assertEqual(r.origin, "abstain")
        self.assertLessEqual(r.cost, 1)

    def test_contradiction(self):
        a = Tool(((0, 0),), (False,))
        b = Tool(((1, 0), (2, 0), (2, 2)), (False, False, True))
        self.assertEqual(discriminate([a, b], {}), (0, 0))
        self.assertIsNone(distinguishing(b, b))

    def test_conditional_proof(self):
        from rinko.inspection import obligations, verify_observations

        target = Tool(((0, 1), (1, 0)), (0, 1))
        sample = obligations(target)
        record = [(w, target(w), "test") for w in sample]
        self.assertEqual(verify_observations(target, record)["requires_max_states"], 2)
        for m in product(range(2), repeat=4):
            for out in product(range(2), repeat=2):
                other = Tool((m[:2], m[2:]), out)
                if all(other(w) == target(w) for w in sample):
                    self.assertIsNone(distinguishing(target, other))
        oversized = Tool(((1,), (2,), (2,)), (0, 0, 1))
        small = Tool(((0,),), (0,))
        self.assertTrue(
            verify_observations(
                small, [(w, oversized(w), "test") for w in obligations(small)]
            )
        )
        self.assertEqual(distinguishing(small, oversized), (0, 0))

    def test_rollback(self):
        from rinko.inspection import inspect

        book = Researcher()
        book.investigate(3, lambda w: len(w) % 2)
        old = book.dump()
        r = inspect(book, 3, lambda w: "new", budget=2)
        self.assertIsNone(r.tool)
        self.assertEqual(book.dump(), old)
        self.assertLessEqual(r.units, 40)
        r = inspect(book, 3, lambda w: len(w) % 2)
        self.assertIsNotNone(r.certificate)
        self.assertEqual(len(r.ledger), len(set(w for w, y, m in r.ledger)))

    def test_deterministic_recovery(self):
        a = Rinko()
        target = lambda w: w.count(1) % 3
        x = a.investigate_checked(2, target)
        b = Rinko()
        b.restore_investigator(a.investigator.dump())
        older = b.investigate_checked(2, target)
        self.assertEqual(older.origin, "reuse")
        self.assertEqual(older.tool, x.tool)
        self.assertIsNotNone(older.certificate)


if __name__ == "__main__":
    unittest.main()
