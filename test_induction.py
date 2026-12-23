import unittest
from itertools import combinations

from rinko.induction import _generalize, _match, _normalize, _size, propose


class InductionTests(unittest.TestCase):
    def test_repeated_holes_and_recursive_instantiation(self):
        history = [(("*", k, k), 1) for k in (0, 1)]
        trees, rules = propose(history, 21, 12)
        self.assertEqual(len(rules), 1)
        self.assertIn("($0*$0)", rules[0])
        self.assertEqual([_size(t) for t in trees[:3]], [2, 4, 8])
        for prior, t in zip(trees, trees[1:3]):
            self.assertEqual(t, ("*", prior, prior))

    def test_align_commuted_anchors_and_reject_aliases(self):
        history = [(("+", 0, 1), 1), (("+", 1, 0), 1)]
        self.assertFalse(propose(history, 0, 8)[1])
        history.append((("+", 1, 2), 1))
        trees, rules = propose(history, 0, 8)
        self.assertEqual(len(rules), 1)
        self.assertIn(1, trees[0][1:])

    def test_signed_feedback_replaces_an_old_rule(self):
        history = [(("*", k, k), 1) for k in (0, 1)]
        history.append((("*", 3, 3), -2))
        self.assertFalse(propose(history, 0, 8)[1])
        history.extend([(("+", k, 7), 1) for k in (4, 5)])
        rules = propose(history, 0, 8)[1]
        self.assertEqual(len(rules), 1)
        self.assertIn("7", rules[0])

    def test_generalization_covers_both_witnesses(self):
        trees = propose([], 73, 30)[0]
        for a, b in combinations(trees, 2):
            p = _generalize(a, b)
            for witness in (a, b):
                self.assertIsNotNone(next(_match(p, witness, {}), None))
        self.assertFalse(list(_match(("*", "$0", "$0"), ("*", 1, 2), {})))

    def test_seed_budget_and_exclusion(self):
        old = propose([], 82, 100)[0]
        history = [(t, 1 if i % 2 else -1) for i, t in enumerate(old)]
        result = propose(history, 61, 56)
        self.assertEqual(result, propose(history, 61, 56))
        trees = result[0]
        self.assertEqual(len(trees), 56)
        self.assertEqual(len(set(trees)), 56)
        self.assertFalse(set(old).intersection(trees))
        self.assertTrue(all(2 <= _size(t) <= 8 and t == _normalize(t) for t in trees))
        self.assertEqual(propose([], 0, 0), ([], []))

    def test_invalid_history(self):
        huge = 1
        for _ in range(4):
            huge = ("*", huge, huge)
        for row in [(0, float("nan")), (8, 1), (huge, 1), (("-", 1, 2), 1)]:
            with self.assertRaises(ValueError):
                propose([row], 0, 1)


if __name__ == "__main__":
    unittest.main()
