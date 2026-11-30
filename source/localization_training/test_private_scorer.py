import itertools
import math
import random
import unittest
from private_scorer import canonicalize, maximum_assignment, score


def row(op='replace', path='a.py', span=(2, 4), symbol='a.f', anchor=None, new=None):
    return dict(operation=op, old_path=path, new_path=new or path, old_span=span,
                symbol=symbol, insertion_anchor=anchor)


class ScoringTests(unittest.TestCase):
    def test_exact_and_empty(self):
        gold = [row()]
        self.assertAlmostEqual(score(gold, gold)['score'], 1)
        self.assertEqual(score([], gold)['score'], 0)
        with self.assertRaises(ValueError): score([], [])

    def test_interval_and_duplicate_guess(self):
        gold = [row()]
        p = [row(span=(2, 5)), row(span=(2, 5))]
        self.assertEqual(len(canonicalize(p)), 1)
        self.assertAlmostEqual(score(p, gold)['edit_f1'], .75)
        self.assertEqual(score([row(span=(8,9))],gold)['edit_f1'], 0)

    def test_insertion_and_rename(self):
        g = row('insert', span=None, anchor=4)
        p = row('insert', span=None, anchor=7)
        self.assertAlmostEqual(score([p],[g])['edit_f1'], math.exp(-1))
        self.assertEqual(score([row('rename', span=None, new='b.py')],
                               [row('rename', span=None, new='c.py')])['edit_f1'], 0)

    def test_missing_gold_symbols_are_masked(self):
        g = row(symbol=None)
        r = score([row(symbol='a.guess')],[g])
        self.assertIsNone(r['symbol_f1'])
        self.assertAlmostEqual(r['score'], 1)

    def test_assignment_matches_brute_force(self):
        rng = random.Random(12)
        for n,m in [(2,3),(3,2),(4,4)]:
            for _ in range(20):
                matrix = [[rng.random() for _ in range(m)] for _ in range(n)]
                if n <= m:
                    expected = max(sum(matrix[i][j] for i,j in enumerate(p)) for p in itertools.permutations(range(m),n))
                else:
                    expected = max(sum(matrix[i][j] for j,i in enumerate(p)) for p in itertools.permutations(range(n),m))
                self.assertAlmostEqual(maximum_assignment(matrix),expected)


if __name__ == '__main__': unittest.main()
