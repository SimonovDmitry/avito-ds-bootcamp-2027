import unittest

from src.core.domain import NONE
from src.evaluation.top3 import Coverage


class Top3CoverageTest(unittest.TestCase):
    def test_union_gives_credit_once_and_none_stays_available(self):
        metrics = Coverage()
        metrics.add("1 000", "1000", "1 000", False, True)
        metrics.add("2 000", NONE, "2 000", True, True)
        metrics.add("3 000", NONE, "3000", False, False)
        metrics.add(NONE, "500", NONE, False, False)
        self.assertEqual(metrics.added, 1)
        self.assertEqual(metrics.union.coverage, 2 / 3)
        self.assertEqual(metrics.union.exact_prices, 2)
        self.assertEqual(metrics.union.exact_none, 1)
        self.assertEqual(metrics.max_aware.exact_prices, 0)
        self.assertGreater(metrics.union.macro_f1, metrics.max_aware_oracle.macro_f1)
