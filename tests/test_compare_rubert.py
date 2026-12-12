import unittest
from importlib.util import find_spec

from src.evaluation.calibration import ScoredPrediction, select_vertical_thresholds
from src.core.data import Example
from src.core.domain import NONE, Dialogue
from src.evaluation.metrics import Evaluation


class VerticalCalibrationTest(unittest.TestCase):
    def test_equal_vertical_weight_differs_from_pooling(self):
        evaluation = Evaluation()
        for vertical, target, prediction in (
            ("Goods", "500", "500"), ("Goods", NONE, NONE), ("Goods", NONE, NONE),
            ("Services", "500", NONE), ("Services", NONE, NONE),
        ):
            evaluation.add(Example(Dialogue("chat", vertical, ()), target), prediction, [])
        self.assertAlmostEqual(evaluation.mean_vertical_macro_f1, (1 + 1 / 3) / 2)
        self.assertNotEqual(evaluation.mean_vertical_macro_f1, evaluation.overall.macro_f1)

    def test_absent_class_uses_the_common_cutoff(self):
        common, thresholds = select_vertical_thresholds({
            "Goods": [ScoredPrediction("500", "500", 0.6, True), ScoredPrediction(NONE, "500", 0.5, False)],
            "Services": [ScoredPrediction(NONE, "500", 0.5, False)],
        })
        self.assertEqual(common, 0.6)
        self.assertEqual(thresholds, {"Goods": 0.6})

    @unittest.skipUnless(
        all(find_spec(name) for name in ("torch", "transformers", "sklearn")),
        "Требуются зависимости RuBERT",
    )
    def test_cutoffs_are_fitted_without_held_out_scores(self):
        from src.evaluation.compare_rubert import _decisions

        rows = [
            ScoredPrediction("500", "500", 0.20, True),
            ScoredPrediction(NONE, "500", 0.10, False),
            ScoredPrediction("600", "600", 0.55, True),
            ScoredPrediction(NONE, "600", 0.45, False),
        ]
        splits = [([0, 1], [2, 3]), ([2, 3], [0, 1])]
        fixed, common, per_vertical = _decisions(rows, ["Goods"] * len(rows), splits, 0.5)
        self.assertEqual(fixed, [NONE, NONE, "600", NONE])
        self.assertEqual(common, [NONE, NONE, "600", "600"])
        self.assertEqual(per_vertical, common)
