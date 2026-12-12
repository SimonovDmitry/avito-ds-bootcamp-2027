import csv
import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from src.core.candidates import CandidateExtractor
from src.core.data import read_examples
from src.core.domain import NONE


@unittest.skipUnless(
    all(find_spec(name) for name in ("catboost", "numpy", "scipy", "sklearn")),
    "Требуются зависимости CatBoost",
)
class CatBoostTest(unittest.TestCase):
    def test_artifact_preserves_predictions_and_threshold(self):
        from src.models.catboost.model import CatBoostPriceModel
        from src.training.catboost import CatBoostTrainer

        with TemporaryDirectory() as directory:
            root = Path(directory)
            train = root / "train.csv"
            artifact = root / "catboost.cbm"
            with train.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("chat_id", "vertical", "payload", "target"))
                for index in range(20):
                    price = str(500 + index)
                    positive = index < 10
                    text = f"За {price} отдадите?" if positive else f"Нужно {price} штук"
                    payload = json.dumps([{"side": False, "text": text}], ensure_ascii=False)
                    writer.writerow((index, "Goods", payload, price if positive else NONE))

            model = CatBoostTrainer(folds=2, iterations=10, threads=1).train(train)
            model.save(artifact)
            restored = CatBoostPriceModel.load(artifact)
            self.assertEqual(
                model.classifier.get_probability_threshold(),
                restored.classifier.get_probability_threshold(),
            )
            extractor = CandidateExtractor()
            predictions = set()
            for example in read_examples(train, require_target=True):
                candidates = extractor.extract(example.dialogue)
                prediction = restored.predict(example.dialogue, candidates)
                self.assertEqual(model.predict(example.dialogue, candidates), prediction)
                self.assertIn(prediction, [None, *candidates])
                predictions.add(prediction is not None)
            self.assertEqual(predictions, {False, True})

    def test_threshold_uses_exact_spans(self):
        from src.evaluation.calibration import ScoredPrediction, select_threshold

        threshold, metrics = select_threshold([
            ScoredPrediction("12к", "12к", 0.66, True),
            ScoredPrediction("NONE", "125", 0.57, False),
            ScoredPrediction("13к", "13", 0.52, True),
        ])

        self.assertAlmostEqual(threshold, 0.66)
        self.assertEqual(metrics.exact_prices, 1)
        self.assertEqual(metrics.predicted_prices, 1)
        self.assertEqual(metrics.exact_none, 1)
