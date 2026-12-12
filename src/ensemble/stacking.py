import math
from collections import Counter, defaultdict
from typing import Sequence

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.evaluation.calibration import ScoredPrediction, select_vertical_thresholds
from src.core.domain import NONE
from src.ensemble.hybrid import HybridResult


class HybridStack:
    def __init__(self) -> None:
        self.model = make_pipeline(StandardScaler(), LogisticRegression(C=0.25, max_iter=500))

    def fit(self, examples: Sequence[HybridResult]) -> None:
        counts = Counter((item.example.dialogue.vertical, item.example.target == NONE) for item in examples)
        features, labels, weights = [], [], []
        for item in examples:
            target = item.example.target
            assert target is not None
            group = (item.example.dialogue.vertical, target == NONE)
            weight = 1 / (counts[group] ** 0.5 * len(item.features))
            for text, values in item.features.items():
                features.append(values)
                labels.append(text == target)
                weights.append(weight)
        if len(set(labels)) != 2:
            raise ValueError("Для слияния нужны верные и ошибочные варианты на размеченных диалогах")
        scale = len(weights) / sum(weights)
        self.model.fit(features, labels, logisticregression__sample_weight=[scale * weight for weight in weights])
        by_vertical = defaultdict(list)
        for item, (text, score) in zip(examples, self._choices(examples), strict=True):
            by_vertical[item.example.dialogue.vertical].append(
                ScoredPrediction(item.example.target, text, score, item.example.target in item.features and item.example.target != NONE),
            )
        self.common, self.thresholds = select_vertical_thresholds(by_vertical)

    def _choices(self, examples: Sequence[HybridResult]) -> list[tuple[str, float]]:
        if not examples:
            return []
        flat = [values for item in examples for values in item.features.values()]
        scores = iter(self.model.decision_function(flat))
        choices = []
        for item in examples:
            by_text = {text: float(next(scores)) for text in item.features}
            none = by_text.pop(NONE)
            if not by_text:
                choices.append((NONE, 0.0))
                continue
            best = max(by_text, key=by_text.__getitem__)
            margin = max(-60, min(60, by_text[best] - none))
            choices.append((best, 1 / (1 + math.exp(-margin))))
        return choices

    def predict(self, examples: Sequence[HybridResult]) -> list[str]:
        return [text if score >= self.thresholds.get(item.example.dialogue.vertical, self.common) else NONE
                for item, (text, score) in zip(examples, self._choices(examples), strict=True)]


def crossfit_stack(examples: Sequence[HybridResult], folds: int) -> list[str]:
    groups = [item.example.dialogue.chat_id for item in examples]
    if not 2 <= folds <= len(set(groups)):
        raise ValueError("Для слияния нужно не меньше двух фолдов и достаточно уникальных chat_id")
    strata = [f"{item.example.dialogue.vertical}:{item.example.target == NONE}" for item in examples]
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=42)
    predictions = [NONE] * len(examples)
    for train, held in splitter.split(groups, strata, groups):
        stack = HybridStack()
        stack.fit([examples[index] for index in train])
        for index, prediction in zip(held, stack.predict([examples[index] for index in held]), strict=True):
            predictions[index] = prediction
    return predictions
