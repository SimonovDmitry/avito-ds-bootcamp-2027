from dataclasses import dataclass, replace
from typing import Iterator, Mapping, Sequence

from src.core.domain import NONE
from src.evaluation.metrics import Metrics


@dataclass(frozen=True)
class ScoredPrediction:
    target: str
    choice: str
    score: float
    covered: bool


def select_threshold(predictions: Sequence[ScoredPrediction]) -> tuple[float, Metrics]:
    return max(_threshold_curve(predictions), key=lambda point: point[1].macro_f1)


def select_vertical_thresholds(
    by_vertical: Mapping[str, Sequence[ScoredPrediction]],
) -> tuple[float, dict[str, float]]:
    if not by_vertical:
        raise ValueError("Для подбора порогов нужны прогнозы хотя бы одной вертикали")
    curves = {name: list(_threshold_curve(items)) for name, items in by_vertical.items()}
    best_step = max(
        zip(*curves.values(), strict=True),
        key=lambda points: sum(metrics.macro_f1 for _, metrics in points),
    )
    common, _ = best_step[0]
    thresholds = {}
    for name, curve in curves.items():
        totals = curve[0][1]
        if 0 < totals.prices < totals.examples:
            local, _ = max(curve, key=lambda point: point[1].macro_f1)
            thresholds[name] = (local + common) / 2
    return common, thresholds


def _threshold_curve(predictions: Sequence[ScoredPrediction]) -> Iterator[tuple[float, Metrics]]:
    # Sweep the same thresholds while adding each accepted prediction only once.
    metrics = Metrics()
    for item in predictions:
        metrics.add(item.target, NONE, item.covered)
    ranked = sorted(
        (item for item in predictions if item.choice != NONE and item.score >= 0.01),
        key=lambda item: item.score, reverse=True,
    )
    index = 0
    for step in range(100, 0, -1):
        threshold = step / 100
        while index < len(ranked) and ranked[index].score >= threshold:
            item = ranked[index]
            metrics.predicted_prices += 1
            metrics.exact_prices += item.choice == item.target
            metrics.exact_none -= item.target == NONE
            index += 1
        yield threshold, replace(metrics)
