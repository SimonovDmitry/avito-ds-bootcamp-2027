from dataclasses import dataclass
from typing import Sequence

from src.core.candidates import group_mentions
from src.core.data import Example
from src.core.domain import NONE, Candidate


def _fraction(numerator: float, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


@dataclass
class Metrics:
    examples: int = 0
    prices: int = 0
    predicted_prices: int = 0
    exact_prices: int = 0
    exact_none: int = 0
    covered_prices: int = 0

    def add(self, target: str, prediction: str, covered: bool) -> None:
        self.examples += 1
        self.prices += target != NONE
        self.predicted_prices += prediction != NONE
        self.exact_prices += target != NONE and prediction == target
        self.exact_none += target == prediction == NONE
        self.covered_prices += covered

    @property
    def price_f1(self) -> float:
        return _fraction(2 * self.exact_prices, self.prices + self.predicted_prices)

    @property
    def none_f1(self) -> float:
        total_none = 2 * self.examples - self.prices - self.predicted_prices
        return _fraction(2 * self.exact_none, total_none)

    @property
    def macro_f1(self) -> float:
        return (self.price_f1 + self.none_f1) / 2

    @property
    def accuracy(self) -> float:
        return _fraction(self.exact_prices + self.exact_none, self.examples)

    @property
    def coverage(self) -> float:
        return _fraction(self.covered_prices, self.prices)


class Evaluation:
    def __init__(self) -> None:
        self.overall = Metrics()
        self.by_vertical: dict[str, Metrics] = {}
        self.none_with_numbers = Metrics()
        self.multiple_numbers = Metrics()

    @property
    def mean_vertical_macro_f1(self) -> float:
        return _fraction(
            sum(metrics.macro_f1 for metrics in self.by_vertical.values()), len(self.by_vertical),
        )

    def add(
        self, example: Example, prediction: str, candidates: Sequence[Candidate], *, covered: bool | None = None,
    ) -> None:
        target = example.target
        if target is None:
            raise ValueError("Для оценки нужен эталонный target")

        if covered is None:
            covered = target != NONE and any(candidate.text == target for candidate in candidates)
        vertical = self.by_vertical.setdefault(example.dialogue.vertical, Metrics())
        self.overall.add(target, prediction, covered)
        vertical.add(target, prediction, covered)
        if target == NONE and any(any(char.isdecimal() for char in item.text) for item in candidates):
            self.none_with_numbers.add(target, prediction, covered)
        mentions = (
            max(group, key=lambda item: item.end - item.start)
            for group in group_mentions(candidates)
        )
        if len({(item.amount, item.currency or "RUB") for item in mentions}) > 1:
            self.multiple_numbers.add(target, prediction, covered)

    def report(self) -> str:
        header = (
            f"{'Срез':<23} {'N':>6} {'Цен':>6} {'Accuracy':>10} {'Macro-F1':>10} "
            f"{'F1 цены':>10} {'F1 NONE':>10} {'Покрытие':>10}"
        )
        lines = [header, "-" * len(header)]
        groups = [("Все диалоги", self.overall), *sorted(self.by_vertical.items())]
        groups.append(("Несколько сумм", self.multiple_numbers))
        for label, metrics in groups:
            coverage = f"{metrics.coverage:.3f}" if metrics.prices else "—"
            lines.append(
                f"{label:<23} {metrics.examples:>6} {metrics.prices:>6} "
                f"{metrics.accuracy:>10.3f} {metrics.macro_f1:>10.3f} "
                f"{metrics.price_f1:>10.3f} {metrics.none_f1:>10.3f} {coverage:>10}"
            )
        lines.append(f"Среднее Macro-F1 по вертикалям = {self.mean_vertical_macro_f1:.5f}")
        lines.append(
            "NONE с числовыми кандидатами: "
            f"{self.none_with_numbers.predicted_prices} ложных извлечений "
            f"из {self.none_with_numbers.examples} диалогов"
        )
        lines.append(
            "Эталон среди кандидатов: "
            f"{self.overall.covered_prices} из {self.overall.prices} диалогов с ценой"
        )
        return "\n".join(lines)
