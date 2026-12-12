import json
import os
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Sequence

from src.core.candidates import CandidateExtractor
from src.core.data import DatasetError, read_examples
from src.core.domain import NONE, TextSpan
from src.evaluation.metrics import Metrics

if TYPE_CHECKING:
    from src.models.rubert.max_aware import MaximumAwareRubertPriceModel
    from src.models.rubert.span import SpanRubertPriceModel


def _prediction(ranked: Sequence[tuple[TextSpan, float]], threshold: float) -> str:
    return ranked[0][0].text if ranked and ranked[0][1] >= threshold else NONE


def _serialize(ranked: Sequence[tuple[TextSpan, float]]) -> list[dict]:
    return [
        {"message_index": span.message_index, "start": span.start, "end": span.end, "text": span.text, "score": score}
        for span, score in ranked
    ]


@dataclass
class Coverage:
    max_aware: Metrics = field(default_factory=Metrics)
    span: Metrics = field(default_factory=Metrics)
    union: Metrics = field(default_factory=Metrics)
    max_aware_oracle: Metrics = field(default_factory=Metrics)

    def add(self, target: str, max_aware: str, span: str, max_aware_hit: bool, span_hit: bool) -> None:
        union_hit = max_aware_hit or span_hit
        self.max_aware.add(target, max_aware, max_aware_hit)
        self.span.add(target, span, span_hit)
        self.union.add(target, target if union_hit else NONE, union_hit)
        self.max_aware_oracle.add(target, target if max_aware_hit else NONE, max_aware_hit)

    @property
    def added(self) -> int:
        return self.union.covered_prices - self.max_aware.covered_prices


def _report(total: Coverage, by_vertical: dict[str, Coverage]) -> str:
    lines = [
        "Точное покрытие топ-3 среди диалогов с эталонной ценой. В объединении до шести строк.",
        f"{'Срез':<15} {'Цен':>6} {'Max-Aware':>13} {'Span':>13} {'Объединение':>13} {'Добавлено к Max-Aware':>14}",
    ]
    for label, item in [("Все диалоги", total), *sorted(by_vertical.items())]:
        coverage = [f"{m.covered_prices} ({m.coverage:.1%})" if m.prices else "—" for m in (item.max_aware, item.span, item.union)]
        lines.append(f"{label:<15} {item.max_aware.prices:>6} " + " ".join(f"{entry:>13}" for entry in coverage) + f" {item.added:>14}")
    lines.extend([
        "",
        "Macro-F1. Идеальный выбор возвращает эталон из списка, иначе NONE.",
        f"{'Срез':<15} {'Max-Aware':>9} {'Span':>9} {'Идеал Max-Aware':>10} {'Идеал вместе':>12} {'Прирост к Max-Aware':>13}",
    ])
    fields = ("max_aware", "span", "max_aware_oracle", "union")
    for label, item in [("Все диалоги", total), *sorted(by_vertical.items())]:
        max_aware, span, oracle, union = [getattr(item, name).macro_f1 for name in fields]
        lines.append(f"{label:<15} {max_aware:9.5f} {span:9.5f} {oracle:10.5f} {union:12.5f} {union - max_aware:+13.5f}")
    max_aware, span, oracle, union = [
        sum(getattr(item, name).macro_f1 for item in by_vertical.values()) / len(by_vertical) for name in fields
    ]
    lines.append(f"{'Среднее':<15} {max_aware:9.5f} {span:9.5f} {oracle:10.5f} {union:12.5f} {union - max_aware:+13.5f}")
    lines.append(f"Вклад расширения списка в идеальное среднее F1 = {union - oracle:+.5f}")
    lines.append(f"Диалогов с ценой, где Max-Aware ошиблась и эталон есть в объединении = {total.union.exact_prices - total.max_aware.exact_prices}")
    return "\n".join(lines)


def evaluate_top3(
    max_aware: "MaximumAwareRubertPriceModel", span: "SpanRubertPriceModel", path: Path, output: Path,
) -> str:
    total = Coverage()
    verticals = defaultdict(Coverage)
    extractor = CandidateExtractor()
    examples = read_examples(path, require_target=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as stream:
            temporary = Path(stream.name)
            while batch := list(islice(examples, 64)):
                prepared = [(item.dialogue, extractor.extract(item.dialogue)) for item in batch]
                max_aware_ranked = max_aware.rank_batch(prepared, 3)
                # The literal word NONE may also occur inside a message. Reserve a slot to filter it.
                span_ranked = span.rank_batch(prepared, 4)
                for item, max_aware_list, span_list in zip(batch, max_aware_ranked, span_ranked, strict=True):
                    target = item.target
                    assert target is not None
                    vertical = item.dialogue.vertical
                    max_aware_answer = _prediction(max_aware_list, max_aware.threshold)
                    span_threshold = span.threshold_for(vertical)
                    span_answer = _prediction(span_list, span_threshold)
                    span_list = [(part, score) for part, score in span_list if part.text != NONE][:3]
                    max_aware_hit = target != NONE and any(part.text == target for part, _ in max_aware_list)
                    span_hit = target != NONE and any(part.text == target for part, _ in span_list)
                    for metrics in (total, verticals[vertical]):
                        metrics.add(target, max_aware_answer, span_answer, max_aware_hit, span_hit)
                    row = {
                        "chat_id": item.dialogue.chat_id, "vertical": vertical, "target": target,
                        # The proposal JSONL format uses this key for RuBERT Max-Aware.
                        "d1": {"top3": _serialize(max_aware_list), "prediction": max_aware_answer, "threshold": max_aware.threshold, "hit": max_aware_hit},
                        "span": {"top3": _serialize(span_list), "prediction": span_answer, "threshold": span_threshold, "hit": span_hit},
                        "union_hit": max_aware_hit or span_hit,
                    }
                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        if not total.max_aware.examples:
            raise DatasetError(f"{path}: нет строк для оценки")
        os.replace(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return _report(total, verticals)
