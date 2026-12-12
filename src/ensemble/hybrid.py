import logging
import math
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Iterator

from src.core.candidates import CandidateExtractor
from src.core.data import Example, read_examples
from src.core.domain import NONE, Candidate, TextSpan, unique_spans
from src.evaluation.metrics import Evaluation
from src.models.rubert.max_aware import MaximumAwareRubertPriceModel
from src.models.rubert.joint import CandidateWindowError
from src.models.rubert.span import VERTICAL_MARKERS, SpanRubertPriceModel
from src.models.rubert.verifier import RubertVerifier
from src.evaluation.top3 import _prediction


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class HybridResult:
    example: Example
    original: list[Candidate]
    shortlisted: list[TextSpan]
    max_aware_answer: str
    span_answer: str
    answer: str
    features: dict[str, tuple[float, ...]]


def log_odds(p: float) -> float:
    clipped = max(1e-6, min(1 - 1e-6, p))
    return math.log(clipped / (1 - clipped))


def _features(vertical, options, margins, max_aware_rank, span_rank, thresholds):
    verifier = {}
    for part, margin in zip(options, margins, strict=True):
        verifier[part.text] = max(verifier.get(part.text, -math.inf), margin)
    offsets = tuple(map(log_odds, thresholds))
    lookups = []
    for ranked, offset in zip((max_aware_rank, span_rank), offsets[:2], strict=True):
        lookup = {part.text: (1.0, log_odds(score) - offset, 1 / rank)
                  for rank, (part, score) in enumerate(ranked, 1) if part.text != NONE}
        top = ranked[0][1] if ranked else 0.0
        lookup[NONE] = (1.0, offset - log_odds(top), 1.0)
        lookups.append(lookup)
    categories = tuple(float(vertical == name) for name in VERTICAL_MARKERS)
    features = {}
    for text in (NONE, *verifier):
        margin = -max(margins, default=-12.0) + offsets[2] if text == NONE else verifier[text] - offsets[2]
        votes = [value for lookup in lookups for value in lookup.get(text, (0.0, 0.0, 0.0))]
        features[text] = (float(text == NONE), margin, math.log1p(len(verifier)), *votes, *categories)
    return features


def _rank_max_aware(model, batch, limit):
    try:
        return model.rank_batch(batch, limit)
    except CandidateWindowError:
        if len(batch) > 1:
            middle = len(batch) // 2
            return _rank_max_aware(model, batch[:middle], limit) + _rank_max_aware(model, batch[middle:], limit)
        dialogue, candidates = batch[0]
        if len(candidates) < 2:
            return [[]]
        logger.debug("Кандидаты Max-Aware для %s распределены между окнами", dialogue.chat_id)
        middle = len(candidates) // 2
        [left] = _rank_max_aware(model, [(dialogue, candidates[:middle])], limit)
        [right] = _rank_max_aware(model, [(dialogue, candidates[middle:])], limit)
        ranked = sorted((*left, *right), key=lambda item: item[1], reverse=True)
        unique = {}
        for part, score in ranked:
            unique.setdefault(part.text, (part, score))
        return [list(unique.values())[:limit]]


def run_hybrid(
    max_aware: MaximumAwareRubertPriceModel, span: SpanRubertPriceModel, verifier: RubertVerifier,
    path: Path, *, top_k: int, require_target: bool = False,
) -> Iterator[HybridResult]:
    extractor = CandidateExtractor()
    examples = read_examples(path, require_target=require_target)
    logger.info("Проверка вариантов из %s. До %d строк от каждого генератора", path, top_k)
    processed = 0
    while batch := list(islice(examples, 32)):
        bases = [(item.dialogue, extractor.extract(item.dialogue)) for item in batch]
        ranked_max_aware = _rank_max_aware(max_aware, bases, top_k)
        ranked_span = span.rank_batch(bases, top_k + 1)
        choices = []
        for max_aware_rank, span_rank in zip(ranked_max_aware, ranked_span, strict=True):
            span_parts = [part for part, _ in span_rank if part.text != NONE][:top_k]
            choices.append(unique_spans([*(part for part, _ in max_aware_rank), *span_parts]))
        encoded = [verifier.encoder.encode(item.dialogue, options) if options else []
                   for item, options in zip(batch, choices, strict=True)]
        for item, (_, generated), options, max_aware_rank, span_rank, margins in zip(
            batch, bases, choices, ranked_max_aware, ranked_span, verifier.score_margins(encoded), strict=True,
        ):
            vertical = item.dialogue.vertical
            span_threshold = span.threshold_for(vertical)
            threshold = verifier.threshold_for(vertical)
            best, confidence = verifier.best_choice(margins)
            answer = options[best].text if best >= 0 and confidence >= threshold else NONE
            features = _features(vertical, options, margins, max_aware_rank, span_rank,
                                 (max_aware.threshold, span_threshold, threshold))
            yield HybridResult(
                item, generated, options, _prediction(max_aware_rank, max_aware.threshold),
                _prediction(span_rank, span_threshold), answer, features,
            )
        processed += len(batch)
        if processed % 512 == 0:
            logger.info("Проверено диалогов в %s: %d", path, processed)


def report_hybrid(results: Iterator[HybridResult], stacked: list[str] | None = None) -> str:
    names = ("Max-Aware", "Span", "Гибрид", "Идеальный выбор")
    if stacked is not None:
        names = (*names, "Слияние OOF")
    evaluations = {name: Evaluation() for name in names}
    pairs = zip(results, stacked, strict=True) if stacked is not None else ((item, None) for item in results)
    for item, extra in pairs:
        target = item.example.target
        assert target is not None
        covered = target != NONE and any(part.text == target for part in item.shortlisted)
        answers = (item.max_aware_answer, item.span_answer, item.answer, target if covered else NONE)
        if extra is not None:
            answers = (*answers, extra)
        for evaluation, answer in zip(evaluations.values(), answers, strict=True):
            evaluation.add(item.example, answer, item.original, covered=covered)
    hybrid = evaluations["Гибрид"]
    if not hybrid.overall.examples:
        raise ValueError("Во входном CSV нет строк для оценки")
    lines = [f"{'Macro-F1':<17} " + " ".join(f"{name:>16}" for name in evaluations)]
    groups = [("Все диалоги", [e.overall.macro_f1 for e in evaluations.values()])]
    groups.extend((vertical, [e.by_vertical[vertical].macro_f1 for e in evaluations.values()])
                  for vertical in sorted(hybrid.by_vertical))
    groups.append(("Среднее", [e.mean_vertical_macro_f1 for e in evaluations.values()]))
    lines.extend(f"{label:<17} " + " ".join(f"{value:16.5f}" for value in values) for label, values in groups)
    lines.append("\nПодробный отчёт гибрида с проверяющей моделью. Покрытие по общему списку Max-Aware и Span.")
    return "\n".join([*lines, hybrid.report()])
