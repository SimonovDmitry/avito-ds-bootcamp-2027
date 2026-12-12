import logging
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Iterable, Iterator, Sequence

from sklearn.model_selection import StratifiedGroupKFold

from src.evaluation.calibration import ScoredPrediction, select_vertical_thresholds
from src.core.candidates import CandidateExtractor
from src.core.data import DatasetError, Example, read_examples, write_predictions
from src.core.domain import NONE, Candidate
from src.evaluation.metrics import Evaluation
from src.models.rubert.joint import JointRubertPriceModel


logger = logging.getLogger(__name__)
_FIXED = "Из чекпойнта"
_GLOBAL = "Общий"
_VERTICAL = "По вертикалям"
PreparedExample = tuple[Example, list[Candidate]]


@dataclass(frozen=True)
class _Result:
    length: int
    policy: str
    evaluation: Evaluation
    rows: list[ScoredPrediction]
    predictions: list[str]


def _score(
    model: JointRubertPriceModel, examples: Iterable[PreparedExample],
) -> Iterator[tuple[Example, list[Candidate], str, float]]:
    remaining = iter(examples)
    while batch := list(islice(remaining, 64)):
        choices = model.score_batch([(example.dialogue, candidates) for example, candidates in batch])
        for (example, candidates), (best, score) in zip(batch, choices, strict=True):
            yield example, candidates, best.text if best is not None else NONE, score


def _fit_thresholds(
    rows: Sequence[ScoredPrediction], verticals: Sequence[str], indices: Iterable[int],
) -> tuple[float, dict[str, float]]:
    by_vertical = defaultdict(list)
    for index in indices:
        by_vertical[verticals[index]].append(rows[index])
    return select_vertical_thresholds(by_vertical)


def _decisions(
    rows: Sequence[ScoredPrediction], verticals: Sequence[str],
    splits: Iterable[tuple[Iterable[int], Iterable[int]]], checkpoint_threshold: float,
) -> tuple[list[str], list[str], list[str]]:
    fixed = [row.choice if row.score >= checkpoint_threshold else NONE for row in rows]
    global_choices = [NONE] * len(rows)
    vertical_choices = [NONE] * len(rows)
    for calibration, held_out in splits:
        common, thresholds = _fit_thresholds(rows, verticals, calibration)
        for index in held_out:
            row = rows[index]
            if row.score >= common:
                global_choices[index] = row.choice
            if row.score >= thresholds.get(verticals[index], common):
                vertical_choices[index] = row.choice
    return fixed, global_choices, vertical_choices


def _error_report(result: _Result, verticals: Sequence[str]) -> str:
    headings = ("Цена при NONE", "Нет эталона", "Эталон снят порогом", "Другой топ-кандидат")
    counts = {name: Counter() for name in sorted(set(verticals))}
    for row, prediction, vertical in zip(result.rows, result.predictions, verticals, strict=True):
        if row.target == prediction:
            continue
        if row.target == NONE:
            error = "Цена при NONE"
        elif not row.covered:
            error = "Нет эталона"
        elif row.choice == row.target:
            error = "Эталон снят порогом"
        else:
            error = "Другой топ-кандидат"
        counts[vertical][error] += 1
    lines = ["Ошибки выбранного режима", f"{'Вертикаль':<12} " + " ".join(f"{name:>21}" for name in headings)]
    for vertical, counter in counts.items():
        lines.append(f"{vertical:<12} " + " ".join(f"{counter[name]:>21}" for name in headings))
    return "\n".join(lines)


def compare_rubert(
    model: JointRubertPriceModel, path: Path, *, lengths: Sequence[int], folds: int,
    predict_input: Path | None = None, output: Path | None = None,
) -> None:
    checkpoint_length = model.encoder.max_length
    limit = min(model.network.config.max_position_embeddings, model.encoder.tokenizer.model_max_length)
    requested = lengths or [length for length in (192, 320, 512) if length <= limit]
    windows = sorted({checkpoint_length, *requested})
    if windows[0] < 32 or windows[-1] > limit:
        raise ValueError(f"Длина окна должна быть от 32 до {limit}")

    extractor = CandidateExtractor()
    dataset = [
        (example, extractor.extract(example.dialogue))
        for example in read_examples(path, require_target=True)
    ]
    groups = [example.dialogue.chat_id for example, _ in dataset]
    if not 2 <= folds <= len(set(groups)):
        raise DatasetError("Нужно от двух фолдов до числа уникальных chat_id в выборке")
    verticals = [example.dialogue.vertical for example, _ in dataset]
    strata = [f"{example.dialogue.vertical}:{example.target == NONE}" for example, _ in dataset]
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=42)
    splits = list(splitter.split(groups, strata, groups))
    names = sorted(set(verticals))

    print(f"Сравнение на {len(dataset)} диалогах. Для подбора порогов использовано {folds} фолдов по chat_id.")
    print(f"{'Окно':>5}  {'Порог':<14} {'Среднее':>8} {'Все':>8}  " + " ".join(f"{name:>10}" for name in names))
    results = []
    for length in windows:
        logger.info("Оценка окна в %d токенов", length)
        model.encoder = model.encoder_type(model.encoder.tokenizer, length)
        rows = []
        for example, candidates, choice, score in _score(model, dataset):
            target = example.target
            assert target is not None
            rows.append(ScoredPrediction(target, choice, score, any(item.text == target for item in candidates)))
        decisions = _decisions(rows, verticals, splits, model.threshold)
        for policy, predictions in zip((_FIXED, _GLOBAL, _VERTICAL), decisions, strict=True):
            metrics = Evaluation()
            for (example, candidates), prediction in zip(dataset, predictions, strict=True):
                metrics.add(example, prediction, candidates)
            results.append(_Result(length, policy, metrics, rows, predictions))
            scores = " ".join(f"{metrics.by_vertical[name].macro_f1:>10.5f}" for name in names)
            print(f"{length:>5}  {policy:<14} {metrics.mean_vertical_macro_f1:8.5f} {metrics.overall.macro_f1:8.5f}  {scores}")

    best = max(results, key=lambda result: result.evaluation.mean_vertical_macro_f1)
    print(f"\nЛучший режим на этой выборке — окно {best.length}, порог «{best.policy}».")
    print(best.evaluation.report())
    print(_error_report(best, verticals))
    if predict_input is None or output is None:
        return

    fallback = model.threshold
    thresholds = {}
    if best.policy != _FIXED:
        fallback, fitted = _fit_thresholds(best.rows, verticals, range(len(best.rows)))
        if best.policy == _VERTICAL:
            thresholds = fitted
    model.encoder = model.encoder_type(model.encoder.tokenizer, best.length)
    logger.info("Порог по умолчанию %.4f, пороги по вертикалям %s", fallback, thresholds)
    prepared = ((example, extractor.extract(example.dialogue)) for example in read_examples(predict_input))
    predictions = (
        (example.dialogue.chat_id, choice if score >= thresholds.get(example.dialogue.vertical, fallback) else NONE)
        for example, _, choice, score in _score(model, prepared)
    )
    count = write_predictions(output, predictions)
    logger.info("Записано %d предсказаний в %s", count, output)
