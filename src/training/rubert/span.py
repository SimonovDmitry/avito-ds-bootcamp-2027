import logging
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import islice
from pathlib import Path
from typing import Callable, Sequence

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from src.evaluation.calibration import ScoredPrediction, select_vertical_thresholds
from src.core.candidates import CandidateExtractor
from src.core.data import DatasetError, read_examples
from src.core.domain import NONE, Dialogue, Message
from src.evaluation.metrics import Evaluation, Metrics
from src.models.rubert.candidate import MARKERS, TokenRow
from src.models.rubert.span import (
    OTHER_VERTICAL, VERTICAL_MARKERS, SpanEncoder, SpanRubertPriceModel,
    gold_spans, pool_candidate_none, pool_intent, pool_span_mass, span_mask,
)
from src.models.rubert.startup import startup_step
from src.training.rubert.candidate import RubertTrainer, TrainingDialogue


logger = logging.getLogger(__name__)
_CANDIDATE_WEIGHTS = (0.0, 0.5, 0.75, 0.9, 1.0)


class SpanEvaluation(Evaluation):
    def __init__(self) -> None:
        super().__init__()
        self.added_targets = 0
        self.added_predictions = 0
        self.correct_added_predictions = 0

    def report(self) -> str:
        return (
            f"{super().report()}\n"
            f"Доступно эталонов за пределами исходного генератора {self.added_targets}\n"
            f"Ответов за пределами исходного генератора {self.added_predictions}. "
            f"Из них точных {self.correct_added_predictions}"
        )


class SpanRubertTrainer(RubertTrainer):
    model_type = SpanRubertPriceModel

    @staticmethod
    def _label_spans(item: TrainingDialogue) -> TrainingDialogue:
        assert item.dialogue is not None
        for row in item.tokens:
            gold = gold_spans(item.dialogue, row, item.target)
            row["gold_starts"] = [start for start, _ in gold]
            row["gold_offsets"] = [offset for _, offset in gold]
        return replace(item, covered=any(row["gold_starts"] for row in item.tokens))

    def check_training(self, model: SpanRubertPriceModel) -> None:
        extractor = CandidateExtractor()
        examples = []
        length = model.encoder.max_length
        for index in range(max(2, self.batch_size)):
            target = "пять тысяч" if index % 2 == 0 else NONE
            text = "Возьмёте за пять тысяч?" if target != NONE else "Можно приехать в 18 часов?"
            context = "да " * (length + 16 if index == 0 else length - 10)
            dialogue = Dialogue(str(index), "Services", (Message(context, True), Message(text, False)))
            candidates = extractor.extract(dialogue)
            rows = model.encoder.encode(dialogue, candidates)
            example = TrainingDialogue(dialogue.chat_id, f"Services:{target == NONE}", target, candidates, rows, False, dialogue)
            examples.append(self._label_spans(example))
        logger.info("Проверка шага обучения rubert-span. Батч %d, окно %d", self.batch_size, length)
        self._fit(model, examples, limit_epochs=1)

    def _make_encoder(self) -> SpanEncoder:
        with startup_step(f"Загрузка токенизатора {self.backbone}"):
            tokenizer = AutoTokenizer.from_pretrained(self.backbone, use_fast=True)
            tokenizer.add_special_tokens({
                "additional_special_tokens": [*MARKERS, *VERTICAL_MARKERS.values(), OTHER_VERTICAL],
            })
        length = self.max_length if self.max_length is not None else min(320, tokenizer.model_max_length)
        return SpanEncoder(tokenizer, length)

    @staticmethod
    def _prepare(
        inputs: Sequence[Path], encoder: SpanEncoder, *, keep_dialogues: bool = True,
    ) -> list[TrainingDialogue]:
        examples = RubertTrainer._prepare(inputs, encoder, keep_dialogues=True)
        prepared = [SpanRubertTrainer._label_spans(item) for item in examples]
        logger.info(
            "Размеченных цен среди достижимых фрагментов %d из %d",
            sum(item.covered for item in prepared), sum(item.target != NONE for item in prepared),
        )
        return prepared

    def _fit(
        self, model: SpanRubertPriceModel, dialogues: list[TrainingDialogue], *,
        on_epoch: Callable[[int], None] | None = None, limit_epochs: int | None = None,
    ) -> None:
        if not any(item.covered for item in dialogues) or not any(item.target == NONE for item in dialogues):
            raise DatasetError("Для rubert-span нужны диалоги с достижимыми ценами и с эталоном NONE")
        counts = Counter(item.stratum for item in dialogues)
        scale = len(dialogues) / sum(count ** 0.5 for count in counts.values())
        samples = [(item.tokens, item.target != NONE, scale / counts[item.stratum] ** 0.5) for item in dialogues]

        def collate(examples: list[tuple[list[TokenRow], bool, float]]) -> dict[str, torch.Tensor]:
            windows, present, weights = zip(*examples, strict=True)
            batch = model.encoder.collate(windows)
            return {
                **batch, "present": torch.tensor(present), "weights": torch.tensor(weights),
                "gold": span_mask([row for rows in windows for row in rows], "gold", batch["input_ids"].size(1)),
            }

        self._optimize(model, samples, collate, lambda batch: self._loss(model, batch),
                       on_epoch=on_epoch, limit_epochs=limit_epochs)

    @staticmethod
    def _loss(model: SpanRubertPriceModel, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        present = batch.pop("present")
        weights = batch.pop("weights")
        groups = batch.pop("window_groups")
        gold = batch.pop("gold") & batch["valid_spans"]
        candidate_gold = (gold & batch["legacy_spans"]).flatten(1)
        intent, spans, candidate_none, candidates = model.network(**batch)
        intent_loss = F.binary_cross_entropy_with_logits(pool_intent(intent, groups), present.float(), reduction="none")
        intent_loss = (intent_loss * weights).sum() / weights.sum()

        gold = gold.flatten(1)
        flat = spans.flatten(1)
        covered = (groups & gold.any(dim=1)).any(dim=1)
        total_mass = pool_span_mass(flat.logsumexp(dim=1), groups)
        gold_mass = pool_span_mass(flat.masked_fill(~gold, torch.finfo(flat.dtype).min).logsumexp(dim=1), groups)
        span_loss = total_mass - torch.where(covered, gold_mass, total_mass)
        span_weights = weights * covered
        span_loss = (span_loss * span_weights).sum() / span_weights.sum().clamp_min(1e-8)

        flat = candidates.flatten(1)
        none = pool_candidate_none(candidate_none, groups)
        candidate_mass = pool_span_mass(flat.logsumexp(dim=1), groups)
        normalizer = torch.logaddexp(candidate_mass, none)
        gold_mass = pool_span_mass(flat.masked_fill(~candidate_gold, torch.finfo(flat.dtype).min).logsumexp(dim=1), groups)
        supervised = ~present | (groups & candidate_gold.any(dim=1)).any(dim=1)
        target_mass = torch.where(present, gold_mass, none)
        candidate_loss = normalizer - torch.where(supervised, target_mass, normalizer)
        candidate_weights = weights * supervised
        candidate_loss = (candidate_loss * candidate_weights).sum() / candidate_weights.sum().clamp_min(1e-8)
        return candidate_loss + 0.5 * (intent_loss + span_loss)

    def _calibrate(self, encoder: SpanEncoder, dialogues: list[TrainingDialogue]) -> float:
        by_configuration: dict[tuple[int, float], dict[str, list[ScoredPrediction]]] = {
            (epoch, weight): defaultdict(list) for epoch in range(1, self.epochs + 1) for weight in _CANDIDATE_WEIGHTS
        }
        for train, held_out in self._folds(dialogues):
            model = self._fresh_model(encoder, 0.5)
            prepared = []
            for item in held_out:
                assert item.dialogue is not None
                prepared.append((item.dialogue, item.tokens))

            def collect(epoch: int) -> None:
                for (dialogue, _), item, distribution in zip(prepared, held_out, model.distributions(prepared), strict=True):
                    for weight in _CANDIDATE_WEIGHTS:
                        span, score = distribution.choose(weight)
                        choice = span.text if span is not None else NONE
                        by_configuration[epoch, weight][dialogue.vertical].append(
                            ScoredPrediction(item.target, choice, score, item.covered),
                        )

            self._fit(model, train, on_epoch=collect)
            del model

        configurations = []
        for (epoch, weight), by_vertical in by_configuration.items():
            common, vertical = select_vertical_thresholds(by_vertical)
            for thresholds in ({}, vertical):
                scores = []
                for name, items in by_vertical.items():
                    cutoff = thresholds.get(name, common)
                    metrics = Metrics()
                    for item in items:
                        metrics.add(item.target, item.choice if item.score >= cutoff else NONE, item.covered)
                    scores.append(metrics.macro_f1)
                configurations.append((sum(scores) / len(scores), epoch, weight, common, thresholds))
        score, self._selected_epoch, self._candidate_weight, common, self._vertical_thresholds = max(
            configurations, key=lambda row: row[0],
        )
        logger.info(
            "OOF по вертикалям %.5f, эпоха %d, вес денежных кандидатов %.2f, общий порог %.3f, пороги вертикалей %s",
            score, self._selected_epoch, self._candidate_weight, common, self._vertical_thresholds,
        )
        return common

    def _fit_final(self, model: SpanRubertPriceModel, dialogues: list[TrainingDialogue]) -> None:
        model.network.config.negotiation_selected_epoch = self._selected_epoch
        model.network.config.negotiation_vertical_thresholds = self._vertical_thresholds
        model.network.config.negotiation_candidate_weight = self._candidate_weight
        self._fit(model, dialogues, limit_epochs=self._selected_epoch)


def evaluate_span(model: SpanRubertPriceModel, path: Path) -> SpanEvaluation:
    logger.info("Оценка rubert-span на %s", path)
    extractor = CandidateExtractor()
    examples = read_examples(path, require_target=True)
    evaluation = SpanEvaluation()
    while batch := list(islice(examples, 64)):
        candidates = [extractor.extract(item.dialogue) for item in batch]
        prepared = [(item.dialogue, model.encoder.encode(item.dialogue, items)) for item, items in zip(batch, candidates, strict=True)]
        for example, items, (dialogue, rows), (span, score) in zip(
            batch, candidates, prepared, model.score_prepared(prepared), strict=True,
        ):
            assert example.target is not None
            covered = any(gold_spans(dialogue, row, example.target) for row in rows)
            prediction = span.text if span is not None and score >= model.threshold_for(dialogue.vertical) else NONE
            original = {candidate.text for candidate in items}
            evaluation.added_targets += covered and example.target not in original
            if prediction != NONE and prediction not in original:
                evaluation.added_predictions += 1
                evaluation.correct_added_predictions += prediction == example.target
            evaluation.add(example, prediction, items, covered=covered)
    return evaluation
