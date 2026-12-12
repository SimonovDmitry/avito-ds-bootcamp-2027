import logging
import os
from dataclasses import replace
from typing import Sequence

import torch
import torch.nn.functional as F

from src.evaluation.calibration import ScoredPrediction, select_threshold
from src.core.candidates import group_mentions, monetary_unit
from src.core.domain import NONE, Candidate
from src.models.rubert.candidate import CandidateEncoder
from src.models.rubert.max_aware import DecodingWeights, MaximumAwareRubertPriceModel, lexical_dialogue_scores
from src.models.rubert.joint import JointRubertPriceModel
from src.models.rubert.startup import startup_step
from src.training.rubert.candidate import TrainingDialogue
from src.training.rubert.joint import JointLabels, JointRubertTrainer


_UNKNOWN = -1
_OFFER_LOSS_WEIGHT = 0.5
_OFFER_WEIGHTS = (0.0, 0.5, 1.0, 2.0)
_SPELLING_WEIGHTS = (0.0, 0.5, 1.0)
logger = logging.getLogger(__name__)


def _offer_labels(candidates: Sequence[Candidate], target: str) -> list[int]:
    if target == NONE:
        return [0] * len(candidates)

    labels = [1 if item.text == target else _UNKNOWN for item in candidates]
    gold = [item for item in candidates if item.text == target]
    if not gold:
        return labels

    mentions: dict[Candidate, Candidate] = {}
    for group in group_mentions(candidates):
        representative = max(group, key=lambda item: item.end - item.start)
        mentions.update(dict.fromkeys(group, representative))

    gold_mentions = {mentions[item] for item in gold}
    references = {(item.amount, monetary_unit(item, mentions[item])) for item in gold}
    if len(references) != 1 or any(item.amount != mentions[item].amount for item in gold):
        # A clipped target or multiple interpretations leave the numeric ceiling ambiguous.
        return labels

    maximum, unit = next(iter(references))
    for index, item in enumerate(candidates):
        mention = mentions[item]
        if mention not in gold_mentions and item.amount > maximum and monetary_unit(item, mention) == unit:
            labels[index] = 0
    return labels


def _offer_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    losses = F.binary_cross_entropy_with_logits(
        logits.float(), labels.clamp_min(0).float(), reduction="none",
    )
    classes = torch.stack((labels == 0, labels == 1), dim=1)
    counts = classes.sum(dim=2)
    class_losses = losses.unsqueeze(1).masked_fill(~classes, 0).sum(dim=2) / counts.clamp_min(1)
    class_counts = (counts > 0).sum(dim=1)
    dialogue_losses = class_losses.sum(dim=1) / class_counts.clamp_min(1)
    return dialogue_losses.sum() / (class_counts > 0).sum().clamp_min(1)


class MaximumAwareRubertTrainer(JointRubertTrainer):
    model_type = MaximumAwareRubertPriceModel
    amount_weights = (1.0,)
    _decoding_weights = DecodingWeights()
    _best_epoch: int | None = None

    def __init__(self, *, lexical: bool = False, **kwargs) -> None:
        super().__init__(**kwargs)
        self.use_lexical = lexical
        self.lexical_threads = min(4, os.cpu_count() or 1)

    def _needs_dialogues(self, model: MaximumAwareRubertPriceModel | None = None) -> bool:
        return self.use_lexical if model is None else bool(model.decoding_weights.lexical)

    @staticmethod
    def _dialogue_items(dialogues: list[TrainingDialogue]):
        items = []
        for item in dialogues:
            assert item.dialogue is not None
            items.append((item.dialogue, item.candidates))
        return items

    def _fit_lexical(self, dialogues: list[TrainingDialogue], *, prepare=None):
        try:
            with startup_step("Импорт CatBoost"):
                from catboost import CatBoostError
                from src.models.catboost.features import CandidateFeatures
                from src.training.catboost import CatBoostTrainer
        except ImportError as error:
            raise ValueError("Для обучения с --lexical установите requirements-catboost.txt") from error

        logger.info("Обучение CatBoost на %d диалогах", len(dialogues))
        features = CandidateFeatures()
        def samples():
            for row, (dialogue, candidates) in zip(dialogues, self._dialogue_items(dialogues), strict=True):
                if row.target == NONE or row.covered:
                    feature_rows = features.build(dialogue, candidates)
                    positive = [item.text == row.target for item in candidates]
                    yield (feature_rows, positive) if prepare is None else prepare(candidates, feature_rows, positive)
        try:
            return CatBoostTrainer(threads=self.lexical_threads).fit_candidates(samples())
        except CatBoostError as error:
            raise ValueError(f"Ошибка обучения CatBoost: {error}") from error

    def _fresh_model(self, encoder: CandidateEncoder, threshold: float) -> MaximumAwareRubertPriceModel:
        model = super()._fresh_model(encoder, threshold)
        model.decoding_weights = self._decoding_weights
        return model

    def decoding_grid(self) -> list[DecodingWeights]:
        weights = [
            DecodingWeights(offer, spelling, amount)
            for amount in self.amount_weights
            for offer in _OFFER_WEIGHTS
            for spelling in _SPELLING_WEIGHTS
        ]
        if self.use_lexical:
            bases = [DecodingWeights(offer, amount=amount) for amount in self.amount_weights for offer in (0.0, 0.5)]
            weights.extend(replace(base, lexical=weight) for base in bases for weight in (0.25, 0.5, 0.75, 0.9))
            weights.append(DecodingWeights(lexical=1.0))
        return weights

    def _fold_lexical_scores(
        self, train: list[TrainingDialogue], held_out: list[TrainingDialogue],
    ) -> dict[str, list[list[float]]]:
        expert = self._fit_lexical(train)
        return {"lexical_scores": lexical_dialogue_scores(
            expert, self._dialogue_items(held_out), threads=self.lexical_threads,
        )}

    def _calibrate(self, encoder: CandidateEncoder, dialogues: list[TrainingDialogue]) -> float:
        weights = self.decoding_grid()
        predictions: list[list[list[ScoredPrediction]]] = [
            [[] for _ in weights] for _ in range(self.epochs)
        ]
        for train, held_out in self._folds(dialogues):
            model = self._fresh_model(encoder, 0.5)
            rows = [row for item in held_out for row in item.tokens]
            lexical = self._fold_lexical_scores(train, held_out) if self.use_lexical else {}

            def collect(epoch: int) -> None:
                choices = model.score_at_weights(rows, weights, **lexical)
                for results, weighted in zip(predictions[epoch - 1], choices, strict=True):
                    results.extend(self._predictions(held_out, weighted))

            self._fit(model, train, on_epoch=collect)
            del model

        grid = (
            (epoch, weight, *select_threshold(results))
            for epoch, by_weight in enumerate(predictions, start=1)
            for weight, results in zip(weights, by_weight, strict=True)
        )
        self._best_epoch, self._decoding_weights, threshold, metrics = max(
            grid, key=lambda result: result[3].macro_f1,
        )
        logger.info(
            "На фолдах train выбрана эпоха %d, порог %.2f, веса предложения %.2f, написания %.2f, "
            "суммы %.2f, лексики %.2f и числовой лексики %.2f. Macro-F1 %.4f",
            self._best_epoch, threshold, self._decoding_weights.offer, self._decoding_weights.spelling,
            self._decoding_weights.amount, self._decoding_weights.lexical, self._decoding_weights.lexical_amount,
            metrics.macro_f1,
        )
        return threshold

    def _fit_final(self, model: JointRubertPriceModel, dialogues: list[TrainingDialogue]) -> None:
        model.network.config.negotiation_selected_epoch = self._best_epoch
        self._fit(model, dialogues, limit_epochs=self._best_epoch)
        self._attach_experts(model, dialogues)

    def _fit_warm_start(self, model: MaximumAwareRubertPriceModel, dialogues: list[TrainingDialogue]) -> None:
        if model.decoding_weights.lexical != 1:
            self._fit(model, dialogues)
        self._attach_experts(model, dialogues)

    def _attach_experts(self, model: MaximumAwareRubertPriceModel, dialogues: list[TrainingDialogue]) -> None:
        if model.decoding_weights.lexical:
            model.lexical_model = self._fit_lexical(dialogues)

    def _labels(self, item: TrainingDialogue) -> JointLabels:
        return {**super()._labels(item), "offers": _offer_labels(item.candidates, item.target)}

    def _collate_labels(self, labels: tuple[JointLabels, ...], width: int) -> dict[str, torch.Tensor]:
        offers = [row["offers"] for row in labels]
        return {
            **super()._collate_labels(labels, width),
            "offers": torch.tensor([row + [_UNKNOWN] * (width - len(row)) for row in offers]),
        }

    def _loss(self, model: JointRubertPriceModel, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        positive = batch.pop("positive")
        offers = batch.pop("offers")
        batch.pop("surface_ids", None)
        choices, offer_logits = model.network(**batch, return_offer_logits=True)
        return self._choice_loss(choices, positive) + _OFFER_LOSS_WEIGHT * _offer_loss(offer_logits, offers)
