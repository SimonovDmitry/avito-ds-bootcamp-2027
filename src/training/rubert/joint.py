from typing import Callable, Iterable, Sequence

import torch
import torch.nn.functional as F

from src.evaluation.calibration import ScoredPrediction
from src.core.data import DatasetError
from src.core.domain import NONE
from src.models.rubert.candidate import TokenRow
from src.models.rubert.joint import JointRubertPriceModel
from src.training.rubert.candidate import RubertTrainer, TrainingDialogue


JointLabels = dict[str, list[bool] | list[int]]


class JointRubertTrainer(RubertTrainer):
    model_type = JointRubertPriceModel

    def _fit(
        self, model: JointRubertPriceModel, dialogues: Iterable[TrainingDialogue],
        *, on_epoch: Callable[[int], None] | None = None, limit_epochs: int | None = None,
    ) -> None:
        samples = [
            (item.tokens[0], self._labels(item))
            for item in dialogues if item.tokens and (item.target == NONE or item.covered)
        ]
        if {labels["positive"][0] for _, labels in samples} != {False, True}:
            raise DatasetError("Для совместного выбора нужны диалоги с ценой и NONE среди извлечённых кандидатов")

        def collate(examples: list[tuple[TokenRow, JointLabels]]) -> dict[str, torch.Tensor]:
            rows, labels = zip(*examples, strict=True)
            batch = model.encoder.collate(rows)
            return {**batch, **self._collate_labels(labels, batch["candidate_starts"].shape[1])}

        self._optimize(
            model, samples, collate, lambda batch: self._loss(model, batch),
            on_epoch=on_epoch, limit_epochs=limit_epochs,
        )

    def _labels(self, item: TrainingDialogue) -> JointLabels:
        return {"positive": [item.target == NONE, *(c.text == item.target for c in item.candidates)]}

    def _collate_labels(self, labels: tuple[JointLabels, ...], width: int) -> dict[str, torch.Tensor]:
        positive = [row["positive"] for row in labels]
        return {"positive": torch.tensor([row + [False] * (width + 1 - len(row)) for row in positive])}

    def _loss(self, model: JointRubertPriceModel, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        positive = batch.pop("positive")
        return self._choice_loss(model.network(**batch), positive)

    @staticmethod
    def _choice_loss(logits: torch.Tensor, positive: torch.Tensor) -> torch.Tensor:
        return JointRubertTrainer._marginal_loss(F.log_softmax(logits.float(), dim=1), positive)

    @staticmethod
    def _marginal_loss(log_probabilities: torch.Tensor, positive: torch.Tensor) -> torch.Tensor:
        return -torch.logsumexp(log_probabilities.masked_fill(~positive, float("-inf")), dim=1).mean()

    @staticmethod
    def _score(model: JointRubertPriceModel, dialogues: list[TrainingDialogue]) -> list[ScoredPrediction]:
        scores = model.score_choices([row for item in dialogues for row in item.tokens])
        return JointRubertTrainer._predictions(dialogues, scores)

    @staticmethod
    def _predictions(
        dialogues: list[TrainingDialogue], choices: Sequence[tuple[int, float]],
    ) -> list[ScoredPrediction]:
        scores = iter(choices)
        predictions = []
        for item in dialogues:
            choice, score = NONE, 0.0
            if item.tokens:
                index, score = next(scores)
                choice = item.candidates[index].text
            predictions.append(ScoredPrediction(item.target, choice, score, item.covered))
        return predictions
