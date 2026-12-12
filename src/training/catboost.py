import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import StratifiedGroupKFold

from src.evaluation.calibration import ScoredPrediction, select_threshold
from src.core.candidates import CandidateExtractor
from src.core.data import DatasetError, read_examples
from src.core.domain import NONE, Candidate
from src.models.catboost.model import CatBoostPriceModel
from src.models.catboost.features import CandidateFeatures, FeatureRow, LexicalEncoder


logger = logging.getLogger(__name__)
_SEED = 42


@dataclass(frozen=True)
class _TrainingDialogue:
    chat_id: str
    vertical: str
    target: str
    candidates: list[Candidate]
    rows: range
    covered: bool


class CatBoostTrainer:
    def __init__(self, *, folds: int = 5, iterations: int = 500, threads: int | None = None) -> None:
        if folds < 2 or iterations < 1 or (threads is not None and threads < 1):
            raise ValueError("Нужно минимум два фолда и положительное число итераций и потоков")
        self.folds = folds
        self.iterations = iterations
        self.threads = threads or min(8, os.cpu_count() or 1)

    def fit_candidates(
        self, dialogues: Iterable[tuple[list[FeatureRow], Sequence[bool]]],
    ) -> CatBoostPriceModel:
        rows, labels, weights = [], [], []
        for candidates, targets in dialogues:
            if not candidates:
                continue
            rows.extend(candidates)
            labels.extend(targets)
            weights.extend([len(candidates) ** -0.5] * len(candidates))
        return self._fit(
            rows, np.asarray(labels, dtype=np.int32), np.asarray(weights, dtype=np.float32), range(len(rows)),
        )

    def train(self, path: Path) -> CatBoostPriceModel:
        extractor = CandidateExtractor()
        features = CandidateFeatures()
        dialogues = []
        rows = []
        labels = []
        weights = []
        logger.info("Подготовка признаков из %s", path)
        for example in read_examples(path, require_target=True):
            dialogue = example.dialogue
            target = example.target
            if target is None:
                raise DatasetError("Для обучения нужен эталонный target")
            candidates = extractor.extract(dialogue)
            targets = [candidate.text == target for candidate in candidates]
            row_start = len(rows)
            rows.extend(features.build(dialogue, candidates))
            labels.extend(targets)
            if candidates:
                weights.extend([len(candidates) ** -0.5] * len(candidates))
            dialogues.append(_TrainingDialogue(
                dialogue.chat_id, dialogue.vertical, target, candidates,
                range(row_start, len(rows)), any(targets),
            ))
        if len({item.chat_id for item in dialogues}) < self.folds:
            raise DatasetError(f"В train нужно не меньше {self.folds} уникальных диалогов")
        logger.info(
            "%d диалогов, %d кандидатов, %d диалогов с ценой вне кандидатов",
            len(dialogues), len(rows), sum(item.target != NONE and not item.covered for item in dialogues),
        )

        labels = np.asarray(labels, dtype=np.int32)
        weights = np.asarray(weights, dtype=np.float32)
        splitter = StratifiedGroupKFold(n_splits=self.folds, shuffle=True, random_state=_SEED)
        strata = [f"{item.vertical}:{item.target == NONE}" for item in dialogues]
        groups = [item.chat_id for item in dialogues]
        oof = []
        for fold, (train, held_out) in enumerate(splitter.split(groups, strata, groups), start=1):
            logger.info("Фолд %d/%d. Обучение на %d диалогах", fold, self.folds, len(train))
            fit_rows = self._fit_rows(dialogues[index] for index in train)
            model = self._fit(rows, labels, weights, fit_rows)
            fold_predictions = self._score_held_out(model, rows, [dialogues[index] for index in held_out])
            oof.extend(fold_predictions)
            logger.info("Фолд %d/%d. Оценено %d диалогов", fold, self.folds, len(fold_predictions))

        threshold, metrics = select_threshold(oof)
        logger.info(
            "Порог %.2f по %d out-of-fold предсказаниям. Macro-F1 %.4f, точная цена F1 %.4f",
            threshold, len(oof), metrics.macro_f1, metrics.price_f1,
        )
        logger.info("Переобучение на полном train")
        model = self._fit(rows, labels, weights, self._fit_rows(dialogues))
        model.classifier.set_probability_threshold(threshold)
        return model

    @staticmethod
    def _fit_rows(dialogues: Iterable[_TrainingDialogue]) -> list[int]:
        return [
            row for dialogue in dialogues
            if dialogue.target == NONE or dialogue.covered
            for row in dialogue.rows
        ]

    def _fit(
        self, rows: list[FeatureRow], labels: np.ndarray, weights: np.ndarray, fit_rows: Sequence[int],
    ) -> CatBoostPriceModel:
        batch = [rows[index] for index in fit_rows]
        fit_labels = labels[fit_rows]
        if len(np.unique(fit_labels)) != 2:
            raise DatasetError("Для CatBoost нужны положительные и отрицательные кандидаты в каждом train-фолде")
        lexical = LexicalEncoder.fit(batch, fit_labels)
        pool = Pool(
            lexical.transform(batch), label=fit_labels, weight=weights[fit_rows],
            thread_count=self.threads,
        )
        classifier = CatBoostClassifier(
            iterations=self.iterations, depth=6, learning_rate=0.1, loss_function="Logloss",
            task_type="CPU", thread_count=self.threads, random_seed=_SEED,
            allow_writing_files=False, verbose=False, metadata=CatBoostPriceModel.metadata(lexical),
        )
        classifier.fit(pool)
        return CatBoostPriceModel(classifier, lexical)

    def _score_held_out(
        self, model: CatBoostPriceModel, rows: list[FeatureRow], dialogues: list[_TrainingDialogue],
    ) -> list[ScoredPrediction]:
        selected = [rows[index] for dialogue in dialogues for index in dialogue.rows]
        probabilities = (
            model.classifier.predict_proba(model.lexical.transform(selected), thread_count=self.threads)[:, 1]
            if selected else np.empty(0)
        )
        predictions = []
        offset = 0
        for dialogue in dialogues:
            end = offset + len(dialogue.rows)
            choice, score = NONE, 0.0
            if end > offset:
                index = int(probabilities[offset:end].argmax())
                choice, score = dialogue.candidates[index].text, float(probabilities[offset + index])
            predictions.append(ScoredPrediction(dialogue.target, choice, score, dialogue.covered))
            offset = end
        return predictions
