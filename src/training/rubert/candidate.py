import logging
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Iterator, Sequence

import torch
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from src.evaluation.calibration import ScoredPrediction, select_threshold
from src.core.candidates import CandidateExtractor
from src.core.data import DatasetError, read_examples
from src.core.domain import NONE, Candidate, Dialogue
from src.models.rubert.candidate import (
    DEFAULT_BACKBONE, MARKERS, CandidateEncoder, RubertPriceModel, TokenRow,
    autocast, best_candidate, resolve_device,
)
from src.models.rubert.startup import startup_step


logger = logging.getLogger(__name__)
_SEED = 42


@dataclass(frozen=True)
class TrainingDialogue:
    chat_id: str
    stratum: str
    target: str
    candidates: list[Candidate]
    tokens: list[TokenRow]
    covered: bool
    dialogue: Dialogue | None = None


class RubertTrainer:
    model_type = RubertPriceModel

    def __init__(
        self, *, backbone: str = DEFAULT_BACKBONE, device: str = "auto",
        max_length: int | None = None, batch_size: int = 32, epochs: int = 3,
        learning_rate: float = 2e-5, folds: int = 5,
    ) -> None:
        if folds < 2 or batch_size < 1 or epochs < 1 or not 0 < learning_rate < 1:
            raise ValueError("Нужны минимум два фолда, положительные batch-size и epochs, 0 < learning-rate < 1")
        self.backbone = backbone
        self.device = resolve_device(device)
        self.max_length = max_length
        self.batch_size = batch_size
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.folds = folds

    def train(
        self, inputs: Sequence[Path], *, warm_start: Path | None = None,
    ) -> RubertPriceModel:
        if len(set(path.resolve() for path in inputs)) != len(inputs):
            raise DatasetError("Каждый входной CSV можно указать один раз")
        if warm_start is None and len(inputs) != 1:
            raise DatasetError("Для обучения с подбором порога нужен один размеченный train CSV")
        if warm_start is not None and not inputs:
            raise DatasetError("Для дообучения требуется хотя бы один размеченный CSV")
        logger.info("Устройство: %s. Эпох: %d. Батч: %d", self.device, self.epochs, self.batch_size)

        if warm_start is not None:
            model = self.model_type.load(warm_start, device=self.device.type, batch_size=self.batch_size)
            if self.max_length is not None and self.max_length != model.encoder.max_length:
                raise ValueError("При дообучении max-length должен совпадать с исходным чекпойнтом")
            dialogues = self._prepare(inputs, model.encoder, keep_dialogues=self._needs_dialogues(model))
            logger.info("Продолжение обучения из %s. Порог %.2f", warm_start, model.threshold)
            self._fit_warm_start(model, dialogues)
            return model

        encoder = self._make_encoder()
        dialogues = self._prepare(inputs, encoder, keep_dialogues=self._needs_dialogues())
        threshold = self._calibrate(encoder, dialogues)
        logger.info("Обучение на полном train. Порог %.2f", threshold)
        model = self._fresh_model(encoder, threshold)
        self._fit_final(model, dialogues)
        return model

    def _fit_final(self, model: RubertPriceModel, dialogues: list[TrainingDialogue]) -> None:
        self._fit(model, dialogues)

    def _fit_warm_start(self, model: RubertPriceModel, dialogues: list[TrainingDialogue]) -> None:
        self._fit(model, dialogues)

    def _needs_dialogues(self, model: RubertPriceModel | None = None) -> bool:
        return False

    def _make_encoder(self) -> CandidateEncoder:
        with startup_step(f"Загрузка токенизатора {self.backbone}"):
            tokenizer = AutoTokenizer.from_pretrained(self.backbone)
            tokenizer.add_special_tokens({"additional_special_tokens": list(MARKERS)})
        return self.model_type.encoder_type(tokenizer, self.max_length if self.max_length is not None else 192)

    @staticmethod
    def _prepare(
        inputs: Sequence[Path], encoder: CandidateEncoder, *, keep_dialogues: bool = False,
    ) -> list[TrainingDialogue]:
        extractor = CandidateExtractor()
        dialogues = []
        seen = set()
        for path in inputs:
            logger.info("Подготовка диалогов из %s", path)
            start = len(dialogues)
            path_ids = set()
            for example in read_examples(path, require_target=True):
                dialogue, target = example.dialogue, example.target
                assert target is not None
                path_ids.add(dialogue.chat_id)
                candidates = extractor.extract(dialogue)
                covered = any(candidate.text == target for candidate in candidates)
                dialogues.append(TrainingDialogue(
                    dialogue.chat_id, f"{dialogue.vertical}:{target == NONE}", target,
                    candidates, encoder.encode(dialogue, candidates), covered, dialogue if keep_dialogues else None,
                ))
                count = len(dialogues) - start
                if count % 1000 == 0:
                    logger.info("%s: подготовлено %d диалогов", path, count)
            if len(dialogues) == start:
                raise DatasetError(f"{path}: нет строк для обучения")
            if seen & path_ids:
                raise DatasetError("Входные CSV для обучения содержат общие chat_id")
            seen.update(path_ids)
            logger.info("%s: %d диалогов", path, len(dialogues) - start)
        logger.info(
            "Кандидатов: %d. Диалогов с эталоном вне кандидатов: %d",
            sum(len(item.candidates) for item in dialogues),
            sum(item.target != NONE and not item.covered for item in dialogues),
        )
        return dialogues

    def _fresh_model(self, encoder: CandidateEncoder, threshold: float) -> RubertPriceModel:
        torch.manual_seed(_SEED)
        with startup_step(f"Загрузка весов {self.backbone}"):
            network = self.model_type.network_type.from_pretrained(self.backbone, num_labels=2)
            network.resize_token_embeddings(len(encoder.tokenizer), mean_resizing=False)
        return self.model_type(network, encoder, threshold, self.device, self.batch_size)

    def _calibrate(self, encoder: CandidateEncoder, dialogues: list[TrainingDialogue]) -> float:
        held_out_predictions = []
        for model, held_out in self._out_of_fold(encoder, dialogues):
            held_out_predictions.extend(self._score(model, held_out))
            del model
        threshold, metrics = select_threshold(held_out_predictions)
        logger.info("Порог %.2f на фолдах train. Macro-F1 %.4f", threshold, metrics.macro_f1)
        return threshold

    def _out_of_fold(
        self, encoder: CandidateEncoder, dialogues: list[TrainingDialogue],
    ) -> Iterator[tuple[RubertPriceModel, list[TrainingDialogue]]]:
        for train, held_out in self._folds(dialogues):
            model = self._fresh_model(encoder, 0.5)
            self._fit(model, train)
            yield model, held_out
            del model

    def _folds(
        self, dialogues: list[TrainingDialogue],
    ) -> Iterator[tuple[list[TrainingDialogue], list[TrainingDialogue]]]:
        groups = [item.chat_id for item in dialogues]
        if len(set(groups)) < self.folds:
            raise DatasetError(f"В train нужно не меньше {self.folds} уникальных диалогов")
        strata = [item.stratum for item in dialogues]
        splitter = StratifiedGroupKFold(n_splits=self.folds, shuffle=True, random_state=_SEED)
        for fold, (train, held_out) in enumerate(splitter.split(groups, strata, groups), start=1):
            logger.info("Фолд %d/%d. Train %d, отложено %d", fold, self.folds, len(train), len(held_out))
            yield [dialogues[index] for index in train], [dialogues[index] for index in held_out]

    def _fit(self, model: RubertPriceModel, dialogues: Iterable[TrainingDialogue]) -> None:
        samples = [
            (tokens, int(candidate.text == item.target))
            for item in dialogues if item.target == NONE or item.covered
            for tokens, candidate in zip(item.tokens, item.candidates, strict=True)
        ]
        if len({label for _, label in samples}) != 2:
            raise DatasetError("Для обучения нужны положительные и отрицательные кандидаты")

        def collate(examples: list[tuple[TokenRow, int]]) -> dict[str, torch.Tensor]:
            tokens, labels = zip(*examples)
            batch = model.encoder.tokenizer.pad(list(tokens), return_tensors="pt")
            return {**batch, "labels": torch.tensor(labels, dtype=torch.long)}

        self._optimize(model, samples, collate, lambda batch: model.network(**batch).loss)

    def _optimize(
        self, model: RubertPriceModel, samples: list, collate: Callable, loss_fn: Callable,
        *, on_epoch: Callable[[int], None] | None = None, limit_epochs: int | None = None,
    ) -> None:
        torch.manual_seed(_SEED)
        batches = DataLoader(
            samples, batch_size=self.batch_size, shuffle=True, collate_fn=collate,
            pin_memory=self.device.type == "cuda",
        )
        with startup_step("Подготовка оптимизатора"):
            optimizer = torch.optim.AdamW(model.network.parameters(), lr=self.learning_rate, weight_decay=0.01)
            steps = self.epochs * len(batches)
            scheduler = get_linear_schedule_with_warmup(optimizer, int(steps * 0.1), steps)
            fp16 = self.device.type == "cuda" and not torch.cuda.is_bf16_supported()
            scaler = torch.amp.GradScaler("cuda", enabled=fp16)
        run_epochs = limit_epochs if limit_epochs is not None else self.epochs
        for epoch in range(1, run_epochs + 1):
            logger.info("Начинаю эпоху %d/%d, батчей %d", epoch, run_epochs, len(batches))
            last_report = time.monotonic()
            model.network.train()
            total_loss = torch.zeros((), device=self.device)
            for step, batch in enumerate(batches, start=1):
                first_step = epoch == 1 and step == 1
                with startup_step("Первый шаг обучения") if first_step else nullcontext():
                    batch = {key: value.to(self.device, non_blocking=True) for key, value in batch.items()}
                    optimizer.zero_grad(set_to_none=True)
                    with autocast(self.device):
                        loss = loss_fn(batch)
                    if first_step and not torch.isfinite(loss).item():
                        raise ValueError("Функция потерь на первом шаге обучения вернула NaN или Inf")
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.network.parameters(), 1.0)
                    previous_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() >= previous_scale:
                        scheduler.step()
                    total_loss += loss.detach() * len(batch["input_ids"])
                    if first_step and self.device.type == "cuda":
                        torch.cuda.synchronize(self.device)
                now = time.monotonic()
                if step == 1 or now - last_report >= 60:
                    logger.info("Эпоха %d/%d, обработано %d/%d батчей", epoch, run_epochs, step, len(batches))
                    last_report = now
            logger.info("Эпоха %d/%d. Log loss %.4f", epoch, run_epochs, total_loss.item() / len(samples))
            if on_epoch is not None:
                on_epoch(epoch)

    @staticmethod
    def _score(model: RubertPriceModel, dialogues: list[TrainingDialogue]) -> list[ScoredPrediction]:
        scores = model.score_rows([row for item in dialogues for row in item.tokens])
        predictions = []
        offset = 0
        for item in dialogues:
            end = offset + len(item.candidates)
            best, score = best_candidate(item.candidates, scores[offset:end])
            predictions.append(ScoredPrediction(item.target, best.text if best else NONE, score, item.covered))
            offset = end
        return predictions
