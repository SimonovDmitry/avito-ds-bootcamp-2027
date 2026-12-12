import json
import logging
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
import torch.nn.functional as F

from src.evaluation.calibration import ScoredPrediction, select_vertical_thresholds
from src.core.candidates import CandidateExtractor
from src.core.data import DatasetError, read_examples
from src.core.domain import NONE, Dialogue, Message, TextSpan, unique_spans
from src.evaluation.metrics import Metrics
from src.models.rubert.candidate import TokenRow
from src.models.rubert.verifier import VERIFIER_MARKERS, RubertVerifier, VerifierEncoder
from src.training.rubert.candidate import RubertTrainer


logger = logging.getLogger(__name__)
_LIMIT = 16


def _gold_spans(dialogue: Dialogue, target: str) -> list[TextSpan]:
    if target == NONE:
        return []
    found = []
    for index, message in enumerate(dialogue.messages):
        if not message.is_seller:
            start = message.text.find(target)
            if start >= 0:
                found.append(TextSpan(index, start, start + len(target), target))
    return found


@dataclass(frozen=True)
class VerifierDialogue:
    chat_id: str
    vertical: str
    target: str
    candidates: list[TextSpan]
    rows: list[TokenRow]
    fit_candidates: list[TextSpan]
    fit_rows: list[TokenRow]

    @property
    def stratum(self) -> str:
        return f"{self.vertical}:{self.target == NONE}"


def _read_proposals(path: Path) -> dict[str, list[dict]]:
    proposals = {}
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, start=1):
            try:
                row = json.loads(line)
                chat_id = row["chat_id"]
                max_aware, span = row["d1"]["top3"], row["span"]["top3"]
                if not isinstance(chat_id, str) or not chat_id:
                    raise ValueError("ожидается непустой chat_id")
                if not isinstance(max_aware, list) or not isinstance(span, list):
                    raise ValueError("ожидаются списки top3")
                proposals.setdefault(chat_id, []).extend(max_aware + span)
            except (TypeError, KeyError, ValueError) as error:
                raise DatasetError(f"{path}, строка {number}: {error}") from error
    return proposals


def _validated_spans(dialogue: Dialogue, entries: Sequence[dict]) -> list[TextSpan]:
    spans = []
    for entry in entries:
        try:
            index, start, end, text = (entry[key] for key in ("message_index", "start", "end", "text"))
            if any(type(value) is not int for value in (index, start, end)) or not 0 <= index < len(dialogue.messages):
                raise ValueError("неверный индекс реплики или границы")
            message = dialogue.messages[index]
            if message.is_seller or not 0 <= start < end <= len(message.text) or text == NONE or message.text[start:end] != text:
                raise ValueError("вариант должен совпадать с фрагментом реплики покупателя")
        except (TypeError, KeyError, ValueError) as error:
            raise DatasetError(f"Неверный кандидат для chat_id={dialogue.chat_id}: {error}") from error
        spans.append(TextSpan(index, start, end, text))
    return spans


class VerifierTrainer(RubertTrainer):
    model_type = RubertVerifier

    def __init__(self, *, train_proposals: Path | None = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self.train_proposals = train_proposals

    def check_training(self, model: RubertVerifier) -> None:
        extractor = CandidateExtractor()
        length = model.encoder.max_length
        examples = []
        for index in range(max(2, self.batch_size)):
            target = "4500" if index % 2 == 0 else NONE
            reply = "Мне называли 5000, готов заплатить 4500" if target != NONE else "Можно приехать в 18 часов?"
            dialogue = Dialogue(str(index), "Services", (Message("да " * length, True), Message(reply, False)))
            candidates = extractor.extract(dialogue)
            rows = model.encoder.encode(dialogue, candidates)
            examples.append(VerifierDialogue(dialogue.chat_id, dialogue.vertical, target, candidates, rows, candidates, rows))
        logger.info("Проверка шага обучения rubert-verifier. Батч %d, окно %d", self.batch_size, length)
        self._fit(model, examples, limit_epochs=1)

    def _make_encoder(self) -> VerifierEncoder:
        from src.models.rubert.candidate import MARKERS
        from src.models.rubert.startup import startup_step
        from transformers import AutoTokenizer

        with startup_step(f"Загрузка токенизатора {self.backbone}"):
            tokenizer = AutoTokenizer.from_pretrained(self.backbone)
            tokenizer.add_special_tokens({"additional_special_tokens": [*MARKERS, *VERIFIER_MARKERS]})
        length = self.max_length if self.max_length is not None else min(512, tokenizer.model_max_length)
        return VerifierEncoder(tokenizer, length)

    def _prepare(self, inputs: Sequence[Path], encoder: VerifierEncoder, *, keep_dialogues=False) -> list[VerifierDialogue]:
        proposals = _read_proposals(self.train_proposals) if self.train_proposals is not None else {}
        extractor = CandidateExtractor()
        examples = []
        seen = set()
        for path in inputs:
            ids = set()
            for item in read_examples(path, require_target=True):
                dialogue, target = item.dialogue, item.target
                assert target is not None
                ids.add(dialogue.chat_id)
                mined = _validated_spans(dialogue, proposals.get(dialogue.chat_id, []))
                generated = extractor.extract(dialogue)
                # Preserve mined alternatives and both ends of a long negotiation.
                candidates = unique_spans([*mined, *generated[:_LIMIT // 2], *generated[-_LIMIT // 2:]])[:_LIMIT]
                rows = encoder.encode(dialogue, candidates) if candidates else []
                training = candidates
                if target != NONE and not any(part.text == target for part in candidates):
                    training = unique_spans([*_gold_spans(dialogue, target), *candidates])[:_LIMIT]
                training_rows = rows if training == candidates else encoder.encode(dialogue, training)
                examples.append(VerifierDialogue(dialogue.chat_id, dialogue.vertical, target, candidates, rows, training, training_rows))
            if not ids:
                raise DatasetError(f"{path}: нет строк для обучения")
            if ids & seen:
                raise DatasetError("Входные CSV содержат общие chat_id")
            seen.update(ids)
        if proposals.keys() - seen:
            raise DatasetError("В --train-proposals есть chat_id вне обучающих CSV")
        return examples

    def _fit(self, model: RubertVerifier, dialogues: list[VerifierDialogue], *, on_epoch=None, limit_epochs=None) -> None:
        counts = Counter(item.stratum for item in dialogues)
        samples = []
        for item in dialogues:
            positive = [item.target == NONE, *(part.text == item.target for part in item.fit_candidates)]
            if item.fit_candidates and any(positive):
                samples.append((item.fit_rows, positive, counts[item.stratum] ** -0.5))
        if {labels[0] for _, labels, _ in samples} != {False, True}:
            raise DatasetError("Для обучения проверяющей модели нужны варианты с ценой и NONE")

        def collate(examples):
            rows, labels, weights = zip(*examples, strict=True)
            batch = model.encoder.tokenizer.pad([row for group in rows for row in group], return_tensors="pt")
            owners = torch.repeat_interleave(torch.arange(len(rows)), torch.tensor([len(group) for group in rows]))
            return {**batch, "groups": torch.arange(len(rows))[:, None] == owners,
                    "gold": torch.tensor([label for group in labels for label in group]), "weights": torch.tensor(weights)}

        self._optimize(model, samples, collate, lambda batch: self._loss(model, batch),
                       on_epoch=on_epoch, limit_epochs=limit_epochs)

    @staticmethod
    def _loss(model: RubertVerifier, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        groups, gold, weights = batch.pop("groups"), batch.pop("gold"), batch.pop("weights")
        logits = model.margins(batch)
        all_mass = logits.masked_fill(~groups, float("-inf")).logsumexp(dim=1)
        gold_mass = logits.masked_fill(~(groups & gold), float("-inf")).logsumexp(dim=1)
        # Also teach absolute validity so a bad shortlist can be rejected as a whole.
        valid = F.binary_cross_entropy_with_logits(logits, gold.float(), reduction="none")
        binary = (valid * groups).sum(dim=1) / groups.sum(dim=1)
        return ((all_mass - gold_mass + 0.25 * binary) * weights).sum() / weights.sum()

    def _calibrate(self, encoder: VerifierEncoder, dialogues: list[VerifierDialogue]) -> float:
        scores = [defaultdict(list) for _ in range(self.epochs)]
        for train, held in self._folds(dialogues):
            model = self._fresh_model(encoder, 0.5)

            def collect(epoch):
                for item, (index, confidence) in zip(held, model.score_choices([item.rows for item in held]), strict=True):
                    choice = item.candidates[index].text if index >= 0 else NONE
                    covered = any(part.text == item.target for part in item.candidates)
                    scores[epoch - 1][item.vertical].append(ScoredPrediction(item.target, choice, confidence, covered))

            self._fit(model, train, on_epoch=collect)
            del model
        configs = []
        for epoch, verticals in enumerate(scores, 1):
            common, local = select_vertical_thresholds(verticals)
            for thresholds in ({}, local):
                means = []
                for vertical, rows in verticals.items():
                    metrics = Metrics()
                    cutoff = thresholds.get(vertical, common)
                    for row in rows:
                        metrics.add(row.target, row.choice if row.score >= cutoff else NONE, row.covered)
                    means.append(metrics.macro_f1)
                configs.append((sum(means) / len(means), epoch, common, thresholds))
        score, self._selected_epoch, common, self._thresholds = max(configs, key=lambda row: row[0])
        logger.info("Проверяющая модель. OOF по вертикалям %.5f, эпоха %d, общий порог %.3f", score, self._selected_epoch, common)
        return common

    def _fit_final(self, model: RubertVerifier, dialogues: list[VerifierDialogue]) -> None:
        model.network.config.negotiation_vertical_thresholds = self._thresholds
        model.network.config.negotiation_selected_epoch = self._selected_epoch
        self._fit(model, dialogues, limit_epochs=self._selected_epoch)
