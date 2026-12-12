import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Sequence

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from src.core.domain import Candidate, Dialogue, TextSpan
from src.models.rubert.startup import startup_step


DEFAULT_BACKBONE = "DeepPavlov/rubert-base-cased-conversational"
MARKERS = ("[PRICE]", "[/PRICE]", "[BUYER]", "[SELLER]", "[PREV]", "[NEXT]")
_METADATA = "negotiation_price.json"
TokenRow = dict[str, list[int]]
logger = logging.getLogger(__name__)


def resolve_device(name: str) -> torch.device:
    if name not in ("auto", "cuda") and not name.startswith("cuda:"):
        return torch.device(name)
    with startup_step("Проверка CUDA"):
        if not torch.cuda.is_available():
            if name == "auto":
                return torch.device("cpu")
            raise ValueError("CUDA недоступна. Запустите команду на GPU-узле с CUDA-версией PyTorch.")
        device = torch.device("cuda" if name == "auto" else name)
        torch.ones(1, device=device).item()
        logger.info("Устройство CUDA %s", torch.cuda.get_device_name(device))
    return device


def autocast(device: torch.device):
    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    return torch.autocast(device.type, dtype=dtype, enabled=device.type == "cuda")


class CandidateEncoder:
    def __init__(self, tokenizer: PreTrainedTokenizerBase, max_length: int) -> None:
        if not 32 <= max_length <= tokenizer.model_max_length:
            raise ValueError("max-length должен быть от 32 до лимита токенизатора")
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.markers = {token: tokenizer.convert_tokens_to_ids(token) for token in MARKERS}
        if len(set(self.markers.values())) != len(MARKERS):
            raise ValueError("Токенизатор модели не содержит отдельных маркеров суммы и ролей")

    def encode(self, dialogue: Dialogue, candidates: Sequence[Candidate]) -> list[TokenRow]:
        rows = []
        messages = dialogue.messages
        chars = 8 * self.max_length
        for candidate in candidates:
            index = candidate.message_index
            text = messages[index].text
            left, price, right = self.tokenizer(
                [text[max(0, candidate.start - chars):candidate.start],
                 candidate.text[:chars],
                 text[candidate.end:candidate.end + chars]],
                add_special_tokens=False, verbose=False,
            ).input_ids
            neighbors = []
            if index:
                neighbors.append(("[PREV]", messages[index - 1], True))
            if index + 1 < len(messages):
                neighbors.append(("[NEXT]", messages[index + 1], False))

            budget = self.max_length - 3  # [CLS] and the two BERT separators.
            neighbor_budget = budget // 3 if neighbors else 0
            main_budget = budget - neighbor_budget - 3
            price = price[:main_budget]
            remaining = main_budget - len(price)
            left_keep = min(len(left), max(remaining // 2, remaining - len(right)))
            right_keep = remaining - left_keep
            first = [
                self.markers["[BUYER]"], *left[len(left) - left_keep:],
                self.markers["[PRICE]"], *price, self.markers["[/PRICE]"], *right[:right_keep],
            ]
            second = []
            for position, message, previous in neighbors:
                role = "[SELLER]" if message.is_seller else "[BUYER]"
                chunk = message.text[-chars:] if previous else message.text[:chars]
                tokens = self.tokenizer(chunk, add_special_tokens=False, verbose=False).input_ids
                take = neighbor_budget // len(neighbors) - 2
                visible = tokens[max(0, len(tokens) - take):] if previous else tokens[:take]
                second.extend((self.markers[position], self.markers[role], *visible))

            # BERT uses segment A for the marked buyer turn and segment B for its neighbors.
            first_segment = [self.tokenizer.cls_token_id, *first, self.tokenizer.sep_token_id]
            second_segment = [*second, self.tokenizer.sep_token_id]
            rows.append({
                "input_ids": first_segment + second_segment,
                "token_type_ids": [0] * len(first_segment) + [1] * len(second_segment),
            })
        return rows


class RubertPriceModel:
    checkpoint_version = 1
    encoder_type = CandidateEncoder
    network_type = AutoModelForSequenceClassification

    def __init__(
        self, network: PreTrainedModel, encoder: CandidateEncoder, threshold: float,
        device: torch.device, batch_size: int,
    ) -> None:
        if not 0 <= threshold <= 1 or batch_size < 1:
            raise ValueError("Ожидается порог от 0 до 1 и положительный размер батча")
        if network.config.model_type != "bert" or network.config.num_labels != 2:
            raise ValueError("Для RuBERT с отдельной оценкой кандидатов нужен BERT с двумя выходами классификатора")
        if encoder.max_length > network.config.max_position_embeddings:
            raise ValueError("max-length превышает число позиционных эмбеддингов модели")
        with startup_step(f"Перенос модели на {device}"):
            self.network = network.to(device)
        self.encoder = encoder
        self.threshold = threshold
        self.device = device
        self.batch_size = batch_size

    @classmethod
    def load(cls, path: Path, *, device: str = "auto", batch_size: int = 32) -> "RubertPriceModel":
        target_device = resolve_device(device)
        with startup_step(f"Загрузка чекпойнта {path}"):
            with (path / _METADATA).open(encoding="utf-8") as stream:
                metadata = json.load(stream)
            if metadata["version"] != cls.checkpoint_version:
                raise ValueError(f"{path}: чекпойнт другой архитектуры")
            tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
            network = cls.network_type.from_pretrained(path, local_files_only=True)
        encoder = cls.encoder_type(tokenizer, metadata["max_length"])
        model = cls(network, encoder, metadata["threshold"], target_device, batch_size)
        model._load_extra(path)
        return model

    def save(self, path: Path) -> None:
        if path.exists():
            raise FileExistsError(f"Каталог чекпойнта уже существует: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as temp:
            staged = Path(temp) / "checkpoint"
            self.network.save_pretrained(staged, safe_serialization=True)
            self.encoder.tokenizer.save_pretrained(staged)
            metadata = {"version": self.checkpoint_version, "max_length": self.encoder.max_length, "threshold": self.threshold}
            (staged / _METADATA).write_text(json.dumps(metadata) + "\n", encoding="utf-8")
            self._save_extra(staged)
            staged.rename(path)

    def _load_extra(self, path: Path) -> None:
        pass

    def _save_extra(self, path: Path) -> None:
        pass

    @torch.inference_mode()
    def score_rows(self, rows: Sequence[TokenRow]) -> list[float]:
        self.network.eval()
        scores = []
        for start in range(0, len(rows), self.batch_size):
            batch = self.encoder.tokenizer.pad(
                rows[start:start + self.batch_size], return_tensors="pt",
            ).to(self.device)
            with autocast(self.device):
                logits = self.network(**batch).logits
            scores.extend(logits.float().softmax(dim=-1)[:, 1].tolist())
        return scores

    def predict(self, dialogue: Dialogue, candidates: Sequence[Candidate]) -> TextSpan | None:
        return self.predict_batch([(dialogue, candidates)])[0]

    def predict_batch(
        self, batch: Sequence[tuple[Dialogue, Sequence[Candidate]]],
    ) -> Sequence[TextSpan | None]:
        rows = [row for dialogue, candidates in batch for row in self.encoder.encode(dialogue, candidates)]
        scores = self.score_rows(rows)
        choices = []
        start = 0
        for _, candidates in batch:
            end = start + len(candidates)
            best, score = best_candidate(candidates, scores[start:end])
            choices.append(best if score >= self.threshold else None)
            start = end
        return choices


def best_candidate(
    candidates: Sequence[Candidate], scores: Sequence[float],
) -> tuple[Candidate | None, float]:
    if not candidates:
        return None, 0.0
    best = max(range(len(candidates)), key=scores.__getitem__)
    return candidates[best], scores[best]
