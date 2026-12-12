import math
from collections.abc import Sequence

import torch

from src.core.domain import Dialogue, TextSpan
from src.models.rubert.candidate import CandidateEncoder, RubertPriceModel, TokenRow, autocast
from src.models.rubert.span import OTHER_VERTICAL, VERTICAL_MARKERS


NO_OFFER = "[NO_OFFER]"
VERIFIER_MARKERS = (*VERTICAL_MARKERS.values(), OTHER_VERTICAL, NO_OFFER)


class VerifierEncoder(CandidateEncoder):
    def __init__(self, tokenizer, max_length: int) -> None:
        super().__init__(tokenizer, max_length)
        if max_length < 64:
            raise ValueError("Для проверяющей модели требуется окно не менее 64 токенов")
        self.extra = {marker: tokenizer.convert_tokens_to_ids(marker) for marker in VERIFIER_MARKERS}
        if len(set(self.extra.values())) != len(self.extra) or tokenizer.unk_token_id in self.extra.values():
            raise ValueError("В токенизаторе отсутствуют маркеры проверяющей модели")
        self.local = CandidateEncoder(tokenizer, max(32, max_length // 2))

    def encode(self, dialogue: Dialogue, candidates: Sequence[TextSpan]) -> list[TokenRow]:
        tokenizer = self.tokenizer
        vertical = self.extra[VERTICAL_MARKERS.get(dialogue.vertical, OTHER_VERTICAL)]
        messages = dialogue.messages
        limit = 8 * self.max_length
        texts = [m.text if len(m.text) <= limit else m.text[:limit // 2] + " " + m.text[-limit // 2:]
                 for m in messages]
        pieces = tokenizer(texts, add_special_tokens=False, verbose=False).input_ids if texts else []
        roles = [self.markers["[SELLER]" if m.is_seller else "[BUYER]"] for m in messages]
        turns = [[role, *ids] for role, ids in zip(roles, pieces, strict=True)]
        anchors = {part.message_index for part in candidates}

        def context(budget: int, focus: int | None) -> list[int]:
            if sum(map(len, turns)) <= budget:
                return [token for turn in turns for token in turn]
            priority = sorted(range(len(turns)), key=lambda index: (
                index not in anchors, abs(index - focus) if focus is not None else -index,
            ))
            selected = {}
            for index in priority:
                if budget < 2:
                    break
                take = min(len(turns[index]), budget, max(12, self.max_length // 8))
                body = turns[index][1:]
                lead = take // 2
                tail = take - 1 - lead
                selected[index] = [roles[index], *body[:lead], *(body[-tail:] if tail else [])]
                budget -= take
            return [token for index in sorted(selected) for token in selected[index]]

        start = [tokenizer.cls_token_id, vertical, self.extra[NO_OFFER], tokenizer.sep_token_id]
        summary = [*context(self.max_length - len(start) - 1, None), tokenizer.sep_token_id]
        rows = [{"input_ids": start + summary, "token_type_ids": [0] * len(start) + [1] * len(summary)}]
        for part, local in zip(candidates, self.local.encode(dialogue, candidates), strict=True):
            ids = local["input_ids"]
            marked = [ids[0], vertical, *ids[1:-1]]
            summary = [*context(self.max_length - len(marked) - 1, part.message_index), tokenizer.sep_token_id]
            rows.append({
                "input_ids": marked + summary,
                "token_type_ids": [0, *local["token_type_ids"][:-1], *([1] * len(summary))],
            })
        return rows


class RubertVerifier(RubertPriceModel):
    checkpoint_version = 7
    encoder_type = VerifierEncoder

    def threshold_for(self, vertical: str) -> float:
        return getattr(self.network.config, "negotiation_vertical_thresholds", {}).get(vertical, self.threshold)

    def margins(self, batch) -> torch.Tensor:
        logits = self.network(**batch).logits.float()
        return logits[:, 1] - logits[:, 0]

    @torch.inference_mode()
    def score_margins(self, rows: Sequence[list[TokenRow]]) -> list[list[float]]:
        self.network.eval()
        flat = [row for group in rows if len(group) > 1 for row in group]
        scores = []
        for start in range(0, len(flat), self.batch_size):
            batch = self.encoder.tokenizer.pad(flat[start:start + self.batch_size], return_tensors="pt").to(self.device)
            with autocast(self.device):
                scores.extend(self.margins(batch).tolist())
        offset = 0
        results = []
        for group in rows:
            if len(group) <= 1:
                results.append([])
                continue
            stop = offset + len(group)
            results.append([score - scores[offset] for score in scores[offset + 1:stop]])
            offset = stop
        return results

    def score_choices(self, rows: Sequence[list[TokenRow]]) -> list[tuple[int, float]]:
        return [self.best_choice(margins) for margins in self.score_margins(rows)]

    @staticmethod
    def best_choice(margins: Sequence[float]) -> tuple[int, float]:
        if not margins:
            return -1, 0.0
        index = max(range(len(margins)), key=margins.__getitem__)
        value = margins[index]
        if value >= 0:
            return index, 1 / (1 + math.exp(-value))
        exp = math.exp(value)
        return index, exp / (1 + exp)

    def predict_batch(
        self, batch: Sequence[tuple[Dialogue, Sequence[TextSpan]]],
    ) -> list[TextSpan | None]:
        encoded = [self.encoder.encode(dialogue, candidates) if candidates else [] for dialogue, candidates in batch]
        return [
            candidates[index] if index >= 0 and score >= self.threshold_for(dialogue.vertical) else None
            for (dialogue, candidates), (index, score) in zip(batch, self.score_choices(encoded), strict=True)
        ]
