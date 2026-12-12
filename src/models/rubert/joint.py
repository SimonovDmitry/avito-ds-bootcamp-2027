from bisect import bisect_left, bisect_right
from typing import Sequence

import torch
from torch import nn
from transformers import BertModel, BertPreTrainedModel

from src.core.domain import Candidate, Dialogue
from src.models.rubert.candidate import CandidateEncoder, RubertPriceModel, TokenRow, autocast


class CandidateWindowError(ValueError):
    pass


class DialogueEncoder(CandidateEncoder):
    def encode(self, dialogue: Dialogue, candidates: Sequence[Candidate]) -> list[TokenRow]:
        if not candidates:
            return []

        boundaries = [{0, len(message.text)} for message in dialogue.messages]
        for item in candidates:
            boundaries[item.message_index].update((item.start, item.end))
        offsets = [sorted(points) for points in boundaries]
        # A WordPiece can straddle two variants' boundaries (for example 12 and 12к).
        segments = [
            message.text[start:end]
            for message, points in zip(dialogue.messages, offsets, strict=True)
            for start, end in zip(points, points[1:])
        ]
        pieces = iter(self.tokenizer(segments, add_special_tokens=False, verbose=False).input_ids)
        tokens, bounds, roles = [], [], []
        for message, points in zip(dialogue.messages, offsets, strict=True):
            roles.append(len(tokens))
            tokens.append(self.markers["[SELLER]" if message.is_seller else "[BUYER]"])
            positions = {}
            for offset in points[:-1]:
                positions[offset] = len(tokens)
                tokens.extend(next(pieces))
            positions[points[-1]] = len(tokens)
            bounds.append(positions)

        spans = []
        for item in candidates:
            start = bounds[item.message_index][item.start]
            end = bounds[item.message_index][item.end]
            role = roles[item.message_index]
            spans.append((start, end - 1) if start < end else (role, role))

        candidate_roles = {roles[item.message_index] for item in candidates}
        selected = self._window(len(tokens), spans, roles, candidate_roles)
        positions = {index: offset for offset, index in enumerate(selected, start=1)}
        return [{
            "input_ids": [
                self.tokenizer.cls_token_id, *(tokens[index] for index in selected),
                self.tokenizer.sep_token_id,
            ],
            "candidate_starts": [positions[start] for start, _ in spans],
            "candidate_ends": [positions[end] for _, end in spans],
        }]

    def _window(
        self, length: int, spans: list[tuple[int, int]], roles: list[int], candidate_roles: set[int],
    ) -> list[int]:
        budget = self.max_length - 2
        if length <= budget:
            return list(range(length))
        anchors = sorted({index for start, end in spans for index in range(start, end + 1)})
        selected = candidate_roles.union(anchors)
        if len(selected) > budget:
            raise CandidateWindowError("Токены кандидатов и их ролей не помещаются в окно RuBERT. Увеличьте --max-length")
        role_positions = set(roles)

        def distance(index: int) -> int:
            pos = bisect_left(anchors, index)
            before = anchors[max(0, pos - 1)]
            after = anchors[min(pos, len(anchors) - 1)]
            return min(abs(index - before), abs(index - after))

        context = sorted(
            (index for index in range(length) if index not in selected and index not in role_positions),
            key=distance,
        )
        for index in context:
            if len(selected) == budget:
                break
            role = roles[bisect_right(roles, index) - 1]
            if role in selected or len(selected) + 2 <= budget:
                selected.update((role, index))
        return sorted(selected)

    def collate(self, rows: Sequence[TokenRow]) -> dict[str, torch.Tensor]:
        batch = self.tokenizer.pad([{"input_ids": row["input_ids"]} for row in rows], return_tensors="pt")
        width = max(len(row["candidate_starts"]) for row in rows)

        def pad_positions(key: str) -> torch.Tensor:
            return torch.tensor([row[key] + [-1] * (width - len(row[key])) for row in rows])

        return {
            "input_ids": batch["input_ids"], "attention_mask": batch["attention_mask"],
            "candidate_starts": pad_positions("candidate_starts"),
            "candidate_ends": pad_positions("candidate_ends"),
        }


def group_membership(ids: torch.Tensor) -> torch.Tensor:
    slots = torch.arange(ids.size(1), device=ids.device)[None, :, None]
    return ids[:, None, :] == slots


def group_logsumexp(logits: torch.Tensor, membership: torch.Tensor) -> torch.Tensor:
    # A finite fill keeps the backward pass defined for unused group slots.
    return logits.float().unsqueeze(1).masked_fill(~membership, torch.finfo(torch.float32).min).logsumexp(dim=2)


class JointBert(BertPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.bert = BertModel(config, add_pooling_layer=False)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self._init_heads(config.hidden_size)
        self.post_init()

    def _init_heads(self, hidden_size: int) -> None:
        self.span_head = nn.Linear(2 * hidden_size, 1)
        self.none_head = nn.Linear(hidden_size, 1)

    def _score_spans(self, input_ids, attention_mask, candidate_starts, candidate_ends):
        encoded = self.dropout(self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state)
        batch = torch.arange(len(input_ids), device=input_ids.device)[:, None]
        starts = encoded[batch, candidate_starts.clamp_min(0)]
        ends = encoded[batch, candidate_ends.clamp_min(0)]
        spans = torch.cat((starts, ends), dim=-1)
        scores = self.span_head(spans).squeeze(-1)
        scores = scores.masked_fill(candidate_starts < 0, float("-inf"))
        none = self.none_head(encoded[:, 0])
        return torch.cat((none, scores), dim=1), spans

    def forward(self, input_ids, attention_mask, candidate_starts, candidate_ends):
        logits, _ = self._score_spans(input_ids, attention_mask, candidate_starts, candidate_ends)
        return logits


class JointRubertPriceModel(RubertPriceModel):
    checkpoint_version = 2
    encoder_type = DialogueEncoder
    network_type = JointBert

    @torch.inference_mode()
    def score_choices(self, rows: Sequence[TokenRow]) -> list[tuple[int, float]]:
        self.network.eval()
        results = []
        for start in range(0, len(rows), self.batch_size):
            batch = self.encoder.collate(rows[start:start + self.batch_size])
            with autocast(self.device):
                logits = self.network(**{key: value.to(self.device) for key, value in batch.items()}).float()
            scores, indices = logits[:, 1:].max(dim=1)
            confidences = (scores - logits[:, 0]).sigmoid().tolist()
            results.extend(zip(indices.tolist(), confidences, strict=True))
        return results

    def predict_batch(
        self, batch: Sequence[tuple[Dialogue, Sequence[Candidate]]],
    ) -> list[Candidate | None]:
        return [candidate if score >= self.threshold else None for candidate, score in self.score_batch(batch)]

    def score_batch(
        self, batch: Sequence[tuple[Dialogue, Sequence[Candidate]]],
    ) -> list[tuple[Candidate | None, float]]:
        scores = iter(self._score_dialogues(batch))
        choices = []
        for _, candidates in batch:
            if not candidates:
                choices.append((None, 0.0))
                continue
            index, confidence = next(scores)
            choices.append((candidates[index], confidence))
        return choices

    def _score_dialogues(
        self, batch: Sequence[tuple[Dialogue, Sequence[Candidate]]],
    ) -> list[tuple[int, float]]:
        rows = [row for dialogue, candidates in batch for row in self.encoder.encode(dialogue, candidates)]
        return self.score_choices(rows)
