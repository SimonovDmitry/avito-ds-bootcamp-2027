import math
from dataclasses import dataclass
from heapq import nlargest
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn
from transformers import BertModel, BertPreTrainedModel

from src.core.domain import NONE, Candidate, Dialogue, TextSpan
from src.models.rubert.candidate import CandidateEncoder, RubertPriceModel, TokenRow, autocast


VERTICAL_MARKERS = {
    "Goods": "[GOODS]", "Realty": "[REALTY]", "Services": "[SERVICES]", "Transport": "[TRANSPORT]",
}
OTHER_VERTICAL = "[OTHER_VERTICAL]"
SPAN_WIDTH = 12
_MASKED = torch.finfo(torch.float32).min
SurfaceScores = dict[str, tuple[TextSpan, float]]


@dataclass(frozen=True)
class SpanScores:
    spans: SurfaceScores
    candidates: SurfaceScores
    span_none: float
    candidate_none: float

    def choose(self, candidate_weight: float) -> tuple[TextSpan | None, float]:
        ranked = self.rank(candidate_weight, 1)
        return ranked[0] if ranked else (None, 0.0)

    def rank(self, candidate_weight: float, limit: int) -> list[tuple[TextSpan, float]]:
        if not self.candidates:
            candidate_weight = 0.0
        combined: SurfaceScores = {}
        for scores, weight in ((self.spans, 1 - candidate_weight), (self.candidates, candidate_weight)):
            if not weight:
                continue
            for text, (span, probability) in scores.items():
                previous = combined.get(text, (span, 0.0))[1]
                combined[text] = span, previous + weight * probability
        absent = (1 - candidate_weight) * self.span_none + candidate_weight * self.candidate_none
        return [
            (span, exact / (exact + absent) if exact + absent else 0.0)
            for span, exact in nlargest(limit, combined.values(), key=lambda item: item[1])
        ]


class SpanEncoder(CandidateEncoder):
    def __init__(self, tokenizer, max_length: int) -> None:
        super().__init__(tokenizer, max_length)
        if not tokenizer.is_fast:
            raise ValueError("Для координат фрагментов rubert-span нужен быстрый токенизатор")
        tokenizer.padding_side = "right"
        self.vertical_markers = {
            name: tokenizer.convert_tokens_to_ids(token) for name, token in VERTICAL_MARKERS.items()
        }
        self.other_vertical = tokenizer.convert_tokens_to_ids(OTHER_VERTICAL)
        markers = {*self.vertical_markers.values(), self.other_vertical}
        if len(markers) != len(VERTICAL_MARKERS) + 1 or tokenizer.unk_token_id in markers:
            raise ValueError("В токенизаторе rubert-span отсутствуют маркеры вертикалей")

    def encode(self, dialogue: Dialogue, candidates: Sequence[Candidate]) -> list[TokenRow]:
        boundaries = [{0, len(message.text)} for message in dialogue.messages]
        for candidate in candidates:
            boundaries[candidate.message_index].update((candidate.start, candidate.end))
        fragments = []
        for index, (message, points) in enumerate(zip(dialogue.messages, boundaries, strict=True)):
            ordered = sorted(points)
            fragments.extend((index, start, message.text[start:end]) for start, end in zip(ordered, ordered[1:]))
        pieces = [[] for _ in dialogue.messages]
        if fragments:
            encoded = self.tokenizer(
                [text for _, _, text in fragments], add_special_tokens=False, return_offsets_mapping=True, verbose=False,
            )
            for (index, origin, _), tokens, offsets in zip(
                fragments, encoded.input_ids, encoded.offset_mapping, strict=True,
            ):
                pieces[index].extend(
                    (token, origin + start, origin + end)
                    for token, (start, end) in zip(tokens, offsets, strict=True) if start < end
                )

        token_ids, turns, buyers, starts, ends = [], [], [], [], []
        for index, message in enumerate(dialogue.messages):
            role = self.markers["[SELLER]" if message.is_seller else "[BUYER]"]
            token_ids.append(role)
            turns.append(index)
            buyers.append(-1)
            starts.append(-1)
            ends.append(-1)
            for token, start, end in pieces[index]:
                token_ids.append(token)
                turns.append(index)
                buyers.append(-1 if message.is_seller else index)
                starts.append(start)
                ends.append(end)

        first = {(index, start): pos for pos, (index, start) in enumerate(zip(buyers, starts)) if index >= 0}
        last = {(index, end): pos for pos, (index, end) in enumerate(zip(buyers, ends)) if index >= 0}
        anchors = {
            (first[(item.message_index, item.start)], last[(item.message_index, item.end)])
            for item in candidates if (item.message_index, item.start) in first and (item.message_index, item.end) in last
        }

        budget = self.max_length - 4
        overlap = max(SPAN_WIDTH - 1, min(64, budget // 3))
        vertical = self.vertical_markers.get(dialogue.vertical, self.other_vertical)
        rows = []
        lo = owned_from = 0
        while True:
            hi = min(len(token_ids), lo + budget)
            prefix = [self.tokenizer.cls_token_id, vertical]
            if lo and turns[lo] == turns[lo - 1]:
                prefix.append(self.markers["[SELLER]" if dialogue.messages[turns[lo]].is_seller else "[BUYER]"])
            offset = len(prefix)
            padding = [-1] * offset
            # Each span belongs to the first window that contains its final token.
            legacy = sorted((offset + start - lo, end - start) for start, end in anchors
                            if lo <= start <= end and owned_from <= end < hi and end - start < SPAN_WIDTH)
            rows.append({
                "input_ids": [*prefix, *token_ids[lo:hi], self.tokenizer.sep_token_id],
                "buyers": [*padding, *buyers[lo:hi], -1],
                "starts": [*padding, *starts[lo:hi], -1],
                "ends": [*padding, *ends[lo:hi], -1],
                "first_end": [offset + owned_from - lo],
                "legacy_starts": [start for start, _ in legacy],
                "legacy_offsets": [width for _, width in legacy],
            })
            if hi == len(token_ids):
                return rows
            lo, owned_from = hi - overlap, hi

    def collate(self, examples: Sequence[Sequence[TokenRow]]) -> dict[str, torch.Tensor]:
        rows = [row for windows in examples for row in windows]
        batch = self.tokenizer.pad([{"input_ids": row["input_ids"]} for row in rows], return_tensors="pt")
        width = batch["input_ids"].size(1)
        buyers = torch.tensor([row["buyers"] + [-1] * (width - len(row["buyers"])) for row in rows])
        first_ends = torch.tensor([row["first_end"][0] for row in rows])
        end_positions = torch.arange(width)[:, None] + torch.arange(SPAN_WIDTH)
        valid = (
            (buyers[:, :, None] >= 0)
            & (buyers[:, :, None] == buyers[:, end_positions.clamp_max(width - 1)])
            & (end_positions < width)
            & (end_positions[None, :, :] >= first_ends[:, None, None])
        )
        labels = torch.repeat_interleave(torch.arange(len(examples)), torch.tensor([len(windows) for windows in examples]))
        return {
            **batch, "buyer_tokens": buyers >= 0, "valid_spans": valid,
            "legacy_spans": span_mask(rows, "legacy", width),
            "window_groups": torch.arange(len(examples))[:, None] == labels,
        }


def span_mask(rows: Sequence[TokenRow], kind: str, width: int) -> torch.Tensor:
    mask = torch.zeros((len(rows), width, SPAN_WIDTH), dtype=torch.bool)
    indices = [
        (index, start, offset) for index, row in enumerate(rows)
        for start, offset in zip(row[f"{kind}_starts"], row[f"{kind}_offsets"], strict=True)
    ]
    if indices:
        mask[tuple(torch.tensor(indices).T)] = True
    return mask


def gold_spans(dialogue: Dialogue, row: TokenRow, target: str) -> list[tuple[int, int]]:
    if target == NONE:
        return []
    ends = {
        (index, end): position for position, (index, end) in enumerate(zip(row["buyers"], row["ends"]))
        if index >= 0 and position >= row["first_end"][0]
    }
    spans = []
    for position, (index, start) in enumerate(zip(row["buyers"], row["starts"])):
        end = ends.get((index, start + len(target)))
        if end is not None and 0 <= end - position < SPAN_WIDTH and dialogue.messages[index].text.startswith(target, start):
            spans.append((position, end - position))
    return spans


class SpanBert(BertPreTrainedModel):
    def __init__(self, config) -> None:
        super().__init__(config)
        self.bert = BertModel(config, add_pooling_layer=False)
        hidden_size = config.hidden_size
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.intent_head = nn.Linear(2 * hidden_size, 1)
        self.start_head = nn.Linear(hidden_size, 64)
        self.end_head = nn.Linear(hidden_size, 64)
        self.start_bias = nn.Linear(hidden_size, 1)
        self.end_bias = nn.Linear(hidden_size, 1)
        self.width_bias = nn.Parameter(torch.zeros(SPAN_WIDTH))
        self.legacy_bias = nn.Parameter(torch.tensor(1.0))
        self.candidate_head = nn.Linear(hidden_size, 2)
        self.candidate_none_head = nn.Linear(hidden_size, 1)
        self.post_init()

    def forward(self, input_ids, attention_mask, buyer_tokens, valid_spans, legacy_spans):
        hidden = self.dropout(self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state)
        buyer_mean = (hidden * buyer_tokens[:, :, None]).sum(dim=1) / buyer_tokens.sum(dim=1).clamp_min(1)[:, None]
        intent = self.intent_head(torch.cat((hidden[:, 0], buyer_mean), dim=1)).squeeze(1).float()

        length = hidden.size(1)
        positions = torch.arange(length, device=hidden.device)[:, None] + torch.arange(SPAN_WIDTH, device=hidden.device)
        positions = positions.clamp_max(length - 1)
        start, end = self.start_head(hidden), self.end_head(hidden)
        pair = torch.einsum("bld,blwd->blw", start, end[:, positions]) / math.sqrt(start.size(-1))
        scores = pair.float() + self.start_bias(hidden).float() + self.end_bias(hidden).squeeze(-1).float()[:, positions]
        scores = scores + self.width_bias + self.legacy_bias * legacy_spans + 0.5 * F.logsigmoid(intent)[:, None, None]
        start_candidate, end_candidate = self.candidate_head(hidden).float().unbind(dim=-1)
        candidates = start_candidate[:, :, None] + end_candidate[:, positions]
        none = self.candidate_none_head(hidden[:, 0]).squeeze(1).float()
        return intent, scores.masked_fill(~valid_spans, _MASKED), none, candidates.masked_fill(~legacy_spans, _MASKED)


def pool_intent(intent: torch.Tensor, groups: torch.Tensor) -> torch.Tensor:
    return intent[None, :].masked_fill(~groups, float("-inf")).max(dim=1).values


def pool_span_mass(mass: torch.Tensor, groups: torch.Tensor) -> torch.Tensor:
    return mass[None, :].masked_fill(~groups, float("-inf")).logsumexp(dim=1)


def pool_candidate_none(none: torch.Tensor, groups: torch.Tensor) -> torch.Tensor:
    return pool_span_mass(none, groups) - groups.sum(dim=1).float().log()


def _surface_scores(
    dialogue: Dialogue, rows: Sequence[TokenRow], window_scores: list[list[float]],
    window_positions: list[list[int]], log_normalizer: float, scale: float = 1.0,
) -> SurfaceScores:
    result: SurfaceScores = {}
    for row, scores, positions in zip(rows, window_scores, window_positions, strict=True):
        for score, position in zip(scores, positions, strict=True):
            if score == _MASKED:
                break
            token, offset = divmod(position, SPAN_WIDTH)
            message = row["buyers"][token]
            lo, hi = row["starts"][token], row["ends"][token + offset]
            text = dialogue.messages[message].text[lo:hi]
            span, previous = result.get(text, (TextSpan(message, lo, hi, text), 0.0))
            result[text] = span, previous + scale * math.exp(score - log_normalizer)
    return result


class SpanRubertPriceModel(RubertPriceModel):
    checkpoint_version = 6
    network_type = SpanBert
    encoder_type = SpanEncoder

    def threshold_for(self, vertical: str) -> float:
        return getattr(self.network.config, "negotiation_vertical_thresholds", {}).get(vertical, self.threshold)

    def rank_batch(
        self, batch: Sequence[tuple[Dialogue, Sequence[Candidate]]], limit: int,
    ) -> list[list[tuple[TextSpan, float]]]:
        prepared = [(dialogue, self.encoder.encode(dialogue, candidates)) for dialogue, candidates in batch]
        weight = getattr(self.network.config, "negotiation_candidate_weight", 0.75)
        return [scores.rank(weight, limit) for scores in self.distributions(prepared)]

    def predict_batch(
        self, batch: Sequence[tuple[Dialogue, Sequence[Candidate]]],
    ) -> list[TextSpan | None]:
        prepared = [(dialogue, self.encoder.encode(dialogue, candidates)) for dialogue, candidates in batch]
        return [
            span if score >= self.threshold_for(dialogue.vertical) else None
            for (dialogue, _), (span, score) in zip(prepared, self.score_prepared(prepared), strict=True)
        ]

    @torch.inference_mode()
    def score_prepared(
        self, examples: Sequence[tuple[Dialogue, list[TokenRow]]],
    ) -> list[tuple[TextSpan | None, float]]:
        weight = getattr(self.network.config, "negotiation_candidate_weight", 0.75)
        return [scores.choose(weight) for scores in self.distributions(examples)]

    @torch.inference_mode()
    def distributions(self, examples: Sequence[tuple[Dialogue, list[TokenRow]]]) -> list[SpanScores]:
        self.network.eval()
        results = []
        for start in range(0, len(examples), self.batch_size):
            current = examples[start:start + self.batch_size]
            batch = {key: value.to(self.device) for key, value in self.encoder.collate([rows for _, rows in current]).items()}
            groups = batch.pop("window_groups")
            with autocast(self.device):
                intent, logits, candidate_none, candidates = self.network(**batch)
            flat = logits.flatten(1)
            normalizers = pool_span_mass(flat.logsumexp(dim=1), groups).tolist()
            intent = pool_intent(intent, groups)
            present, absent = intent.sigmoid().tolist(), (-intent).sigmoid().tolist()
            top = flat.topk(min(16, flat.size(1)), dim=1)
            window_scores, window_positions = top.values.tolist(), top.indices.tolist()

            flat = candidates.flatten(1)
            none = pool_candidate_none(candidate_none, groups)
            candidate_norm = torch.logaddexp(pool_span_mass(flat.logsumexp(dim=1), groups), none)
            candidate_absent = (none - candidate_norm).exp().tolist()
            candidate_normalizers = candidate_norm.tolist()
            ranked = flat.topk(min(16, flat.size(1)), dim=1)
            candidate_scores, candidate_positions = ranked.values.tolist(), ranked.indices.tolist()

            window = 0
            for index, (dialogue, rows) in enumerate(current):
                end = window + len(rows)
                spans = _surface_scores(dialogue, rows, window_scores[window:end], window_positions[window:end],
                                        normalizers[index], present[index])
                proposals = _surface_scores(dialogue, rows, candidate_scores[window:end], candidate_positions[window:end],
                                            candidate_normalizers[index])
                results.append(SpanScores(spans, proposals, absent[index], candidate_absent[index]))
                window = end
        return results
