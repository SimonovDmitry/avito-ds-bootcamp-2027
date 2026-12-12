from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Iterator, Sequence

import torch
from torch import nn
from torch.nn.functional import logsigmoid

from src.core.domain import Candidate, Dialogue
from src.models.rubert.startup import startup_step
from src.models.rubert.candidate import TokenRow, autocast
from src.models.rubert.joint import DialogueEncoder, JointBert, JointRubertPriceModel, group_logsumexp, group_membership

if TYPE_CHECKING:
    from src.models.catboost.model import CatBoostPriceModel


@dataclass(frozen=True)
class DecodingWeights:
    offer: float = 0.0
    spelling: float = 0.0
    amount: float = 1.0
    lexical: float = 0.0
    lexical_amount: float = 0.0


class MaximumAwareDialogueEncoder(DialogueEncoder):
    def encode(self, dialogue: Dialogue, candidates: Sequence[Candidate]) -> list[TokenRow]:
        rows = super().encode(dialogue, candidates)
        if rows:
            ids: dict[str, int] = {}
            rows[0]["surface_ids"] = [ids.setdefault(item.text, len(ids)) for item in candidates]
        return rows

    def collate(self, rows: Sequence[TokenRow]) -> dict[str, torch.Tensor]:
        batch = super().collate(rows)
        width = batch["candidate_starts"].shape[1]
        surfaces = [row["surface_ids"] for row in rows]
        batch["surface_ids"] = torch.tensor([row + [-1] * (width - len(row)) for row in surfaces])
        return batch


class MaximumAwareBert(JointBert):
    def _init_heads(self, hidden_size: int) -> None:
        super()._init_heads(hidden_size)
        self.offer_head = nn.Linear(2 * hidden_size, 1)

    def forward(self, input_ids, attention_mask, candidate_starts, candidate_ends, *, return_offer_logits=False):
        logits, spans = self._score_spans(input_ids, attention_mask, candidate_starts, candidate_ends)
        if return_offer_logits:
            return logits, self.offer_head(spans).squeeze(-1)
        return logits


class MaximumAwareRubertPriceModel(JointRubertPriceModel):
    checkpoint_version = 3
    encoder_type = MaximumAwareDialogueEncoder
    network_type = MaximumAwareBert
    lexical_model: "CatBoostPriceModel | None" = None

    @property
    def decoding_weights(self) -> DecodingWeights:
        return DecodingWeights(
            getattr(self.network.config, "negotiation_offer_weight", 0.0),
            getattr(self.network.config, "negotiation_spelling_weight", 0.0),
            getattr(self.network.config, "negotiation_amount_weight", 1.0),
            getattr(self.network.config, "negotiation_lexical_weight", 0.0),
            getattr(self.network.config, "negotiation_lexical_amount_weight", 0.0),
        )

    @decoding_weights.setter
    def decoding_weights(self, weights: DecodingWeights) -> None:
        self.network.config.negotiation_offer_weight = weights.offer
        self.network.config.negotiation_spelling_weight = weights.spelling
        self.network.config.negotiation_amount_weight = weights.amount
        self.network.config.negotiation_lexical_weight = weights.lexical
        self.network.config.negotiation_lexical_amount_weight = weights.lexical_amount

    def _load_extra(self, path: Path) -> None:
        if self.decoding_weights.lexical:
            self.lexical_model = _load_lexical(path / "lexical.cbm")

    def _save_extra(self, path: Path) -> None:
        if self.decoding_weights.lexical:
            if self.lexical_model is None:
                raise ValueError("Для выбранных весов требуется лексическая модель CatBoost")
            self.lexical_model.save(path / "lexical.cbm")

    def _score_dialogues(
        self, batch: Sequence[tuple[Dialogue, Sequence[Candidate]]],
    ) -> list[tuple[int, float]]:
        weights = self.decoding_weights
        if not weights.lexical:
            return super()._score_dialogues(batch)
        if self.lexical_model is None:
            raise ValueError("Для выбранных весов требуется лексическая модель CatBoost")
        lexical = lexical_dialogue_scores(self.lexical_model, batch)
        if weights.lexical == 1 and not weights.lexical_amount:
            return [lexical_choice(scores) for scores in lexical]
        rows = [row for dialogue, candidates in batch for row in self.encoder.encode(dialogue, candidates)]
        return self.score_at_weights(
            rows, (weights,), lexical_scores=lexical, lexical_amount_scores=self._lexical_amount_scores(batch),
        )[0]

    def _lexical_amount_scores(self, batch: Sequence[tuple[Dialogue, Sequence[Candidate]]]) -> list[list[float]] | None:
        return None

    def score_choices(self, rows: Sequence[TokenRow]) -> list[tuple[int, float]]:
        return self.score_at_weights(rows, (self.decoding_weights,))[0]

    @torch.inference_mode()
    def score_at_weights(
        self, rows: Sequence[TokenRow], weights: Sequence[DecodingWeights],
        *, lexical_scores: Sequence[list[float]] | None = None,
        lexical_amount_scores: Sequence[list[float]] | None = None,
    ) -> list[list[tuple[int, float]]]:
        results: list[list[tuple[int, float]]] = [[] for _ in weights]
        for batch in self._decoding_batches(rows, lexical_scores, lexical_amount_scores):
            indices, scores = zip(*self._batch_choices(batch, weights), strict=True)
            for result, ids, confidences in zip(
                results, torch.stack(indices).tolist(), torch.stack(scores).tolist(), strict=True,
            ):
                result.extend(zip(ids, confidences, strict=True))
        return results

    def _decoding_batches(
        self, rows: Sequence[TokenRow], lexical_scores: Sequence[list[float]] | None,
        lexical_amount_scores: Sequence[list[float]] | None = None,
    ) -> Iterator[dict[str, torch.Tensor]]:
        lexical_inputs = {"lexical_scores": lexical_scores, "lexical_amount_scores": lexical_amount_scores}
        if any(values is not None and len(values) != len(rows) for values in lexical_inputs.values()):
            raise ValueError("Оценки CatBoost должны соответствовать диалогам с кандидатами")
        self.network.eval()
        for start in range(0, len(rows), self.batch_size):
            end = start + self.batch_size
            batch = self.encoder.collate(rows[start:end])
            for key, values in lexical_inputs.items():
                if values is None:
                    continue
                width = batch["candidate_starts"].shape[1]
                batch[key] = torch.tensor([
                    row + [float("-inf")] * (width - len(row)) for row in values[start:end]
                ])
            yield {key: value.to(self.device) for key, value in batch.items()}

    @torch.inference_mode()
    def rank_batch(
        self, batch: Sequence[tuple[Dialogue, Sequence[Candidate]]], limit: int,
    ) -> list[list[tuple[Candidate, float]]]:
        weights = self.decoding_weights
        lexical = None
        if weights.lexical:
            if self.lexical_model is None:
                raise ValueError("Для выбранных весов требуется лексическая модель CatBoost")
            lexical = lexical_dialogue_scores(self.lexical_model, batch)
        prepared = [(dialogue, candidates) for dialogue, candidates in batch if candidates]
        if weights.lexical == 1:
            assert lexical is not None
            margins = [torch.tensor(scores, dtype=torch.float64) for scores in lexical]
            scored = [(scores.tolist(), scores.sigmoid().tolist()) for scores in margins]
        else:
            rows = [row for dialogue, candidates in prepared for row in self.encoder.encode(dialogue, candidates)]
            scored = []
            for part in self._decoding_batches(rows, lexical):
                margins = self._batch_margins(part, (weights,))[0]
                scored.extend(zip(margins.tolist(), margins.sigmoid().tolist(), strict=True))
        ranks = iter(scored)
        result = []
        for _, candidates in batch:
            ranked = []
            if candidates:
                scores, confidences = next(ranks)
                order = sorted(range(len(candidates)), key=scores.__getitem__, reverse=True)
                seen = set()
                for index in order:
                    candidate = candidates[index]
                    if len(ranked) == limit:
                        break
                    if candidate.text not in seen:
                        seen.add(candidate.text)
                        ranked.append((candidate, confidences[index]))
            result.append(ranked)
        return result

    def _batch_choices(
        self, batch: dict[str, torch.Tensor], weights: Sequence[DecodingWeights],
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return [_best_margin(margins) for margins in self._batch_margins(batch, weights)]

    def _batch_margins(
        self, batch: dict[str, torch.Tensor], weights: Sequence[DecodingWeights],
    ) -> list[torch.Tensor]:
        surface_ids = batch.pop("surface_ids", None)
        lexical = batch.pop("lexical_scores", None)
        use_offers = any(weight.offer for weight in weights)
        with autocast(self.device):
            output = self.network(**batch, return_offer_logits=use_offers)
        logits, offer_logits = output if use_offers else (output, None)
        choices = logits[:, 1:].float()
        none = logits[:, 0].float()
        results = []
        for weight in weights:
            if weight.lexical == 1:
                results.append(blend_logits(choices, lexical, 1))
                continue
            adjusted = offer_adjusted(choices, offer_logits, weight.offer)
            adjusted = blend_logits(adjusted - none[:, None], lexical, weight.lexical)
            if weight.spelling:
                assert surface_ids is not None
                adjusted = _merge_spellings(adjusted, surface_ids, weight.spelling)
            results.append(adjusted)
        return results


def lexical_dialogue_scores(
    expert: "CatBoostPriceModel", batch: Sequence[tuple[Dialogue, Sequence[Candidate]]], *, threads: int = 1,
) -> list[list[float]]:
    rows = [row for dialogue, candidates in batch for row in expert.features.build(dialogue, candidates)]
    logits = expert.raw_scores(rows, threads=threads).tolist()
    result = []
    start = 0
    for _, candidates in batch:
        if candidates:
            end = start + len(candidates)
            result.append(logits[start:end])
            start = end
    return result


def _load_lexical(path: Path) -> "CatBoostPriceModel":
    try:
        with startup_step("Импорт CatBoost"):
            from catboost import CatBoostError
            from src.models.catboost.model import CatBoostPriceModel
    except ImportError as error:
        raise ValueError("Для загрузки лексической модели установите requirements-catboost.txt") from error
    try:
        with startup_step(f"Загрузка CatBoost {path}"):
            return CatBoostPriceModel.load(path)
    except CatBoostError as error:
        raise ValueError(f"{path}: не удалось загрузить лексическую модель: {error}") from error


def lexical_choice(scores: list[float]) -> tuple[int, float]:
    indices, probabilities = _best_margin(torch.tensor([scores], dtype=torch.float64))
    return indices.item(), probabilities.item()


def _best_margin(margins: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scores, indices = margins.max(dim=1)
    return indices, scores.sigmoid()


def blend_logits(logits: torch.Tensor, lexical: torch.Tensor | None, weight: float) -> torch.Tensor:
    if weight == 0:
        return logits
    if lexical is None:
        raise ValueError("Для выбранных весов требуются оценки CatBoost")
    if weight == 1:
        return lexical
    return (1 - weight) * logits + weight * lexical


def _merge_spellings(scores: torch.Tensor, ids: torch.Tensor, weight: float) -> torch.Tensor:
    memberships = group_membership(ids)
    totals = group_logsumexp(scores, memberships)
    maxima = scores[:, None, :].masked_fill(~memberships, torch.finfo(torch.float32).min).max(dim=2).values
    combined = maxima + weight * (totals - maxima)
    return combined.gather(1, ids.clamp_min(0)).masked_fill(ids < 0, float("-inf"))


def offer_adjusted(choices: torch.Tensor, offer_logits: torch.Tensor | None, weight: float) -> torch.Tensor:
    if weight:
        assert offer_logits is not None
        return choices + weight * logsigmoid(offer_logits.float())
    return choices
