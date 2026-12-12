from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from src.core.candidates import group_mentions, monetary_unit
from src.core.domain import Candidate, Dialogue
from src.models.rubert.candidate import TokenRow, autocast
from src.models.rubert.max_aware import (
    DecodingWeights, MaximumAwareBert, MaximumAwareRubertPriceModel, _best_margin, _load_lexical,
    blend_logits, lexical_dialogue_scores, offer_adjusted,
)
from src.models.rubert.joint import DialogueEncoder, group_logsumexp, group_membership

if TYPE_CHECKING:
    from src.models.catboost.model import CatBoostPriceModel


def _hierarchy(candidates: Sequence[Candidate]) -> tuple[list[int], list[int], list[int], list[int]]:
    keys: dict[Candidate, tuple[Decimal, str, str, int]] = {}
    occurrences: dict[Candidate, int] = {}
    for occurrence, mention in enumerate(group_mentions(candidates), start=1):
        complete = max(mention, key=lambda item: item.end - item.start)
        currencies = {item.currency for item in mention if item.currency}
        for item in mention:
            currency, period = monetary_unit(item, complete)
            ambiguous = occurrence if len(currencies) > 1 and not item.currency else 0
            keys[item] = complete.amount, currency, period, ambiguous
            occurrences[item] = occurrence

    evidence: dict[tuple[int, tuple[Decimal, str, str, int]], Candidate] = {}
    for item in candidates:
        key = occurrences[item], keys[item]
        previous = evidence.get(key)
        if previous is None or item.end - item.start > previous.end - previous.start:
            evidence[key] = item
    representatives = set(evidence.values())

    groups: dict[tuple[Decimal, str, str, int], int] = {}
    surfaces: dict[tuple[int, str], int] = {}
    comparable: dict[tuple[str, str], set[Decimal]] = defaultdict(set)
    for amount, currency, period, ambiguous in keys.values():
        if not ambiguous:
            comparable[currency, period].add(amount)
    ranks = {
        (amount, *unit): round(100 * index / max(1, len(amounts) - 1))
        for unit, amounts in comparable.items()
        for index, amount in enumerate(sorted(amounts))
    }

    group_ids, surface_ids, amount_ranks = [], [], []
    for item in candidates:
        key = keys[item]
        group_id = groups.setdefault(key, len(groups))
        surface = group_id, item.text
        group_ids.append(group_id)
        surface_ids.append(surfaces.setdefault(surface, len(surfaces)))
        amount_ranks.append(ranks.get(key[:3], 0) if not key[3] else 0)
    return group_ids, surface_ids, amount_ranks, [int(item in representatives) for item in candidates]


class HierarchicalDialogueEncoder(DialogueEncoder):
    def encode(self, dialogue: Dialogue, candidates: Sequence[Candidate]) -> list[TokenRow]:
        rows = super().encode(dialogue, candidates)
        if rows:
            group_ids, surface_ids, amount_ranks, amount_evidence = _hierarchy(candidates)
            rows[0].update(
                group_ids=group_ids, surface_ids=surface_ids, amount_ranks=amount_ranks,
                amount_evidence=amount_evidence,
            )
        return rows

    def collate(self, rows: Sequence[TokenRow]) -> dict[str, torch.Tensor]:
        batch = super().collate(rows)
        width = batch["candidate_starts"].shape[1]
        for key, padding in (("group_ids", -1), ("surface_ids", -1), ("amount_ranks", 0), ("amount_evidence", 0)):
            batch[key] = torch.tensor([row[key] + [padding] * (width - len(row[key])) for row in rows])
        return batch


def _amount_scores(logits: torch.Tensor, membership: torch.Tensor) -> torch.Tensor:
    counts = membership.sum(dim=2)
    # An equal amount does not gain probability simply by appearing in more spellings.
    means = group_logsumexp(logits, membership) - counts.clamp_min(1).log()
    return means.masked_fill(counts == 0, float("-inf"))


def _conditional_spans(logits: torch.Tensor, group_ids: torch.Tensor, membership: torch.Tensor) -> torch.Tensor:
    normalizers = group_logsumexp(logits, membership).gather(1, group_ids.clamp_min(0))
    return (logits.float() - normalizers).masked_fill(group_ids < 0, float("-inf"))


def hierarchy_losses(
    choices: torch.Tensor, amounts: torch.Tensor, positive: torch.Tensor,
    group_ids: torch.Tensor, representative: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    membership = group_membership(group_ids)
    positive_spans = membership & positive[:, None, 1:]
    positive_groups = positive_spans.any(dim=2)
    group_logits = _amount_scores(amounts, membership & representative[:, None, :].bool())
    group_logits = torch.cat((choices[:, :1].float(), group_logits), dim=1)
    group_targets = torch.cat((positive[:, :1], positive_groups), dim=1)
    group_log_probs = F.log_softmax(group_logits, dim=1)
    amount_loss = -group_log_probs.masked_fill(~group_targets, float("-inf")).logsumexp(dim=1).mean()

    conditional = _conditional_spans(choices[:, 1:], group_ids, membership)
    positive_mass = group_logsumexp(conditional, positive_spans)
    # Each compatible gold amount teaches its own spelling, regardless of its current numeric score.
    counts = positive_groups.sum(dim=1)
    per_dialogue = -positive_mass.masked_fill(~positive_groups, 0).sum(dim=1) / counts.clamp_min(1)
    spelling_loss = per_dialogue.sum() / (counts > 0).sum().clamp_min(1)
    return amount_loss, spelling_loss


def _surface_scores(conditional: torch.Tensor, surface_ids: torch.Tensor) -> torch.Tensor:
    # Several occurrences can produce the same exact answer string.
    scores = group_logsumexp(conditional, group_membership(surface_ids))
    return scores.gather(1, surface_ids.clamp_min(0))


def _best_in_groups(logits: torch.Tensor, membership: torch.Tensor) -> torch.Tensor:
    return logits[:, None, :].masked_fill(~membership, float("-inf")).max(dim=2).values


class HierarchicalBert(MaximumAwareBert):
    def _init_heads(self, hidden_size: int) -> None:
        super()._init_heads(hidden_size)
        self.amount_head = nn.Linear(2 * hidden_size + 1, 1)

    def forward(
        self, input_ids, attention_mask, candidate_starts, candidate_ends, amount_ranks, *, return_offer_logits=False,
    ):
        choices, spans = self._score_spans(input_ids, attention_mask, candidate_starts, candidate_ends)
        ranks = amount_ranks.unsqueeze(-1).to(spans.dtype) / 100
        amounts = self.amount_head(torch.cat((spans, ranks), dim=-1)).squeeze(-1)
        offers = self.offer_head(spans).squeeze(-1) if return_offer_logits else None
        return choices, amounts, offers


class HierarchicalRubertPriceModel(MaximumAwareRubertPriceModel):
    checkpoint_version = 4
    encoder_type = HierarchicalDialogueEncoder
    network_type = HierarchicalBert
    lexical_amount_model: "CatBoostPriceModel | None" = None

    def _load_extra(self, path: Path) -> None:
        super()._load_extra(path)
        if self.decoding_weights.lexical_amount:
            self.lexical_amount_model = _load_lexical(path / "lexical_amount.cbm")

    def _save_extra(self, path: Path) -> None:
        super()._save_extra(path)
        if self.decoding_weights.lexical_amount:
            if self.lexical_amount_model is None:
                raise ValueError("Для выбранных весов требуется числовая модель CatBoost")
            self.lexical_amount_model.save(path / "lexical_amount.cbm")

    def _lexical_amount_scores(self, batch: Sequence[tuple[Dialogue, Sequence[Candidate]]]) -> list[list[float]] | None:
        if not self.decoding_weights.lexical_amount:
            return None
        if self.lexical_amount_model is None:
            raise ValueError("Для выбранных весов требуется числовая модель CatBoost")
        return lexical_dialogue_scores(self.lexical_amount_model, batch)

    def _batch_choices(
        self, batch: dict[str, torch.Tensor], weights: Sequence[DecodingWeights],
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        group_ids = batch.pop("group_ids")
        surface_ids = batch.pop("surface_ids")
        representative = batch.pop("amount_evidence", None)
        lexical = batch.pop("lexical_scores", None)
        lexical_amount = batch.pop("lexical_amount_scores", None)
        membership = group_membership(group_ids)
        use_representative = getattr(getattr(self.network, "config", None), "negotiation_mention_pooling", False) is True
        real_mentions = membership & representative[:, None, :].bool() if representative is not None else membership
        evidence = real_mentions if use_representative else membership
        lexical_groups = _best_in_groups(lexical, membership) if lexical is not None else None
        lexical_amount_groups = _best_in_groups(lexical_amount, real_mentions) if lexical_amount is not None else None
        if any(weight.lexical < 1 for weight in weights):
            with autocast(self.device):
                choices, amount_logits, offers = self.network(**batch, return_offer_logits=any(w.offer for w in weights))
            none = choices[:, 0].float()

        results = []
        scores_by_offer: dict[float, tuple[torch.Tensor, torch.Tensor]] = {}
        spelling_by_lexical: dict[float, tuple[torch.Tensor, torch.Tensor]] = {}
        for weight in weights:
            weighted_lexical = lexical_groups
            if weight.lexical_amount:
                if lexical_groups is None:
                    raise ValueError("Для выбора суммы требуются лексические оценки")
                weighted_lexical = blend_logits(lexical_groups, lexical_amount_groups, weight.lexical_amount)
            if weight.lexical == 1:
                if lexical is None:
                    raise ValueError("Для выбранных весов требуются оценки CatBoost")
                if weight.lexical_amount:
                    results.append(_hierarchical_choice(weighted_lexical, lexical, group_ids))
                else:
                    results.append(_best_margin(lexical))
                continue
            if weight.lexical not in spelling_by_lexical:
                spelling_logits = blend_logits(choices[:, 1:].float(), lexical, weight.lexical)
                conditional = _conditional_spans(spelling_logits, group_ids, membership)
                spellings = _surface_scores(conditional, surface_ids)
                spelling_by_lexical[weight.lexical] = spellings, _best_in_groups(spellings, membership)
            surface_scores, best_spelling = spelling_by_lexical[weight.lexical]
            if weight.offer not in scores_by_offer:
                amount_scores = offer_adjusted(amount_logits.float(), offers, weight.offer)
                flat_scores = offer_adjusted(choices[:, 1:].float(), offers, weight.offer)
                scores_by_offer[weight.offer] = (
                    _amount_scores(amount_scores, evidence), _best_in_groups(flat_scores, membership),
                )
            numerical, flat = scores_by_offer[weight.offer]
            if weight.amount == 1:
                amounts = numerical
            elif weight.amount == 0:
                amounts = flat
            else:
                amounts = weight.amount * numerical + (1 - weight.amount) * flat
            amounts = blend_logits(amounts - none[:, None], weighted_lexical, weight.lexical)
            if weight.spelling:
                amounts = amounts + weight.spelling * best_spelling
            results.append(_hierarchical_choice(amounts, surface_scores, group_ids))
        return results


def _hierarchical_choice(amounts, surface_scores, group_ids):
    scores, groups = amounts.max(dim=1)
    indices = surface_scores.masked_fill(group_ids != groups[:, None], float("-inf")).argmax(dim=1)
    return indices, scores.sigmoid()
