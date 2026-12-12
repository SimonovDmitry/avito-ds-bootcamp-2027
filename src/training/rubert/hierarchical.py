import torch

from src.models.rubert.max_aware import DecodingWeights, lexical_dialogue_scores
from src.models.rubert.hierarchical import HierarchicalRubertPriceModel, _hierarchy, hierarchy_losses
from src.training.rubert.candidate import TrainingDialogue
from src.training.rubert.max_aware import MaximumAwareRubertTrainer, _OFFER_LOSS_WEIGHT, _offer_loss


class HierarchicalRubertTrainer(MaximumAwareRubertTrainer):
    model_type = HierarchicalRubertPriceModel
    amount_weights = (1.0, 0.5, 0.0)

    def decoding_grid(self) -> list[DecodingWeights]:
        weights = super().decoding_grid()
        if self.use_lexical:
            weights.extend(
                DecodingWeights(amount=0.5, lexical=lexical, lexical_amount=amount)
                for lexical in (0.75, 0.9, 1.0)
                for amount in (0.25, 0.5, 0.75, 1.0)
            )
        return weights

    @staticmethod
    def _numeric_examples(candidates, rows, positive):
        groups, _, _, evidence = _hierarchy(candidates)
        gold = {group for group, is_positive in zip(groups, positive, strict=True) if is_positive}
        selected = [(row, group in gold) for row, group, keep in zip(rows, groups, evidence, strict=True) if keep]
        return [row for row, _ in selected], [label for _, label in selected]

    def _fold_lexical_scores(
        self, train: list[TrainingDialogue], held_out: list[TrainingDialogue],
    ) -> dict[str, list[list[float]]]:
        scores = super()._fold_lexical_scores(train, held_out)
        numeric = self._fit_lexical(train, prepare=self._numeric_examples)
        scores["lexical_amount_scores"] = lexical_dialogue_scores(
            numeric, self._dialogue_items(held_out), threads=self.lexical_threads,
        )
        return scores

    def _attach_experts(self, model: HierarchicalRubertPriceModel, dialogues: list[TrainingDialogue]) -> None:
        super()._attach_experts(model, dialogues)
        if model.decoding_weights.lexical_amount:
            model.lexical_amount_model = self._fit_lexical(dialogues, prepare=self._numeric_examples)

    def _fresh_model(self, encoder, threshold: float) -> HierarchicalRubertPriceModel:
        model = super()._fresh_model(encoder, threshold)
        model.network.config.negotiation_mention_pooling = True
        return model

    def _loss(self, model: HierarchicalRubertPriceModel, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        positive = batch.pop("positive")
        offers = batch.pop("offers")
        group_ids = batch.pop("group_ids")
        batch.pop("surface_ids")
        representative = batch.pop("amount_evidence")
        if not getattr(model.network.config, "negotiation_mention_pooling", False):
            representative = group_ids >= 0
        choices, amounts, offer_logits = model.network(**batch, return_offer_logits=True)
        amount_loss, spelling_loss = hierarchy_losses(choices, amounts, positive, group_ids, representative)
        return (
            amount_loss + spelling_loss
            + 0.5 * self._choice_loss(choices, positive)
            + _OFFER_LOSS_WEIGHT * _offer_loss(offer_logits, offers)
        )
