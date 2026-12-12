import unittest
from importlib.util import find_spec
from unittest.mock import Mock

from src.core.candidates import CandidateExtractor
from src.core.domain import Dialogue, Message


@unittest.skipUnless(
    all(find_spec(name) for name in ("torch", "transformers")),
    "Требуются зависимости RuBERT",
)
class HierarchicalRubertTest(unittest.TestCase):
    def test_numeric_groups_keep_distinct_units_and_exact_writings(self):
        from src.models.rubert.hierarchical import _hierarchy

        texts = ["12к", "12 000 рублей", "$12 000", "12 000/мес", "12 000/месяц", "15к"]
        dialogue = Dialogue("007", "Goods", tuple(Message(text, False) for text in texts))
        items = CandidateExtractor().extract(dialogue)
        groups, surfaces, ranks, _ = _hierarchy(items)
        answers = {
            (item.message_index, item.text): (group, surface, rank)
            for item, group, surface, rank in zip(items, groups, surfaces, ranks, strict=True)
        }
        short = answers[0, "12к"]
        rubles = answers[1, "12 000 рублей"]
        dollars = answers[2, "$12 000"]
        per_month = answers[3, "12 000/мес"]
        self.assertEqual(short[0], rubles[0])
        self.assertEqual(short[0], answers[0, "12"][0])
        self.assertNotEqual(short[1], rubles[1])
        self.assertEqual(len({short[0], dollars[0], per_month[0]}), 3)
        self.assertEqual(per_month[0], answers[4, "12 000/месяц"][0])
        self.assertGreater(answers[5, "15к"][2], short[2])

    def test_hierarchical_loss_normalizes_counts_and_masks_padding(self):
        import torch

        from math import log

        from src.models.rubert.hierarchical import hierarchy_losses

        choices = torch.tensor([[0.0] * 4, [0.0, 0.0, -torch.inf, -torch.inf]], requires_grad=True)
        amounts = torch.zeros(2, 3, requires_grad=True)
        group_ids = torch.tensor([[0, 0, 1], [0, -1, -1]])
        targets = torch.tensor([[False, True, False, False], [True, False, False, False]])
        amount_loss, spelling_loss = hierarchy_losses(choices, amounts, targets, group_ids, group_ids >= 0)
        self.assertAlmostEqual(amount_loss.item(), (log(3) + log(2)) / 2, places=6)
        self.assertAlmostEqual(spelling_loss.item(), log(2), places=6)
        (amount_loss + spelling_loss).backward()
        self.assertTrue(torch.isfinite(choices.grad).all())
        self.assertTrue(torch.isfinite(amounts.grad).all())
        self.assertEqual(amounts.grad[1, 1:].tolist(), [0.0, 0.0])

    def test_surface_choice_marginalizes_repeated_text_only_in_winning_group(self):
        import torch

        from src.models.rubert.hierarchical import _surface_scores

        log_probabilities = torch.tensor([[0.4, 0.3, 0.3, 1.0]]).log()
        groups = torch.tensor([[0, 0, 0, 1]])
        surfaces = torch.tensor([[0, 1, 1, 2]])
        scores = _surface_scores(log_probabilities, surfaces)
        self.assertTrue(torch.allclose(scores.exp(), torch.tensor([[0.4, 0.6, 0.6, 1.0]])))
        self.assertEqual(scores.masked_fill(groups != 0, float("-inf")).argmax(dim=1).tolist(), [1])

    def test_decoding_uses_one_encoder_call_for_all_weights(self):
        import torch

        from src.models.rubert.max_aware import DecodingWeights
        from src.models.rubert.hierarchical import HierarchicalRubertPriceModel

        model = object.__new__(HierarchicalRubertPriceModel)
        model.device = torch.device("cpu")
        model.network = Mock(return_value=(torch.tensor([[0.0, 0.0, 0.0, 0.2]]), torch.tensor([[0.6, 0.6, 0.4]]), None))
        batch = {"group_ids": torch.tensor([[0, 0, 1]]), "surface_ids": torch.tensor([[0, 1, 2]])}
        weights = [DecodingWeights(), DecodingWeights(spelling=1.0), DecodingWeights(amount=0.0)]
        results = model._batch_choices(batch, weights)
        self.assertEqual([indices.item() for indices, _ in results], [0, 2, 2])
        model.network.assert_called_once()

    def test_numeric_pool_uses_one_representative_per_mention(self):
        import torch

        from src.models.rubert.hierarchical import _hierarchy, hierarchy_losses

        dialogue = Dialogue("007", "Goods", (
            Message("За 12к", False), Message("12 000 рублей", False), Message("15к", False),
        ))
        candidates = CandidateExtractor().extract(dialogue)
        groups, _, _, evidence = _hierarchy(candidates)
        self.assertEqual([item.text for item, keep in zip(candidates, evidence, strict=True) if keep],
                         ["12к", "12 000 рублей", "15к"])
        choices = torch.zeros(1, len(groups) + 1, requires_grad=True)
        amounts = torch.tensor([[0.0 if keep else 20.0 for keep in evidence]], requires_grad=True)
        positive = torch.tensor([[False, *(item.text == "12к" for item in candidates)]])
        losses = hierarchy_losses(choices, amounts, positive, torch.tensor([groups]), torch.tensor([evidence]))
        self.assertAlmostEqual(losses[0].item(), 1.098612, places=5)
        self.assertGreater(losses[1].item(), 0)
        sum(losses).backward()
        self.assertTrue(torch.isfinite(choices.grad).all())
        self.assertTrue(torch.isfinite(amounts.grad).all())
        self.assertTrue(all(grad == 0 for grad, keep in zip(amounts.grad[0].tolist(), evidence) if not keep))

    def test_lexical_scores_can_change_both_decisions_and_reproduce_lexical_only(self):
        import torch

        from src.models.rubert.max_aware import DecodingWeights
        from src.models.rubert.hierarchical import HierarchicalRubertPriceModel

        model = object.__new__(HierarchicalRubertPriceModel)
        model.device = torch.device("cpu")
        model.network = Mock(return_value=(torch.tensor([[0.0, 1.0, -0.5, 0.8, 0.0]]),
                                           torch.tensor([[1.0, 1.0, -1.0, -1.0]]), None))
        lexical = torch.tensor([[-2.0, -3.0, 0.25, 3.0]])
        batch = {
            "group_ids": torch.tensor([[0, 0, 1, 1]]),
            "surface_ids": torch.tensor([[0, 1, 2, 3]]),
            "lexical_scores": lexical,
        }
        weights = [DecodingWeights(), DecodingWeights(lexical=0.75), DecodingWeights(lexical=1.0)]
        results = model._batch_choices(batch, weights)
        self.assertEqual([indices.item() for indices, _ in results], [0, 3, 3])
        self.assertTrue(torch.allclose(results[-1][1], lexical.max(dim=1).values.sigmoid()))

    def test_numeric_lexical_head_selects_group_and_exact_head_selects_spelling(self):
        import torch

        from src.models.rubert.max_aware import DecodingWeights
        from src.models.rubert.hierarchical import HierarchicalRubertPriceModel

        model = object.__new__(HierarchicalRubertPriceModel)
        model.device = torch.device("cpu")
        model.network = Mock()
        batch = {
            "group_ids": torch.tensor([[0, 0, 1, 1]]),
            "surface_ids": torch.tensor([[0, 1, 2, 3]]),
            "amount_evidence": torch.tensor([[1, 0, 1, 0]]),
            "lexical_scores": torch.tensor([[2.0, 3.0, 0.25, 1.0]]),
            "lexical_amount_scores": torch.tensor([[-2.0, 30.0, 4.0, 0.0]]),
        }
        settings = [DecodingWeights(lexical=1.0), DecodingWeights(lexical=1.0, lexical_amount=0.5)]
        results = model._batch_choices(batch, settings)
        self.assertEqual([indices.item() for indices, _ in results], [1, 3])
        model.network.assert_not_called()
