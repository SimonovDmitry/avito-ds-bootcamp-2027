import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.core.candidates import CandidateExtractor
from src.core.domain import NONE, Dialogue, Message


@unittest.skipUnless(
    all(find_spec(name) for name in ("torch", "transformers")),
    "Требуются зависимости RuBERT",
)
class RubertEncodingTest(unittest.TestCase):
    def setUp(self):
        from transformers import AutoTokenizer

        from src.models.rubert.candidate import MARKERS

        with TemporaryDirectory() as work:
            path = Path(work)
            (path / "config.json").write_text('{"model_type":"bert"}', encoding="utf-8")
            (path / "vocab.txt").write_text(
                "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nцена\n500\n12к\n12\nк\nуступлю\n",
                encoding="utf-8",
            )
            self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.tokenizer.add_special_tokens({"additional_special_tokens": list(MARKERS)})

    def test_long_turn_keeps_price_and_speaker_markers(self):
        from src.models.rubert.candidate import CandidateEncoder

        tokenizer = self.tokenizer
        encoder = CandidateEncoder(tokenizer, max_length=32)
        dialogue = Dialogue("007", "Goods", (
            Message("цена " * 100, True),
            Message("цена " * 100 + "500 " + "цена " * 100, False),
            Message("цена " * 100, True),
        ))
        candidates = CandidateExtractor().extract(dialogue)
        [row] = encoder.encode(dialogue, candidates)
        input_ids = row["input_ids"]
        token_types = row["token_type_ids"]
        price_index = input_ids.index(tokenizer.convert_tokens_to_ids("[PRICE]"))
        self.assertLessEqual(len(input_ids), 32)
        self.assertEqual(len(input_ids), len(token_types))
        self.assertEqual(tokenizer.convert_ids_to_tokens(input_ids[price_index:price_index + 3]),
                         ["[PRICE]", "500", "[/PRICE]"])
        self.assertEqual(token_types[price_index], 0)
        context = tokenizer.convert_ids_to_tokens([
            token for token, segment in zip(input_ids, token_types) if segment == 1
        ])
        self.assertEqual(context[:2], ["[PREV]", "[SELLER]"])
        self.assertIn("[NEXT]", context)

    def test_joint_window_preserves_distinct_spans_and_nearby_roles(self):
        from src.models.rubert.joint import DialogueEncoder

        dialogue = Dialogue("007", "Goods", (
            *(Message("цена", True) for _ in range(40)),
            Message("уступлю", True),
            Message("12к или 500", False),
        ))
        candidates = CandidateExtractor().extract(dialogue)
        [row] = DialogueEncoder(self.tokenizer, max_length=32).encode(dialogue, candidates)
        tokens = self.tokenizer.convert_ids_to_tokens(row["input_ids"])
        self.assertLessEqual(len(tokens), 32)
        self.assertEqual(tokens[-8:-5], ["[SELLER]", "уступлю", "[BUYER]"])
        spans = [
            tokens[start:end + 1]
            for start, end in zip(row["candidate_starts"], row["candidate_ends"], strict=True)
        ]
        self.assertEqual(list(zip([item.text for item in candidates], spans)), [
            ("12", ["12"]), ("12к", ["12", "к"]), ("500", ["500"]),
        ])

    def test_joint_model_scores_all_candidates_and_none_in_one_pass(self):
        import torch
        from transformers import BertConfig

        from src.models.rubert.joint import DialogueEncoder, JointBert, JointRubertPriceModel

        network = JointBert(BertConfig(
            vocab_size=len(self.tokenizer), hidden_size=8, num_hidden_layers=1,
            num_attention_heads=2, intermediate_size=16,
        ))
        with torch.no_grad():
            network.span_head.weight.zero_()
            network.span_head.bias.fill_(1)
            network.none_head.weight.zero_()
            network.none_head.bias.zero_()
        encoder = DialogueEncoder(self.tokenizer, max_length=32)
        model = JointRubertPriceModel(network, encoder, 0.5, torch.device("cpu"), batch_size=2)
        extractor = CandidateExtractor()
        first = Dialogue("007", "Goods", (Message("12к", False),))
        empty = Dialogue("008", "Goods", (Message("цена", False),))
        last = Dialogue("009", "Goods", (Message("500", False),))
        first_choices, last_choices = extractor.extract(first), extractor.extract(last)
        batch = [(first, first_choices), (empty, []), (last, last_choices)]

        with patch.object(network.bert, "forward", wraps=network.bert.forward) as forward:
            self.assertEqual(model.predict_batch(batch), [first_choices[0], None, last_choices[0]])
            forward.assert_called_once()
            self.assertEqual(forward.call_args.kwargs["input_ids"].shape[0], 2)

        rows = encoder.encode(first, first_choices) + encoder.encode(last, last_choices)
        with torch.no_grad():
            network.none_head.bias.fill_(2)
            logits = network(**encoder.collate(rows))
        self.assertEqual(logits.argmax(dim=1).tolist(), [0, 0])
        self.assertTrue(torch.isneginf(logits[1, 2]))
        self.assertEqual(model.predict_batch(batch), [None, None, None])

    @unittest.skipUnless(find_spec("sklearn"), "Требуются зависимости обучения Max-Aware")
    def test_max_aware_heads_share_one_bert_pass(self):
        import torch
        from transformers import BertConfig

        from src.models.rubert.max_aware import MaximumAwareBert, MaximumAwareRubertPriceModel
        from src.models.rubert.joint import DialogueEncoder
        from src.training.rubert.candidate import TrainingDialogue
        from src.training.rubert.max_aware import MaximumAwareRubertTrainer

        dialogue = Dialogue("007", "Goods", (Message("500 или 12к", False),))
        other = Dialogue("008", "Goods", (Message("цена 500", False),))
        extractor = CandidateExtractor()
        candidates, other_candidates = extractor.extract(dialogue), extractor.extract(other)
        encoder = DialogueEncoder(self.tokenizer, max_length=32)
        rows = encoder.encode(dialogue, candidates)
        other_rows = encoder.encode(other, other_candidates)
        network = MaximumAwareBert(BertConfig(
            vocab_size=len(self.tokenizer), hidden_size=8, num_hidden_layers=1,
            num_attention_heads=2, intermediate_size=16,
        ))
        model = MaximumAwareRubertPriceModel(network, encoder, 0.5, torch.device("cpu"), batch_size=2)
        trainer = MaximumAwareRubertTrainer(device="cpu")
        labels = trainer._labels(TrainingDialogue("007", "Goods:False", "500", candidates, rows, True))
        other_labels = trainer._labels(TrainingDialogue("008", "Goods:True", NONE, other_candidates, other_rows, False))
        targets = trainer._collate_labels((labels, other_labels), len(candidates))
        self.assertEqual(targets["offers"].tolist(), [[1, -1, 0], [0, -1, -1]])

        with patch.object(network.bert, "forward", wraps=network.bert.forward) as forward:
            batch = {**encoder.collate(rows + other_rows), **targets}
            trainer._loss(model, batch).backward()
            forward.assert_called_once()
        self.assertTrue(network.offer_head.weight.grad.abs().sum().item() > 0)
        with patch.object(network.offer_head, "forward", wraps=network.offer_head.forward) as forward:
            self.assertEqual(len(model.score_choices(rows)), 1)
            forward.assert_not_called()


@unittest.skipUnless(
    all(find_spec(name) for name in ("torch", "transformers", "sklearn")),
    "Требуются зависимости обучения Max-Aware",
)
class MaximumAwareRubertTrainingTest(unittest.TestCase):
    def test_offer_labels_respect_maximum_and_comparability(self):
        from src.training.rubert.max_aware import _offer_labels

        dialogue = Dialogue("007", "Goods", (
            Message("За 8к, потом 12к. Видел 15 тыс., 12 000, $20 000 и 14 000 руб/мес.", False),
        ))
        candidates = CandidateExtractor().extract(dialogue)
        labels = dict(zip([item.text for item in candidates], _offer_labels(candidates, "12к"), strict=True))

        self.assertEqual({text for text, label in labels.items() if label == 1}, {"12к"})
        self.assertEqual({text for text, label in labels.items() if label == 0}, {"15 тыс", "15 тыс."})
        for text in ("8к", "12", "12 000", "20 000", "$20 000", "14 000 руб/мес"):
            self.assertEqual(labels[text], -1, text)
        self.assertEqual(_offer_labels(candidates, NONE), [0] * len(candidates))
        self.assertEqual(_offer_labels(candidates, "нет фрагмента"), [-1] * len(candidates))
        clipped = _offer_labels(candidates, "12")
        self.assertEqual({item.text for item, label in zip(candidates, clipped) if label == 1}, {"12"})
        self.assertNotIn(0, clipped)

    def test_offer_loss_excludes_unknown_and_padding(self):
        import torch

        from src.training.rubert.max_aware import _offer_loss

        logits = torch.tensor([[0.0, 3.0, -3.0, 0.0]], requires_grad=True)
        labels = torch.tensor([[1, -1, -1, 0]])
        loss = _offer_loss(logits, labels)
        self.assertAlmostEqual(loss.item(), 0.693147, places=6)
        loss.backward()
        self.assertEqual(logits.grad.tolist(), [[-0.25, 0.0, 0.0, 0.25]])
        self.assertEqual(_offer_loss(logits, torch.full_like(labels, -1)).item(), 0.0)

    def test_offer_loss_weights_dialogues_and_known_classes_evenly(self):
        import torch

        from src.training.rubert.max_aware import _offer_loss

        logits = torch.zeros(2, 4, requires_grad=True)
        labels = torch.tensor([[1, 0, 0, 0], [0, -1, -1, -1]])
        _offer_loss(logits, labels).backward()
        expected = torch.tensor([[-0.125, 1 / 24, 1 / 24, 1 / 24], [0.25, 0, 0, 0]])
        self.assertTrue(torch.allclose(logits.grad, expected))

    def test_spelling_votes_can_change_choice_and_exclude_padding(self):
        import torch

        from src.models.rubert.max_aware import _merge_spellings

        scores = torch.tensor([[-0.5, -0.5, 0.0, -torch.inf]])
        combined = _merge_spellings(scores, torch.tensor([[0, 0, 1, -1]]), 1.0)
        self.assertEqual(combined.argmax(dim=1).tolist(), [0])
        self.assertTrue(torch.isneginf(combined[0, 3]))
