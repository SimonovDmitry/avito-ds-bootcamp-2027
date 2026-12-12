import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from src.core.candidates import CandidateExtractor
from src.core.domain import NONE, Dialogue, Message, TextSpan


@unittest.skipUnless(
    all(find_spec(name) for name in ("torch", "transformers", "sklearn")),
    "Требуются зависимости RuBERT",
)
class SpanRubertTest(unittest.TestCase):
    def setUp(self):
        from transformers import AutoTokenizer

        from src.models.rubert.candidate import MARKERS
        from src.models.rubert.span import OTHER_VERTICAL, VERTICAL_MARKERS, SpanEncoder

        with TemporaryDirectory() as work:
            path = Path(work)
            (path / "config.json").write_text('{"model_type":"bert"}', encoding="utf-8")
            (path / "vocab.txt").write_text(
                "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nшум\nпять\nтысяч\n800\n",
                encoding="utf-8",
            )
            tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        tokenizer.add_special_tokens({"additional_special_tokens": [*MARKERS, *VERTICAL_MARKERS.values(), OTHER_VERTICAL]})
        self.encoder = SpanEncoder(tokenizer, max_length=32)

    def test_exact_buyer_span_survives_window_boundary_without_regex_candidate(self):
        from src.models.rubert.span import gold_spans

        target = "пять\u00a0тысяч"
        dialogue = Dialogue("007", "Services", (
            Message("800", True), Message("шум " * 24 + target + " шум" * 45, False),
        ))
        candidates = CandidateExtractor().extract(dialogue)
        self.assertNotIn(target, [candidate.text for candidate in candidates])
        rows = self.encoder.encode(dialogue, candidates)
        self.assertGreater(len(rows), 1)
        self.assertTrue(all(len(row["input_ids"]) <= 32 for row in rows))
        matches = [(row, start, offset) for row in rows for start, offset in gold_spans(dialogue, row, target)]
        self.assertEqual(len(matches), 1)
        row, start, offset = matches[0]
        self.assertIsNot(row, rows[0])
        self.assertEqual(dialogue.messages[1].text[row["starts"][start]:row["ends"][start + offset]], target)
        self.assertFalse(any(gold_spans(dialogue, row, "800") for row in rows))

    def test_intent_and_span_loss_handle_batch_with_unreachable_and_empty_dialogues(self):
        import torch
        from transformers import BertConfig

        from src.models.rubert.span import SpanBert, SpanRubertPriceModel, gold_spans, span_mask
        from src.training.rubert.span import SpanRubertTrainer

        dialogues = [
            Dialogue("1", "Services", (Message("пять тысяч", False),)),
            Dialogue("2", "Goods", (Message("800", True),)),
            Dialogue("3", "Realty", ()),
            Dialogue("4", "Transport", (Message("800", False),)),
            Dialogue("5", "Transport", (Message("шум 800", False),)),
        ]
        extractor = CandidateExtractor()
        prepared = []
        for dialogue, target in zip(dialogues, ("пять тысяч", "800", NONE, "800", NONE), strict=True):
            rows = self.encoder.encode(dialogue, extractor.extract(dialogue))
            for row in rows:
                gold = gold_spans(dialogue, row, target)
                row["gold_starts"] = [start for start, _ in gold]
                row["gold_offsets"] = [width for _, width in gold]
            prepared.append(rows)

        config = BertConfig(vocab_size=len(self.encoder.tokenizer), hidden_size=8, num_hidden_layers=1,
                            num_attention_heads=2, intermediate_size=16)
        network = SpanBert(config)
        model = SpanRubertPriceModel(network, self.encoder, 0.1, torch.device("cpu"), batch_size=5)
        batch = self.encoder.collate(prepared)
        batch["present"] = torch.tensor([True, True, False, True, False])
        batch["weights"] = torch.ones(5)
        batch["gold"] = span_mask([row for rows in prepared for row in rows], "gold", batch["input_ids"].size(1))
        loss = SpanRubertTrainer._loss(model, batch)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        for head in (network.intent_head, network.start_head, network.end_head, network.candidate_head, network.candidate_none_head):
            self.assertTrue(torch.isfinite(head.weight.grad).all())
            self.assertGreater(head.weight.grad.abs().sum().item(), 0)
        scores = model.score_prepared(list(zip(dialogues, prepared, strict=True)))
        self.assertIsNotNone(scores[0][0])
        self.assertEqual(scores[1:3], [(None, 0.0), (None, 0.0)])

    def test_candidate_probabilities_merge_by_exact_text_and_fall_back_to_spans(self):
        from src.models.rubert.span import SpanScores

        digits = TextSpan(1, 0, 3, "800")
        words = TextSpan(1, 4, 14, "пять тысяч")
        learned = SpanScores({words.text: (words, 0.8)}, {}, 0.2, 1.0)
        self.assertEqual(learned.choose(1.0), (words, 0.8))
        both = SpanScores(
            {words.text: (words, 0.5), digits.text: (digits, 0.3)}, {digits.text: (digits, 0.6)}, 0.2, 0.4,
        )
        span, score = both.choose(0.5)
        self.assertEqual(span, digits)
        self.assertAlmostEqual(score, 0.6)
