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


if __name__ == "__main__":
    unittest.main()
