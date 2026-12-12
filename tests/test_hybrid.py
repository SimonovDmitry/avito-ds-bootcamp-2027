import unittest
from importlib.util import find_spec

from src.core.data import Example
from src.core.domain import NONE, Dialogue, Message, TextSpan, unique_spans


class HybridTest(unittest.TestCase):
    def test_merge_keeps_same_spelling_at_different_positions(self):
        left, right = TextSpan(0, 0, 3, "800"), TextSpan(2, 4, 7, "800")
        self.assertEqual(unique_spans([left, right, left]), [left, right])

    @unittest.skipUnless(all(find_spec(name) for name in ("torch", "transformers")), "Требуются зависимости RuBERT")
    def test_long_max_aware_candidate_list_can_be_ranked_in_parts(self):
        from src.ensemble.hybrid import _rank_max_aware
        from src.models.rubert.joint import CandidateWindowError

        class ShortWindow:
            def rank_batch(self, batch, limit):
                if any(len(parts) > 1 for _, parts in batch):
                    raise CandidateWindowError()
                return [[(part, float(part.text) / 1000) for part in parts] for _, parts in batch]

        dialogue = Dialogue("1", "Goods", (Message("800 900", False),))
        spans = [TextSpan(0, 0, 3, "800"), TextSpan(0, 4, 7, "900")]
        self.assertEqual(_rank_max_aware(ShortWindow(), [(dialogue, spans)], 2), [[(spans[1], 0.9), (spans[0], 0.8)]])

    @unittest.skipUnless(all(find_spec(name) for name in ("torch", "transformers", "sklearn")), "Требуются зависимости RuBERT")
    def test_crossfit_makes_exact_choices_in_order(self):
        from src.ensemble.hybrid import HybridResult, _features
        from src.ensemble.stacking import crossfit_stack

        examples = []
        for index in range(20):
            target = "800" if index % 2 else NONE
            dialogue = Dialogue(str(index), "Goods", (Message("800", False),))
            candidate = TextSpan(0, 0, 3, "800")
            margin = 4.0 if target != NONE else -4.0
            ranked = [(candidate, 0.9 if target != NONE else 0.1)]
            features = _features("Goods", [candidate], [margin], ranked, ranked, (0.5, 0.5, 0.5))
            examples.append(HybridResult(Example(dialogue, target), [], [candidate], NONE, NONE, NONE, features))
        self.assertEqual(crossfit_stack(examples, 2), [item.example.target for item in examples])
