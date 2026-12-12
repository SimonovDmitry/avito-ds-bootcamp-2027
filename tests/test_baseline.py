import unittest
from decimal import Decimal

from src.core.candidates import CandidateExtractor
from src.core.domain import Dialogue, Message
from src.evaluation.metrics import Metrics
from src.models.rules import RulesPriceModel


class CandidateExtractorTest(unittest.TestCase):
    def test_exact_spans_include_ruble_abbreviations_and_non_breaking_spaces(self):
        buyer = r"<PERSON_NAME-#1>\nЗа 12тр или 13 500" + "\u00a0₽?"
        dialogue = Dialogue("1", "Goods", (Message(buyer, False), Message("15 000", True)))

        candidates = CandidateExtractor().extract(dialogue)

        self.assertEqual(
            {item.text for item in candidates},
            {"12", "12тр", "13 500", "13 500\u00a0₽"},
        )
        for candidate in candidates:
            self.assertEqual(candidate.message_index, 0)
            self.assertEqual(candidate.text, buyer[candidate.start:candidate.end])
        self.assertEqual(
            next(item.amount for item in candidates if item.text == "12тр"), Decimal("12000")
        )


class RulesPriceModelTest(unittest.TestCase):
    def price(self, *messages: tuple[bool, str]) -> str | None:
        dialogue = Dialogue("1", "Goods", tuple(Message(text, seller) for seller, text in messages))
        candidates = CandidateExtractor().extract(dialogue)
        prediction = RulesPriceModel().predict(dialogue, candidates)
        return prediction.text if prediction else None

    def test_chooses_largest_comparable_offer_in_buyer_messages(self):
        self.assertEqual(
            self.price(
                (False, "За 12к отдадите?"),
                (True, "Только 15 000"),
                (False, "13 000\u00a0₽ могу предложить."),
            ),
            "13 000\u00a0₽",
        )

    def test_ignores_amount_the_buyer_rejects(self):
        self.assertEqual(self.price((False, "Готов дать 10к. 15к не заплачу.")), "10к")

    def test_ignores_seller_price_and_buyer_quantities_or_dates(self):
        self.assertIsNone(self.price(
            (False, "Нужны 300 штук к 16:00 08.08.26, сделаете за 10 дней?"),
            (True, "За 15 000 сделаем"),
        ))

    def test_recognizes_range_upper_bound(self):
        self.assertEqual(self.price((False, "За 300-350 отдадите?")), "350")

    def test_uses_sellers_budget_question_to_interpret_short_reply(self):
        self.assertEqual(self.price((True, "Какой у вас бюджет?"), (False, "500")), "500")


class MetricsTest(unittest.TestCase):
    def test_wrong_spelling_adds_false_positive_and_false_negative_for_price(self):
        metrics = Metrics()
        for target, prediction in [("3к", "3к"), ("1 000", "1000"), ("NONE", "NONE")]:
            metrics.add(target, prediction, target != "NONE")
        self.assertEqual(metrics.price_f1, 0.5)
        self.assertEqual(metrics.none_f1, 1.0)
        self.assertEqual(metrics.macro_f1, 0.75)
