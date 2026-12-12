import re
from dataclasses import dataclass
from typing import Sequence

from src.core.candidates import group_mentions
from src.core.domain import Candidate, Dialogue


_CLAUSE_BREAK = re.compile(r"[.!?;\n]+|\\+n")
_RANGE = re.compile(r"\s*[-–—]\s*")
_GREETING = re.compile(r"^(?:(?:здравствуйте|привет|добрый (?:день|вечер)|доброе утро)[\s!,.]*)")
_PRICE_LEFT = re.compile(r"\bза\s*(?:все\s*)?$")
_OFFER_LEFT = re.compile(
    r"\b(?:бюджет|предлага(?:ю|ем)|могу\s+предложить|готов(?:а|ы)?\s+"
    r"(?:дать|платить|заплатить|предложить)|рассчитыва(?:ю|ем)\s+на|"
    r"уложиться\s+в|в\s+пределах|(?:не\s+)?больше|максимум|потолок|"
    r"на\s+руках|(?:есть|имеется)\s+(?:только|всего))\b[\s:,-]*(?:до\s+)?$"
)
_CONDITION_LEFT = re.compile(r"\b(?:если|можно|давайте|например|либо)\s*$")
_OFFER_RIGHT = re.compile(
    r"^(?:\s*[,–—-]?\s*(?:сегодня\s+|сразу\s+|наличными\s+|не\s+)?)"
    r"(?:отдадите|отда(?:шь|дите)|продадите|продашь|уступите|"
    r"рассмотр(?:ите|ишь|ю|им)|соглас(?:ны|итесь)|договоримся|"
    r"забер(?:у|ём|ем|ете)|куп(?:лю|им)|возьм(?:у|ём|ем)|заплач(?:у|ем)|"
    r"устроит|подойд[её]т|предлага(?:ю|ем)|могу\s+предложить|"
    r"смогу\s+(?:дать|заплатить)|дам|готов(?:а|ы)?\s+(?:дать|заплатить|забрать)|"
    r"край|максимум|наличкой|торг)\b"
)
_TRANSACTION = re.compile(
    r"\b(?:куплю|купим|заказал[аи]?\s+бы|заберу|забер[её]м|возьму|"
    r"возьм[её]м|договоримся|оформим|готов[аы]?|предложить|предлагаю|"
    r"беру|согласен|согласна|торг)\b"
)
_REJECTION = re.compile(
    r"^\W*(?:(?:это|для\s+меня|в\s+объявлении)\s+)?(?:не\s+(?:дам|плачу|заплачу|готов\w*|"
    r"возьму|куплю|заберу|закажу|буду\s+(?:брать|платить)|"
    r"потяну|смогу|подходит|устраивает|беру)|не\s+надо|дорого|слишком\s+много)\b"
)
_OTHER_PRICE = re.compile(
    r"\b(?:у\s+других|там\s+стоит|наш[её]л[аи]?\s+за|"
    r"уже\s+купил[аи]?\s+за|брал[аи]?\s+за|вы\s+указали|"
    r"в\s+объявлении|стоило|покупал[аи]?\s+за)\b"
)
_NON_MONEY_LEFT = re.compile(
    r"\b(?:размер|пробег|номер|артикул|диаметр|длина|ширина|высота|"
    r"толщина|вес|объ[её]м|возраст|модель|квартира\s+номер)\s*[:№]?\s*$"
)
_NON_MONEY_RIGHT = re.compile(
    r"^\s*(?:%|°|(?:лет|год(?:а|ов)?|дн(?:я|ей)|день|час(?:а|ов)?|"
    r"минут(?:а|ы)?|кг|км|мм|см|м[²2³3]?|мл|шт(?:ук[аи]?)?|"
    r"этаж(?:а|ей)?|литр(?:а|ов)?|комнат(?:а|ы)?|человек(?:а)?)\b)"
)
_BUDGET_QUESTION = re.compile(
    r"\b(?:какой\s+(?:у\s+вас\s+)?бюджет|на\s+какую\s+сумму|"
    r"сколько\s+(?:готов\w*|да[её]те|предлагаете|можете\s+(?:дать|предложить))|"
    r"предложите\s+цену|какую\s+цену\s+(?:предлагаете|хотите))\b"
)
_SELLER_PRICE_TALK = re.compile(r"\b(?:цена|сумма|торг|отдам|уступлю|продам|дорого)\b")
_TERMS = re.compile(
    r"^\s*(?:/\s*|(?:за|в)\s+)(?P<unit>мес(?:яц)?|час|сутки|день|"
    r"штук[уа]?|шт|м[²2]|квадрат|кг)\b"
)
_PLAIN_END = re.compile(r"^[\s.!?…)]*$")
_ESCAPED_NEWLINE = re.compile(r"\\+n")
_TERMS_ALIASES = {"месяц": "мес", "м²": "м2", "квадрат": "м2", "штука": "шт", "штуку": "шт"}


def _normalize_context(text: str) -> str:
    return text.lower().replace("ё", "е")


@dataclass(frozen=True)
class _ScoredOffer:
    candidate: Candidate
    score: int
    terms: str | None

    @property
    def comparison_group(self) -> tuple[str, str | None]:
        candidate = self.candidate
        currency = candidate.currency
        if currency is None:
            currency = "RUB" if candidate.amount >= 1_000 else "shorthand"
        return currency, self.terms


class RulesPriceModel:
    """Score buyer offers using local wording, amount format and dialogue turns."""

    def __init__(self, min_score: int = 3) -> None:
        self.min_score = min_score

    def predict(self, dialogue: Dialogue, candidates: Sequence[Candidate]) -> Candidate | None:
        offers = [
            offer for offer in self._score_candidates(dialogue, candidates)
            if offer.score >= self.min_score
        ]
        if not offers:
            return None

        anchor = max(offers, key=lambda offer: (offer.score, offer.candidate.message_index))
        comparable = (offer for offer in offers if offer.comparison_group == anchor.comparison_group)
        best = max(
            comparable,
            key=lambda offer: (offer.candidate.amount, offer.score, offer.candidate.message_index),
        )
        return best.candidate

    def _score_candidates(
        self, dialogue: Dialogue, candidates: Sequence[Candidate]
    ) -> list[_ScoredOffer]:
        by_message: dict[int, list[Candidate]] = {}
        for variants in group_mentions(candidates):
            representative = self._preferred_spelling(variants)
            by_message.setdefault(representative.message_index, []).append(representative)

        results = []
        for index, mentions in by_message.items():
            text = dialogue.messages[index].text
            for position, candidate in enumerate(mentions):
                previous = mentions[position - 1] if position else None
                following = mentions[position + 1] if position + 1 < len(mentions) else None
                results.append(self._score_offer(dialogue, text, candidate, previous, following))
        return results

    @staticmethod
    def _preferred_spelling(variants: Sequence[Candidate]) -> Candidate:
        return max(
            variants,
            key=lambda item: (len(item.text.rstrip(".")), not item.text.endswith(".")),
        )

    def _score_offer(
        self,
        dialogue: Dialogue,
        text: str,
        candidate: Candidate,
        previous: Candidate | None,
        following: Candidate | None,
    ) -> _ScoredOffer:
        left_start = previous.end if previous else 0
        right_end = following.start if following else len(text)
        left = text[left_start:candidate.start]
        right = text[candidate.end:right_end]
        if previous and _RANGE.fullmatch(left):
            left = text[:previous.start]
        if following and _RANGE.fullmatch(right):
            right = text[following.end:]
        left = _CLAUSE_BREAK.split(_normalize_context(left))[-1][-70:]
        right_clause = _CLAUSE_BREAK.split(_normalize_context(right), maxsplit=1)[0][:70]
        before = _normalize_context(text[:candidate.start])
        after = _normalize_context(text[candidate.end:])
        terms = _TERMS.match(after)
        if "/" in candidate.text:
            terms = _TERMS.match("/" + candidate.text.lower().rsplit("/", 1)[1])
        unit = terms["unit"] if terms else None
        unit = _TERMS_ALIASES.get(unit, unit) if unit is not None else None

        explicit = bool(candidate.multiplier or candidate.currency or candidate.text.isalpha())
        price_wording = bool(_OFFER_LEFT.search(left) or _OFFER_RIGHT.match(right_clause))
        transaction = bool(_TRANSACTION.search(left) or _TRANSACTION.search(right_clause))
        standalone = bool(
            not _GREETING.sub("", _ESCAPED_NEWLINE.sub(" ", before).strip()).strip()
            and _PLAIN_END.fullmatch(after)
        )
        context_score = self._previous_turn_score(dialogue, candidate.message_index, standalone)

        score = 2 if explicit else 0
        if _PRICE_LEFT.search(left) or price_wording:
            score += 4
        elif _CONDITION_LEFT.search(left) or transaction:
            score += 2
        if standalone:
            score += 2
        if right.lstrip().startswith("?") or "?" in right[:45]:
            score += 1
        if 100 <= candidate.number or candidate.multiplier:
            score += 1
        score += context_score

        not_money = _NON_MONEY_LEFT.search(left) or _NON_MONEY_RIGHT.match(right_clause)
        if not_money and not (explicit and candidate.currency):
            score -= 6
        if _REJECTION.match(right_clause) or _OTHER_PRICE.search(left):
            score -= 6
        if re.fullmatch(r"(?:19|20)[0-9]{2}", candidate.text) and not price_wording:
            if not _PRICE_LEFT.search(left) and not context_score:
                score -= 3

        return _ScoredOffer(candidate=candidate, score=score, terms=unit)

    @staticmethod
    def _previous_turn_score(dialogue: Dialogue, index: int, standalone: bool) -> int:
        if index == 0:
            return 0
        previous = dialogue.messages[index - 1]
        if not previous.is_seller:
            return 0
        if _BUDGET_QUESTION.search(previous.text.lower()):
            return 4
        if standalone and (
            _SELLER_PRICE_TALK.search(previous.text.lower()) or re.search(r"\d", previous.text)
        ):
            return 2
        return 0
