import re
from decimal import Decimal
from typing import Iterator, Sequence

from src.core.domain import Candidate, Dialogue


_SPACE = r"[ \t\u00a0\u202f]"
_NUMBER = rf"[0-9]+(?:(?:{_SPACE}+[0-9]{{3}})+|(?:[.,][0-9]{{3}}){{2,}}|[.,][0-9]+)?"
_MILLION = r"миллион(?:а|ов)?|мильон(?:а|ов)?|млн|мил|мл|лям(?:а|ов)?"
_THOUSAND = r"тысяч(?:а|и|у)?|тысч?|тыщ(?:а|и|у)?|тр|[кkт]"
_RUBLE = r"₽|рубл(?:ей|я|ь)|руб|рэ|[рp]"
_DOLLAR = r"\$|usd|доллар(?:а|ов)?"
_EURO = r"€|eur|евро"
_CURRENCY = rf"{_RUBLE}|{_DOLLAR}|{_EURO}"
_WORD_VALUES = {
    "миллион": 1_000_000, "мильон": 1_000_000, "лям": 1_000_000,
    "полмиллиона": 500_000, "тысяча": 1_000, "тысячу": 1_000,
    "тыщу": 1_000, "сотку": 100, "полтинник": 50, "десятку": 10,
}

_NUMBERS = re.compile(rf"(?<!\w){_NUMBER}(?![0-9])")
_WORDS = re.compile(rf"\b(?:{'|'.join(_WORD_VALUES)})\b", re.IGNORECASE)
_SCALE_SUFFIX = re.compile(
    rf"{_SPACE}*(?:(?P<million>{_MILLION})|(?P<thousand>{_THOUSAND}))"
    r"(?![^\W\d_])",
    re.IGNORECASE,
)
_CURRENCY_PREFIX = re.compile(rf"[₽$€]{_SPACE}*$")
_CURRENCY_SUFFIX = re.compile(
    rf"(?:\.{_SPACE}*|{_SPACE}*)(?P<currency>{_CURRENCY})(?![^\W\d_])",
    re.IGNORECASE,
)
_RATE = re.compile(
    rf"{_SPACE}*/{_SPACE}*(?:месяц|мес|час|сутки|день|шт|м[²2])(?![^\W\d_])",
    re.IGNORECASE,
)
_IGNORED = re.compile(
    r"<[A-Z_]+(?:-#[0-9]+)?>"
    r"|(?:https?://|www\.)\S+"
    r"|\\+(?:[uU][0-9A-Fa-f]{4}|[nr])"
    r"|(?<!\w)[0-9]{1,2}:[0-9]{2}(?::[0-9]{2})?(?!\w)"
    r"|(?<!\w)[0-9]{1,2}[./-][0-9]{1,2}[./-](?:[0-9]{4}|[0-9]{2})(?!\w)"
    r"|(?<!\w)(?:\+7|8)[ -]?\(?[0-9]{3}\)?[ -]?[0-9]{3}[- ][0-9]{2}[- ][0-9]{2}(?!\w)"
)
_ABBREVIATION = re.compile(r"(?:млн|мил|мл|тыс|руб|[ктрp])$", re.IGNORECASE)


def _currency(token: str) -> str:
    if re.fullmatch(_DOLLAR, token, re.IGNORECASE):
        return "USD"
    if re.fullmatch(_EURO, token, re.IGNORECASE):
        return "EUR"
    return "RUB"


def _number(raw: str, multiplier: int | None) -> Decimal:
    compact = re.sub(_SPACE, "", raw)
    if compact.count(".") + compact.count(",") > 1:
        return Decimal(re.sub(r"[.,]", "", compact))
    if not multiplier and re.fullmatch(r"[0-9]+[.,][0-9]{3}", compact):
        return Decimal(re.sub(r"[.,]", "", compact))
    return Decimal(compact.replace(",", "."))


def group_mentions(candidates: Sequence[Candidate]) -> Iterator[list[Candidate]]:
    """Group overlapping spellings of the same occurrence within a message."""
    group: list[Candidate] = []
    group_end = -1
    for candidate in sorted(candidates, key=lambda item: (item.message_index, item.start, item.end)):
        if group and (candidate.message_index != group[0].message_index or candidate.start >= group_end):
            yield group
            group = []
            group_end = -1
        group.append(candidate)
        group_end = max(group_end, candidate.end)
    if group:
        yield group


def monetary_unit(candidate: Candidate, mention: Candidate) -> tuple[str, str]:
    currency = candidate.currency or mention.currency or "RUB"
    period = mention.text.partition("/")[2].strip().casefold()
    return currency, {"мес": "месяц", "м²": "м2"}.get(period, period)


class CandidateExtractor:
    def extract(self, dialogue: Dialogue) -> list[Candidate]:
        candidates = []
        for index, message in enumerate(dialogue.messages):
            if not message.is_seller:
                candidates.extend(self._extract_message(index, message.text))
        return candidates

    def _extract_message(self, index: int, text: str) -> list[Candidate]:
        # A non-word separator preserves offsets without joining nearby digits.
        searchable = _IGNORED.sub(lambda match: "\0" * len(match[0]), text)
        candidates = []
        for match in _NUMBERS.finditer(searchable):
            candidates.extend(self._variants(index, text, match))
        for match in _WORDS.finditer(searchable):
            if not any(item.start <= match.start() < item.end for item in candidates):
                candidates.extend(self._variants(index, text, match, is_word=True))
        return sorted(candidates, key=lambda item: (item.start, item.end))

    def _variants(
        self, index: int, text: str, match: re.Match[str], *, is_word: bool = False
    ) -> list[Candidate]:
        start, end = match.span()
        scale = None if is_word else _SCALE_SUFFIX.match(text, end)
        multiplier = None
        if scale:
            multiplier = 1_000_000 if scale["million"] else 1_000
        number = (
            Decimal(_WORD_VALUES[match[0].lower()])
            if is_word
            else _number(match[0], multiplier)
        )

        spans: list[tuple[int, int, int | None, str | None]] = [(start, end, None, None)]
        if scale:
            end = scale.end()
            spans.append((start, end, multiplier, None))

        prefix = _CURRENCY_PREFIX.search(text[:start])
        if prefix:
            spans.append((prefix.start(), end, multiplier, _currency(prefix[0][0])))

        suffix = _CURRENCY_SUFFIX.match(text, end)
        if suffix and (scale or not suffix[0].startswith(".")):
            end = suffix.end()
            spans.append((start, end, multiplier, _currency(suffix["currency"])))

        rate = _RATE.match(text, end)
        if rate:
            span_start, _, factor, currency = spans[-1]
            spans.append((span_start, rate.end(), factor, currency))

        variants = []
        for span_start, span_end, factor, currency in spans:
            span = text[span_start:span_end]
            variants.append(Candidate(index, span_start, span_end, span, number, factor, currency))
            if text[span_end:span_end + 1] == "." and _ABBREVIATION.search(span):
                variants.append(
                    Candidate(index, span_start, span_end + 1, span + ".", number, factor, currency)
                )
        return variants
