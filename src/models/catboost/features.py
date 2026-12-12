import re
from dataclasses import dataclass
from math import log1p
from typing import Sequence

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_selection import chi2

from src.core.candidates import group_mentions
from src.core.domain import Candidate, Dialogue, Message


_VERTICALS = ("Goods", "Realty", "Services", "Transport")
_CURRENCIES = ("RUB", "USD", "EUR")
_NUMBERS = re.compile(r"\d+")
_ESCAPED_NEWLINES = re.compile(r"\\+[nr]")
_REDACTIONS = re.compile(r"<[A-Z_]+(?:-#\d+)?>|\\+u[0-9a-f]{4}", re.IGNORECASE)
_UNIT = re.compile(
    r"^\s*(?:%|°|(?:лет|год\w*|дн(?:ей|я)|час\w*|минут\w*|"
    r"см|мм|км|кг|шт\w*|м[²2]?|этаж\w*|литр\w*)\b)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class FeatureRow:
    numeric: tuple[float, ...]
    contexts: tuple[str, ...]


def _normalize(text: str) -> str:
    text = _REDACTIONS.sub(" ", text)
    text = _ESCAPED_NEWLINES.sub(" ", text).lower().replace("ё", "е")
    return " ".join(_NUMBERS.sub("0", text).split())


def _neighbor(message: Message | None, *, previous: bool) -> str:
    if message is None:
        return "∅"
    text = message.text
    chunk = text[-100:] if previous else text[:100]
    return ("seller " if message.is_seller else "buyer ") + _normalize(chunk)


class CandidateFeatures:
    def build(self, dialogue: Dialogue, candidates: Sequence[Candidate]) -> list[FeatureRow]:
        if not candidates:
            return []

        mentions = list(group_mentions(candidates))
        representatives = [max(group, key=lambda item: len(item.text)) for group in mentions]
        amounts = sorted({item.amount for item in representatives})
        ranks = {amount: rank / max(1, len(amounts) - 1) for rank, amount in enumerate(amounts)}
        per_message: dict[int, int] = {}
        for item in representatives:
            per_message[item.message_index] = per_message.get(item.message_index, 0) + 1

        rows = {}
        messages = dialogue.messages
        vertical = tuple(dialogue.vertical == name for name in _VERTICALS)
        neighbors = {}
        for index in per_message:
            previous = messages[index - 1] if index else None
            following = messages[index + 1] if index + 1 < len(messages) else None
            neighbors[index] = (
                _neighbor(previous, previous=True),
                _neighbor(following, previous=False),
                bool(previous and previous.is_seller),
                bool(following and following.is_seller),
            )

        for mention_index, (group, representative) in enumerate(zip(mentions, representatives)):
            index = representative.message_index
            raw = messages[index].text
            left = _normalize(raw[max(0, representative.start - 54):representative.start])
            right = _normalize(raw[representative.end:representative.end + 54])
            previous_text, following_text, previous_seller, following_seller = neighbors[index]
            location = (
                len(messages), index, len(messages) - index - 1,
                len(mentions), mention_index, len(mentions) - mention_index - 1,
                per_message[index], len(amounts), ranks[representative.amount],
                previous_seller, following_seller,
            )

            for candidate in group:
                form = candidate.text
                width = len(raw)
                tail = raw[candidate.end:candidate.end + 32]
                numeric = (
                    log1p(float(min(candidate.number, 10**18))),
                    log1p(float(min(candidate.amount, 10**18))),
                    candidate.multiplier == 1_000, candidate.multiplier == 1_000_000,
                    *(candidate.currency == name for name in _CURRENCIES),
                    len(form), sum(char.isdecimal() for char in form), form.isdecimal(),
                    any(char.isalpha() for char in form), any(char.isspace() for char in form),
                    "." in form, "," in form, "/" in form, form.endswith("."),
                    candidate.start, width - candidate.end, candidate.start / max(1, width),
                    width, len(group), len(representative.text) - len(form),
                    bool(re.fullmatch(r"(?:19|20)[0-9]{2}", form)),
                    bool(_UNIT.match(tail)), tail.lstrip().startswith("?"),
                    "?" in raw, len(left), len(right),
                    *location, *vertical,
                )
                rows[candidate] = FeatureRow(
                    numeric=numeric,
                    contexts=(
                        f"^{left}$", f"^{right}$", f"^{left} ‹цена› {right}$",
                        f"^{previous_text}$", f"^{following_text}$", f"^{_normalize(form)}$",
                    ),
                )
        return [rows[candidate] for candidate in candidates]


class LexicalEncoder:
    """Keep a compact vocabulary of informative character n-grams per context."""

    def __init__(self, vocabularies: list[list[str]]) -> None:
        self.vocabularies = vocabularies
        self._vectorizers = [
            self._vectorizer(vocabulary=vocabulary)
            for vocabulary in vocabularies
        ]

    @staticmethod
    def _vectorizer(**options) -> CountVectorizer:
        return CountVectorizer(
            analyzer="char", ngram_range=(2, 5), lowercase=False,
            binary=True, dtype=np.float32, **options,
        )

    @classmethod
    def fit(cls, rows: Sequence[FeatureRow], labels: np.ndarray) -> "LexicalEncoder":
        vocabularies = []
        for column, limit in zip(zip(*(row.contexts for row in rows)), (120, 120, 120, 96, 96, 40)):
            vectorizer = cls._vectorizer(max_features=3_000)
            counts = vectorizer.fit_transform(column)
            relevance, _ = chi2(counts, labels)
            order = np.argsort(-relevance, kind="stable")[:limit]
            vocabulary = vectorizer.get_feature_names_out()[order].tolist()
            vocabularies.append(vocabulary)
        return cls(vocabularies)

    def transform(self, rows: Sequence[FeatureRow]) -> sparse.csr_matrix:
        numeric = sparse.csr_matrix(np.asarray([row.numeric for row in rows], dtype=np.float32))
        contexts = zip(*(row.contexts for row in rows))
        lexical = [
            vectorizer.transform(column)
            for vectorizer, column in zip(self._vectorizers, contexts)
        ]
        return sparse.hstack([numeric, *lexical], format="csr", dtype=np.float32)
