from dataclasses import dataclass
from decimal import Decimal
from typing import Protocol, Sequence, runtime_checkable


NONE = "NONE"


@dataclass(frozen=True)
class Message:
    text: str
    is_seller: bool


@dataclass(frozen=True)
class Dialogue:
    chat_id: str
    vertical: str
    messages: tuple[Message, ...]


@dataclass(frozen=True)
class TextSpan:
    message_index: int
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class Candidate(TextSpan):
    number: Decimal
    multiplier: int | None = None
    currency: str | None = None

    @property
    def amount(self) -> Decimal:
        return self.number * (self.multiplier or 1)


def unique_spans(items: Sequence[TextSpan]) -> list[TextSpan]:
    unique = {}
    for part in items:
        unique.setdefault((part.message_index, part.start, part.end), part)
    return list(unique.values())


class PriceModel(Protocol):
    def predict(
        self, dialogue: Dialogue, candidates: Sequence[Candidate]
    ) -> TextSpan | None:
        """Return an exact span from a buyer message, or None."""
        ...


@runtime_checkable
class BatchPriceModel(PriceModel, Protocol):
    def predict_batch(
        self, batch: Sequence[tuple[Dialogue, Sequence[Candidate]]]
    ) -> Sequence[TextSpan | None]:
        """Return one decision per dialogue in input order."""
        ...
