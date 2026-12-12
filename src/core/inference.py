import logging
import time
from itertools import islice
from pathlib import Path
from typing import Iterator

from src.core.candidates import CandidateExtractor
from src.core.data import Example, read_examples
from src.core.domain import NONE, BatchPriceModel, Candidate, PriceModel, TextSpan


logger = logging.getLogger(__name__)


class Inference:
    def __init__(self, model: PriceModel, extractor: CandidateExtractor) -> None:
        self.model = model
        self.extractor = extractor

    def run(
        self, path: Path, *, require_target: bool = False
    ) -> Iterator[tuple[Example, str, list[Candidate]]]:
        started = time.perf_counter()
        count = prices = total_candidates = 0
        logger.info("Чтение %s", path)
        examples = read_examples(path, require_target=require_target)
        for example, candidates, choice in self._predict(examples):
            count += 1
            prices += choice is not None
            total_candidates += len(candidates)
            if count % 1_000 == 0:
                logger.info("Обработано диалогов: %d", count)
            yield example, choice.text if choice is not None else NONE, candidates
        logger.info(
            "Обработано %d диалогов за %.2f с. Цена: %d, NONE: %d",
            count, time.perf_counter() - started, prices, count - prices,
        )
        logger.debug("Количество вариантов написания среди всех кандидатов: %d", total_candidates)

    def _predict(
        self, examples: Iterator[Example],
    ) -> Iterator[tuple[Example, list[Candidate], TextSpan | None]]:
        prepared = ((example, self.extractor.extract(example.dialogue)) for example in examples)
        if isinstance(self.model, BatchPriceModel):
            while batch := list(islice(prepared, 64)):
                choices = self.model.predict_batch(
                    [(example.dialogue, candidates) for example, candidates in batch]
                )
                for (example, candidates), choice in zip(batch, choices, strict=True):
                    yield example, candidates, choice
        else:
            for example, candidates in prepared:
                yield example, candidates, self.model.predict(example.dialogue, candidates)
