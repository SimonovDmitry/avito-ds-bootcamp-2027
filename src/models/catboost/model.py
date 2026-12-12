import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Sequence

import numpy as np
from catboost import CatBoostClassifier

from src.core.domain import Candidate, Dialogue
from src.models.catboost.features import CandidateFeatures, FeatureRow, LexicalEncoder


_METADATA_KEY = "negotiation_price_features_v1"


class CatBoostPriceModel:
    def __init__(self, classifier: CatBoostClassifier, lexical: LexicalEncoder) -> None:
        self.classifier = classifier
        self.lexical = lexical
        self.features = CandidateFeatures()

    @classmethod
    def load(cls, path: Path) -> "CatBoostPriceModel":
        classifier = CatBoostClassifier().load_model(str(path))
        metadata = classifier.get_metadata()
        if _METADATA_KEY not in metadata:
            raise ValueError(f"{path}: модель CatBoost с неизвестной схемой признаков")
        lexical = LexicalEncoder(json.loads(metadata[_METADATA_KEY]))
        return cls(classifier, lexical)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
        try:
            self.classifier.save_model(str(temporary), format="cbm")
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    @staticmethod
    def metadata(lexical: LexicalEncoder) -> dict[str, str]:
        return {_METADATA_KEY: json.dumps(lexical.vocabularies, ensure_ascii=False)}

    def predict(self, dialogue: Dialogue, candidates: Sequence[Candidate]) -> Candidate | None:
        if not candidates:
            return None
        rows = self.features.build(dialogue, candidates)
        probabilities = self.classifier.predict_proba(
            self.lexical.transform(rows), thread_count=1,
        )[:, 1]
        best_index = int(probabilities.argmax())
        if probabilities[best_index] < self.classifier.get_probability_threshold():
            return None
        return candidates[best_index]

    def raw_scores(self, rows: Sequence[FeatureRow], *, threads: int = 1) -> np.ndarray:
        if not rows:
            return np.empty(0)
        return self.classifier.predict(
            self.lexical.transform(rows), prediction_type="RawFormulaVal", thread_count=threads,
        )
