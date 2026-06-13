"""Text classifier: encoder + prototype learner.

Inference is one Hamming-distance comparison per class -- a single XOR
and popcount on an 8192-bit integer.
"""

from collections.abc import Callable

from core.learner import PrototypeLearner
from encoders.text import encode_ngram_profile


class TextClassifier:
    def __init__(self, encoder: Callable[[str], int] = encode_ngram_profile,
                 seed: str = "classifier"):
        self.encoder = encoder
        self.learner = PrototypeLearner(seed=seed)

    def fit(self, texts: list[str], labels: list[str], refine_passes: int = 2) -> int:
        encoded = [self.encoder(t) for t in texts]
        return self.learner.fit(encoded, labels, refine_passes=refine_passes)

    def predict(self, text: str) -> str | None:
        return self.learner.predict(self.encoder(text))

    def accuracy(self, texts: list[str], labels: list[str]) -> float:
        hits = sum(1 for t, y in zip(texts, labels) if self.predict(t) == y)
        return hits / len(texts) if texts else 0.0

    def model_size_bytes(self) -> int:
        return self.learner.model_size_bytes()
