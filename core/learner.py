"""The learning rule: consensus init + mistake-driven bit-flip correction.

Each class is represented by a single 8192-bit prototype (1 KB of state).
Learning happens in two bitwise steps:

1. Consensus init -- the prototype starts as the majority-bundle of the
   class's training examples. One pass, no epochs, no loss function.

2. Mistake-driven correction -- examples are replayed; whenever one is
   misclassified, the true class's prototype flips a random half of the
   bits where it disagrees with the example (pulling it closer), and the
   wrongly-predicted prototype flips a quarter of the bits where it agrees
   (pushing it away). Only disagreeing/agreeing bits ever move, so a
   correction can never destroy what the prototype already knows.

There is no gradient, no learning-rate float, no matrix anywhere.
"""

import random

from core.bitvec import DIM, MASK, bundle, density_mask, hamming


class PrototypeLearner:
    def __init__(self, seed: str = "learner"):
        self.protos: dict[str, int] = {}
        self._rng = random.Random(seed)

    def fit(self, encoded: list[int], labels: list[str], refine_passes: int = 2) -> int:
        """Train from encoded examples. Returns number of corrections made."""
        by_class: dict[str, list[int]] = {}
        for x, y in zip(encoded, labels):
            by_class.setdefault(y, []).append(x)
        for y, xs in by_class.items():
            self.protos[y] = bundle(xs)

        corrections = 0
        for _ in range(refine_passes):
            mistakes = 0
            for x, y in zip(encoded, labels):
                if self.observe(x, y):
                    mistakes += 1
            corrections += mistakes
            if mistakes == 0:
                break
        return corrections

    def observe(self, x: int, label: str) -> bool:
        """Online update from one example. Returns True if a correction fired."""
        if label not in self.protos:
            self.protos[label] = x
            return False
        pred = self.predict(x)
        if pred == label:
            return False
        # Pull the true prototype toward x on half the disagreeing bits.
        disagree = self.protos[label] ^ x
        self.protos[label] ^= disagree & density_mask(self._rng, 0.5)
        # Push the impostor away from x on a quarter of the agreeing bits.
        if pred is not None and pred in self.protos:
            agree = (self.protos[pred] ^ x) ^ MASK
            self.protos[pred] ^= agree & density_mask(self._rng, 0.25)
        return True

    def predict(self, x: int) -> str | None:
        best, best_d = None, DIM + 1
        for label, proto in self.protos.items():
            d = hamming(x, proto)
            if d < best_d:
                best, best_d = label, d
        return best

    def model_size_bytes(self) -> int:
        """Actual learned state: one DIM-bit prototype per class."""
        return len(self.protos) * (DIM // 8)
