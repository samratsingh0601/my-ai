"""Associative hypervector memory: the assistant's knowledge store.

Each fact is a (question -> answer) pair. The question is encoded as a
hypervector key; retrieval encodes the incoming query and returns the
answer whose key is most similar, plus a confidence score. Below the
confidence threshold the assistant says "I don't know" instead of
guessing -- honesty is a feature of the logic, not a prompt trick.

Facts taught at runtime persist to knowledge/learned.json.
"""

import json
import os

from core.bitvec import similarity
from encoders.text import encode_words

CONFIDENCE_THRESHOLD = 0.16


class Fact:
    __slots__ = ("question", "answer", "key")

    def __init__(self, question: str, answer: str):
        self.question = question
        self.answer = answer
        self.key = encode_words(question)


class AssociativeMemory:
    def __init__(self, learned_path: str | None = None):
        self.facts: list[Fact] = []
        self.learned_path = learned_path

    def add(self, question: str, answer: str) -> None:
        self.facts.append(Fact(question, answer))

    def load_base(self, path: str) -> int:
        """Load 'question | answer' lines from a seed knowledge file."""
        count = 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "|" not in line:
                    continue
                q, _, a = line.partition("|")
                self.add(q.strip(), a.strip())
                count += 1
        return count

    def load_learned(self) -> int:
        if not self.learned_path or not os.path.exists(self.learned_path):
            return 0
        with open(self.learned_path, encoding="utf-8") as f:
            items = json.load(f)
        for item in items:
            self.add(item["q"], item["a"])
        return len(items)

    def teach(self, question: str, answer: str) -> None:
        """Add a fact and persist it across restarts."""
        self.add(question, answer)
        if not self.learned_path:
            return
        items = []
        if os.path.exists(self.learned_path):
            with open(self.learned_path, encoding="utf-8") as f:
                items = json.load(f)
        items.append({"q": question, "a": answer})
        os.makedirs(os.path.dirname(self.learned_path), exist_ok=True)
        with open(self.learned_path, "w", encoding="utf-8") as f:
            json.dump(items, f, indent=2)

    def retrieve(self, query: str) -> tuple[str | None, float, str | None]:
        """Return (answer, confidence, matched_question) for the best fact."""
        key = encode_words(query)
        if key == 0 or not self.facts:
            return None, 0.0, None
        best, best_sim = None, 0.0
        for fact in self.facts:
            s = similarity(key, fact.key)
            if s > best_sim:
                best, best_sim = fact, s
        if best is None or best_sim < CONFIDENCE_THRESHOLD:
            return None, best_sim, None
        return best.answer, best_sim, best.question

    def size_bytes(self) -> int:
        return sum(len(f.question) + len(f.answer) + 1024 for f in self.facts)
