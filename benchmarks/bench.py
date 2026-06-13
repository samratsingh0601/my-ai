#!/usr/bin/env python3
"""Benchmark: hard numbers behind the resource claims.

Run:  python3 benchmarks/bench.py

Measures training time, inference latency/throughput, learned-model size,
and held-out accuracy for the language-identification task, plus
retrieval latency over the assistant's full knowledge base.
"""

import os
import sys
import time
import tracemalloc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core.classifier import TextClassifier
from core.memory import AssociativeMemory
from examples.language_demo import TEST, TRAIN


def bench_classifier() -> list[tuple[str, str]]:
    texts, labels = [], []
    for lang, sentences in TRAIN.items():
        texts.extend(sentences)
        labels.extend([lang] * len(sentences))

    tracemalloc.start()
    clf = TextClassifier()
    t0 = time.perf_counter()
    clf.fit(texts, labels)
    train_ms = (time.perf_counter() - t0) * 1000
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    test_texts = [t for t, _ in TEST]
    test_labels = [y for _, y in TEST]
    # warm encoder caches, then measure steady-state latency
    clf.accuracy(test_texts, test_labels)
    n_queries = 200
    t0 = time.perf_counter()
    for i in range(n_queries):
        clf.predict(test_texts[i % len(test_texts)])
    total = time.perf_counter() - t0
    acc = clf.accuracy(test_texts, test_labels)

    return [
        ("task", "language identification (4 classes)"),
        ("training sentences", str(len(texts))),
        ("training time", f"{train_ms:.0f} ms"),
        ("peak training memory", f"{peak / 1024:.0f} KB"),
        ("learned model size", f"{clf.model_size_bytes()} bytes"),
        ("inference latency", f"{total / n_queries * 1e6:.0f} us/query"),
        ("inference throughput", f"{n_queries / total:,.0f} queries/sec"),
        ("held-out accuracy", f"{acc * 100:.0f}%"),
    ]


def bench_memory() -> list[tuple[str, str]]:
    memory = AssociativeMemory()
    n = memory.load_base(os.path.join(ROOT, "knowledge", "base.txt"))
    queries = ["capital of france", "why is the sky blue",
               "who painted the mona lisa", "how many bones in the body"]
    memory.retrieve(queries[0])  # warm caches
    n_queries = 100
    t0 = time.perf_counter()
    for i in range(n_queries):
        memory.retrieve(queries[i % len(queries)])
    total = time.perf_counter() - t0
    return [
        ("facts in knowledge base", str(n)),
        ("retrieval latency", f"{total / n_queries * 1000:.1f} ms/query"),
        ("knowledge store size", f"{memory.size_bytes() / 1024:.0f} KB"),
    ]


def main() -> None:
    print("new_logic_ai benchmark -- pure Python, zero dependencies, CPU only\n")
    for title, rows in [("Classifier (core engine)", bench_classifier()),
                        ("Assistant knowledge memory", bench_memory())]:
        print(title)
        print("-" * 46)
        for key, value in rows:
            print(f"  {key:<26} {value}")
        print()
    print("Reference point: a small neural text classifier typically needs a")
    print("multi-MB framework, MBs of weights, and seconds-to-minutes of training.")


if __name__ == "__main__":
    main()
