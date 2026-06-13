#!/usr/bin/env python3
"""Self-contained test suite -- no pytest needed.

Run:  python3 tests/test_core.py
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core.bitvec import DIM, bind, bundle, hamming, random_hv, similarity
from core.learner import PrototypeLearner
from core.mathskill import try_math
from core.memory import AssociativeMemory
from encoders.text import encode_ngram_profile, encode_words

PASSED = 0
FAILED = []


def check(name: str, condition: bool, detail: str = "") -> None:
    global PASSED
    if condition:
        PASSED += 1
        print(f"  ok   {name}")
    else:
        FAILED.append(name)
        print(f"  FAIL {name}  {detail}")


print("bitvec")
a, b, c = random_hv("a"), random_hv("b"), random_hv("c")
check("deterministic vectors", random_hv("a") == a)
check("distinct symbols differ", a != b)
check("random pair ~50% hamming", abs(hamming(a, b) - DIM // 2) < DIM // 8,
      f"hamming={hamming(a, b)}")
check("bind self-inverse", bind(bind(a, b), b) == a)
check("similarity self = 1", similarity(a, a) == 1.0)
check("similarity random ~ 0", similarity(a, b) < 0.1, f"{similarity(a, b):.3f}")
m = bundle([a, b, c])
check("bundle resembles members", all(similarity(m, v) > 0.2 for v in (a, b, c)))
check("bundle of 3 beats outsider",
      similarity(m, a) > similarity(m, random_hv("z")) + 0.2)
e1 = bundle([a, b])
e2 = bundle([random_hv("p"), random_hv("q")])
check("unrelated even bundles unrelated", similarity(e1, e2) < 0.1,
      f"{similarity(e1, e2):.3f}")
check("even bundle deterministic", bundle([a, b]) == e1)

print("encoders")
check("encoding deterministic",
      encode_ngram_profile("hello world") == encode_ngram_profile("hello world"))
check("similar text similar vectors",
      similarity(encode_words("the capital of france"),
                 encode_words("what is the capital of france?")) > 0.6)
check("unrelated text unrelated vectors",
      similarity(encode_words("the capital of france"),
                 encode_words("gdp of liechtenstein")) < 0.12)

print("learner")
learner = PrototypeLearner()
xs = [encode_ngram_profile(t) for t in
      ["aaa aab aba abb", "aab aba baa aaa", "abb aaa aab bab",
       "zzz zzy zyz zyy", "zzy zyz yzz zzz", "zyy zzz zzy yzy"]]
ys = ["alpha", "alpha", "alpha", "zulu", "zulu", "zulu"]
learner.fit(xs, ys)
check("learns separable classes",
      learner.predict(encode_ngram_profile("aaa abb aba")) == "alpha"
      and learner.predict(encode_ngram_profile("zzz zyy zyz")) == "zulu")
check("model is tiny", learner.model_size_bytes() == 2 * DIM // 8,
      f"{learner.model_size_bytes()} bytes")

print("memory")
memory = AssociativeMemory()
memory.add("what is the capital of france", "Paris.")
memory.add("what is photosynthesis", "How plants make food from light.")
ans, conf, _ = memory.retrieve("capital of france?")
check("retrieves known fact", ans == "Paris.", f"got {ans!r} conf={conf:.2f}")
ans, conf, _ = memory.retrieve("what is the gdp of liechtenstein")
check("admits unknown", ans is None, f"got {ans!r} conf={conf:.2f}")

print("math skill")
check("computes arithmetic", try_math("what is 23 * 17 + 4") == "23 * 17 + 4 = 395",
      repr(try_math("what is 23 * 17 + 4")))
check("word operators", try_math("12 plus 30") == "12 + 30 = 42",
      repr(try_math("12 plus 30")))
check("ignores plain numbers", try_math("world war 2") is None)
check("ignores prose", try_math("why is the sky blue") is None)
check("survives divide by zero", try_math("1/0") is None)

print(f"\n{PASSED} passed, {len(FAILED)} failed" +
      (f": {FAILED}" if FAILED else ""))
sys.exit(1 if FAILED else 0)
