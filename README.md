# new_logic_ai

An experimental AI built **without neural networks** — no gradient descent, no
matrix multiplication, no GPU, no floating-point math in learning or inference,
and zero external dependencies (not even NumPy). The entire system runs on
three bitwise operations over 8192-bit binary integers.

Why: mainstream deep learning buys capability with enormous compute and power.
This project explores the opposite corner — how much intelligence you can get
from **kilobytes of state and microseconds of CPU**, using hyperdimensional
computing fused with a mistake-driven logic rule.

## Quick start

```bash
python3 tests/test_core.py          # verify everything works (no pytest needed)
python3 examples/language_demo.py   # watch it learn 4 languages in one pass
python3 benchmarks/bench.py         # speed / memory / accuracy numbers
python3 assistant.py                # chat with it
```

In the assistant:

```
you> what is the capital of france
ai > The capital of France is Paris.
you> what is 23 * 17 + 4
ai > 23 * 17 + 4 = 395
you> teach: what is the tallest building => The Burj Khalifa, 828 meters.
ai > Learned! Ask me: "what is the tallest building"
```

Taught facts persist in `knowledge/learned.json` across restarts. When the
assistant isn't confident, it says *"I don't know"* instead of guessing —
honesty is enforced by the confidence threshold in `core/memory.py`, not by a
prompt.

## The logic (how it actually works)

**Representation** (`core/bitvec.py`): every concept is an 8192-bit vector
stored as one Python big-int. Two random vectors disagree on ~50% of bits, so
"unrelated" is the statistical default and similarity is meaningful signal.
Only three operations exist:

| operation | meaning | implementation |
|---|---|---|
| `bind(a, b)` | associate two concepts | `a ^ b` (XOR) |
| `bundle(vs)` | merge concepts into one memory | per-bit majority vote, computed with bit-sliced ripple-carry counters |
| `similarity(a, b)` | how alike two concepts are | normalized Hamming distance (XOR + popcount) |

Even-sized bundles are tie-broken by a pad derived from the inputs themselves
(a rotation of their XOR) — a design choice that keeps unrelated bundles
statistically unrelated.

**Encoding** (`encoders/text.py`): a word or character trigram maps to a fixed
pseudo-random vector derived from its hash — the "embedding table" is computed
on the fly and costs zero bytes. Text = the bundle of its parts. No training
is ever needed to encode.

**Learning** (`core/learner.py`): each class is one 8192-bit prototype (1 KB).
1. *Consensus init* — the prototype starts as the majority-bundle of its
   training examples. Single pass, no epochs.
2. *Mistake-driven correction* — misclassified examples flip a random half of
   the bits where the true prototype disagrees with them (pull), and a quarter
   of the bits where the impostor prototype agrees (push). Only
   disagreeing/agreeing bits ever move, so corrections can't erase knowledge.

There is no loss function, no learning-rate float, no backprop.

**Inference** (`core/classifier.py`): one XOR + popcount per class.

**Knowledge memory** (`core/memory.py`): facts are (question → answer) pairs
keyed by word-level hypervectors (stopwords dropped). Retrieval = nearest key
by similarity, with a confidence score; below threshold the assistant asks to
be taught. ~140 seed facts live in `knowledge/base.txt` (plain text, one
`question | answer` per line — edit it freely).

**Built-in reasoning** (`core/mathskill.py`): arithmetic in a question is
parsed through a strict AST whitelist and computed exactly.

## Resource profile

- Learned model for the 4-language classifier: **4 KB** (one 1 KB prototype per language)
- Training: one pass + a couple of correction passes, milliseconds on a laptop CPU
- Inference: a few XOR/popcounts — microseconds per query
- Dependencies: **none** — Python 3.10+ standard library only

Run `benchmarks/bench.py` for measured numbers on your machine.

## Honest limitations (v1)

- It retrieves and matches; it does not *understand*. "What is the population
  of France?" will match the capital-of-France fact (shared word "france") and
  answer wrongly with confidence. Word-level matching has no semantics yet.
- It cannot compose answers to questions it was never taught, beyond arithmetic.
- Classification accuracy will trail a tuned neural network on hard tasks;
  the trade is a ~million-fold reduction in resources.

## Roadmap ideas

- Position-aware binding (`bind` word vectors with role vectors) so word order
  matters — distinguishes "population of france" from "capital of france".
- Multi-prototype classes (k prototypes per class) for non-linear boundaries.
- A C version of `bitvec.py` for another ~50x speedup on the same logic.
- Sequence prediction by binding n-gram contexts to next-token vectors.
