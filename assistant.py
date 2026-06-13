#!/usr/bin/env python3
"""new_logic_ai interactive assistant.

Run:  python3 assistant.py

Answers come from an associative hypervector memory (see core/memory.py)
plus a built-in arithmetic skill. When confidence is too low it says so
and asks to be taught:

    teach: what is the tallest building => The Burj Khalifa, 828 meters.

Taught facts persist to knowledge/learned.json.
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.mathskill import try_math
from core.memory import AssociativeMemory

ROOT = os.path.dirname(os.path.abspath(__file__))
BASE_PATH = os.path.join(ROOT, "knowledge", "base.txt")
LEARNED_PATH = os.path.join(ROOT, "knowledge", "learned.json")

DONT_KNOW = ("I don't know that yet. Teach me with:  "
             "teach: <question> => <answer>")


def build_memory() -> AssociativeMemory:
    memory = AssociativeMemory(learned_path=LEARNED_PATH)
    n_base = memory.load_base(BASE_PATH)
    n_learned = memory.load_learned()
    print(f"[new_logic_ai] loaded {n_base} built-in facts"
          + (f" + {n_learned} learned facts" if n_learned else ""))
    return memory


def answer(memory: AssociativeMemory, query: str) -> tuple[str, float]:
    """Return (reply, confidence) for one query."""
    math_reply = try_math(query)
    if math_reply is not None:
        return math_reply, 1.0
    reply, confidence, _matched = memory.retrieve(query)
    if reply is None:
        return DONT_KNOW, confidence
    return reply, confidence


def handle_teach(memory: AssociativeMemory, body: str) -> str:
    if "=>" not in body:
        return "Teach format:  teach: <question> => <answer>"
    q, _, a = body.partition("=>")
    q, a = q.strip(), a.strip()
    if not q or not a:
        return "Teach format:  teach: <question> => <answer>"
    memory.teach(q, a)
    return f"Learned! Ask me: \"{q}\""


def repl() -> None:
    memory = build_memory()
    print("[new_logic_ai] ready. Type a question, 'teach: q => a', or 'quit'.\n")
    while True:
        try:
            query = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not query:
            continue
        if query.lower() in ("quit", "exit"):
            print("ai > Goodbye!")
            break
        if query.lower().startswith("teach:"):
            print("ai >", handle_teach(memory, query[6:]))
            continue
        t0 = time.perf_counter()
        reply, confidence = answer(memory, query)
        dt_ms = (time.perf_counter() - t0) * 1000
        print(f"ai > {reply}")
        print(f"     (confidence {confidence:.2f}, {dt_ms:.1f} ms)")


def selftest() -> None:
    """Scripted session used to verify the assistant end to end."""
    memory = build_memory()
    queries = [
        "hello",
        "who are you?",
        "What's the capital of France?",
        "capital of japan",
        "why is the sky blue",
        "how many bones in the human body?",
        "what is 23 * 17 + 4",
        "who walked on the moon first",
        "what is the gdp of liechtenstein",   # should honestly not know
    ]
    failures = 0
    for q in queries:
        reply, confidence = answer(memory, q)
        known = reply != DONT_KNOW
        print(f"you> {q}\nai > {reply}   [conf {confidence:.2f}]\n")
        if q.startswith("what is the gdp"):
            failures += known       # must NOT pretend to know this
        else:
            failures += not known   # must know all the others
    # teach + recall round-trip (in-memory only)
    memory.add("what is the tallest building", "The Burj Khalifa, 828 meters.")
    reply, _ = answer(memory, "tallest building in the world?")
    print(f"you> tallest building in the world?\nai > {reply}\n")
    failures += "Burj" not in reply
    print("SELFTEST:", "PASS" if failures == 0 else f"FAIL ({failures})")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        repl()
