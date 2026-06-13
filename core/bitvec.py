"""Bit-vector engine: the entire math of new_logic_ai.

Concepts are 8192-bit binary hypervectors stored as plain Python ints.
There are only three operations in the whole system:

  bind(a, b)      -- associate two concepts        (XOR)
  bundle(vs)      -- merge many concepts into one  (per-bit majority vote)
  similarity(a,b) -- how alike two concepts are    (normalized Hamming)

No floating-point math is used anywhere in learning or inference.
"""

import hashlib
import random

DIM = 8192
MASK = (1 << DIM) - 1


def random_hv(seed: str) -> int:
    """Deterministic pseudo-random hypervector for a symbol.

    The same symbol always maps to the same vector, in any process, on any
    machine -- so the "embedding table" costs zero bytes of storage.
    """
    digest = hashlib.sha256(seed.encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(digest, "big"))
    return rng.getrandbits(DIM)


def bind(a: int, b: int) -> int:
    """Associate two hypervectors. Self-inverse: bind(bind(a, b), b) == a."""
    return a ^ b


def _rot1(x: int) -> int:
    """Cyclic left rotation by one bit position."""
    return ((x << 1) | (x >> (DIM - 1))) & MASK


def bundle(vecs: list[int]) -> int:
    """Per-bit majority vote over any number of hypervectors.

    Uses bit-sliced ripple-carry counters so the cost is O(n * log n)
    big-int operations instead of O(n * DIM) per-bit loops.

    Even-sized bundles get a tie-breaking pad derived from the inputs
    themselves (a rotation of their XOR). A single global tiebreak vector
    would make all even bundles spuriously similar to each other; a
    per-bundle pad keeps unrelated bundles unrelated while identical
    part-sets still produce identical results.
    """
    n = len(vecs)
    if n == 0:
        return 0
    if n == 1:
        return vecs[0]
    if n % 2 == 0:
        acc = 0
        for v in vecs:
            acc ^= v
        vecs = vecs + [_rot1(acc)]
        n += 1

    # planes[i] holds bit i of the per-position counters.
    planes: list[int] = []
    for v in vecs:
        carry = v
        i = 0
        while carry:
            if i == len(planes):
                planes.append(0)
            planes[i], carry = planes[i] ^ carry, planes[i] & carry
            i += 1

    # A bit wins if its count > n // 2 (n is always odd here, so no ties).
    t = n >> 1
    width = max(len(planes), t.bit_length())
    gt, eq = 0, MASK
    for i in range(width - 1, -1, -1):
        c = planes[i] if i < len(planes) else 0
        if (t >> i) & 1:
            eq &= c
        else:
            gt |= eq & c
            eq &= c ^ MASK
    return gt


def hamming(a: int, b: int) -> int:
    """Number of bits where two hypervectors disagree."""
    return (a ^ b).bit_count()


def similarity(a: int, b: int) -> float:
    """0.0 = unrelated (random baseline is ~0.0), 1.0 = identical.

    Raw bit agreement of two random vectors is ~50%, so we rescale
    [0.5, 1.0] agreement onto [0.0, 1.0].
    """
    agree = 1.0 - hamming(a, b) / DIM
    return max(0.0, (agree - 0.5) * 2.0)


def density_mask(rng: random.Random, density: float) -> int:
    """Random mask where each bit is set with the given probability.

    Built by AND/OR-combining 50% masks, so it stays pure bitwise.
    Supports densities that are sums of powers of 1/2 (0.5, 0.25, 0.75...).
    """
    mask, remaining, layer = 0, density, None
    p = 0.5
    while remaining > 1e-9 and p > 1e-3:
        layer = rng.getrandbits(DIM) if layer is None else layer & rng.getrandbits(DIM)
        if remaining >= p:
            mask |= layer
            remaining -= p
        p /= 2
    return mask
