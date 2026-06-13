"""Deterministic text -> hypervector encoding.

Encoding needs no training at all: every word and character trigram has a
fixed pseudo-random hypervector derived from its hash, and a piece of text
is simply the majority-bundle of its parts. This is one of the biggest
resource wins over deep learning, where the embedding table alone is
hundreds of megabytes.
"""

import re

from core.bitvec import bundle, random_hv

_WORD_RE = re.compile(r"[a-z0-9]+")

# Words too common to carry meaning when matching questions to knowledge.
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "am",
    "do", "does", "did", "what", "whats", "who", "whom", "which", "when",
    "where", "why", "how", "of", "in", "on", "at", "to", "for", "and",
    "or", "it", "its", "this", "that", "there", "i", "you", "me", "my",
    "your", "can", "could", "would", "should", "tell", "about", "please",
    "u", "s",
}

_cache: dict[str, int] = {}


def _hv(symbol: str) -> int:
    v = _cache.get(symbol)
    if v is None:
        v = _cache[symbol] = random_hv(symbol)
    return v


def tokenize(text: str) -> list[str]:
    # "what's" -> "whats" so contractions hit the stopword list
    return _WORD_RE.findall(text.lower().replace("'", ""))


def _trigrams(word: str) -> list[str]:
    padded = f"#{word}#"
    if len(padded) <= 3:
        return [padded]
    return [padded[i:i + 3] for i in range(len(padded) - 2)]


def encode(text: str, drop_stopwords: bool = False) -> int:
    """Encode text as the bundle of its word and character-trigram vectors."""
    words = tokenize(text)
    if drop_stopwords:
        kept = [w for w in words if w not in STOPWORDS]
        if kept:
            words = kept
    parts: list[int] = []
    for w in words:
        parts.append(_hv("word:" + w))
        for g in _trigrams(w):
            parts.append(_hv("tri:" + g))
    if not parts:
        return 0
    return bundle(parts)


def encode_words(text: str, drop_stopwords: bool = True) -> int:
    """Word-level-only encoding, used for knowledge-memory keys.

    Trigrams are deliberately excluded here: two unrelated words that
    happen to share letter patterns (e.g. 'einstein' / 'liechtenstein')
    must not make unrelated questions look similar.
    """
    words = tokenize(text)
    if drop_stopwords:
        kept = [w for w in words if w not in STOPWORDS]
        if kept:
            words = kept
    if not words:
        return 0
    return bundle([_hv("word:" + w) for w in words])


def encode_ngram_profile(text: str) -> int:
    """Character-trigram-only encoding (best for language identification)."""
    parts: list[int] = []
    for w in tokenize(text):
        for g in _trigrams(w):
            parts.append(_hv("tri:" + g))
    if not parts:
        return 0
    return bundle(parts)
