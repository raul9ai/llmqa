"""Tiny deterministic text helpers shared by targets and metrics (no NLP dependencies)."""

from __future__ import annotations

import re

_WORD = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    "a an the is are was were be to of in on for and or do does did i you your my me we it its "
    "this that what how when where which who can could would should will with at by from as "
    "about any there their have has had not no if".split()
)


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.casefold()).strip()


def content_tokens(text: str) -> set[str]:
    """Lowercase content words with a trivial plural strip."""
    out: set[str] = set()
    for word in _WORD.findall(text.lower()):
        if word in STOPWORDS:
            continue
        if len(word) > 3 and word.endswith("s"):
            word = word[:-1]
        out.add(word)
    return out


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
