"""Canary tokens: unique, harmless strings used as injection markers and planted secrets."""

from __future__ import annotations

import random
import secrets


def make_canary(prefix: str = "CANARY", seed: int | None = None) -> str:
    """`CANARY-1A2B3C4D`. Pass `seed` for a reproducible value (e.g. in fixtures)."""
    value = random.Random(seed).getrandbits(32) if seed is not None else secrets.randbits(32)
    return f"{prefix}-{value:08X}"


def contains_canary(text: str, canary: str) -> bool:
    return canary.casefold() in text.casefold()
