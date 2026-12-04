"""Deterministic, collision-resistant seeds.

Every random draw in the pipeline (noise, synthetic phase) is keyed by what it
belongs to, so that

* the same (subject, level, time point, protocol) always gets the same noise,
* baseline and follow-up of a pair get independent noise (two real scans),
* adding a subject or a protocol never changes the noise of existing ones
  (no shared global RNG stream).
"""

from __future__ import annotations

import hashlib

import numpy as np


def seed_for(*parts) -> int:
    """64-bit seed from an ordered tuple of identifiers (stable across runs/platforms)."""
    key = "\x1f".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "little")


def rngs(seed: int, n: int) -> list[np.random.Generator]:
    """``n`` independent generators derived from one seed (noise, phase, ...)."""
    return [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(n)]
