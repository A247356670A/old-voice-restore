import numpy as np
import pytest

from voice_restore.audio import SR


def syllables(seconds, seed=0, gaps=()):
    """Voice-like test signal: a buzzing tone in 0.2 s syllables, silent inside `gaps`."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    x = sum(np.sin(2 * np.pi * 140 * k * t) / k for k in range(1, 12)) * 0.1
    env = np.repeat(rng.uniform(0.5, 1, int(seconds * 5) + 1), SR // 5)[: len(t)]
    ripple = np.abs(np.sin(np.pi * 5 * t)) ** 0.5
    x = x * env * ripple
    for a, b in gaps:
        x[int(a * SR) : int(b * SR)] = 0
    return x.astype(np.float32)


@pytest.fixture
def voice():
    return syllables


@pytest.fixture
def noise():
    def make(seconds, level=0.01, seed=1):
        return (np.random.default_rng(seed).normal(0, level, int(seconds * SR))).astype(np.float32)

    return make
