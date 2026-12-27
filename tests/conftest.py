import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

SR = 16000


def make_voice(seconds=2.0, f0=120.0, sr=SR):
    """Похожий на гласную сигнал: гармоники f0 с формантами 700 и 1200 Гц."""
    t = np.arange(int(seconds * sr)) / sr
    y = np.zeros_like(t)
    for k in range(1, int(4000 / f0)):
        f = k * f0
        gain = sum(1 / (1 + ((f - c) / 120) ** 2) for c in (700, 1200)) + 0.02
        y += gain * np.sin(2 * np.pi * f * t)
    return 0.3 * y / np.abs(y).max()


@pytest.fixture
def speech():
    return make_voice()


@pytest.fixture
def rng():
    return np.random.default_rng(1)
