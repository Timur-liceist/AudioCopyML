"""Изменение голоса вокодером WORLD.

WORLD раскладывает речь на высоту тона, тембр (огибающую спектра) и шумовую
часть. Их можно менять по отдельности, поэтому получается другой диктор,
а не «бурундук», как при простом ускорении записи.
"""

from __future__ import annotations

import numpy as np
import pyworld
from scipy.signal import butter, sosfiltfilt

FRAME_MS = 5.0

# pitch: множитель высоты голоса; formant: множитель частот формант
# (больше 1 - короче речевой тракт); speed: множитель темпа.
# Кортеж задаёт диапазон, из которого берётся случайное значение.
PRESETS: dict[str, dict] = {
    "deep": {"pitch": (0.70, 0.82), "formant": (0.84, 0.92), "speed": (0.95, 1.0)},
    "high": {"pitch": (1.25, 1.5), "formant": (1.08, 1.18), "speed": (1.0, 1.05)},
    "child": {"pitch": (1.6, 1.9), "formant": (1.2, 1.3), "speed": (0.95, 1.05)},
    "random": {"pitch": (0.8, 1.3), "formant": (0.88, 1.15), "speed": (0.88, 1.12)},
    "whisper": {"pitch": (1.0, 1.0), "formant": (1.0, 1.05), "speed": (0.95, 1.0)},
    "robot": {"pitch": (1.0, 1.0), "formant": (0.95, 1.05), "speed": (1.0, 1.0)},
    "phone": {"pitch": (1.0, 1.0), "formant": (1.0, 1.0), "speed": (1.0, 1.0)},
}
DEFAULT_PRESETS = ["deep", "high", "child", "random", "phone"]


def _shift_formants(sp: np.ndarray, ratio: float) -> np.ndarray:
    """Растягивает огибающую спектра по частоте в ratio раз."""
    bins = np.arange(sp.shape[1])
    source = np.minimum(bins / ratio, sp.shape[1] - 1)
    low = source.astype(int)
    high = np.minimum(low + 1, sp.shape[1] - 1)
    frac = source - low
    log_sp = np.log(sp)
    return np.exp(log_sp[:, low] * (1 - frac) + log_sp[:, high] * frac)


def _phone(x: np.ndarray, sr: int) -> np.ndarray:
    """Телефонная линия: полоса 300-3400 Гц и 8-битный mu-law."""
    sos = butter(4, [300, min(3400, sr * 0.45)], "bandpass", fs=sr, output="sos")
    y = sosfiltfilt(sos, x)
    peak = np.max(np.abs(y), initial=0.0)
    if peak == 0:
        return y
    mu = 255.0
    z = y / peak
    code = np.round(np.sign(z) * np.log1p(mu * np.abs(z)) / np.log1p(mu) * 127) / 127
    return np.sign(code) * np.expm1(np.abs(code) * np.log1p(mu)) / mu * peak


def convert(
    x: np.ndarray,
    sr: int,
    pitch: float = 1.0,
    formant: float = 1.0,
    speed: float = 1.0,
    mode: str = "normal",
) -> np.ndarray:
    """Пересинтез речи. mode: normal, whisper (без тона), robot (ровный тон)."""
    x = np.ascontiguousarray(x, dtype=np.float64)
    f0, times = pyworld.dio(x, sr, frame_period=FRAME_MS)
    f0 = pyworld.stonemask(x, f0, times, sr)
    sp = pyworld.cheaptrick(x, f0, times, sr)
    ap = pyworld.d4c(x, f0, times, sr)

    if formant != 1.0:
        sp = _shift_formants(sp, formant)
        ap = np.clip(_shift_formants(np.maximum(ap, 1e-12), formant), 0, 1)
    if mode == "whisper":
        f0 = np.zeros_like(f0)
        ap = np.ones_like(ap)
    elif mode == "robot" and np.any(f0 > 0):
        f0 = np.where(f0 > 0, np.median(f0[f0 > 0]), 0.0)
    y = pyworld.synthesize(
        f0 * pitch, np.ascontiguousarray(sp), np.ascontiguousarray(ap), sr, FRAME_MS / speed
    )
    n = int(round(len(x) / speed))
    return y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))


def apply_preset(
    x: np.ndarray, sr: int, rng: np.random.Generator, name: str
) -> tuple[np.ndarray, dict]:
    if name == "phone":
        return _phone(x, sr), {"voice": name, "speed": 1.0}
    params = {k: float(rng.uniform(*v)) for k, v in PRESETS[name].items()}
    mode = name if name in ("whisper", "robot") else "normal"
    y = convert(x, sr, **params, mode=mode)
    return y, {"voice": name, **{k: round(v, 3) for k, v in params.items()}}
