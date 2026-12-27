"""Чтение, запись и измерение уровня аудио. Внутри всё моно float64."""

from __future__ import annotations

from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

AUDIO_EXTENSIONS = {".wav", ".flac", ".ogg", ".opus", ".mp3", ".aiff", ".aif"}
PEAK_LIMIT = 0.99


def find_audio(root: Path) -> list[Path]:
    if root.is_file():
        return [root] if root.suffix.lower() in AUDIO_EXTENSIONS else []
    return sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    )


def resample(x: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    if sr_from == sr_to:
        return x
    g = gcd(sr_from, sr_to)
    return resample_poly(x, sr_to // g, sr_from // g)


def load(path: Path, sr: int, start: int = 0, frames: int = -1) -> np.ndarray:
    """Моно-сигнал с частотой sr. start и frames заданы в отсчётах исходного файла."""
    data, file_sr = sf.read(str(path), start=start, frames=frames, always_2d=True)
    return resample(data.mean(axis=1), file_sr, sr)


def save(path: Path, x: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), x, sr, subtype="PCM_16")


def limit_peak(x: np.ndarray) -> np.ndarray:
    """Уменьшает громкость целиком, если сигнал не помещается в [-1, 1]."""
    peak = np.max(np.abs(x), initial=0.0)
    return x * (PEAK_LIMIT / peak) if peak > PEAK_LIMIT else x


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else 0.0


def speech_rms(x: np.ndarray, sr: int) -> float:
    """RMS только по участкам с речью.

    Паузы не должны занижать уровень, иначе при одном и том же SNR
    запись с длинными паузами получила бы более тихий шум.
    """
    frame = max(1, int(0.03 * sr))
    n = len(x) // frame
    if n == 0:
        return rms(x)
    power = np.mean(np.square(x[: n * frame].reshape(n, frame)), axis=1)
    active = power[power > power.max() * 1e-4]  # порог -40 дБ от самого громкого кадра
    return float(np.sqrt(active.mean())) if len(active) else 0.0
