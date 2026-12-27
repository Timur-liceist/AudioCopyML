import numpy as np
import pytest
import pyworld

from audiocopy import voice
from audiocopy.audio import rms

SR = 16000


def median_f0(x):
    f0, _ = pyworld.harvest(np.ascontiguousarray(x), SR)
    return np.median(f0[f0 > 0])


def centroid(x):
    p = np.abs(np.fft.rfft(x)) ** 2
    return np.sum(p * np.fft.rfftfreq(len(x), 1 / SR)) / p.sum()


@pytest.mark.parametrize("pitch", [0.75, 1.0, 1.5])
def test_pitch(speech, pitch):
    assert median_f0(voice.convert(speech, SR, pitch=pitch)) == pytest.approx(120 * pitch, rel=0.03)


def test_formants_move_without_pitch(speech):
    low = voice.convert(speech, SR, formant=0.85)
    high = voice.convert(speech, SR, formant=1.2)
    assert centroid(high) > 1.2 * centroid(low)
    assert median_f0(high) == pytest.approx(120, rel=0.03)


@pytest.mark.parametrize("speed", [0.88, 1.12])
def test_speed_keeps_pitch(speech, speed):
    y = voice.convert(speech, SR, speed=speed)
    assert len(y) == round(len(speech) / speed)
    assert median_f0(y) == pytest.approx(120, rel=0.03)


@pytest.mark.parametrize("name", voice.PRESETS)
def test_presets(speech, rng, name):
    y, meta = voice.apply_preset(speech, SR, rng, name)
    assert np.all(np.isfinite(y)) and meta["voice"] == name
    assert 0.3 < rms(y) / rms(speech) < 2


def test_phone_band(rng):
    y, _ = voice.apply_preset(0.1 * rng.standard_normal(SR), SR, rng, "phone")
    p = np.abs(np.fft.rfft(y)) ** 2
    assert p[5000:].mean() < 0.02 * p[500:3000].mean()
