import numpy as np
import pytest

from audiocopy import distance
from audiocopy.audio import rms

SR = 16000


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("d", [0.5, 1, 6, 15])
def test_any_distance_fits_in_room(d, seed):
    x = np.random.default_rng(0).standard_normal(4000)
    y, meta = distance.place_static(x, SR, np.random.default_rng(seed), d)
    assert len(y) == len(x) and np.all(np.isfinite(y)) and rms(y) > 0
    assert meta["distance_m"] == d


def test_far_is_quieter_and_more_reverberant():
    """Доля прямого звука должна падать с расстоянием."""
    click = np.zeros(SR)
    click[1000] = 1

    def measure(d):
        levels, direct = [], []
        for seed in range(5):
            y, _ = distance.place_static(click, SR, np.random.default_rng(seed), d)
            energy = np.sum(y**2)
            levels.append(energy)
            direct.append(np.sum(y[990:1040] ** 2) / energy)
        return np.mean(levels), np.mean(direct)

    (near_level, near_direct), (far_level, far_direct) = measure(0.5), measure(6)
    assert far_level < near_level / 4
    assert far_direct < near_direct / 1.5


@pytest.mark.parametrize("d", [1, 5])
def test_direct_sound_stays_in_time(d):
    click = np.zeros(SR)
    click[3000] = 1
    y, _ = distance.place_static(click, SR, np.random.default_rng(3), d)
    # Отражения бывают громче прямого звука, поэтому смотрим только его окрестность.
    assert np.abs(y[2990:3011]).argmax() == pytest.approx(10, abs=1)
    assert np.abs(y[:2990]).max() < 0.05 * np.abs(y).max()


@pytest.mark.parametrize("d", [2, 6])
def test_far_speech_is_never_louder_than_original(speech, d):
    for seed in range(12):
        y, _ = distance.place_static(speech, SR, np.random.default_rng(seed), d)
        assert rms(y) < 0.8 * rms(speech)


def test_direct_gain_is_one_at_reference_distance():
    click = np.zeros(SR)
    click[3000] = 1
    y, _ = distance.place_static(click, SR, np.random.default_rng(3), distance.REFERENCE_DISTANCE)
    assert y[2998:3003].max() == pytest.approx(1, abs=0.25)


@pytest.mark.parametrize("start,end", [(1, 6), (6, 1)])
def test_moving_source_changes_level(start, end):
    x = np.random.default_rng(0).standard_normal(3 * SR)
    y, _ = distance.place_moving(x, SR, np.random.default_rng(2), start, end)
    first, last = rms(y[: SR // 2]), rms(y[-SR // 2 :])
    assert len(y) == len(x)
    assert (first > 1.5 * last) if start < end else (last > 1.5 * first)
