import io
import tarfile
import zipfile

import numpy as np
import pytest
import soundfile as sf

from audiocopy.audio import rms, speech_rms
from audiocopy.noise import SYNTHETIC, NoiseLibrary, download_dataset, fit_length, mix

SR = 16000


@pytest.mark.parametrize("snr", [-5, 0, 20])
def test_snr_is_exact(speech, rng, snr):
    noise = rng.standard_normal(len(speech))
    added = mix(speech, noise, SR, snr) - speech
    assert 20 * np.log10(speech_rms(speech, SR) / rms(added)) == pytest.approx(snr, abs=0.01)


def test_pauses_do_not_change_level(speech):
    padded = np.concatenate([speech, np.zeros(5 * SR)])
    assert speech_rms(padded, SR) == pytest.approx(speech_rms(speech, SR), rel=0.02)


@pytest.mark.parametrize("name", SYNTHETIC)
def test_synthetic(name, rng):
    y = SYNTHETIC[name](SR, SR, rng)
    assert len(y) == SR and np.all(np.isfinite(y)) and rms(y) > 0


def test_brown_is_lower_than_white(rng):
    def centroid(y):
        p = np.abs(np.fft.rfft(y)) ** 2
        return np.sum(p * np.arange(len(p))) / p.sum()

    c = [centroid(SYNTHETIC[n](SR, SR, rng)) for n in ("white", "pink", "brown")]
    assert c[0] > c[1] > c[2]


@pytest.mark.parametrize("n", [1, 100, 999, 1000, 1001, 50000])
def test_fit_length(n, rng):
    assert len(fit_length(rng.standard_normal(1000), n, SR, rng)) == n


def test_loop_has_no_clicks(rng):
    x = np.sin(2 * np.pi * 100.3 * np.arange(5000) / SR)
    y = fit_length(x, 20000, SR, rng)
    assert np.abs(np.diff(y)).max() < 3 * np.abs(np.diff(x)).max()


def test_custom_files_with_silence(tmp_path, rng):
    good = np.concatenate([0.2 * rng.standard_normal(4000), np.zeros(40000)])
    sf.write(tmp_path / "my.wav", np.stack([good, good], 1), 44100)
    sf.write(tmp_path / "empty.wav", np.zeros(44100), 44100)
    lib = NoiseLibrary([tmp_path], [])
    for _ in range(10):
        y, name = lib.sample(SR, SR, rng)
        assert name == "my.wav" and len(y) == SR
        assert min(rms(b) for b in y.reshape(10, -1)) > 0.01  # тишины внутри нет


def test_bad_folders(tmp_path):
    with pytest.raises(FileNotFoundError):
        NoiseLibrary([tmp_path / "nope"], [])
    with pytest.raises(ValueError):
        NoiseLibrary([tmp_path], ["white"])


def _wav():
    b = io.BytesIO()
    sf.write(b, np.zeros(100), 16000, format="WAV")
    return b.getvalue()


def test_download(tmp_path):
    with zipfile.ZipFile(tmp_path / "e.zip", "w") as z:
        z.writestr("ESC-50-master/audio/1-1-A-0.wav", _wav())
        z.writestr("ESC-50-master/audio/../../../evil.wav", _wav())
        z.writestr("ESC-50-master/README.md", "x")
    out = tmp_path / "n"
    assert download_dataset("esc50", out, (tmp_path / "e.zip").as_uri()) == 2
    assert sorted(p.name for p in out.iterdir()) == ["esc50"]
    assert not list(tmp_path.glob("evil.wav"))
    with pytest.raises(FileExistsError):
        download_dataset("esc50", out, (tmp_path / "e.zip").as_uri())

    with tarfile.open(tmp_path / "m.tgz", "w:gz") as t:
        for name in ("musan/noise/free-sound/a.wav", "musan/speech/b.wav"):
            info = tarfile.TarInfo(name)
            info.size = len(_wav())
            t.addfile(info, io.BytesIO(_wav()))
    assert download_dataset("musan", out, (tmp_path / "m.tgz").as_uri()) == 1


def test_failed_download_leaves_nothing(tmp_path):
    with zipfile.ZipFile(tmp_path / "e.zip", "w") as z:
        z.writestr("readme", "x")
    with pytest.raises(ValueError):
        download_dataset("esc50", tmp_path / "n", (tmp_path / "e.zip").as_uri())
    assert not list((tmp_path / "n").iterdir())
