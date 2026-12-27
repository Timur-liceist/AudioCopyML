"""Источники шума: синтез, папка с записями, скачиваемые датасеты."""

from __future__ import annotations

import shutil
import tarfile
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

from audiocopy.audio import find_audio, load, rms, speech_rms


def _coloured(n: int, sr: int, rng: np.random.Generator, exponent: float) -> np.ndarray:
    """Шум со спектром мощности 1/f**exponent."""
    spectrum = np.fft.rfft(rng.standard_normal(n))
    freqs = np.fft.rfftfreq(n, 1 / sr)
    spectrum *= np.maximum(freqs, 20.0) ** (-exponent / 2)
    spectrum[0] = 0
    return np.fft.irfft(spectrum, n)


def _white(n, sr, rng):
    return rng.standard_normal(n)


def _pink(n, sr, rng):
    return _coloured(n, sr, rng, 1.0)


def _brown(n, sr, rng):
    return _coloured(n, sr, rng, 2.0)


def _hum(n, sr, rng):
    """Сетевая наводка 50 Гц с гармониками."""
    t = np.arange(n) / sr
    y = sum(
        rng.uniform(0.3, 1) / k * np.sin(2 * np.pi * 50 * k * t + rng.uniform(0, 2 * np.pi))
        for k in range(1, 9)
    )
    return y + 0.05 * rng.standard_normal(n)


def _traffic(n, sr, rng):
    """Гул улицы: низкочастотный фон и проезжающие машины."""
    t = np.arange(n) / sr
    rumble = _brown(n, sr, rng)
    y = rumble / (rms(rumble) + 1e-12)
    sos = butter(2, [150, min(2500, sr * 0.45)], "bandpass", fs=sr, output="sos")
    for _ in range(1 + rng.poisson(t[-1] / 5)):
        centre, width = rng.uniform(0, t[-1]), rng.uniform(0.7, 2.0)
        car = sosfilt(sos, rng.standard_normal(n))
        envelope = np.exp(-0.5 * ((t - centre) / width) ** 2)
        y += rng.uniform(0.7, 2) * envelope * car / (rms(car) + 1e-12)
    return y


SYNTHETIC: dict[str, Callable[[int, int, np.random.Generator], np.ndarray]] = {
    "white": _white,
    "pink": _pink,
    "brown": _brown,
    "hum": _hum,
    "traffic": _traffic,
}


def fit_length(x: np.ndarray, n: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Случайный кусок нужной длины; короткая запись зацикливается без щелчков."""
    if len(x) > n:
        start = rng.integers(0, len(x) - n + 1)
        return x[start : start + n]
    fade = min(int(0.05 * sr), len(x) // 4)
    if fade:
        ramp = np.sqrt(np.linspace(0, 1, fade))
        x = x.copy()
        x[-fade:] = x[-fade:] * ramp[::-1] + x[:fade] * ramp
        # После первого прохода начало уже подмешано в конец предыдущего.
        body = x[fade:]
        repeats = int(np.ceil(n / len(body)))
        return np.concatenate([x[:fade], np.tile(body, repeats)])[:n]
    return np.tile(x, int(np.ceil(n / len(x))))[:n]


class NoiseLibrary:
    """Выбирает случайный шум из файлов и синтезированных типов.

    Если есть и файлы, и синтез, файлы выбираются с вероятностью file_share:
    реальные записи полезнее, но их может быть мало.
    """

    def __init__(self, folders: list[Path], synthetic: list[str], file_share: float = 0.75):
        unknown = set(synthetic) - set(SYNTHETIC)
        if unknown:
            raise ValueError(f"неизвестные типы шума: {', '.join(sorted(unknown))}")
        self.files: list[Path] = []
        for folder in folders:
            if not folder.exists():
                raise FileNotFoundError(f"папка с шумами не найдена: {folder}")
            found = find_audio(folder)
            if not found:
                raise ValueError(f"в папке с шумами нет аудиофайлов: {folder}")
            self.files += found
        self.synthetic = list(synthetic)
        self.file_share = file_share
        if not self.files and not self.synthetic:
            raise ValueError("не задано ни одного источника шума")

    def sample(self, n: int, sr: int, rng: np.random.Generator) -> tuple[np.ndarray, str]:
        use_file = self.files and (not self.synthetic or rng.random() < self.file_share)
        if use_file:
            for _ in range(10):  # тихие куски и пустые файлы пропускаем
                path = self.files[rng.integers(len(self.files))]
                x = self._read_file(path, n, sr, rng)
                if rms(x) > 1e-4:
                    return fit_length(x, n, sr, rng), path.name
            if not self.synthetic:
                raise ValueError("файлы шума почти не содержат звука")
        name = self.synthetic[rng.integers(len(self.synthetic))]
        return SYNTHETIC[name](n, sr, rng), name

    @staticmethod
    def _read_file(path: Path, n: int, sr: int, rng: np.random.Generator) -> np.ndarray:
        """Читает только нужный кусок: записи города бывают длиной в часы."""
        info = sf.info(str(path))
        need = int(np.ceil(n * info.samplerate / sr)) + info.samplerate // 10
        start = int(rng.integers(0, info.frames - need + 1)) if info.frames > need else 0
        x = load(path, sr, start=start, frames=min(need, info.frames))
        # В ESC-50 короткие звуки дополнены до 5 секунд цифровой тишиной.
        loud = np.flatnonzero(np.abs(x) > 1e-4)
        return x[loud[0] : loud[-1] + 1] if len(loud) else x[:0]


def mix(speech: np.ndarray, noise: np.ndarray, sr: int, snr_db: float) -> np.ndarray:
    """Добавляет шум так, чтобы он был на snr_db тише речи."""
    level, noise_level = speech_rms(speech, sr), rms(noise)
    if level == 0 or noise_level == 0:
        return speech
    return speech + noise * (level / noise_level * 10 ** (-snr_db / 20))


DATASETS = {
    "esc50": {
        "url": "https://github.com/karolpiczak/ESC-50/archive/master.zip",
        "size": "около 600 МБ",
        "license": "CC BY-NC 3.0, только некоммерческое использование",
    },
    "musan": {
        "url": "https://www.openslr.org/resources/17/musan.tar.gz",
        "size": "около 11 ГБ",
        "license": "CC BY 4.0",
    },
}


def download_dataset(name: str, target: Path, url: str | None = None) -> int:
    """Скачивает датасет и кладёт аудиофайлы шума в target/name. Возвращает их число."""
    url = url or DATASETS[name]["url"]
    out = target / name
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} уже существует и не пуста")
    target.mkdir(parents=True, exist_ok=True)
    archive = target / f"{name}.download"
    unpacking = target / f"{name}.partial"
    if unpacking.exists():
        shutil.rmtree(unpacking)
    count = 0
    try:
        with urllib.request.urlopen(url, timeout=60) as response, open(archive, "wb") as f:
            shutil.copyfileobj(response, f, 1 << 20)
        # Из имён в архиве берём только последнюю часть, поэтому файл
        # не может оказаться за пределами target.
        unpacking.mkdir()
        if name == "esc50":
            with zipfile.ZipFile(archive) as z:
                for item in z.namelist():
                    if "/audio/" in item and item.endswith(".wav"):
                        with z.open(item) as src, open(unpacking / Path(item).name, "wb") as dst:
                            shutil.copyfileobj(src, dst)
                        count += 1
        else:
            with tarfile.open(archive, "r|gz") as t:
                for member in t:
                    # Из MUSAN нужны шумы; музыка и речь занимают почти весь объём.
                    if member.isfile() and "/noise/" in member.name and member.name.endswith(".wav"):
                        with t.extractfile(member) as src, open(
                            unpacking / Path(member.name).name, "wb"
                        ) as dst:
                            shutil.copyfileobj(src, dst)
                        count += 1
        if not count:
            raise ValueError(f"в архиве {url} не найдены файлы шума")
        if out.exists():
            out.rmdir()
        unpacking.rename(out)
    finally:
        archive.unlink(missing_ok=True)
        if unpacking.exists():
            shutil.rmtree(unpacking)
    return count
