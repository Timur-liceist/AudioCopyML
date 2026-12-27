"""Обработка датасета: какие копии сделать, куда сохранить, что записать в манифест."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from audiocopy import audio, distance, voice
from audiocopy.noise import SYNTHETIC, NoiseLibrary, mix

KINDS = ("far", "move", "noise", "voice", "mix")
MIN_DISTANCE = 0.5


@dataclass
class Config:
    input: Path
    output: Path
    copies: dict[str, int] = field(default_factory=lambda: dict.fromkeys(KINDS, 1))
    sample_rate: int = 16000
    noise_dirs: list[Path] = field(default_factory=list)
    synthetic: list[str] = field(default_factory=lambda: list(SYNTHETIC))
    snr: tuple[float, float] = (5.0, 20.0)
    distance: tuple[float, float] = (1.0, 6.0)
    voices: list[str] = field(default_factory=lambda: list(voice.DEFAULT_PRESETS))
    transcripts: Path | None = None
    keep_original: bool = True
    seed: int = 0
    workers: int = 0

    def validate(self) -> None:
        if not self.input.exists():
            raise FileNotFoundError(f"не найдено: {self.input}")
        source = self.input if self.input.is_dir() else self.input.parent
        if self.output.resolve() == source.resolve():
            raise ValueError("папка результата совпадает с папкой исходных записей")
        if self.sample_rate < 8000:
            raise ValueError("частота дискретизации должна быть не меньше 8000 Гц")
        if any(n < 0 for n in self.copies.values()):
            raise ValueError("число копий не может быть отрицательным")
        if self.snr[0] > self.snr[1]:
            raise ValueError("нижняя граница SNR больше верхней")
        if not MIN_DISTANCE <= self.distance[0] <= self.distance[1] <= 15:
            raise ValueError(f"расстояние должно быть от {MIN_DISTANCE} до 15 м, меньшее первым")
        unknown = set(self.voices) - set(voice.PRESETS)
        if unknown:
            raise ValueError(f"неизвестные голоса: {', '.join(sorted(unknown))}")
        if not self.voices and (self.copies.get("voice") or self.copies.get("mix")):
            raise ValueError("не задано ни одного голоса")


def read_transcripts(path: Path) -> dict[str, str]:
    """CSV/TSV: имя файла и текст. Строка заголовка необязательна.

    Разделитель (табуляция, | ; или запятая) определяется по первой строке.
    """
    rows: dict[str, str] = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        first = f.readline()
        f.seek(0)
        delimiter = next((d for d in "\t|;" if d in first), ",")
        quoting = csv.QUOTE_MINIMAL if delimiter in ",;" else csv.QUOTE_NONE
        for row in csv.reader(f, delimiter=delimiter, quoting=quoting):
            if len(row) >= 2:
                key = row[0].strip().replace("\\", "/")
                if key in rows:
                    raise ValueError(f"в {path.name} файл {key} указан дважды")
                rows[key] = row[1].strip()
    return rows


def _find_text(path: Path, relative: Path, table: dict[str, str]) -> str | None:
    keys = (relative.as_posix(), relative.with_suffix("").as_posix(), path.name, path.stem)
    for key in keys:
        if key in table:
            return table[key]
    sidecar = path.with_suffix(".txt")
    return sidecar.read_text(encoding="utf-8-sig").strip() if sidecar.exists() else None


def _rng(seed: int, *parts: object) -> np.random.Generator:
    """Генератор зависит только от seed и имени копии, а не от порядка обработки."""
    digest = hashlib.sha256("|".join(map(str, (seed, *parts))).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def make_variant(
    kind: str, x: np.ndarray, cfg: Config, rng: np.random.Generator, noises: NoiseLibrary | None,
    index: int = 0,
) -> tuple[np.ndarray, dict]:
    """Одна копия. mix применяет всё по порядку: голос, расстояние, шум."""
    sr, meta, y = cfg.sample_rate, {}, x
    if kind in ("voice", "mix"):
        # voice перебирает голоса по очереди, чтобы копии одной записи различались
        i = index if kind == "voice" else int(rng.integers(len(cfg.voices)))
        name = cfg.voices[i % len(cfg.voices)]
        y, info = voice.apply_preset(y, sr, rng, name)
        meta |= info
    if kind == "far" or (kind == "mix" and rng.random() < 0.5):
        y, info = distance.place_static(y, sr, rng, float(rng.uniform(*cfg.distance)))
        meta |= info
    elif kind in ("move", "mix"):
        near, far = cfg.distance
        third = (far - near) / 3
        a, b = float(rng.uniform(near, near + third)), float(rng.uniform(far - third, far))
        if rng.random() < 0.5:
            a, b = b, a
        y, info = distance.place_moving(y, sr, rng, a, b)
        meta |= info
    if kind in ("noise", "mix"):
        noise, name = noises.sample(len(y), sr, rng)
        snr = float(rng.uniform(*cfg.snr))
        y = mix(y, noise, sr, snr)
        meta |= {"noise": name, "snr_db": round(snr, 1)}
    return audio.limit_peak(y), meta


def _process_file(
    path: Path, relative: Path, text: str | None, cfg: Config, noises: NoiseLibrary | None
) -> list[dict]:
    x = audio.load(path, cfg.sample_rate)
    if len(x) < 0.1 * cfg.sample_rate:
        raise ValueError("запись короче 0.1 с")
    if audio.rms(x) < 1e-5:
        raise ValueError("в записи нет звука")
    # Расширение входит в имя: a.wav и a.mp3 не должны перезаписать друг друга.
    base = relative.with_name(relative.name.replace(".", "_"))
    entries = []
    # Иначе первая копия каждой записи получала бы один и тот же голос.
    first_voice = int(_rng(cfg.seed, relative.as_posix(), "first voice").integers(1000))

    def emit(kind: str, name: str, y: np.ndarray, meta: dict) -> None:
        target = Path("audio") / base.with_name(f"{base.name}__{name}.wav")
        audio.save(cfg.output / target, y, cfg.sample_rate)
        entry = {
            "audio": target.as_posix(),
            "duration": round(len(y) / cfg.sample_rate, 3),
            "source": relative.as_posix(),
            "kind": kind,
        }
        if text is not None:
            entry["text"] = text
        entries.append(entry | {"params": meta})

    if cfg.keep_original:
        emit("original", "original", audio.limit_peak(x), {})
    for kind in KINDS:
        for i in range(cfg.copies.get(kind, 0)):
            rng = _rng(cfg.seed, relative.as_posix(), kind, i)
            y, meta = make_variant(kind, x, cfg, rng, noises, first_voice + i)
            emit(kind, f"{kind}{i + 1}", y, meta)
    return entries


@dataclass
class Result:
    entries: list[dict]
    errors: list[tuple[str, str]]
    without_text: int
    manifest: Path


def run(cfg: Config, progress: Callable[[int, int], None] | None = None) -> Result:
    """Обрабатывает все записи. Ошибка в одном файле не останавливает остальные."""
    cfg.validate()
    root = cfg.input if cfg.input.is_dir() else cfg.input.parent
    out = cfg.output.resolve()
    files = [p for p in audio.find_audio(cfg.input) if not p.resolve().is_relative_to(out)]
    if not files:
        raise ValueError(f"аудиофайлы не найдены: {cfg.input}")
    needs_noise = cfg.copies.get("noise") or cfg.copies.get("mix")
    noises = NoiseLibrary(cfg.noise_dirs, cfg.synthetic) if needs_noise else None
    table = read_transcripts(cfg.transcripts) if cfg.transcripts else {}

    jobs = [(p, p.relative_to(root), _find_text(p, p.relative_to(root), table)) for p in files]
    entries: list[dict] = []
    errors: list[tuple[str, str]] = []
    workers = min(cfg.workers or max(1, (os.cpu_count() or 2) // 2), len(jobs), 60)

    def collect(relative: Path, get: Callable[[], list[dict]], done: int) -> None:
        try:
            entries.extend(get())
        except Exception as e:  # noqa: BLE001 - попадёт в отчёт, остальные файлы нужны
            errors.append((relative.as_posix(), f"{type(e).__name__}: {e}"))
        if progress:
            progress(done, len(jobs))

    if workers == 1:
        for n, job in enumerate(jobs, 1):
            collect(job[1], lambda job=job: _process_file(*job, cfg, noises), n)
    else:
        with ProcessPoolExecutor(workers) as pool:
            futures = {pool.submit(_process_file, *job, cfg, noises): job[1] for job in jobs}
            for n, future in enumerate(as_completed(futures), 1):
                collect(futures[future], future.result, n)

    entries.sort(key=lambda e: (e["source"], e["audio"]))
    cfg.output.mkdir(parents=True, exist_ok=True)
    manifest = cfg.output / "manifest.jsonl"
    with open(manifest, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(e, ensure_ascii=False) + "\n" for e in entries)
    return Result(entries, sorted(errors), sum(text is None for *_, text in jobs), manifest)
