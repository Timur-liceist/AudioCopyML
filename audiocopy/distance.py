"""Имитация удалённого и движущегося источника в виртуальной комнате."""

from __future__ import annotations

import numpy as np
import pyroomacoustics as pra
from scipy.signal import fftconvolve

REFERENCE_DISTANCE = 0.3  # м: считаем, что исходник записан с такого расстояния
WALL_MARGIN = 0.3
MAX_IMAGE_ORDER = 25  # больше почти не слышно, но считается намного дольше
PATH_STEP = 0.25  # м между соседними точками траектории


def _make_room(rng: np.random.Generator, sr: int, min_diagonal: float):
    """Случайная комната, в горизонтальную диагональ которой помещается min_diagonal."""
    size = np.array([rng.uniform(3, 8), rng.uniform(3, 6), rng.uniform(2.4, 3.5)])
    inner = np.hypot(size[0] - 2 * WALL_MARGIN, size[1] - 2 * WALL_MARGIN)
    if inner < min_diagonal:
        size[:2] = (size[:2] - 2 * WALL_MARGIN) * (min_diagonal / inner) + 2 * WALL_MARGIN
    rt60 = rng.uniform(0.2, 0.7)
    while True:
        try:
            absorption, order = pra.inverse_sabine(rt60, size)
            break
        except ValueError:  # для большой комнаты такое короткое эхо недостижимо
            rt60 *= 1.2
    room = pra.ShoeBox(
        size,
        fs=sr,
        materials=pra.Material(absorption),
        max_order=min(order, MAX_IMAGE_ORDER),
        air_absorption=True,
    )
    return room, size, float(rt60)


def _place_mic(rng: np.random.Generator, size: np.ndarray, distance: float) -> np.ndarray:
    """Микрофон ближе к случайному углу, чтобы источник поместился на distance.

    От стен он по возможности отодвинут: вплотную к углу отражения складываются
    и далёкая речь становится громче близкой.
    """
    corner = rng.integers(0, 2, size=2)
    offset = rng.uniform(0.6, 1.2, size=2)
    while np.hypot(*(size[:2] - WALL_MARGIN - offset)) < distance and np.any(offset > WALL_MARGIN):
        offset = np.maximum(offset - 0.05, WALL_MARGIN)
    xy = np.where(corner == 0, offset, size[:2] - offset)
    return np.array([*xy, rng.uniform(0.8, 1.6)])


def _source_at(
    rng: np.random.Generator, size: np.ndarray, mic: np.ndarray, distance: float
) -> np.ndarray:
    """Точка внутри комнаты на заданном горизонтальном расстоянии от микрофона."""
    far_corner = np.where(mic[:2] < size[:2] / 2, size[:2] - WALL_MARGIN, WALL_MARGIN)
    to_far_corner = far_corner - mic[:2]
    base = np.arctan2(to_far_corner[1], to_far_corner[0])
    for spread in np.linspace(np.pi / 4, 0, 40):
        angle = base + rng.uniform(-spread, spread)
        xy = mic[:2] + distance * np.array([np.cos(angle), np.sin(angle)])
        if np.all(xy >= WALL_MARGIN - 1e-6) and np.all(xy <= size[:2] - WALL_MARGIN + 1e-6):
            return np.array([*xy, mic[2]])
    raise ValueError(f"расстояние {distance:.1f} м не помещается в комнату {size}")


def _impulse_responses(room, mic: np.ndarray, sources: list[np.ndarray], sr: int):
    """Отклики без задержки прямого звука, чтобы разметка по времени не съезжала."""
    room.add_microphone(mic)
    for s in sources:
        room.add_source(s)
    room.compute_rir()
    filter_delay = pra.constants.get("frac_delay_length") // 2
    out = []
    for i, s in enumerate(sources):
        d = np.linalg.norm(s - mic)
        delay = int(round(d / room.c * sr)) + filter_delay
        # pyroomacoustics даёт прямой звук с амплитудой 1/d
        out.append(room.rir[0][i][delay:] * REFERENCE_DISTANCE)
    return out


def place_static(
    x: np.ndarray, sr: int, rng: np.random.Generator, distance: float
) -> tuple[np.ndarray, dict]:
    """Источник стоит на расстоянии distance метров."""
    room, size, rt60 = _make_room(rng, sr, distance + 0.6)
    mic = _place_mic(rng, size, distance)
    source = _source_at(rng, size, mic, distance)
    rir = _impulse_responses(room, mic, [source], sr)[0]
    y = fftconvolve(x, rir)[: len(x)]
    return y, {
        "distance_m": round(distance, 2),
        "rt60_s": round(rt60, 2),
        "room_m": [round(float(v), 1) for v in size],
    }


def place_moving(
    x: np.ndarray, sr: int, rng: np.random.Generator, start: float, end: float
) -> tuple[np.ndarray, dict]:
    """Источник движется по прямой от расстояния start до расстояния end.

    Отклик считается в нескольких точках пути, результаты плавно перетекают
    друг в друга. Эффект Доплера не моделируется: при скорости пешехода
    сдвиг частоты меньше 0.5 %.
    """
    room, size, rt60 = _make_room(rng, sr, max(start, end) + 0.6)
    mic = _place_mic(rng, size, max(start, end))
    a = _source_at(rng, size, mic, start)
    b = _source_at(rng, size, mic, end)
    points = int(np.clip(np.ceil(np.linalg.norm(b - a) / PATH_STEP) + 1, 2, 24))
    path = [a + (b - a) * t for t in np.linspace(0, 1, points)]
    rirs = _impulse_responses(room, mic, path, sr)

    # Треугольные веса соседних точек в каждый момент времени дают в сумме 1.
    position = np.linspace(0, points - 1, len(x))
    y = np.zeros(len(x))
    for i, rir in enumerate(rirs):
        weight = np.clip(1 - np.abs(position - i), 0, None)
        active = np.flatnonzero(weight)
        if not len(active):
            continue
        lo, hi = active[0], active[-1] + 1
        part = fftconvolve(x[lo:hi] * weight[lo:hi], rir)[: len(x) - lo]
        y[lo : lo + len(part)] += part
    return y, {
        "distance_start_m": round(start, 2),
        "distance_end_m": round(end, 2),
        "rt60_s": round(rt60, 2),
        "room_m": [round(float(v), 1) for v in size],
    }
