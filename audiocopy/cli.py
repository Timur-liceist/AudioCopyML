"""Командная строка."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from audiocopy import voice
from audiocopy.noise import DATASETS, SYNTHETIC, download_dataset
from audiocopy.pipeline import KINDS, Config, run

KIND_HELP = {
    "far": "источник отдалён от микрофона",
    "move": "источник движется",
    "noise": "добавлен фоновый шум",
    "voice": "изменён голос",
    "mix": "голос, расстояние и шум вместе",
}


def _names(value: str) -> list[str]:
    return [] if value == "none" else [v.strip() for v in value.split(",") if v.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="audiocopy", description="Размножение речевых записей для обучения распознавания речи"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="создать копии записей")
    r.add_argument("input", type=Path, help="аудиофайл или папка")
    r.add_argument("output", type=Path, help="папка для результата")
    for kind in KINDS:
        r.add_argument(f"--{kind}", type=int, default=1, metavar="N",
                       help=f"копий на запись: {KIND_HELP[kind]} (по умолчанию 1)")
    r.add_argument("--noise-dir", type=Path, action="append", default=[], metavar="ПАПКА",
                   help="папка со своими шумами, можно указать несколько раз")
    r.add_argument("--synthetic", type=_names, default=list(SYNTHETIC), metavar="СПИСОК",
                   help=f"встроенные шумы через запятую или none ({','.join(SYNTHETIC)})")
    r.add_argument("--snr", type=float, nargs=2, default=(5, 20), metavar=("ОТ", "ДО"),
                   help="насколько речь громче шума, дБ (5 20)")
    r.add_argument("--distance", type=float, nargs=2, default=(1, 6), metavar=("ОТ", "ДО"),
                   help="расстояние до микрофона, м (1 6)")
    r.add_argument("--voices", type=_names, default=list(voice.DEFAULT_PRESETS), metavar="СПИСОК",
                   help=f"голоса через запятую ({','.join(voice.PRESETS)})")
    r.add_argument("--transcripts", type=Path, help="CSV/TSV: имя файла, текст")
    r.add_argument("--sample-rate", type=int, default=16000, help="частота результата, Гц (16000)")
    r.add_argument("--no-original", action="store_true", help="не копировать исходники в результат")
    r.add_argument("--seed", type=int, default=0, help="одинаковый seed даёт одинаковый результат")
    r.add_argument("--workers", type=int, default=0, help="число процессов (половина ядер)")

    d = sub.add_parser("download-noises", help="скачать библиотеку реальных шумов")
    d.add_argument("dataset", choices=list(DATASETS),
                   help="; ".join(f"{k}: {v['size']}, {v['license']}" for k, v in DATASETS.items()))
    d.add_argument("--to", type=Path, default=Path("noises"), help="папка (noises)")

    sub.add_parser("gui", help="открыть окно приложения")
    return parser


def _run(args: argparse.Namespace) -> int:
    cfg = Config(
        input=args.input, output=args.output,
        copies={k: getattr(args, k) for k in KINDS},
        sample_rate=args.sample_rate, noise_dirs=args.noise_dir, synthetic=args.synthetic,
        snr=tuple(args.snr), distance=tuple(args.distance), voices=args.voices,
        transcripts=args.transcripts, keep_original=not args.no_original,
        seed=args.seed, workers=args.workers,
    )
    result = run(cfg, lambda done, total: print(f"\r{done}/{total}", end="", flush=True))
    print(f"\nСоздано файлов: {len(result.entries)}. Манифест: {result.manifest}")
    if result.without_text:
        print(f"Записей без текста: {result.without_text}")
    for name, error in result.errors:
        print(f"Ошибка в {name}: {error}", file=sys.stderr)
    return 1 if result.errors else 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # консоль Windows бывает не в UTF-8
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    args = build_parser().parse_args(argv)
    try:
        if args.command == "gui":
            from audiocopy.gui import main as gui_main

            gui_main()
            return 0
        if args.command == "download-noises":
            info = DATASETS[args.dataset]
            print(f"Скачиваю {args.dataset}: {info['size']}, лицензия {info['license']}")
            print(f"Готово, файлов: {download_dataset(args.dataset, args.to)}")
            return 0
        return _run(args)
    except (ValueError, OSError) as e:
        print(f"Ошибка: {e}", file=sys.stderr)
        return 2
