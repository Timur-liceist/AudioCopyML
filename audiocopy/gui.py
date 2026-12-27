"""Простое окно для запуска без командной строки."""

from __future__ import annotations

import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from audiocopy.cli import KIND_HELP
from audiocopy.pipeline import KINDS, Config, run


class App(ttk.Frame):
    def __init__(self, master: tk.Tk):
        super().__init__(master, padding=12)
        self.events: queue.Queue = queue.Queue()
        self.columnconfigure(1, weight=1)
        self.input = self._path_row(0, "Папка с записями")
        self.output = self._path_row(1, "Папка результата")
        self.noise = self._path_row(2, "Свои шумы (необязательно)")
        self.transcripts = self._path_row(3, "Тексты CSV (необязательно)", file=True)

        self.copies = {}
        for i, kind in enumerate(KINDS, 4):
            self.copies[kind] = self._number_row(i, f"Копий: {KIND_HELP[kind]}", 1, 0, 50, 1)
        self.snr_low = self._number_row(9, "Речь громче шума, от (дБ)", 5, -10, 40, 1)
        self.snr_high = self._number_row(10, "Речь громче шума, до (дБ)", 20, -10, 40, 1)
        self.near = self._number_row(11, "Расстояние, от (м)", 1, 0.5, 15, 0.5)
        self.far = self._number_row(12, "Расстояние, до (м)", 6, 0.5, 15, 0.5)

        self.bar = ttk.Progressbar(self)
        self.bar.grid(row=13, column=0, columnspan=3, sticky="ew", pady=(12, 4))
        self.status = tk.StringVar(value="Готово к запуску")
        ttk.Label(self, textvariable=self.status).grid(row=14, column=0, columnspan=2, sticky="w")
        self.button = ttk.Button(self, text="Создать копии", command=self.start)
        self.button.grid(row=14, column=2, sticky="e")

    def _path_row(self, row: int, label: str, file: bool = False) -> tk.StringVar:
        var = tk.StringVar()

        def choose() -> None:
            path = filedialog.askopenfilename() if file else filedialog.askdirectory()
            if path:
                var.set(path)

        ttk.Label(self, text=label).grid(row=row, column=0, sticky="w", pady=2)
        ttk.Entry(self, textvariable=var, width=50).grid(row=row, column=1, sticky="ew", padx=6)
        ttk.Button(self, text="Выбрать", command=choose).grid(row=row, column=2)
        return var

    def _number_row(self, row, label, value, low, high, step) -> tk.StringVar:
        var = tk.StringVar(value=str(value))
        ttk.Label(self, text=label).grid(row=row, column=0, sticky="w", pady=2)
        ttk.Spinbox(self, textvariable=var, from_=low, to=high, increment=step, width=8).grid(
            row=row, column=1, sticky="w", padx=6
        )
        return var

    def config_from_form(self) -> Config:
        if not self.input.get() or not self.output.get():
            raise ValueError("укажите папку с записями и папку результата")
        try:
            copies = {k: int(v.get()) for k, v in self.copies.items()}
            snr = (float(self.snr_low.get()), float(self.snr_high.get()))
            distance = (float(self.near.get()), float(self.far.get()))
        except ValueError:
            raise ValueError("в числовых полях должны быть числа") from None
        return Config(
            input=Path(self.input.get()), output=Path(self.output.get()), copies=copies,
            noise_dirs=[Path(self.noise.get())] if self.noise.get() else [],
            transcripts=Path(self.transcripts.get()) if self.transcripts.get() else None,
            snr=snr, distance=distance,
        )

    def start(self) -> None:
        try:
            cfg = self.config_from_form()
        except ValueError as e:
            messagebox.showerror("Проверьте поля", str(e))
            return
        self.button.state(["disabled"])
        self.status.set("Обработка")
        self.bar["value"] = 0
        threading.Thread(target=self._work, args=(cfg,), daemon=True).start()
        self.after(100, self._poll)

    def _work(self, cfg: Config) -> None:
        # tkinter нельзя трогать из другого потока, поэтому всё идёт через очередь
        try:
            result = run(cfg, lambda done, total: self.events.put(("progress", (done, total))))
            self.events.put(("done", result))
        except Exception as e:  # noqa: BLE001 - показываем пользователю
            self.events.put(("error", str(e)))

    def _poll(self) -> None:
        while not self.events.empty():
            kind, value = self.events.get()
            if kind == "progress":
                self.bar.configure(maximum=value[1], value=value[0])
                self.status.set(f"Обработано записей: {value[0]} из {value[1]}")
                continue
            self.button.state(["!disabled"])
            if kind == "error":
                self.status.set("Не удалось")
                messagebox.showerror("Ошибка", value)
            else:
                self.status.set(f"Создано файлов: {len(value.entries)}")
                if value.errors:
                    lines = "\n".join(f"{n}: {e}" for n, e in value.errors[:10])
                    messagebox.showwarning(f"Файлов с ошибками: {len(value.errors)}", lines)
            return
        self.after(100, self._poll)


def main() -> None:
    root = tk.Tk()
    root.title("AudioCopyML")
    App(root).pack(fill="both", expand=True)
    root.mainloop()
