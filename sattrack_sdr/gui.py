"""Графичен интерфейс на SatTrack (Tkinter).

Планировчикът работи във фонова нишка; прозорецът само чете `Scheduler.status`
и праща команди (старт, стоп, пауза, сверка, нов график). Всички бавни операции
(мрежа, радио, прогноза) вървят във фонови нишки, а резултатите се връщат през
опашка, за да не замръзва прозорецът.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import queue
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import tkinter as tk
from tkinter import messagebox, ttk
from tkinter.scrolledtext import ScrolledText
from zoneinfo import ZoneInfo

from sattrack_sdr import __version__, catalog
from sattrack_sdr.config import MODES, ConfigError, load_config
from sattrack_sdr.fmt import fmt_mhz
from sattrack_sdr.fsutil import read_json
from sattrack_sdr.logsetup import setup_logging
from sattrack_sdr.predict import Pass, Predictor, choose_non_overlapping
from sattrack_sdr.sources import DataStore

log = logging.getLogger("sattrack_sdr.gui")

STATE_TEXT = {
    "stopped": ("Автоматиката е спряна", "#6b7280"),
    "starting": ("Стартира…", "#2563eb"),
    "waiting": ("Изчаква следващото преминаване", "#15803d"),
    "paused": ("ПАУЗА — приемникът е свободен", "#c2410c"),
    "tracking": ("ЗАПИСВА", "#b91c1c"),
}

FONT = ("Segoe UI", 10)
FONT_BOLD = ("Segoe UI", 10, "bold")
FONT_BIG = ("Segoe UI", 22, "bold")
FONT_MID = ("Segoe UI", 13)
FONT_MONO = ("Consolas", 9)


def fmt_td(td: timedelta) -> str:
    s = max(0, int(td.total_seconds()))
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


class QueueHandler(logging.Handler):
    def __init__(self, q: queue.Queue):
        super().__init__()
        self.q = q
        self.setFormatter(logging.Formatter("%(asctime)s  %(message)s", "%H:%M:%S"))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.q.put(("log", record.levelno, self.format(record)))
        except Exception:
            pass


# --------------------------------------------------------------------------
# Небесна карта: хоризонт по края, зенит в центъра
# --------------------------------------------------------------------------

class SkyPlot(tk.Canvas):
    def __init__(self, master, size: int = 300):
        super().__init__(master, width=size, height=size, bg="white", highlightthickness=0)
        self.track: list[tuple[float, float]] = []
        self.pos: tuple[float, float] | None = None
        self.min_el: float | None = None
        self.title = ""
        self.bind("<Configure>", lambda e: self.redraw())

    def show(self, track=None, pos=None, min_el=None, title="") -> None:
        self.track, self.pos, self.min_el, self.title = track or [], pos, min_el, title
        self.redraw()

    def _geom(self):
        w, h = self.winfo_width(), self.winfo_height()
        top = 26  # място за заглавието
        return w / 2, top + (h - top) / 2, max(10, min(w, h - top) / 2 - 22)

    def _xy(self, el: float, az: float):
        cx, cy, R = self._geom()
        r = R * (90 - max(el, 0)) / 90
        a = math.radians(az)
        return cx + r * math.sin(a), cy - r * math.cos(a)

    def redraw(self) -> None:
        self.delete("all")
        cx, cy, R = self._geom()
        for el, dash in ((0, None), (30, (2, 3)), (60, (2, 3))):
            r = R * (90 - el) / 90
            self.create_oval(cx - r, cy - r, cx + r, cy + r, outline="#9ca3af", dash=dash)
            if el:
                self.create_text(cx + 3, cy - r + 7, text=f"{el}°", fill="#9ca3af", anchor="w",
                                 font=("Segoe UI", 7))
        if self.min_el:
            r = R * (90 - self.min_el) / 90
            self.create_oval(cx - r, cy - r, cx + r, cy + r, outline="#f59e0b", dash=(4, 2))
        self.create_line(cx - R, cy, cx + R, cy, fill="#e5e7eb")
        self.create_line(cx, cy - R, cx, cy + R, fill="#e5e7eb")
        for txt, dx, dy in (("С", 0, -R - 10), ("И", R + 10, 0), ("Ю", 0, R + 10), ("З", -R - 10, 0)):
            self.create_text(cx + dx, cy + dy, text=txt, fill="#374151", font=FONT_BOLD)
        if self.title:
            self.create_text(6, 4, text=self.title, anchor="nw", fill="#111827", font=FONT_BOLD)
        if len(self.track) >= 2:
            pts = [c for el, az in self.track for c in self._xy(el, az)]
            self.create_line(*pts, fill="#2563eb", width=2, smooth=True)
            for (el, az), col in ((self.track[0], "#16a34a"), (self.track[-1], "#dc2626")):
                x, y = self._xy(el, az)
                self.create_oval(x - 4, y - 4, x + 4, y + 4, fill=col, outline="")
        if self.pos and self.pos[0] > -5:
            x, y = self._xy(*self.pos)
            self.create_oval(x - 7, y - 7, x + 7, y + 7, fill="#dc2626", outline="white", width=2)


def fmt_mmss(s: float) -> str:
    s = max(0, int(s))
    return f"{s // 60}:{s % 60:02d}"


# --------------------------------------------------------------------------
# Времева линия на запис: къде в него има сигнал
# --------------------------------------------------------------------------

class SignalTimeline(tk.Canvas):
    """Whole recording on one strip: activity envelope, detected signals, playhead.

    Clicking calls on_seek(seconds).
    """
    COLORS = {"FM": "#16a34a", "tone": "#d97706"}

    def __init__(self, master, height: int, on_seek: Callable[[float], None]):
        super().__init__(master, height=height, bg="#f8fafc", highlightthickness=1,
                         highlightbackground="#d1d5db", cursor="hand2")
        self.on_seek = on_seek
        self.duration = 0.0
        self.sig: dict | None = None
        self.message = ""
        self.pos = 0.0
        self.bind("<Configure>", lambda e: self.redraw())
        self.bind("<Button-1>", self._click)

    def show(self, duration: float, sig: dict | None, message: str = "") -> None:
        self.duration, self.sig, self.message, self.pos = duration, sig, message, 0.0
        self.redraw()

    def set_position(self, pos: float) -> None:
        self.pos = pos
        self._draw_playhead()

    def _x(self, t: float) -> float:
        w = max(1, self.winfo_width() - 2)
        return 1 + w * t / self.duration if self.duration else 1

    def _click(self, e) -> None:
        if self.duration:
            w = max(1, self.winfo_width() - 2)
            self.on_seek(max(0.0, min(self.duration, (e.x - 1) / w * self.duration)))

    def redraw(self) -> None:
        self.delete("all")
        W, H = self.winfo_width(), self.winfo_height()
        axis_h = 14
        top, bot = 4, H - axis_h
        if self.duration <= 0:
            self.create_text(W / 2, H / 2, text=self.message or "Изберете запис с аудио",
                             fill="#6b7280", font=FONT)
            return
        sig = self.sig or {}
        act, step = sig.get("activity") or "", sig.get("activity_step_s") or 1.0
        for i, ch in enumerate(act):          # activity envelope (0-9 per second)
            v = int(ch)
            if v:
                y = bot - (bot - top) * v / 9
                self.create_rectangle(self._x(i * step), y, self._x((i + 1) * step), bot,
                                      fill="#93c5fd", outline="")
        for s in sig.get("segments") or []:   # detected signals: band on top, light area below
            x0, x1 = self._x(s["start"]), self._x(s["end"])
            x1 = max(x1, x0 + 3)
            col = self.COLORS.get(s.get("kind"), "#16a34a")
            self.create_rectangle(x0, top, x1, bot, fill="", outline=col, width=1)
            self.create_rectangle(x0, top, x1, top + 8, fill=col, outline="")
        self.create_line(0, bot, W, bot, fill="#9ca3af")
        span = self.duration / 60
        every = 1 if span <= 16 else 2 if span <= 32 else 5
        for m in range(every, int(span) + 1, every):
            x = self._x(m * 60)
            self.create_line(x, bot, x, bot + 4, fill="#6b7280")
            self.create_text(x, bot + 3, text=f"{m}:00", anchor="n", fill="#6b7280", font=("Segoe UI", 7))
        if self.message:
            self.create_text(6, top + 10, text=self.message, anchor="nw", fill="#6b7280", font=FONT)
        self._draw_playhead()

    def _draw_playhead(self) -> None:
        self.delete("playhead")
        if self.duration > 0:
            x = self._x(self.pos)
            self.create_line(x, 0, x, self.winfo_height(), fill="#dc2626", width=2, tags="playhead")


# --------------------------------------------------------------------------
# Главен прозорец
# --------------------------------------------------------------------------

class App:
    def __init__(self, root: tk.Tk, cfg):
        self.root = root
        self.cfg = cfg
        self.tz = ZoneInfo(cfg.station["timezone"])
        self.q: queue.Queue = queue.Queue()
        self.store = DataStore(cfg)
        self.sched = None
        self.thread: threading.Thread | None = None
        self.busy: set[str] = set()
        self.predictor: Predictor | None = None
        self.forecast: list[Pass] = []
        self.chosen: list[Pass] = []
        self.track_cache: dict[tuple[int, datetime], list[tuple[float, float]]] = {}
        self.records: list[dict[str, Any]] = []

        handler = QueueHandler(self.q)
        handler.setLevel(logging.INFO)
        logging.getLogger().addHandler(handler)

        root.title(f"SatTrack SDR {__version__} — {cfg.station['name']}")
        set_window_icon(root)
        self.sc = max(1.0, root.winfo_fpixels("1i") / 96.0)  # мащабиране на Windows (125 %, 150 %…)
        w = min(self.px(1120), root.winfo_screenwidth() - 40)
        h = min(self.px(860), int(root.winfo_screenheight() * 0.85))  # да не влиза под лентата на задачите
        root.geometry(f"{w}x{h}+20+10")
        root.minsize(min(self.px(900), w), min(self.px(640), h))
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        style = ttk.Style()
        from tkinter import font as tkfont
        row_h = tkfont.Font(root=root, font=FONT).metrics("linespace") + 10  # отчита мащабирането
        style.configure("Treeview", rowheight=row_h, font=FONT)
        style.configure("Treeview.Heading", font=FONT_BOLD)
        style.configure("TButton", padding=(10, 4))
        style.configure("Big.TButton", font=FONT_BOLD, padding=(14, 6))

        self._build()
        self.refresh_forecast()
        self.refresh_satellites()
        self.refresh_records()
        self.refresh_data_info()
        self.root.after(300, self._tick)
        log.info("SatTrack SDR е готов. Натиснете „Старт“ за автоматичен режим.")

    # ---------------- общи помощни ----------------
    def px(self, n: float) -> int:
        """Пиксели, съобразени с мащабирането на екрана."""
        return int(n * getattr(self, "sc", 1.0))

    def _columns(self, tree: ttk.Treeview, spec, stretch=()) -> None:
        for c, title, w in spec:
            tree.heading(c, text=title)
            tree.column(c, width=self.px(w), minwidth=self.px(min(w, 50)), anchor="w", stretch=c in stretch)

    @property
    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def state(self) -> str:
        return self.sched.status.get("state", "stopped") if self.running and self.sched else "stopped"

    def local(self, t: datetime, fmt: str = "%H:%M:%S") -> str:
        lt = t.astimezone(self.tz)
        if "%a" in fmt:  # дните на български, независимо от езика на Windows
            fmt = fmt.replace("%a", ("Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Нд")[lt.weekday()])
        return lt.strftime(fmt)

    def bg(self, name: str, fn: Callable[[], Any], done: Callable[[Any, Exception | None], None] | None = None):
        """Изпълнява fn във фонова нишка; done(резултат, грешка) се вика в главната нишка."""
        if name in self.busy:
            return
        self.busy.add(name)

        def run():
            try:
                res, err = fn(), None
            except Exception as e:  # noqa: BLE001 — показва се на потребителя
                res, err = None, e
                log.error("%s: %s", name, e)
            self.q.put(("done", name, done, res, err))

        threading.Thread(target=run, daemon=True).start()

    def _tick(self) -> None:
        try:
            while True:
                msg = self.q.get_nowait()
                if msg[0] == "log":
                    self._append_log(msg[1], msg[2])
                elif msg[0] == "done":
                    _, name, done, res, err = msg
                    self.busy.discard(name)
                    if done:
                        done(res, err)
                elif msg[0] == "out":
                    self._out(msg[1])
                elif msg[0] == "stopped":
                    self.refresh_records()
                    self.refresh_forecast()
        except queue.Empty:
            pass
        try:
            self._update_status()
        except Exception as e:  # интерфейсът не бива да спира заради грешка в показването
            log.debug("status: %s", e)
        self.root.after(500, self._tick)

    # ---------------- изграждане ----------------
    def _build(self) -> None:
        top = ttk.Frame(self.root, padding=(10, 8))
        top.pack(fill="x")
        self.dry_var = tk.BooleanVar(value=False)
        self.btn_close = ttk.Button(top, text="Изход", command=self.on_close)
        self.btn_close.pack(side="right", padx=(6, 0))
        self.btn_pause = ttk.Button(top, text="Пауза", command=self.toggle_pause)
        self.btn_pause.pack(side="right", padx=4)
        self.btn_stop = ttk.Button(top, text="■ Стоп", command=self.stop)
        self.btn_stop.pack(side="right", padx=4)
        self.btn_start = ttk.Button(top, text="▶ Старт", style="Big.TButton", command=self.start)
        self.btn_start.pack(side="right", padx=4)
        ttk.Checkbutton(top, text="Тест без приемник", variable=self.dry_var).pack(side="right", padx=12)
        # статусът се подрежда последен, за да се свие той, а не бутоните
        self.state_lbl = tk.Label(top, text="", font=("Segoe UI", 13, "bold"), fg="#6b7280", anchor="w")
        self.state_lbl.pack(side="left", fill="x", expand=True)

        paned = ttk.PanedWindow(self.root, orient="vertical")
        paned.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        self.nb = ttk.Notebook(paned)
        paned.add(self.nb, weight=4)

        logf = ttk.LabelFrame(paned, text="Журнал на събитията", padding=4)
        paned.add(logf, weight=1)
        self.log_txt = ScrolledText(logf, height=5, font=FONT_MONO, state="disabled", wrap="word")
        self.log_txt.pack(fill="both", expand=True)
        self.log_txt.tag_configure("warn", foreground="#b45309")
        self.log_txt.tag_configure("err", foreground="#b91c1c")

        self._build_status_tab()
        self._build_forecast_tab()
        self._build_sats_tab()
        self._build_records_tab()
        self._build_data_tab()
        self.nb.enable_traversal()  # Ctrl+Tab / Ctrl+Shift+Tab сменят разделите

    def _append_log(self, level: int, text: str) -> None:
        tag = "err" if level >= logging.ERROR else "warn" if level >= logging.WARNING else ""
        self.log_txt.configure(state="normal")
        self.log_txt.insert("end", text + "\n", tag)
        lines = int(self.log_txt.index("end-1c").split(".")[0])
        if lines > 1500:
            self.log_txt.delete("1.0", f"{lines - 1500}.0")
        self.log_txt.see("end")
        self.log_txt.configure(state="disabled")

    # ---------------- Статус ----------------
    def _build_status_tab(self) -> None:
        tab = ttk.Frame(self.nb, padding=12)
        self.nb.add(tab, text="  Статус  ")
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(1, weight=1)
        left = ttk.Frame(tab)
        left.grid(row=0, column=0, sticky="nsew")
        self.sky = SkyPlot(tab, self.px(270))
        self.sky.grid(row=0, column=1, sticky="ne", padx=(12, 0))
        bottom = ttk.Frame(tab)
        bottom.grid(row=1, column=0, columnspan=2, sticky="nsew", pady=(12, 0))

        self.st_title = tk.Label(left, text="—", font=FONT_BIG, anchor="w")
        self.st_title.pack(fill="x")
        self.st_sub = tk.Label(left, text="", font=FONT_MID, anchor="w", fg="#374151")
        self.st_sub.pack(fill="x", pady=(0, 6))

        grid = ttk.Frame(left)
        grid.pack(fill="x")
        self.st_vals: dict[str, tk.Label] = {}
        rows = [("freq", "Настроен на"), ("calc", "Изчислена"), ("offset", "Доплер"), ("el", "Височина"),
                ("az", "Азимут"), ("mode", "Режим"), ("audio", "Аудио файл")]
        for i, (key, name) in enumerate(rows):
            ttk.Label(grid, text=name + ":", font=FONT).grid(row=i, column=0, sticky="w", pady=1)
            lbl = tk.Label(grid, text="—", font=("Segoe UI", 12), anchor="w")
            lbl.grid(row=i, column=1, sticky="w", padx=10)
            self.st_vals[key] = lbl
        r = len(rows)
        ttk.Label(grid, text="SNR:", font=FONT).grid(row=r, column=0, sticky="w", pady=2)
        self.sm_bar = ttk.Progressbar(grid, maximum=40, length=260)
        self.sm_bar.grid(row=r, column=1, sticky="w", padx=10)
        self.sm_lbl = ttk.Label(grid, text="—")
        self.sm_lbl.grid(row=r, column=2, sticky="w")
        ttk.Label(grid, text="Преминаване:", font=FONT).grid(row=r + 1, column=0, sticky="w", pady=2)
        self.pass_bar = ttk.Progressbar(grid, maximum=1000, length=260)
        self.pass_bar.grid(row=r + 1, column=1, sticky="w", padx=10)
        self.pass_lbl = ttk.Label(grid, text="—")
        self.pass_lbl.grid(row=r + 1, column=2, sticky="w")

        ttk.Label(bottom, text="Следващи записи", font=FONT_BOLD).pack(anchor="w", pady=(0, 4))
        cols = ("when", "sat", "el", "mode", "freq")
        self.next_tree = ttk.Treeview(bottom, columns=cols, show="headings", height=5)
        self._columns(self.next_tree, (("when", "Кога", 170), ("sat", "Сателит", 200), ("el", "Макс.", 70),
                                       ("mode", "Режим", 70), ("freq", "Честота MHz", 110)), stretch=("sat",))
        self.next_tree.pack(fill="both", expand=True)

    def _pass_track(self, p: Pass) -> list[tuple[float, float]]:
        key = (p.sat.norad_id, p.aos)
        if key not in self.track_cache:
            pred = (self.sched.predictor if self.running and self.sched and self.sched.predictor
                    else self.predictor)
            if pred is None or not pred.has(p.sat.norad_id):
                return []
            pts, t = [], p.aos
            while t <= p.los:
                el, az, _ = pred.look(p.sat.norad_id, t)
                pts.append((el, az))
                t += timedelta(seconds=10)
            self.track_cache[key] = pts
        return self.track_cache[key]

    def _update_status(self) -> None:
        st = self.sched.status if self.running and self.sched else {"state": "stopped"}
        state = st.get("state", "stopped")
        text, color = STATE_TEXT.get(state, (state, "#000"))
        if self.running and self.sched and self.sched.dry_run:
            text += "  [dry-run]"
        self.state_lbl.configure(text=text, fg=color)

        self.btn_start.state(["disabled"] if self.running else ["!disabled"])
        self.btn_stop.state(["!disabled"] if self.running else ["disabled"])
        self.btn_pause.state(["!disabled"] if self.running else ["disabled"])
        paused = self.running and self.sched.controls.paused
        self.btn_pause.configure(text="▶ Продължи" if paused else "❚❚ Пауза")
        self.btn_listen.state(["disabled"] if self.running and not paused else ["!disabled"])

        now = datetime.now(timezone.utc)
        min_el = self.cfg.section("passes")["min_elevation_deg"]
        v = self.st_vals
        if state == "tracking":
            p: Pass = st["pass"]
            live = st.get("live") or {}
            now = st.get("now", now)
            self.st_title.configure(text=p.sat.name, fg="#b91c1c")
            self.st_sub.configure(text=f"Записва до {self.local(p.los)}  •  макс. {p.max_elevation_deg:.0f}°")
            if live:
                sent = live.get("sent")
                thr = self.cfg.doppler_params(p.sat.mode)["threshold_hz"]
                if sent:
                    v["freq"].configure(text=f"{fmt_mhz(sent)} MHz")
                    v["calc"].configure(text=f"{fmt_mhz(live['freq'])} MHz   (разлика {sent - live['freq']:+.0f} Hz,"
                                             f" нова честота се праща при > {thr} Hz)")
                else:
                    v["freq"].configure(text="—")
                    v["calc"].configure(text=f"{fmt_mhz(live['freq'])} MHz")
                v["offset"].configure(text=f"{live['offset']:+.0f} Hz")
                v["el"].configure(text=f"{live['el']:.1f}°")
                v["az"].configure(text=f"{live['az']:.0f}°")
                sm = live.get("smeter")
                self.sm_bar["value"] = sm or 0
                self.sm_lbl.configure(text="—" if sm is None else f"{sm:.1f} dB")
                v["audio"].configure(text=Path(live["audio"]).name if live.get("audio") else "без запис")
            v["mode"].configure(text=f"{p.sat.mode}  ({fmt_mhz(p.sat.frequency_hz)} MHz номинално)")
            total = max(1.0, (p.los - p.aos).total_seconds())
            done = (now - p.aos).total_seconds()
            self.pass_bar["value"] = max(0, min(1000, 1000 * done / total))
            self.pass_lbl.configure(text=f"остават {fmt_td(p.los - now)}")
            pos = (live["el"], live["az"]) if live else None
            self.sky.show(self._pass_track(p), pos, min_el, f"{p.sat.name} — сега")
        else:
            nxt: Pass | None = st.get("next") if state in ("waiting", "paused") else None
            if nxt is None and not self.running:
                nxt = next((p for p in self.chosen if p.los > now + timedelta(seconds=60)), None)
            for lbl in v.values():
                lbl.configure(text="—")
            self.sm_bar["value"] = 0
            self.sm_lbl.configure(text="—")
            self.pass_bar["value"] = 0
            if nxt and nxt.in_progress(now):
                self.st_title.configure(text=f"Над нас: {nxt.sat.name}", fg="#c2410c")
                self.st_sub.configure(text=f"преминава в момента, до {self.local(nxt.los, '%H:%M')} "
                                           f"(още {fmt_td(nxt.los - now)})  •  макс. {nxt.max_elevation_deg:.0f}°"
                                           + ("" if self.running else "  •  натиснете ▶ Старт за запис"))
                v["mode"].configure(text=f"{nxt.sat.mode}  {fmt_mhz(nxt.sat.frequency_hz)} MHz")
                self.pass_lbl.configure(text="")
                pos = None
                pred = self.predictor
                if pred and pred.has(nxt.sat.norad_id):
                    el, az, _ = pred.look(nxt.sat.norad_id, now)
                    pos = (el, az)
                self.sky.show(self._pass_track(nxt), pos, min_el, f"{nxt.sat.name} — сега")
            elif nxt:
                self.st_title.configure(text=f"Следва: {nxt.sat.name}", fg="#111827")
                wait = nxt.aos - now
                self.st_sub.configure(text=f"в {self.local(nxt.aos, '%H:%M')} (след {fmt_td(wait)})  •  "
                                           f"макс. {nxt.max_elevation_deg:.0f}°  •  "
                                           f"{fmt_td(nxt.los - nxt.aos)} мин")
                v["mode"].configure(text=f"{nxt.sat.mode}  {fmt_mhz(nxt.sat.frequency_hz)} MHz")
                self.pass_lbl.configure(text="")
                self.sky.show(self._pass_track(nxt), None, min_el,
                              f"{nxt.sat.name} — {self.local(nxt.aos, '%H:%M')}")
            else:
                self.st_title.configure(text="Няма предстоящи записи", fg="#111827")
                self.st_sub.configure(text="Обновете данните или намалете минималната височина.")
                self.sky.show([], None, min_el)

        upcoming = (list(self.sched.schedule) if self.running and self.sched
                    else [p for p in self.chosen if p.los > now + timedelta(seconds=60)])[:8]
        ids = [f"{p.sat.norad_id}-{p.aos.timestamp():.0f}" for p in upcoming]
        if ids != list(self.next_tree.get_children()):
            self.next_tree.delete(*self.next_tree.get_children())
            for iid, p in zip(ids, upcoming):
                self.next_tree.insert("", "end", iid=iid, values=(
                    self.local(p.aos, "%a %d.%m  %H:%M"), p.sat.name, f"{p.max_elevation_deg:.0f}°",
                    p.sat.mode, f"{fmt_mhz(p.sat.frequency_hz)}"))

    # ---------------- Управление ----------------
    def start(self) -> None:
        if self.running:
            return
        from sattrack_sdr.app import build_scheduler
        try:
            sched = build_scheduler(self.cfg, dry_run=self.dry_var.get(), keyboard=False)
        except Exception as e:
            messagebox.showerror("SatTrack SDR", f"Не може да стартира: {e}")
            return
        self.sched = sched

        def run():
            try:
                sched.run()
            except Exception:
                log.exception("Автоматиката спря с грешка")
            finally:
                try:
                    sched.radio.close()
                except Exception:
                    pass
                self.q.put(("stopped",))

        self.thread = threading.Thread(target=run, name="scheduler", daemon=True)
        self.thread.start()
        log.info("Автоматиката е стартирана%s.", " (dry-run)" if self.dry_var.get() else "")

    def stop(self, wait: bool = False) -> None:
        if not self.running:
            return
        if self.state() == "tracking" and not wait and not messagebox.askyesno(
                "SatTrack SDR", "В момента се записва преминаване. Да се спре ли записът?"):
            return
        self.sched.controls.quit = True
        log.info("Спиране на автоматиката…")
        if wait:
            self.thread.join(timeout=15)

    def toggle_pause(self) -> None:
        if not self.running:
            return
        c = self.sched.controls
        if c.paused:
            c.resume()
        else:
            if self.state() == "tracking" and not messagebox.askyesno(
                    "SatTrack SDR", "Тече запис. Пауза ще го прекъсне. Продължаване?"):
                return
            c.pause()

    def on_close(self) -> None:
        if self.running:
            if not messagebox.askyesno("SatTrack SDR", "Автоматиката работи. Да се спре ли и да се затвори?"):
                return
            self.stop(wait=True)
        self.player.stop()
        self.root.destroy()

    def _after_settings_change(self) -> None:
        """Нов график: в работещия планировчик и в прогнозата на прозореца."""
        if self.running and self.sched:
            self.sched.request_reload()
        self.track_cache.clear()
        self.refresh_forecast()

    # ---------------- Прогноза ----------------
    def _build_forecast_tab(self) -> None:
        tab = ttk.Frame(self.nb, padding=10)
        self.nb.add(tab, text="  Прогноза  ")
        bar = ttk.Frame(tab)
        bar.pack(fill="x", pady=(0, 8))
        ttk.Label(bar, text="Мин. височина на запис:").pack(side="left")
        self.minel_var = tk.IntVar(value=int(self.cfg.section("passes")["min_elevation_deg"]))
        ttk.Spinbox(bar, from_=0, to=90, increment=5, width=5, textvariable=self.minel_var).pack(side="left", padx=4)
        ttk.Label(bar, text="°").pack(side="left")
        ttk.Button(bar, text="Запази", command=self.save_min_el).pack(side="left", padx=(6, 20))
        ttk.Label(bar, text="Часове напред:").pack(side="left")
        self.hours_var = tk.IntVar(value=int(self.cfg.section("passes")["horizon_hours"]))
        ttk.Spinbox(bar, from_=6, to=96, increment=6, width=5, textvariable=self.hours_var).pack(side="left", padx=4)
        self.showall_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar, text="Покажи и ниските", variable=self.showall_var,
                        command=self.refresh_forecast).pack(side="left", padx=16)
        ttk.Button(bar, text="⟳ Преизчисли", command=self.refresh_forecast).pack(side="left")
        self.fc_info = ttk.Label(tab, text="", foreground="#4b5563")
        self.fc_info.pack(side="bottom", anchor="w", pady=(6, 0))

        body = ttk.Frame(tab)
        body.pack(fill="both", expand=True)
        cols = ("date", "aos", "tca", "los", "el", "dur", "sat", "freq", "mode", "rec")
        self.fc_tree = ttk.Treeview(body, columns=cols, show="headings", selectmode="browse")
        self._columns(self.fc_tree, (("date", "Дата", 80), ("aos", "Начало", 62), ("tca", "Връх", 55),
                                     ("los", "Край", 55), ("el", "Макс.", 55), ("dur", "Мин.", 45),
                                     ("sat", "Сателит", 150), ("freq", "MHz", 90), ("mode", "Режим", 58),
                                     ("rec", "Запис", 115)), stretch=("sat",))
        sb = ttk.Scrollbar(body, orient="vertical", command=self.fc_tree.yview)
        self.fc_tree.configure(yscrollcommand=sb.set)
        self.fc_tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="left", fill="y")
        self.fc_tree.tag_configure("rec", foreground="#15803d")
        self.fc_tree.tag_configure("skip", foreground="#9ca3af")
        self.fc_tree.bind("<<TreeviewSelect>>", self._on_fc_select)
        self.fc_sky = SkyPlot(body, self.px(250))
        self.fc_sky.pack(side="left", fill="both", padx=(10, 0))

    def save_min_el(self) -> None:
        try:
            v = int(self.minel_var.get())
            self.cfg.save_value(["passes", "min_elevation_deg"], v)
        except (ValueError, tk.TclError, ConfigError) as e:
            messagebox.showerror("SatTrack SDR", f"Невалидна стойност: {e}")
            return
        log.info("Минималната височина е %d° (записано в config.json).", v)
        self._after_settings_change()

    def refresh_forecast(self) -> None:
        cfg = self.cfg
        try:
            hours = int(self.hours_var.get())
        except (tk.TclError, ValueError):
            hours = cfg.section("passes")["horizon_hours"]
        show_all = self.showall_var.get()
        self.fc_info.configure(text="изчислява…")

        def work():
            tle = self.store.load_tle_text()
            if not tle:
                raise RuntimeError("няма TLE — обновете данните")
            sel = catalog.load_selection(cfg)
            pred = Predictor(cfg.station, tle)
            p = cfg.section("passes")
            allp = pred.passes(sel, datetime.now(timezone.utc), hours, 0 if show_all else p["min_elevation_deg"])
            eligible = [x for x in allp if x.max_elevation_deg >= p["min_elevation_deg"]]
            chosen = choose_non_overlapping(eligible, p["overlap_rule"], p["prestart_s"], p["priority_norad"])
            return pred, allp, chosen

        def done(res, err):
            if err:
                self.fc_info.configure(text=f"Грешка: {err}")
                return
            self.predictor, self.forecast, self.chosen = res
            min_el = cfg.section("passes")["min_elevation_deg"]
            chosen_ids = {id(x) for x in self.chosen}
            self.fc_tree.delete(*self.fc_tree.get_children())
            for i, p in enumerate(self.forecast):
                if id(p) in chosen_ids and p.in_progress(datetime.now(timezone.utc)):
                    rec, tag = "▶ тече сега", "rec"
                elif id(p) in chosen_ids:
                    rec, tag = "✓ запис", "rec"
                elif p.max_elevation_deg < min_el:
                    rec, tag = "под прага", "skip"
                else:
                    rec, tag = "припокриване", "skip"
                self.fc_tree.insert("", "end", iid=str(i), tags=(tag,), values=(
                    self.local(p.aos, "%a %d.%m"), self.local(p.aos, "%H:%M"), self.local(p.tca, "%H:%M"),
                    self.local(p.los, "%H:%M"), f"{p.max_elevation_deg:.0f}°", f"{p.duration_s / 60:.0f}",
                    p.sat.name, f"{fmt_mhz(p.sat.frequency_hz)}", p.sat.mode, rec))
            self.fc_info.configure(text=f"{len(self.chosen)} преминавания за запис от {len(self.forecast)} показани.  "
                                        "Изберете ред, за да видите траекторията.")
            first = next((str(i) for i, p in enumerate(self.forecast) if id(p) in chosen_ids), None)
            if first:
                self.fc_tree.selection_set(first)
                self.fc_tree.see(first)

        self.bg("Прогноза", work, done)

    def _on_fc_select(self, _e=None) -> None:
        sel = self.fc_tree.selection()
        if not sel:
            return
        p = self.forecast[int(sel[0])]
        self.fc_sky.show(self._pass_track(p), None, self.cfg.section("passes")["min_elevation_deg"],
                         f"{p.sat.name} {self.local(p.aos, '%d.%m %H:%M')}")

    # ---------------- Сателити ----------------
    def _build_sats_tab(self) -> None:
        tab = ttk.Frame(self.nb, padding=10)
        self.nb.add(tab, text="  Сателити  ")
        bar = ttk.Frame(tab)
        bar.pack(fill="x", pady=(0, 8))
        ttk.Button(bar, text="Включи / изключи избрания", command=self.toggle_sat).pack(side="left")
        self.sat_info = tk.Label(bar, text="", font=FONT, fg="#4b5563")
        self.sat_info.pack(side="left", padx=12)

        cols = ("on", "norad", "name", "freq", "mode", "heard", "src", "tx")
        self.sat_tree = ttk.Treeview(tab, columns=cols, show="headings", selectmode="browse")
        self._columns(self.sat_tree, (("on", "Вкл.", 45), ("norad", "NORAD", 65), ("name", "Сателит", 165),
                                      ("freq", "MHz", 90), ("mode", "Режим", 58), ("heard", "Чут 24 ч", 75),
                                      ("src", "Източник", 75), ("tx", "Предавател (SatNOGS)", 300)),
                      stretch=("tx",))
        self.sat_tree.pack(fill="both", expand=True)
        self.sat_tree.tag_configure("off", foreground="#9ca3af")
        self.sat_tree.bind("<Double-1>", lambda e: self.toggle_sat())
        ttk.Label(tab, foreground="#4b5563", wraplength=1000, justify="left", text=(
            "Списъкът се съставя автоматично при всяка сверка: активни предаватели в разрешените обхвати "
            "от SatNOGS DB, подредени по доклади „чут“ в AMSAT status. Двоен клик включва или изключва "
            "сателит (записва се в config.json). Честота и режим на ръка се задават в "
            "config.json → satellites.overrides."
        )).pack(fill="x", pady=(8, 0))

    def refresh_satellites(self) -> None:
        data = read_json(catalog.selection_path(self.cfg), {}) or {}
        sel = [catalog.SatEntry(**s) for s in data.get("selection", [])]
        self.sat_tree.delete(*self.sat_tree.get_children())
        for s in sel:
            self.sat_tree.insert("", "end", iid=str(s.norad_id), tags=(() if s.enabled else ("off",)), values=(
                "✓" if s.enabled else "—", s.norad_id, s.name, f"{fmt_mhz(s.frequency_hz)}", s.mode,
                "-" if s.activity is None else s.activity,
                {"manual": "ръчен", "weather": "метео"}.get(s.source, "авто"), s.transmitter or ""))
        on = sum(1 for s in sel if s.enabled)
        upd = data.get("updated")
        when = f", обновен {self.local(datetime.fromisoformat(upd), '%d.%m %H:%M')}" if upd else ""
        self.sat_info.configure(text=f"{len(sel)} сателита, {on} включени{when}")

    def _rebuild_selection(self) -> None:
        catalog.update_selection(self.cfg, self.store.load_transmitters(), self.store.load_activity(),
                                 self.store.load_tle_text())

    def toggle_sat(self) -> None:
        sel = self.sat_tree.selection()
        if not sel:
            return
        norad = int(sel[0])
        currently_on = self.sat_tree.set(sel[0], "on") == "✓"
        overrides = [dict(o) for o in self.cfg.section("satellites").get("overrides", [])]
        o = next((x for x in overrides if x["norad_id"] == norad), None)
        if o is None:
            overrides.append({"norad_id": norad, "enabled": not currently_on})
        else:
            o["enabled"] = not currently_on
            if set(o) == {"norad_id", "enabled"} and o["enabled"]:
                overrides.remove(o)  # само „включен“ — не е нужна ръчна настройка
        try:
            self.cfg.save_value(["satellites", "overrides"], overrides)
            self._rebuild_selection()
        except Exception as e:
            messagebox.showerror("SatTrack SDR", str(e))
            return
        log.info("%s е %s.", self.sat_tree.set(sel[0], "name"), "изключен" if currently_on else "включен")
        self.refresh_satellites()
        self.sat_tree.selection_set(str(norad))
        self._after_settings_change()

    # ---------------- Записи ----------------
    def _build_records_tab(self) -> None:
        from sattrack_sdr.player import Player
        self.player = Player()
        self.rec_sig: dict | None = None        # signals of the selected record
        self.rec_start: datetime | None = None  # its start time (for clock time of a position)
        self._play_job: str | None = None
        tab = ttk.Frame(self.nb, padding=10)
        self.nb.add(tab, text="  Записи  ")
        bar = ttk.Frame(tab)
        bar.pack(fill="x", pady=(0, 8))
        self.btn_play = ttk.Button(bar, text="▶ Пусни", width=10, command=self.play)
        self.btn_play.pack(side="left")
        ttk.Button(bar, text="■ Спри", command=self.stop_play).pack(side="left", padx=4)
        ttk.Button(bar, text="⏮ Предишен сигнал", command=lambda: self.jump_signal(-1)).pack(side="left", padx=(12, 4))
        ttk.Button(bar, text="Следващ сигнал ⏭", command=lambda: self.jump_signal(1)).pack(side="left", padx=4)
        self.btn_sstv = ttk.Button(bar, text="🖼 SSTV", command=self.show_sstv)
        self.btn_sstv.pack(side="left", padx=(12, 4))
        self.btn_lrpt = ttk.Button(bar, text="🛰 LRPT", command=self.show_lrpt)
        self.btn_lrpt.pack(side="left", padx=4)
        ttk.Button(bar, text="Отвори в плейър", command=self.open_player).pack(side="left", padx=(12, 4))
        ttk.Button(bar, text="Папка", command=self.open_folder).pack(side="left", padx=4)
        ttk.Button(bar, text="⟳ Обнови", command=self.refresh_records).pack(side="right")
        ttk.Button(bar, text="🗑 Изтрий", command=self.delete_record).pack(side="right", padx=(0, 16))

        tl = ttk.Frame(tab)
        tl.pack(side="bottom", fill="x", pady=(8, 0))
        info = ttk.Frame(tl)
        info.pack(fill="x")
        self.tl_info = ttk.Label(info, text="", font=FONT)
        self.tl_info.pack(side="left")
        self.tl_pos = ttk.Label(info, text="", font=FONT_BOLD)
        self.tl_pos.pack(side="right")
        self.timeline = SignalTimeline(tl, height=self.px(70), on_seek=self.seek_play)
        self.timeline.pack(fill="x", pady=(2, 0))

        paned = ttk.PanedWindow(tab, orient="horizontal")
        paned.pack(fill="both", expand=True)
        cols = ("when", "sat", "el", "mode", "smax", "status", "audio", "sig")
        self.rec_tree = ttk.Treeview(paned, columns=cols, show="headings", selectmode="browse")
        self._columns(self.rec_tree, (("when", "Начало", 130), ("sat", "Сателит", 140), ("el", "Макс.", 55),
                                      ("mode", "Режим", 58), ("smax", "SNR макс.", 75), ("status", "Статус", 90),
                                      ("audio", "Аудио", 55), ("sig", "Сигнали", 85)), stretch=("sat",))
        self.rec_tree.tag_configure("bad", foreground="#c2410c")
        self.rec_tree.bind("<<TreeviewSelect>>", self._on_rec_select)
        self.rec_tree.bind("<Double-1>", lambda e: self.play())
        self.rec_tree.bind("<Delete>", lambda e: self.delete_record())
        paned.add(self.rec_tree, weight=3)
        self.rec_detail = ScrolledText(paned, font=FONT_MONO, width=48, state="disabled")
        paned.add(self.rec_detail, weight=2)

    @staticmethod
    def _sig_text(sig: dict | None) -> str:
        from sattrack_sdr.signals import summary
        if sig is None:
            return "…"
        n, total = summary(sig)
        return f"{n} · {total:.0f} s" if n else "няма"

    def refresh_records(self) -> None:
        from sattrack_sdr import signals
        idx = read_json(self.cfg.data_dir / "index.json", {}) or {}
        self.records = list(reversed(idx.get("passes", [])))
        self.rec_tree.delete(*self.rec_tree.get_children())
        status_bg = {"complete": "завършен", "incomplete": "непълен", "aborted": "прекъснат",
                     "in_progress": "записва"}
        pending = []
        for i, r in enumerate(self.records):
            rec = read_json(self.cfg.data_dir / r["file"], {}) or {}
            audio = rec.get("audio_file")
            has_audio = bool(audio) and self.cfg.path(audio).exists()
            sig_txt = "—"
            if has_audio and rec.get("status") != "in_progress":
                sig = signals.cached(rec, self.cfg.path(audio))
                sig_txt = self._sig_text(sig)
                if sig is None:
                    pending.append(r["file"])
            start = r.get("start") or ""
            when = start[:16].replace("T", "  ") if start else "?"
            self.rec_tree.insert("", "end", iid=str(i), tags=(() if r.get("status") == "complete" else ("bad",)),
                                 values=(when, r.get("satellite"), f"{r.get('max_elevation_deg') or 0:.0f}°",
                                         r.get("mode"), f"{r['snr_max']:.0f} dB" if r.get("snr_max") is not None else "—",
                                         status_bg.get(r.get("status"), r.get("status")),
                                         "✓" if has_audio else "—", sig_txt))
        if pending:
            self._analyze_pending(pending)

    def _analyze_pending(self, files: list[str], job: str = "signals") -> None:
        """Find signals in recordings that have not been analysed yet (background, one by one)."""
        from sattrack_sdr.signals import analyze_record

        def work():
            out = {}
            for f in files:
                try:
                    out[f] = analyze_record(self.cfg, self.cfg.data_dir / f)
                except Exception as e:  # noqa: BLE001 — a broken file must not stop the rest
                    log.warning("Анализ на %s: %s", f, e)
            return out

        def done(res, err):
            for i, r in enumerate(self.records):
                if res and r["file"] in res and self.rec_tree.exists(str(i)):
                    self.rec_tree.set(str(i), "sig", self._sig_text(res[r["file"]]) if res[r["file"]] else "—")
            f = self._selected_file()
            if res and res.get(f) and self.rec_sig is None and self.player.path is not None:
                self.rec_sig = res[f]          # keep playing; just draw the result
                self._show_signals()
                self._update_play_ui()

        self.bg(job, work, done)

    def _selected_file(self) -> str | None:
        sel = self.rec_tree.selection()
        return self.records[int(sel[0])]["file"] if sel else None

    def _selected_record(self) -> dict | None:
        f = self._selected_file()
        return (read_json(self.cfg.data_dir / f, {}) or {}) if f else None

    def _selected_audio(self) -> Path | None:
        rec = self._selected_record()
        if not rec or not rec.get("audio_file"):
            messagebox.showinfo("SatTrack SDR", "Този запис няма аудио файл.")
            return None
        p = self.cfg.path(rec["audio_file"])
        if not p.exists():
            messagebox.showinfo("SatTrack SDR", f"Файлът липсва: {p}")
            return None
        return p

    def _on_rec_select(self, _e=None) -> None:
        rec = self._selected_record()
        self.rec_detail.configure(state="normal")
        self.rec_detail.delete("1.0", "end")
        if rec:
            shown = dict(rec)
            if isinstance(shown.get("signals"), dict):   # the activity envelope is long and unreadable
                shown["signals"] = {k: v for k, v in shown["signals"].items() if k != "activity"}
            self.rec_detail.insert("end", json.dumps(shown, ensure_ascii=False, indent=2))
        self.rec_detail.configure(state="disabled")
        self._load_timeline(rec)

    def _load_timeline(self, rec: dict | None) -> None:
        from sattrack_sdr import signals
        self.player.unload()
        self.rec_sig = None
        self.rec_start = None
        self.tl_pos.configure(text="")
        audio = self.cfg.path(rec["audio_file"]) if rec and rec.get("audio_file") else None
        if not audio or not audio.exists():
            self.timeline.show(0, None, "Няма аудио файл" if rec else "")
            self.tl_info.configure(text="")
            self._update_play_ui()
            return
        try:
            self.player.load(audio)
        except Exception as e:  # noqa: BLE001
            self.timeline.show(0, None, f"Файлът не може да се отвори: {e}")
            return
        try:
            self.rec_start = datetime.fromisoformat(rec["start"]) if rec.get("start") else None
        except ValueError:
            pass
        if rec.get("status") == "in_progress":
            self.timeline.show(self.player.duration, None, "Записът тече — анализът ще е след края му")
            self.tl_info.configure(text="")
        else:
            self.rec_sig = signals.cached(rec, audio)
            if self.rec_sig is None:
                self.timeline.show(self.player.duration, None, "Търсене на сигнали…")
                self.tl_info.configure(text="")
                f = self._selected_file()
                self._analyze_pending([f], job=f"signals:{f}")
            else:
                self._show_signals()
        self._update_play_ui()

    def _show_signals(self) -> None:
        from sattrack_sdr.signals import summary
        segs = self.rec_sig.get("segments") or []
        n, total = summary(self.rec_sig)
        self.timeline.show(self.player.duration, self.rec_sig,
                           "" if n else "Не са открити сигнали — само шум")
        kinds = {s["kind"] for s in segs}
        legend = "   ■ зелено: FM сигнал (шумът затихва)" if "FM" in kinds else ""
        legend += "   ■ оранжево: носеща / тон" if "tone" in kinds else ""
        self.tl_info.configure(text=(f"Сигнали: {n}, общо {total:.0f} s.{legend}   "
                                     "Щракнете върху лентата, за да слушате от там.") if n else "")

    # --- playback ---
    def _update_play_ui(self) -> None:
        playing = self.player.playing
        self.btn_play.configure(text="⏸ Пауза" if playing else "▶ Пусни")
        pos, dur = self.player.position, self.player.duration
        self.timeline.set_position(pos)
        if dur:
            clock = f"   ({self.local(self.rec_start + timedelta(seconds=pos))})" if self.rec_start else ""
            self.tl_pos.configure(text=f"{fmt_mmss(pos)} / {fmt_mmss(dur)}{clock}")
        if playing and self._play_job is None:
            self._play_job = self.root.after(100, self._play_tick)

    def _play_tick(self) -> None:
        self._play_job = None
        self._update_play_ui()

    def _start_playback(self, start: float | None = None) -> None:
        if self.player.path is None:
            if self._selected_audio() is None:
                return
            self._on_rec_select()
        try:
            self.player.play(start)
            log.info("Възпроизвежда се %s от %s", self.player.path.name, fmt_mmss(self.player.position))
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("SatTrack SDR", f"Не може да се пусне: {e}")
        self._update_play_ui()

    def play(self) -> None:
        """Play / pause toggle."""
        if self.player.playing:
            self.player.stop()
            self._update_play_ui()
        else:
            self._start_playback()

    def seek_play(self, seconds: float) -> None:
        self._start_playback(seconds)

    def jump_signal(self, direction: int) -> None:
        """Play from 1 s before the next (+1) or previous (-1) detected signal."""
        segs = (self.rec_sig or {}).get("segments") or []
        if not segs:
            messagebox.showinfo("SatTrack SDR", "В този запис не са открити сигнали." if self.rec_sig
                                else "Изберете запис с аудио (анализът може още да тече).")
            return
        pos = self.player.position
        starts = [max(0.0, s["start"] - 1.0) for s in segs]
        if direction > 0:
            nxt = [t for t in starts if t > pos + 0.5]
            target = nxt[0] if nxt else starts[0]
        else:
            prv = [t for t in starts if t < pos - 1.5]
            target = prv[-1] if prv else starts[-1]
        self._start_playback(target)

    # --- SSTV ---
    def show_sstv(self) -> None:
        """Decode the selected recording's SSTV pictures (once) and show them."""
        from sattrack_sdr import sstv
        f = self._selected_file()
        if not f:
            messagebox.showinfo("SatTrack SDR", "Изберете запис от списъка.")
            return
        rec = self._selected_record() or {}
        old = rec.get("sstv") or {}
        audio = self.cfg.path(rec["audio_file"]) if rec.get("audio_file") else None
        have_pngs = old.get("images") and all(self.cfg.path(i["file"]).exists() for i in old["images"])
        if old.get("version") == sstv.VERSION and (have_pngs or not old.get("images")) and (
                not audio or not audio.exists() or old.get("audio_size") == audio.stat().st_size):
            self._sstv_result(rec, old)           # already decoded (the WAV may be gone by now)
            return
        if not audio or not audio.exists():
            messagebox.showinfo("SatTrack SDR", "Този запис няма аудио файл.")
            return
        if rec.get("status") == "in_progress":
            messagebox.showinfo("SatTrack SDR", "Записът още тече. Декодирането е възможно след края му.")
            return
        self.btn_sstv.state(["disabled"])
        self.btn_sstv.configure(text="Декодиране…")

        def done(res, err):
            self.btn_sstv.state(["!disabled"])
            self.btn_sstv.configure(text="🖼 SSTV")
            if err:
                messagebox.showerror("SatTrack SDR", f"SSTV декодирането не успя: {err}")
            elif res is not None:
                self._sstv_result(read_json(self.cfg.data_dir / f, {}) or rec, res)

        self.bg(f"sstv:{f}", lambda: sstv.decode_record(self.cfg, self.cfg.data_dir / f), done)

    def _sstv_result(self, rec: dict, res: dict) -> None:
        if not res.get("images"):
            messagebox.showinfo("SatTrack SDR", "В този запис не е открито SSTV изображение (Robot36).")
            return
        self.open_sstv_viewer(rec, res["images"])

    # --- Meteor LRPT ---
    def show_lrpt(self) -> None:
        """Decode the selected Meteor pass (once; it takes minutes) and show the pictures."""
        from sattrack_sdr import lrpt
        f = self._selected_file()
        if not f:
            messagebox.showinfo("SatTrack SDR", "Изберете запис от списъка.")
            return
        rec = self._selected_record() or {}
        old = rec.get("lrpt") or {}
        iq = self.cfg.path(rec["iq_file"]) if rec.get("iq_file") else None
        have_pngs = old.get("images") and all(self.cfg.path(i["file"]).exists() for i in old["images"])
        if old.get("version") == lrpt.VERSION and (have_pngs or not old.get("images")) and (
                not iq or not iq.exists() or old.get("iq_size") == iq.stat().st_size):
            self._lrpt_result(rec, old)
            return
        if rec.get("mode") != "LRPT" or not iq or not iq.exists():
            messagebox.showinfo("SatTrack SDR", "LRPT снимки има само в записите на Meteor (режим LRPT) "
                                "с IQ файл.")
            return
        if rec.get("status") == "in_progress":
            messagebox.showinfo("SatTrack SDR", "Записът още тече. Декодирането е възможно след края му.")
            return
        self.btn_lrpt.state(["disabled"])
        self.btn_lrpt.configure(text="Декодиране…")

        def done(res, err):
            self.btn_lrpt.state(["!disabled"])
            self.btn_lrpt.configure(text="🛰 LRPT")
            if err:
                messagebox.showerror("SatTrack SDR", f"LRPT декодирането не успя: {err}")
            elif res is not None:
                self._lrpt_result(read_json(self.cfg.data_dir / f, {}) or rec, res)

        self.bg(f"lrpt:{f}", lambda: lrpt.decode_record(self.cfg, self.cfg.data_dir / f), done)

    def _lrpt_result(self, rec: dict, res: dict) -> None:
        if not res.get("images"):
            st = res.get("stats") or {}
            messagebox.showinfo("SatTrack SDR", "В този запис не е получено изображение от Meteor.\n"
                                f"Намерени кадри: {st.get('sync_frames', 0)}, без грешка: {st.get('frames_ok', 0)}.")
            return
        self.open_lrpt_viewer(rec, res)

    def open_lrpt_viewer(self, rec: dict, res: dict) -> tk.Toplevel:
        win = tk.Toplevel(self.root)
        sat = (rec.get("satellite") or {}).get("name", "")
        when = (rec.get("start") or "")[:16].replace("T", " ")
        win.title(f"LRPT — {sat}, {when}")
        set_window_icon(win)
        side = ttk.Frame(win, padding=8)
        side.pack(side="left", fill="y")
        main = ttk.Frame(win, padding=8)
        main.pack(side="left", fill="both", expand=True)
        top = ttk.Frame(main)
        top.pack(fill="x")
        caption = ttk.Label(top, font=FONT_BOLD)
        caption.pack(side="left")
        zoom = tk.StringVar(value="1:2")
        st = res.get("stats") or {}
        ttk.Label(main, text=f"Кадри: {st.get('frames_ok', 0)} без грешка от {st.get('sync_frames', 0)} намерени, "
                             f"пакети: {st.get('packets', 0)}", foreground="gray").pack(anchor="w")
        box = ttk.Frame(main)
        box.pack(fill="both", expand=True, pady=(6, 0))
        canvas = tk.Canvas(box, width=800, height=620, background="black", highlightthickness=0)
        vs = ttk.Scrollbar(box, orient="vertical", command=canvas.yview)
        hs = ttk.Scrollbar(box, orient="horizontal", command=canvas.xview)
        canvas.configure(yscrollcommand=vs.set, xscrollcommand=hs.set)
        vs.pack(side="right", fill="y")
        hs.pack(side="bottom", fill="x")
        canvas.pack(side="left", fill="both", expand=True)
        canvas.bind("<MouseWheel>", lambda e: canvas.yview_scroll(-1 if e.delta > 0 else 1, "units"))
        win.photos = []
        images = []
        for im in res["images"]:
            try:
                ph = tk.PhotoImage(file=str(self.cfg.path(im["file"])))
            except tk.TclError as e:
                log.warning("LRPT изображение %s: %s", im["file"], e)
                continue
            win.photos.append({"1:1": ph, "1:2": ph.subsample(2), "thumb": ph.subsample(8)})
            images.append(im)
        if not win.photos:
            win.destroy()
            messagebox.showerror("SatTrack SDR", "Изображенията не могат да се отворят.")
            return win
        current = {"i": 0}

        def select(i: int) -> None:
            current["i"] = i
            ph = win.photos[i][zoom.get()]
            canvas.delete("all")
            canvas.create_image(0, 0, image=ph, anchor="nw")
            canvas.configure(scrollregion=(0, 0, ph.width(), ph.height()))
            caption.configure(text=f"{images[i]['mode']} · {images[i].get('rows', 0)} реда")

        for i, im in enumerate(images):
            ttk.Button(side, image=win.photos[i]["thumb"], text=im["mode"], compound="top",
                       command=lambda i=i: select(i)).pack(pady=(0, 6))
        ttk.Radiobutton(top, text="1:2", value="1:2", variable=zoom,
                        command=lambda: select(current["i"])).pack(side="right")
        ttk.Radiobutton(top, text="1:1", value="1:1", variable=zoom,
                        command=lambda: select(current["i"])).pack(side="right", padx=4)
        ttk.Button(top, text="Папка", command=self.open_folder).pack(side="right", padx=8)
        ttk.Button(top, text="Отвори файла",
                   command=lambda: os.startfile(self.cfg.path(images[current["i"]]["file"]))).pack(side="right")  # type: ignore[attr-defined]
        select(0)
        return win

    def open_sstv_viewer(self, rec: dict, images: list[dict]) -> tk.Toplevel:
        win = tk.Toplevel(self.root)
        sat = (rec.get("satellite") or {}).get("name", "")
        when = (rec.get("start") or "")[:16].replace("T", " ")
        win.title(f"SSTV — {sat}, {when}")
        set_window_icon(win)
        side = ttk.Frame(win, padding=8)
        side.pack(side="left", fill="y")
        main = ttk.Frame(win, padding=8)
        main.pack(side="left", fill="both", expand=True)
        big = ttk.Label(main)
        big.pack()
        caption = ttk.Label(main, font=FONT_BOLD)
        caption.pack(anchor="w", pady=(6, 2))
        btns = ttk.Frame(main)
        btns.pack(anchor="w")
        win.photos = []                 # Tk forgets images that Python does not reference
        current = {}

        def select(i: int) -> None:
            im = images[i]
            current["i"] = i
            big.configure(image=win.photos[i][1])
            whole = "цяло" if im.get("rows", 0) >= 240 else f"част: {im.get('rows')} от 240 реда"
            caption.configure(text=f"Изображение {i + 1} от {len(images)} · {im.get('mode')} · "
                                   f"от {fmt_mmss(im['start_s'])} в записа · {whole}")

        def listen() -> None:
            self.root.lift()
            self.seek_play(images[current["i"]]["start_s"])

        for i, im in enumerate(images):
            try:
                ph = tk.PhotoImage(file=str(self.cfg.path(im["file"])))
            except tk.TclError as e:
                log.warning("SSTV изображение %s: %s", im["file"], e)
                continue
            win.photos.append((ph.subsample(2), ph.zoom(2)))
            ttk.Button(side, image=win.photos[-1][0], text=f"{i + 1} · {fmt_mmss(im['start_s'])}",
                       compound="top", command=lambda i=len(win.photos) - 1: select(i)).pack(pady=(0, 6))
        if not win.photos:
            win.destroy()
            messagebox.showerror("SatTrack SDR", "Изображенията не могат да се отворят.")
            return win
        images = [im for im in images if self.cfg.path(im["file"]).exists()][: len(win.photos)]
        ttk.Button(btns, text="▶ Слушай от тук", command=listen).pack(side="left")
        ttk.Button(btns, text="Отвори файла",
                   command=lambda: os.startfile(self.cfg.path(images[current["i"]]["file"]))).pack(side="left", padx=4)  # type: ignore[attr-defined]
        ttk.Button(btns, text="Папка", command=self.open_folder).pack(side="left", padx=4)
        select(0)
        return win

    def stop_play(self) -> None:
        self.player.stop()
        self.player.seek(0)
        self._update_play_ui()

    def delete_record(self, confirm: bool = True) -> None:
        """Delete the selected pass (JSON + WAV + index entry) after confirmation."""
        from sattrack_sdr.passlog import PassLog
        sel = self.rec_tree.selection()
        if not sel:
            messagebox.showinfo("SatTrack SDR", "Изберете запис от списъка.")
            return
        i = int(sel[0])
        entry = self.records[i]
        stem = Path(entry["file"]).stem
        rec = self._selected_record() or {}
        if rec.get("status") == "in_progress":
            messagebox.showwarning("SatTrack SDR", "Този запис тече в момента и не може да се изтрие.")
            return
        audio = self.cfg.path(rec["audio_file"]) if rec.get("audio_file") else None
        size = audio.stat().st_size / 1e6 if audio and audio.exists() else 0
        what = f"{entry.get('satellite')}, {self.rec_tree.set(sel[0], 'when')}"
        files = f"\n\nАудио: {audio.name} ({size:.0f} MB)" if size else "\n\n(без аудио файл)"
        if confirm and not messagebox.askyesno(
                "Изтриване на запис", f"Да се изтрие ли записът\n{what}?{files}\nДанни: {stem}.json\n\n"
                                      "Това не може да се върне.", icon="warning"):
            return
        self.player.unload()  # the player holds the WAV file open while playing
        try:
            PassLog(self.cfg).delete(stem)
        except Exception as e:
            messagebox.showerror("SatTrack SDR", f"Не може да се изтрие: {e}")
            return
        self.refresh_records()
        self._on_rec_select()
        # keep the selection near the deleted row
        rows = self.rec_tree.get_children()
        if rows:
            nxt = rows[min(i, len(rows) - 1)]
            self.rec_tree.selection_set(nxt)
            self.rec_tree.focus(nxt)

    def open_player(self) -> None:
        p = self._selected_audio()
        if p:
            os.startfile(p)  # type: ignore[attr-defined]

    def open_folder(self) -> None:
        d = self.cfg.recordings_dir
        d.mkdir(parents=True, exist_ok=True)
        os.startfile(d)  # type: ignore[attr-defined]

    # ---------------- Data and receiver ----------------
    def _build_data_tab(self) -> None:
        tab = ttk.Frame(self.nb, padding=10)
        self.nb.add(tab, text="  Данни и приемник  ")
        top = ttk.Frame(tab)
        top.pack(fill="x")

        df = ttk.LabelFrame(top, text="Данни (TLE, честоти, активност)", padding=10)
        df.pack(side="left", fill="both", expand=True)
        self.data_lbls: dict[str, ttk.Label] = {}
        for i, (k, name) in enumerate((("tle", "Орбити (CelesTrak)"), ("transmitters", "Честоти (SatNOGS DB)"),
                                       ("activity", "Активност (AMSAT)"))):
            ttk.Label(df, text=name + ":").grid(row=i, column=0, sticky="w", pady=2)
            lbl = ttk.Label(df, text="—")
            lbl.grid(row=i, column=1, sticky="w", padx=8)
            self.data_lbls[k] = lbl
        self.data_warn = tk.Label(df, text="", fg="#b45309", justify="left", wraplength=380)
        self.data_warn.grid(row=3, column=0, columnspan=2, sticky="w", pady=(6, 0))
        self.btn_refresh = ttk.Button(df, text="⟳ Обнови данните сега", command=self.refresh_data)
        self.btn_refresh.grid(row=4, column=0, sticky="w", pady=(8, 0))
        ind = ttk.Frame(df)
        ind.grid(row=4, column=1, sticky="w", padx=8, pady=(8, 0))
        self.refresh_pb = ttk.Progressbar(ind, mode="indeterminate", length=self.px(110))
        self.refresh_lbl = tk.Label(ind, text="", font=FONT_BOLD)
        self.refresh_lbl.pack(side="right", padx=(8, 0))
        self._refresh_t0: float | None = None

        rf = ttk.LabelFrame(top, text="SDR приемник", padding=10)
        rf.pack(side="left", fill="both", expand=True, padx=(10, 0))
        r = self.cfg.section("sdr")
        gain = (f"AGC {r['agc_setpoint_dbfs']} dBFS" if r["agc"] else f"IF −{r['if_gain_reduction_db']} dB")
        ttk.Label(rf, text=f"SDRplay RSP1B{' SN ' + r['serial'] if r.get('serial') else ''}  •  "
                           f"LNA {r['lna_state']}, {gain}  •  Bias-T {'вкл.' if r['bias_t'] else 'изкл.'}"
                  ).pack(anchor="w")
        ttk.Label(rf, text=f"Записи: {self.cfg.recordings_dir}"
                           + ("  (+ IQ)" if self.cfg.section("recording")["save_iq"] else "")
                  ).pack(anchor="w", pady=(2, 8))
        btns = ttk.Frame(rf)
        btns.pack(anchor="w")
        ttk.Button(btns, text="Провери приемника", command=self.radio_check).pack(side="left")
        ttk.Label(btns, text="  MHz:").pack(side="left")
        self.test_freq = tk.StringVar(value="145.800")
        ttk.Entry(btns, textvariable=self.test_freq, width=9).pack(side="left")
        self.test_mode = tk.StringVar(value="FM")
        ttk.Combobox(btns, textvariable=self.test_mode, values=MODES, width=8,
                     state="readonly").pack(side="left", padx=4)
        self.btn_listen = ttk.Button(btns, text="Тест на приемането (5 s)", command=self.listen_test)
        self.btn_listen.pack(side="left", padx=4)
        ttk.Label(rf, foreground="#4b5563", wraplength=460, justify="left", text=(
            "Тестът на приемането е достъпен, когато автоматиката е спряна или на пауза: "
            "приемникът се заема за 5 s и после се освобождава. Записът е cache/sdrtest.wav.")
                  ).pack(anchor="w", pady=(8, 0))

        ttk.Label(tab, text="Резултат:", font=FONT_BOLD).pack(anchor="w", pady=(12, 4))
        self.out_txt = ScrolledText(tab, font=FONT_MONO, height=12, state="disabled")
        self.out_txt.pack(fill="both", expand=True)
        self._out("Тук се показват резултатите от бутоните „Обнови данните сега“, „Провери приемника“\n"
                  "и „Тест на приемането“.")

    def _out(self, text: str, clear: bool = False) -> None:
        self.out_txt.configure(state="normal")
        if clear:
            self.out_txt.delete("1.0", "end")
        self.out_txt.insert("end", text + "\n")
        self.out_txt.see("end")
        self.out_txt.configure(state="disabled")

    def refresh_data_info(self) -> None:
        for k, lbl in self.data_lbls.items():
            t = self.store.fetched_at(k)
            if t is None:
                lbl.configure(text="няма данни")
            else:
                age = self.store.age_days(k) or 0
                age_txt = f"{age * 24:.0f} ч" if age < 2 else f"{age:.1f} дни"
                lbl.configure(text=f"{self.local(t, '%d.%m.%Y %H:%M')}  (преди {age_txt})")
        warns = self.store.freshness_warnings()
        self.data_warn.configure(text="\n".join("⚠ " + w for w in warns))

    # --- индикатор за сверката ---
    def _refresh_busy_start(self) -> None:
        self._refresh_t0 = time.time()
        self.btn_refresh.state(["disabled"])
        self.refresh_pb.pack(side="left", before=self.refresh_lbl)
        self.refresh_pb.start(12)
        self._refresh_busy_tick()

    def _refresh_busy_tick(self) -> None:
        if self._refresh_t0 is None:
            return
        secs = int(time.time() - self._refresh_t0)
        waiting = (self.running and self.sched and self.sched._refresh_req)
        if waiting and self.state() == "tracking":
            text = f"чака края на записа… {secs} s"
        else:
            text = f"сверява се… {secs} s"
        self.refresh_lbl.configure(text=text, fg="#2563eb")
        self.root.after(1000, self._refresh_busy_tick)

    def _refresh_busy_done(self, ok: bool | None) -> None:
        secs = int(time.time() - (self._refresh_t0 or time.time()))
        self._refresh_t0 = None
        self.refresh_pb.stop()
        self.refresh_pb.pack_forget()
        self.btn_refresh.state(["!disabled"])
        now = datetime.now().strftime("%H:%M")
        if ok is True:
            self.refresh_lbl.configure(text=f"✓ Готово в {now} ({secs} s)", fg="#15803d")
        elif ok is False:
            self.refresh_lbl.configure(text=f"⚠ Готово в {now}, с грешки — вижте „Резултат“", fg="#c2410c")
        else:
            self.refresh_lbl.configure(text="✗ Прекъснато", fg="#b91c1c")

    def _show_refresh_report(self, rep, err=None) -> None:
        names = {"tle": "Орбити (CelesTrak)", "transmitters": "Честоти (SatNOGS DB)",
                 "activity": "Активност (AMSAT)"}
        if err is not None or rep is None:
            self._out(f"ГРЕШКА при сверката: {err}")
        else:
            for k, name in names.items():
                if rep.ok.get(k):
                    self._out(f"  ✓ {name}: обновено")
                else:
                    e = str(rep.errors.get(k, "не е опитано"))
                    short = "сървърът не отговаря" if "timed out" in e or "Timeout" in e else e[:150]
                    self._out(f"  ✗ {name}: {short} — ползва се кешът")
            self._out("Сверката приключи." if rep.all_ok else
                      "Сверката е непълна. Програмата ще опита пак по-късно.")
        self._refresh_busy_done(None if err is not None or rep is None else rep.all_ok)
        self._after_refresh()

    def refresh_data(self) -> None:
        if self._refresh_t0 is not None:
            return  # вече тече
        self._refresh_busy_start()
        if self.running and self.sched:
            self.sched.request_refresh()
            asked = time.time()
            self._out("Сверката е заявена. Ще се изпълни между преминаванията (около 1 минута)…", clear=True)
            log.info("Сверката е заявена; ще се изпълни между преминаванията.")

            def wait():
                lr = self.sched.last_refresh if self.sched else None
                if lr and lr[0] >= asked:
                    self._show_refresh_report(lr[1])
                elif self.running:
                    self.root.after(1000, wait)
                else:
                    self._out("Автоматиката е спряна преди сверката.")
                    self._refresh_busy_done(None)
            self.root.after(1000, wait)
            return
        self._out("Сверка на данните (около 1 минута)…", clear=True)
        log.info("Сверка на данните…")

        def work():
            rep = self.store.refresh()
            self._rebuild_selection()
            return rep

        self.bg("Сверка", work, lambda rep, err: self._show_refresh_report(rep, err))

    def _after_refresh(self) -> None:
        self.refresh_data_info()
        self.refresh_satellites()
        self.track_cache.clear()
        self.refresh_forecast()

    def _radio(self):
        """A receiver of our own: the scheduler's one is busy while it runs."""
        from sattrack_sdr.radio import make_radio
        return make_radio(self.cfg, False)

    def radio_check(self) -> None:
        self._out("Проверка на приемника…", clear=True)

        def work():
            radio = self.sched.radio if self.running and self.sched else self._radio()
            return f"Приемник: {radio.identify()}"

        self.bg("Проверка на приемника", work,
                lambda res, err: self._out(res if err is None else f"ГРЕШКА: {err}\n"
                                           "Проверете USB кабела и дали SDRconnect/SDRuno не държи приемника."))

    def listen_test(self) -> None:
        from sattrack_sdr.sdrtest import format_result, listen
        try:
            freq = int(round(float(self.test_freq.get().replace(",", ".")) * 1e6))
        except ValueError:
            messagebox.showerror("SatTrack SDR", "Невалидна честота.")
            return
        mode = self.test_mode.get()
        self._out(f"Запис 5 секунди на {fmt_mhz(freq)} MHz {mode}…", clear=True)

        def work():
            return format_result(listen(self._radio(), self.cfg.cache_dir / "sdrtest.wav", freq, mode, 5.0))

        self.bg("Тест на приемането", work, lambda res, err: self._out(res if err is None else f"ГРЕШКА: {err}"))


ASSETS = Path(__file__).resolve().parent / "assets"


def set_window_icon(root: tk.Tk) -> None:
    """Window/taskbar icon: .ico for Windows (all sizes), PNG as a fallback."""
    try:
        if sys.platform == "win32":
            root.iconbitmap(default=str(ASSETS / "sattrack_sdr.ico"))
        else:
            root._icon_img = tk.PhotoImage(file=str(ASSETS / "sattrack_sdr.png"))  # keep a reference
            root.iconphoto(True, root._icon_img)
    except Exception as e:  # a missing icon must never stop the program
        log.debug("icon: %s", e)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="sattrack-sdr-gui")
    ap.add_argument("--config", "-c")
    args = ap.parse_args(argv)
    path = args.config
    if path is None and not Path("config.json").exists():
        # стартиране от пряк път: config.json до пакета (редактируема инсталация)
        cand = Path(__file__).resolve().parents[1] / "config.json"
        path = str(cand) if cand.exists() else None
    try:
        if sys.platform == "win32":
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)  # ясен текст при мащабиране
            # Own taskbar identity, so Windows shows the SatTrack icon instead of Python's.
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("SatTrackSDR.GUI")
    except Exception:
        pass
    root = tk.Tk()
    try:
        cfg = load_config(path)
    except ConfigError as e:
        root.withdraw()
        messagebox.showerror("SatTrack SDR — грешка в конфигурацията", str(e))
        return 2
    setup_logging(cfg.log_dir, cfg.section("log")["level"], console=False)
    App(root, cfg)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
