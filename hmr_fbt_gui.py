#!/usr/bin/env python3
"""HMR_FBT — Live full-body tracking GUI and VRChat OSC streamer powered by InstantHMR."""
from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk

# pythonw.exe on Windows leaves sys.stdout/sys.stderr as None; libraries such as
# tqdm and huggingface_hub call .write() on them during model downloads/loading.
_CONSOLE_QUEUE: queue.Queue[str] = queue.Queue(maxsize=4096)


class _ConsoleStream:
    """Thread-safe stream tee that forwards stdout/stderr to the GUI console."""

    def __init__(self, orig) -> None:
        self._orig = orig
        self.encoding = getattr(orig, "encoding", "utf-8") or "utf-8"

    def write(self, data: str) -> int:
        if not data:
            return 0
        if self._orig is not None:
            try:
                self._orig.write(data)
            except Exception:
                pass
        try:
            _CONSOLE_QUEUE.put_nowait(data)
        except queue.Full:
            try:
                _CONSOLE_QUEUE.get_nowait()
                _CONSOLE_QUEUE.put_nowait(data)
            except Exception:
                pass
        return len(data)

    def flush(self) -> None:
        if self._orig is not None:
            try:
                self._orig.flush()
            except Exception:
                pass

    def isatty(self) -> bool:
        return False


sys.stdout = _ConsoleStream(sys.stdout)
sys.stderr = _ConsoleStream(sys.stderr)

ROOT_DIR = Path(__file__).resolve().parent
MODELS_DIR = ROOT_DIR / "models"
REPO_DIR = ROOT_DIR / "InstantHMR"

os.environ.setdefault("RF_HOME", str(MODELS_DIR / "rfdetr"))
os.environ.setdefault("HF_HOME", str(MODELS_DIR / "hf_cache"))
os.environ.setdefault("TORCH_HOME", str(MODELS_DIR / "torch"))

if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import cv2
import numpy as np

from instanthmr.skeleton import NUM_JOINTS, SKELETON_EDGES

APP_VERSION = "0.2.0"
MODELS = ["nano", "tiny", "small", "medium", "medium-commercial"]
DETECTORS = ["nano", "small", "medium", "base", "large"]
DEVICES = ["tensorrt", "cuda", "directml", "cpu"]
RUNTIME_LABELS = {
    "tensorrt": "TensorRT (NVIDIA GTX 10xx–RTX 50xx)",
    "cuda": "CUDA (NVIDIA GTX 750/9xx–RTX 50xx, CUDA 12.8)",
    "directml": "DirectML (AMD, Intel, Integrated GPUs)",
    "cpu": "CPU (No GPU)",
}
RUNTIME_BY_LABEL = {v: k for k, v in RUNTIME_LABELS.items()}
AUTO_GPU_LABEL = "Auto (Default GPU)"
DML_ORT_DIR = ROOT_DIR / ".dml_ort"
POSE_FILTERS = ["none", "adaptive-kalman", "one-euro", "alpha-beta"]


def _enumerate_gpus() -> list[dict]:
    """Enumerate hardware GPUs via DXGI on Windows (for DirectML and CUDA device selection)."""
    if not sys.platform.startswith("win"):
        return []
    try:
        import ctypes
        import ctypes.wintypes as wt

        class LUID(ctypes.Structure):
            _fields_ = [("LowPart", wt.DWORD), ("HighPart", wt.LONG)]

        class DXGI_ADAPTER_DESC1(ctypes.Structure):
            _fields_ = [
                ("Description", wt.WCHAR * 128),
                ("VendorId", wt.UINT),
                ("DeviceId", wt.UINT),
                ("SubSysId", wt.UINT),
                ("Revision", wt.UINT),
                ("DedicatedVideoMemory", ctypes.c_size_t),
                ("DedicatedSystemMemory", ctypes.c_size_t),
                ("SharedSystemMemory", ctypes.c_size_t),
                ("AdapterLuid", LUID),
                ("Flags", wt.UINT),
            ]

        class GUID(ctypes.Structure):
            _fields_ = [
                ("Data1", wt.DWORD),
                ("Data2", wt.WORD),
                ("Data3", wt.WORD),
                ("Data4", wt.BYTE * 8),
            ]

        iid = GUID(0x770AAE78, 0xF26F, 0x4DBA, (wt.BYTE * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87))
        factory = ctypes.c_void_p()
        if ctypes.windll.dxgi.CreateDXGIFactory1(ctypes.byref(iid), ctypes.byref(factory)) != 0:
            return []

        vtbl = ctypes.cast(ctypes.cast(factory, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
        enum_adapters1 = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, wt.UINT, ctypes.POINTER(ctypes.c_void_p))(vtbl[12])
        release_factory = ctypes.WINFUNCTYPE(wt.ULONG, ctypes.c_void_p)(vtbl[2])

        gpus: list[dict] = []
        seen_hw: set[tuple] = set()
        cuda_idx = 0
        idx = 0
        try:
            while True:
                adapter = ctypes.c_void_p()
                if enum_adapters1(factory, idx, ctypes.byref(adapter)) != 0:
                    break
                avtbl = ctypes.cast(ctypes.cast(adapter, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
                get_desc1 = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(DXGI_ADAPTER_DESC1))(avtbl[10])
                release_adapter = ctypes.WINFUNCTYPE(wt.ULONG, ctypes.c_void_p)(avtbl[2])
                desc = DXGI_ADAPTER_DESC1()
                hr = get_desc1(adapter, ctypes.byref(desc))
                release_adapter(adapter)
                if hr == 0 and (desc.Flags & 2) == 0:
                    name = desc.Description.strip()
                    vram_mb = int(desc.DedicatedVideoMemory // (1024 * 1024))
                    # Deduplicate virtual display adapters (e.g. Meta/Parsec) that mirror the same physical GPU.
                    hw_key = (int(desc.VendorId), int(desc.DeviceId), int(desc.SubSysId), name, vram_mb)
                    if hw_key not in seen_hw:
                        seen_hw.add(hw_key)
                        is_nvidia = desc.VendorId == 0x10DE
                        c_idx = cuda_idx if is_nvidia else None
                        if is_nvidia:
                            cuda_idx += 1
                        mem_str = f" ({vram_mb / 1024:.1f} GB)" if vram_mb >= 1024 else (f" ({vram_mb} MB)" if vram_mb > 0 else "")
                        gpus.append({
                            "dxgi_index": idx,
                            "cuda_index": c_idx,
                            "name": name,
                            "vendor_id": int(desc.VendorId),
                            "vram_mb": vram_mb,
                            "label": f"{idx}: {name}{mem_str}",
                        })
                idx += 1
        finally:
            release_factory(factory)
        return gpus
    except Exception:
        return []

BODY_EDGES = [
    (69, 5), (69, 6), (5, 9), (6, 10), (9, 10), (5, 7), (7, 62),
    (6, 8), (8, 41), (9, 11), (11, 13), (13, 17), (10, 12), (12, 14), (14, 20),
    (0, 69), (0, 5), (0, 6), (0, 3), (0, 4),
]
BODY_JOINTS = list(range(21)) + [41, 62] + list(range(63, 70))
FULL_EDGES = SKELETON_EDGES
FULL_JOINTS = list(range(NUM_JOINTS))

TRACKER_KEYS = (
    "head", "chest", "hips",
    "left_elbow", "right_elbow",
    "left_knee", "right_knee",
    "left_foot", "right_foot",
)

BG = "#141416"
SURFACE = "#1c1c1f"
INPUT_BG = "#252529"
BORDER = "#2e2e34"
TEXT = "#f0f0f2"
MUTED = "#94949e"
ACCENT = "#3b82f6"
ACCENT_HOVER = "#2563eb"
GREEN = "#16a34a"
GREEN_HOVER = "#15803d"
RED = "#dc2626"
RED_HOVER = "#b91c1c"
AMBER = "#d97706"
VIEWPORT_BG = "#0d0d0f"


class _Tooltip:
    """Lightweight hover tooltip for Tkinter widgets."""

    def __init__(self, widget: tk.Widget, text: str, delay_ms: int = 350):
        self.widget = widget
        self.text = text
        self.delay_ms = delay_ms
        self._after_id: str | None = None
        self._win: tk.Toplevel | None = None

        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<ButtonPress>", self._hide, add="+")
        widget.bind("<MouseWheel>", self._hide, add="+")
        widget.bind("<Destroy>", self._hide, add="+")

    def _schedule(self, _event=None) -> None:
        self._cancel()
        self._after_id = self.widget.after(self.delay_ms, self._show)

    def _cancel(self) -> None:
        if self._after_id is not None:
            try:
                self.widget.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None

    def _show(self) -> None:
        self._after_id = None
        if self._win is not None or not self.widget.winfo_exists():
            return
        x = self.widget.winfo_pointerx() + 14
        y = self.widget.winfo_pointery() + 18

        win = tk.Toplevel(self.widget)
        win.wm_overrideredirect(True)
        win.wm_attributes("-topmost", True)
        frame = tk.Frame(win, bg="#18181b", highlightbackground="#3f3f46", highlightthickness=1)
        frame.pack()
        tk.Label(
            frame, text=self.text, bg="#18181b", fg=TEXT,
            font=("Segoe UI", 8), justify="left", wraplength=260, padx=8, pady=5,
        ).pack()

        win.update_idletasks()
        sw, sh = win.winfo_screenwidth(), win.winfo_screenheight()
        ww, wh = win.winfo_reqwidth(), win.winfo_reqheight()
        if x + ww > sw - 8:
            x = max(8, self.widget.winfo_pointerx() - ww - 10)
        if y + wh > sh - 8:
            y = max(8, self.widget.winfo_pointery() - wh - 10)
        win.wm_geometry(f"+{x}+{y}")
        self._win = win

    def _hide(self, _event=None) -> None:
        self._cancel()
        if self._win is not None:
            try:
                self._win.destroy()
            except Exception:
                pass
            self._win = None


def attach_tooltip(widgets: tk.Widget | tuple[tk.Widget, ...], text: str | None) -> None:
    if not text:
        return
    if not isinstance(widgets, tuple):
        widgets = (widgets,)
    for w in widgets:
        _Tooltip(w, text)


class _TabForm:
    """Auto-incrementing grid helper for clean, consistent form rows."""

    def __init__(self, parent: tk.Frame):
        self.parent = parent
        self.row = 0

    def section(self, title: str) -> None:
        pad_top = 12 if self.row == 0 else 18
        tk.Label(
            self.parent, text=title.upper(), bg=SURFACE, fg=MUTED,
            font=("Segoe UI", 8, "bold"), anchor="w",
        ).grid(row=self.row, column=0, sticky="w", padx=14, pady=(pad_top, 4))
        self.row += 1
        tk.Frame(self.parent, bg=BORDER, height=1).grid(
            row=self.row, column=0, sticky="ew", padx=14, pady=(0, 6)
        )
        self.row += 1

    def combo(self, label: str, var: tk.Variable, values: list, tip: str | None = None) -> None:
        lbl = tk.Label(
            self.parent, text=label, bg=SURFACE, fg=TEXT,
            font=("Segoe UI", 9), anchor="w",
        )
        lbl.grid(row=self.row, column=0, sticky="w", padx=14, pady=(6, 2))
        self.row += 1
        cb = ttk.Combobox(
            self.parent, textvariable=var, values=values, state="readonly",
            style="App.TCombobox", font=("Segoe UI", 9),
        )
        cb.grid(row=self.row, column=0, sticky="ew", padx=14, pady=(0, 4))
        self.row += 1
        attach_tooltip((lbl, cb), tip)

    def spinbox(self, label: str, var: tk.Variable, from_: float, to: float,
                increment: float, tip: str | None = None) -> None:
        lbl = tk.Label(
            self.parent, text=label, bg=SURFACE, fg=TEXT,
            font=("Segoe UI", 9), anchor="w",
        )
        lbl.grid(row=self.row, column=0, sticky="w", padx=14, pady=(6, 2))
        self.row += 1
        sp = ttk.Spinbox(
            self.parent, textvariable=var, from_=from_, to=to, increment=increment,
            style="App.TSpinbox", font=("Segoe UI", 9),
        )
        sp.grid(row=self.row, column=0, sticky="ew", padx=14, pady=(0, 4))
        self.row += 1
        attach_tooltip((lbl, sp), tip)

    def entry(self, label: str, var: tk.StringVar, tip: str | None = None) -> None:
        lbl = tk.Label(
            self.parent, text=label, bg=SURFACE, fg=TEXT,
            font=("Segoe UI", 9), anchor="w",
        )
        lbl.grid(row=self.row, column=0, sticky="w", padx=14, pady=(6, 2))
        self.row += 1
        ent = tk.Entry(
            self.parent, textvariable=var, bg=INPUT_BG, fg=TEXT, insertbackground=TEXT,
            font=("Segoe UI", 9), relief="flat", highlightbackground=BORDER, highlightthickness=1,
        )
        ent.grid(row=self.row, column=0, sticky="ew", padx=14, pady=(0, 4), ipady=4)
        self.row += 1
        attach_tooltip((lbl, ent), tip)

    def slider(self, label: str, var: tk.Variable, from_: float, to: float,
               resolution: float, unit: str = "", fmt: str = "{:.2f}", tip: str | None = None) -> None:
        hdr = tk.Frame(self.parent, bg=SURFACE)
        hdr.grid(row=self.row, column=0, sticky="ew", padx=14, pady=(6, 1))
        hdr.columnconfigure(0, weight=1)
        lbl = tk.Label(hdr, text=label, bg=SURFACE, fg=TEXT, font=("Segoe UI", 9), anchor="w")
        lbl.grid(row=0, column=0, sticky="w")
        val_lbl = tk.Label(hdr, text="", bg=SURFACE, fg=MUTED, font=("Consolas", 9), anchor="e")
        val_lbl.grid(row=0, column=1, sticky="e")
        self.row += 1

        def _sync_label(*_):
            try:
                v = float(var.get())
                txt = fmt.format(v) if isinstance(var, tk.DoubleVar) else str(int(round(v)))
                val_lbl.config(text=f"{txt}{(' ' + unit) if unit else ''}")
            except Exception:
                pass

        var.trace_add("write", _sync_label)
        _sync_label()

        sc = tk.Scale(
            self.parent, variable=var, from_=from_, to=to, resolution=resolution,
            orient="horizontal", showvalue=False, bg=SURFACE, fg=TEXT,
            troughcolor=INPUT_BG, activebackground=ACCENT, highlightthickness=0, bd=0,
            sliderlength=14, width=10,
        )
        sc.grid(row=self.row, column=0, sticky="ew", padx=14, pady=(0, 4))
        self.row += 1
        attach_tooltip((hdr, lbl, val_lbl, sc), tip)

    def check(self, text: str, var: tk.BooleanVar, tip: str | None = None) -> None:
        chk = tk.Checkbutton(
            self.parent, text=text, variable=var, bg=SURFACE, fg=TEXT,
            selectcolor=INPUT_BG, activebackground=SURFACE, activeforeground=TEXT,
            font=("Segoe UI", 9), cursor="hand2", anchor="w",
        )
        chk.grid(row=self.row, column=0, sticky="w", padx=12, pady=2)
        self.row += 1
        attach_tooltip(chk, tip)

    def button(self, text: str, command, fg: str = TEXT, bg: str = INPUT_BG,
               pady: int = 6, tip: str | None = None) -> tk.Button:
        btn = tk.Button(
            self.parent, text=text, command=command, bg=bg, fg=fg,
            activebackground=BORDER, activeforeground=TEXT, relief="flat",
            font=("Segoe UI", 9), cursor="hand2", padx=10, pady=pady,
            highlightthickness=1, highlightbackground=BORDER,
        )
        btn.grid(row=self.row, column=0, sticky="ew", padx=14, pady=3)
        self.row += 1
        attach_tooltip(btn, tip)
        return btn


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(f"HMR_FBT v{APP_VERSION}")
        self.geometry("1280x820")
        self.minsize(1060, 680)
        self.configure(bg=BG)

        self.process = None
        self._starting = False
        self._failed = False
        self.stop_event = threading.Event()
        self._photo = None
        self._photo_size = None
        self._fps_ts: list[float] = []
        self._stats = {"det_ms": 0.0, "hmr_ms": 0.0, "persons": 0, "fps": 0.0}
        self._last_3d_result = None
        self._last_vrc_trackers = None
        self._last_raw_joints = None
        self._calib_frames: list[np.ndarray] = []
        self._calib_waiting_tpose = False
        self._calib_prev_joints: np.ndarray | None = None
        self._calibrating = False
        self._calib_mode = "stand"
        self._osc_streamer = None
        self._cached_hmr = None
        self._cached_hmr_key = None
        self._cached_detector = None
        self._cached_det_key = None
        self._smoother = None
        self._ui_lock = threading.Lock()
        self._pending_ui = None
        self._ui_scheduled = False
        self._pipeline_lock = threading.Lock()
        self._reload_after_id = None
        self._reloading_models = False
        self._camera_dirty = threading.Event()

        self._build_ui()
        self._default_settings = self._snapshot_settings()
        self._load_settings()
        self._bind_realtime_settings()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ---------------- UI ----------------
    def _configure_styles(self) -> None:
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure(
            "App.TCombobox", fieldbackground=INPUT_BG, background=INPUT_BG,
            foreground=TEXT, arrowcolor=MUTED, bordercolor=BORDER,
            lightcolor=BORDER, darkcolor=BORDER, padding=5,
        )
        style.map(
            "App.TCombobox",
            fieldbackground=[("readonly", INPUT_BG)],
            foreground=[("readonly", TEXT)],
            bordercolor=[("focus", ACCENT)],
        )
        style.configure(
            "App.TSpinbox", fieldbackground=INPUT_BG, background=INPUT_BG,
            foreground=TEXT, bordercolor=BORDER, arrowcolor=MUTED, arrowsize=12, padding=4,
        )
        style.configure("App.TNotebook", background=BG, borderwidth=0, tabmargins=(0, 0, 0, 0))
        style.configure(
            "App.TNotebook.Tab", background=SURFACE, foreground=MUTED,
            padding=(12, 7), font=("Segoe UI", 9, "bold"), borderwidth=0,
        )
        style.map(
            "App.TNotebook.Tab",
            background=[("selected", INPUT_BG)],
            foreground=[("selected", TEXT)],
        )
        style.configure(
            "Vertical.TScrollbar", background=SURFACE, troughcolor=BG,
            bordercolor=BG, arrowcolor=MUTED, relief="flat",
        )

    def _build_ui(self) -> None:
        self._configure_styles()

        # Header
        header = tk.Frame(self, bg=BG)
        header.grid(row=0, column=0, sticky="ew", padx=18, pady=(14, 10))
        header.columnconfigure(1, weight=1)

        title_box = tk.Frame(header, bg=BG)
        title_box.grid(row=0, column=0, sticky="w")
        tk.Label(title_box, text="HMR_FBT", bg=BG, fg=TEXT, font=("Segoe UI Semibold", 17)).pack(side="left")
        tk.Label(title_box, text=f"VRChat Full-Body Tracking · InstantHMR · v{APP_VERSION}", bg=BG, fg=MUTED, font=("Segoe UI", 10)).pack(
            side="left", padx=(10, 0), pady=(4, 0)
        )

        right_hdr = tk.Frame(header, bg=BG)
        right_hdr.grid(row=0, column=1, sticky="e")
        self.stats_label = tk.Label(right_hdr, text="", bg=BG, fg=MUTED, font=("Consolas", 9))
        self.stats_label.pack(side="left", padx=(0, 14))
        self.state_badge = tk.Label(
            right_hdr, text="IDLE", bg=INPUT_BG, fg=MUTED,
            font=("Segoe UI", 8, "bold"), padx=10, pady=4,
            highlightthickness=1, highlightbackground=BORDER,
        )
        self.state_badge.pack(side="left")

        # Main body
        body = tk.Frame(self, bg=BG)
        body.grid(row=1, column=0, sticky="nsew", padx=18, pady=(0, 10))

        sidebar_wrap = tk.Frame(body, bg=BG, width=332)
        sidebar_wrap.pack(side="left", fill="y")
        sidebar_wrap.pack_propagate(False)

        sash = tk.Frame(body, bg=BG, width=8, cursor="sb_h_double_arrow")
        sash.pack(side="left", fill="y")
        sash.pack_propagate(False)

        right = tk.Frame(body, bg=BG)
        right.pack(side="left", fill="both", expand=True)

        nb = ttk.Notebook(sidebar_wrap, style="App.TNotebook")
        nb.pack(fill="both", expand=True)

        def _make_tab(title: str):
            outer = tk.Frame(nb, bg=BG)
            nb.add(outer, text=title)
            cv = tk.Canvas(outer, bg=SURFACE, highlightthickness=1, highlightbackground=BORDER)
            sb = ttk.Scrollbar(outer, orient="vertical", command=cv.yview)
            inner = tk.Frame(cv, bg=SURFACE)
            win = cv.create_window((0, 0), window=inner, anchor="nw")
            cv.configure(yscrollcommand=sb.set)
            cv.pack(side="left", fill="both", expand=True)
            sb.pack(side="right", fill="y")
            cv.bind("<Configure>", lambda e, c=cv, w=win: c.itemconfigure(w, width=e.width))
            inner.bind("<Configure>", lambda e, c=cv: c.configure(scrollregion=c.bbox("all")))
            for widget in (cv, inner):
                widget.bind("<MouseWheel>", lambda e, c=cv: c.yview_scroll(int(-e.delta / 120), "units"))
            inner.columnconfigure(0, weight=1)
            return inner, cv

        tab_track, c_track = _make_tab("Tracking")
        tab_cal, c_cal = _make_tab("Calibrate")
        tab_off, c_off = _make_tab("Offsets")
        tab_adv, c_adv = _make_tab("Advanced")

        self._build_tracking_tab(tab_track)
        self._build_calibrate_tab(tab_cal)
        self._build_offsets_tab(tab_off)
        self._build_advanced_tab(tab_adv)
        for cv in (c_track, c_cal, c_off, c_adv):
            cv.configure(scrollregion=cv.bbox("all"))

        tab_console = tk.Frame(nb, bg=SURFACE, highlightthickness=1, highlightbackground=BORDER)
        nb.add(tab_console, text="Console")
        self._build_console_tab(tab_console)
        self.after(100, self._poll_console_logs)

        def _sash_start(e):
            sash.grab_set()
            sash.bind("<B1-Motion>", _sash_move)

        def _sash_move(e):
            body_w = max(body.winfo_width(), 1)
            new_w = max(250, min(int(e.x_root - body.winfo_rootx()), int(body_w * 0.50), 520))
            sidebar_wrap.configure(width=new_w)

        def _sash_end(e):
            sash.grab_release()
            sash.unbind("<B1-Motion>")

        sash.bind("<ButtonPress-1>", _sash_start)
        sash.bind("<ButtonRelease-1>", _sash_end)

        # Right viewports
        preview_card = tk.Frame(right, bg=SURFACE, highlightbackground=BORDER, highlightthickness=1)
        preview_card.pack(side="top", fill="x")
        preview_card.pack_propagate(False)
        tk.Label(
            preview_card, text="CAMERA FEED", bg=SURFACE, fg=MUTED,
            font=("Segoe UI", 8, "bold"), anchor="w",
        ).pack(side="top", fill="x", padx=12, pady=(8, 4))
        self.preview_label = tk.Label(
            preview_card, bg=VIEWPORT_BG, text="Camera preview",
            fg=MUTED, font=("Segoe UI", 11),
        )
        self.preview_label.pack(side="top", fill="both", expand=True, padx=8, pady=(0, 8))

        sash_h = tk.Frame(right, bg=BG, height=8, cursor="sb_v_double_arrow")
        sash_h.pack(side="top", fill="x")
        sash_h.pack_propagate(False)

        p3d_card = tk.Frame(right, bg=SURFACE, highlightbackground=BORDER, highlightthickness=1)
        p3d_card.pack(side="top", fill="both", expand=True)
        tk.Label(
            p3d_card, text="3D SKELETON", bg=SURFACE, fg=MUTED,
            font=("Segoe UI", 8, "bold"), anchor="w",
        ).pack(side="top", fill="x", padx=12, pady=(8, 4))
        self.p3d_canvas = tk.Canvas(p3d_card, bg=VIEWPORT_BG, highlightthickness=0)
        self.p3d_canvas.pack(side="top", fill="both", expand=True, padx=8, pady=(0, 8))
        self.p3d_canvas.bind("<Configure>", lambda e: self._on_3d_resize())

        def _sash_h_start(e):
            sash_h.grab_set()
            sash_h.bind("<B1-Motion>", _sash_h_move)

        def _sash_h_move(e):
            h = max(right.winfo_height(), 1)
            new_h = max(160, min(int(e.y_root - right.winfo_rooty()), h - 160))
            preview_card.configure(height=new_h)

        def _sash_h_end(e):
            sash_h.grab_release()
            sash_h.unbind("<B1-Motion>")

        sash_h.bind("<ButtonPress-1>", _sash_h_start)
        sash_h.bind("<ButtonRelease-1>", _sash_h_end)

        self._right_pane = right
        self._preview_card = preview_card
        self._sash_h = sash_h
        self._p3d_card = p3d_card

        def _fit_preview_height():
            h = right.winfo_height()
            if h < 200:
                self.after(50, _fit_preview_height)
                return
            preview_card.configure(height=int(h * 0.58))
            self._update_3d_panel_visibility()
            self._draw_3d_empty()

        self.after(60, _fit_preview_height)

        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        # Action bar
        actions = tk.Frame(self, bg=BG)
        actions.grid(row=2, column=0, sticky="ew", padx=18, pady=(0, 8))
        actions.columnconfigure(0, weight=1)
        actions.columnconfigure(1, weight=1)

        self.start_btn = tk.Button(
            actions, text="Start Tracking", command=self.start,
            bg=GREEN, fg="#ffffff", activebackground=GREEN_HOVER, activeforeground="#ffffff",
            font=("Segoe UI Semibold", 10), relief="flat", padx=18, pady=9, cursor="hand2",
        )
        self.start_btn.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        attach_tooltip(self.start_btn, "Start the camera capture, InstantHMR pose pipeline, and OSC output.")

        self.stop_btn = tk.Button(
            actions, text="Stop", command=self.stop,
            bg=INPUT_BG, fg=MUTED, activebackground=RED_HOVER, activeforeground="#ffffff",
            font=("Segoe UI Semibold", 10), relief="flat", padx=18, pady=9, cursor="hand2",
            state="disabled",
        )
        self.stop_btn.grid(row=0, column=1, sticky="ew", padx=(6, 12))
        attach_tooltip(self.stop_btn, "Stop tracking and release the camera.")

        save_btn = tk.Button(
            actions, text="Save Settings", command=self._save_settings,
            bg=INPUT_BG, fg=TEXT, activebackground=BORDER, activeforeground=TEXT,
            font=("Segoe UI", 9), relief="flat", padx=14, pady=9, cursor="hand2",
            highlightthickness=1, highlightbackground=BORDER,
        )
        save_btn.grid(row=0, column=2, sticky="ns", padx=(0, 6))
        attach_tooltip(save_btn, "Save all current settings and calibration values to hmr_fbt_settings.json.")

        reset_btn = tk.Button(
            actions, text="Reset Defaults", command=self._reset_settings,
            bg=INPUT_BG, fg=MUTED, activebackground=BORDER, activeforeground=TEXT,
            font=("Segoe UI", 9), relief="flat", padx=14, pady=9, cursor="hand2",
            highlightthickness=1, highlightbackground=BORDER,
        )
        reset_btn.grid(row=0, column=3, sticky="ns")
        attach_tooltip(reset_btn, "Restore all settings and calibration offsets to factory defaults.")

        # Status bar
        self.status = tk.StringVar(value="Ready")
        status_bar = tk.Frame(self, bg=SURFACE, highlightbackground=BORDER, highlightthickness=1)
        status_bar.grid(row=3, column=0, sticky="ew")
        tk.Label(
            status_bar, textvariable=self.status, bg=SURFACE, fg=MUTED,
            font=("Segoe UI", 9), anchor="w",
        ).pack(side="left", padx=18, pady=6)

    def _build_console_tab(self, parent: tk.Frame) -> None:
        toolbar = tk.Frame(parent, bg=SURFACE)
        toolbar.pack(fill="x", padx=8, pady=(8, 4))

        self._console_autoscroll = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            toolbar, text="Auto-scroll", variable=self._console_autoscroll
        ).pack(side="left")

        def _clear():
            self._console_text.configure(state="normal")
            self._console_text.delete("1.0", "end")
            self._console_text.configure(state="disabled")

        ttk.Button(toolbar, text="Clear", command=_clear).pack(side="right")

        text_wrap = tk.Frame(parent, bg=BG)
        text_wrap.pack(fill="both", expand=True, padx=8, pady=(0, 8))

        sb = ttk.Scrollbar(text_wrap, orient="vertical")
        self._console_text = tk.Text(
            text_wrap,
            bg=BG,
            fg=TEXT,
            insertbackground=TEXT,
            relief="flat",
            font=("Consolas", 9),
            wrap="word",
            state="disabled",
            yscrollcommand=sb.set,
        )
        sb.configure(command=self._console_text.yview)
        self._console_text.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

    def _poll_console_logs(self) -> None:
        chunks = []
        while True:
            try:
                chunks.append(_CONSOLE_QUEUE.get_nowait())
            except queue.Empty:
                break
        if chunks:
            self._console_text.configure(state="normal")
            self._console_text.insert("end", "".join(chunks))
            line_count = int(self._console_text.index("end-1c").split(".")[0])
            if line_count > 5000:
                self._console_text.delete("1.0", f"{line_count - 5000}.0")
            self._console_text.configure(state="disabled")
            if self._console_autoscroll.get():
                self._console_text.see("end")
        self.after(100, self._poll_console_logs)

    def _build_tracking_tab(self, parent: tk.Frame) -> None:
        f = _TabForm(parent)

        f.section("Model")
        self.model = tk.StringVar(value="medium")
        f.combo(
            "Pose model", self.model, MODELS,
            tip="InstantHMR backbone size. 'medium' is the most accurate; smaller ones (nano/tiny) run faster. Note: 'medium-commercial' is the worst in accuracy.",
        )
        self.fit = tk.IntVar(value=2)
        f.combo(
            "Kinematic fit crops", self.fit, [0, 1, 2],
            tip="Refines the 3D pose with an analytical kinematic fit. 2 crops gives the best accuracy; 0 disables the fit for maximum speed.",
        )
        self._gpus = _enumerate_gpus()
        has_nvidia = any(g["vendor_id"] == 0x10DE for g in self._gpus)
        default_device = "tensorrt" if (has_nvidia or not sys.platform.startswith("win")) else "directml"
        self.device = tk.StringVar(value=default_device)
        self.device_label = tk.StringVar(value=RUNTIME_LABELS[default_device])
        self._syncing_device = False

        def _on_device_var(*_):
            if self._syncing_device:
                return
            self._syncing_device = True
            try:
                val = self.device.get()
                if val in RUNTIME_LABELS:
                    self.device_label.set(RUNTIME_LABELS[val])
            finally:
                self._syncing_device = False

        def _on_device_label(*_):
            if self._syncing_device:
                return
            self._syncing_device = True
            try:
                lbl = self.device_label.get()
                if lbl in RUNTIME_BY_LABEL:
                    self.device.set(RUNTIME_BY_LABEL[lbl])
            finally:
                self._syncing_device = False

        self.device.trace_add("write", _on_device_var)
        self.device_label.trace_add("write", _on_device_label)

        f.combo(
            "Inference backend", self.device_label, [RUNTIME_LABELS[d] for d in DEVICES],
            tip=(
                "Hardware backend for InstantHMR. TensorRT is fastest on NVIDIA GTX 10xx–RTX 50xx (builds a cache on first run); "
                "CUDA supports NVIDIA GPUs compatible with CUDA 12.8; DirectML supports AMD, Intel, and integrated GPUs on Windows; "
                "CPU runs without a GPU."
            ),
        )
        gpu_choices = [AUTO_GPU_LABEL, *(g["label"] for g in self._gpus)]
        self.gpu = tk.StringVar(value=AUTO_GPU_LABEL)
        f.combo(
            "GPU", self.gpu, gpu_choices,
            tip="Select which GPU to run inference on (useful for systems with multiple GPUs or integrated + discrete graphics).",
        )

        f.section("Detector")
        self.detector = tk.StringVar(value="nano")
        f.combo(
            "RF-DETR variant", self.detector, DETECTORS,
            tip="Person detector model size. Nano is fastest and usually sufficient for single-person webcam tracking.",
        )
        self.max_persons = tk.IntVar(value=1)
        f.spinbox(
            "Max persons", self.max_persons, 1, 8, 1,
            tip="Maximum number of people tracked per frame. Keep at 1 for solo VRChat FBT.",
        )
        self.det_stride = tk.IntVar(value=0)
        f.spinbox(
            "Detector stride (0 = lock-on)", self.det_stride, 0, 60, 1,
            tip="How often (in frames) to re-run the person detector. 0 locks onto the detected person using keypoints until lost.",
        )
        self.det_conf = tk.DoubleVar(value=0.5)
        f.spinbox(
            "Confidence threshold", self.det_conf, 0.1, 0.95, 0.05,
            tip="Minimum confidence required to accept a person detection. Lower this if tracking drops in dim lighting.",
        )

        f.section("Camera & Filtering")
        self.camera = tk.IntVar(value=0)
        f.spinbox(
            "Camera index", self.camera, 0, 9, 1,
            tip="Webcam device index (0 is usually your primary webcam). Changes take effect immediately.",
        )
        self.focal = tk.StringVar(value="")
        f.entry(
            "Focal length (px, optional)", self.focal,
            tip="Camera focal length in pixels for more accurate depth estimation. Leave blank to auto-estimate from frame size.",
        )
        self.pose_filter = tk.StringVar(value="adaptive-kalman")
        f.combo(
            "Pose filter", self.pose_filter, POSE_FILTERS,
            tip="Temporal smoothing filter applied to joint angles and translation. Adaptive-Kalman cuts resting jitter by ~68% with ~0 ms lag on fast movement; One-Euro cuts ~57% and adapts to speed; Alpha-Beta cuts ~27%.",
        )
        self.pose_filter_strength = tk.DoubleVar(value=0.1)
        f.slider(
            "Filter strength", self.pose_filter_strength, 0.0, 1.0, 0.05,
            tip="Smoothing intensity. Higher values reduce jitter more (0 disables filtering); 0.10 is the tuned default.",
        )
        self.vrc_deadzone_px = tk.DoubleVar(value=1.5)
        f.slider(
            "Pixel deadzone", self.vrc_deadzone_px, 0.0, 8.0, 0.5, unit="px", fmt="{:.1f}",
            tip="Ignores tiny tracker movements smaller than this pixel radius (scaled by depth and focal length) to keep limbs still while idle.",
        )

        f.section("Preview Overlays")
        self.mirror = tk.BooleanVar(value=True)
        f.check(
            "Mirror camera feed", self.mirror,
            tip="Flips the camera image horizontally like a mirror before inference.",
        )
        self.ovl_skeleton = tk.BooleanVar(value=True)
        f.check(
            "2D skeleton overlay (Blue)", self.ovl_skeleton,
            tip="Draws the raw unfiltered 2D keypoints from HMR on the camera preview in blue.",
        )
        self.ovl_filtered_skeleton = tk.BooleanVar(value=True)
        f.check(
            "Filtered skeleton overlay (Orange)", self.ovl_filtered_skeleton,
            tip="Projects the temporally filtered 3D skeleton (sent to VRChat OSC) onto the camera preview in orange.",
        )
        self.ovl_3d_skeleton = tk.BooleanVar(value=True)
        self.ovl_3d_skeleton.trace_add("write", lambda *_: self._update_3d_panel_visibility())
        f.check(
            "3D skeleton preview", self.ovl_3d_skeleton,
            tip="Shows the 3D skeleton viewport below the camera feed. Uncheck to hide it and expand the camera feed.",
        )
        self.ovl_boxes = tk.BooleanVar(value=True)
        f.check(
            "Detection bounding boxes", self.ovl_boxes,
            tip="Draws person bounding boxes and confidence scores on the camera preview.",
        )
        self.ovl_timings = tk.BooleanVar(value=True)
        f.check(
            "Latency overlay", self.ovl_timings,
            tip="Displays detector, InstantHMR, and total frame timings in the top-left corner of the camera feed.",
        )

    def _build_calibrate_tab(self, parent: tk.Frame) -> None:
        f = _TabForm(parent)

        f.section("VRChat OSC")
        self.vrc_osc_enabled = tk.BooleanVar(value=True)
        f.check(
            "Stream OSC to 127.0.0.1:9000", self.vrc_osc_enabled,
            tip="Sends tracker positions and rotations to VRChat via UDP OSC on port 9000.",
        )

        f.section("Calibration")
        self.vrc_real_height = tk.StringVar(value="")
        f.entry(
            "Real height (m, optional)", self.vrc_real_height,
            tip="Your real-world standing height in meters (e.g. 1.75). Used during calibration to automatically compute body scale.",
        )
        f.button(
            "Calibrate Tilt, Scale & Depth (Stand Straight)",
            lambda: self._start_calibration("stand"), fg="#ffffff", bg=ACCENT,
            tip="Stand straight facing the camera for 15 frames to automatically level camera pitch/roll, depth offset, and body scale.",
        )
        f.button(
            "Calibrate Leg Scale (Touch Toes)",
            lambda: self._start_calibration("toes"),
            tip="Bend down and touch your hands to your feet for 15 frames to match your leg length to your avatar.",
        )
        f.button(
            "Use Kinect v2 1080p Focal (1081.4 px)",
            lambda: self.focal.set("1081.37"),
            tip="Sets the focal length field to the known Kinect v2 1080p color camera value (1081.37 px).",
        )

        f.section("Alignment")
        self.vrc_pitch = tk.DoubleVar(value=0.0)
        f.slider(
            "Camera pitch", self.vrc_pitch, -45.0, 45.0, 0.5, unit="deg", fmt="{:.1f}",
            tip="Compensates for upward or downward tilt of your webcam.",
        )
        self.vrc_roll = tk.DoubleVar(value=0.0)
        f.slider(
            "Camera roll", self.vrc_roll, -45.0, 45.0, 0.5, unit="deg", fmt="{:.1f}",
            tip="Compensates for sideways tilt of your webcam.",
        )
        self.vrc_yaw = tk.DoubleVar(value=0.0)
        f.slider(
            "Camera yaw", self.vrc_yaw, -180.0, 180.0, 1.0, unit="deg", fmt="{:.0f}",
            tip="Rotates your tracking playspace horizontally to match your VR playspace facing direction.",
        )
        self.vrc_scale = tk.DoubleVar(value=1.0)
        f.slider(
            "Body scale", self.vrc_scale, 0.5, 1.5, 0.02,
            tip="Global multiplier for all tracker positions relative to the origin.",
        )
        self.vrc_leg_scale = tk.DoubleVar(value=1.0)
        f.slider(
            "Leg scale", self.vrc_leg_scale, 0.7, 1.4, 0.02,
            tip="Scales knee and foot distances from the hips to match avatar leg proportions.",
        )
        self.vrc_knee_straighten = tk.DoubleVar(value=0.0)
        f.slider(
            "Straight-leg assist", self.vrc_knee_straighten, 0.0, 1.0, 0.05,
            tip="Pulls knee trackers toward the hip-ankle line when legs are nearly straight to prevent false knee bending.",
        )
        self.vrc_off_x = tk.DoubleVar(value=0.0)
        f.slider(
            "Global offset X (right)", self.vrc_off_x, -2.0, 2.0, 0.02, unit="m",
            tip="Shifts all trackers left or right in VRChat space (meters).",
        )
        self.vrc_off_y = tk.DoubleVar(value=0.0)
        f.slider(
            "Global offset Y (up)", self.vrc_off_y, -2.0, 2.0, 0.02, unit="m",
            tip="Shifts all trackers up or down in VRChat space (meters).",
        )
        self.vrc_off_z = tk.DoubleVar(value=0.0)
        f.slider(
            "Global offset Z (fwd)", self.vrc_off_z, -2.0, 2.0, 0.02, unit="m",
            tip="Shifts all trackers forward or backward in VRChat space (meters).",
        )

        f.section("Active Trackers")
        self.vrc_head = tk.BooleanVar(value=True)
        f.check(
            "Head position", self.vrc_head,
            tip="Sends head position over OSC so VRChat can align camera-space tracking with your headset.",
        )
        self.vrc_head_rot = tk.BooleanVar(value=False)
        f.check(
            "Head yaw alignment", self.vrc_head_rot,
            tip="Sends chest-derived head yaw to VRChat for automatic playspace orientation alignment.",
        )
        self.vrc_chest = tk.BooleanVar(value=True)
        f.check("Chest", self.vrc_chest, tip="Enables OSC tracker 6 for upper torso / chest.")
        self.vrc_hips = tk.BooleanVar(value=True)
        f.check("Hips", self.vrc_hips, tip="Enables OSC tracker 1 for pelvis / hips.")
        self.vrc_knees = tk.BooleanVar(value=True)
        f.check("Left / Right knee", self.vrc_knees, tip="Enables OSC trackers 4 and 5 for left and right knees.")
        self.vrc_feet = tk.BooleanVar(value=True)
        f.check("Left / Right foot", self.vrc_feet, tip="Enables OSC trackers 2 and 3 for left and right feet.")
        self.vrc_foot_rot = tk.BooleanVar(value=True)
        f.check("Foot rotation", self.vrc_foot_rot, tip="Sends 3-DOF ankle/foot orientation in addition to foot position.")
        self.vrc_elbows = tk.BooleanVar(value=False)
        f.check("Left / Right elbow", self.vrc_elbows, tip="Enables OSC trackers 7 and 8 for left and right elbows.")

    def _build_offsets_tab(self, parent: tk.Frame) -> None:
        f = _TabForm(parent)
        f.section("Select Tracker")

        self._vrc_offsets = {k: [0.0] * 6 for k in TRACKER_KEYS}
        self._selected_tracker = tk.StringVar(value="chest")
        self._off_vars = [tk.DoubleVar(value=0.0) for _ in range(6)]
        self._off_syncing = False

        skel_cv = tk.Canvas(
            parent, bg=VIEWPORT_BG, height=224,
            highlightthickness=1, highlightbackground=BORDER,
        )
        skel_cv.grid(row=f.row, column=0, sticky="ew", padx=14, pady=(2, 8))
        f.row += 1
        attach_tooltip(skel_cv, "Click any tracker node to fine-tune its individual position and rotation offset.")

        nodes = {
            "head": (150, 24, "Head"),
            "chest": (150, 68, "Chest"),
            "hips": (150, 114, "Hips"),
            "left_elbow": (90, 74, "L Elbow"),
            "right_elbow": (210, 74, "R Elbow"),
            "left_knee": (118, 160, "L Knee"),
            "right_knee": (182, 160, "R Knee"),
            "left_foot": (114, 204, "L Foot"),
            "right_foot": (186, 204, "R Foot"),
        }
        edges = [
            ("head", "chest"), ("chest", "hips"),
            ("chest", "left_elbow"), ("chest", "right_elbow"),
            ("hips", "left_knee"), ("hips", "right_knee"),
            ("left_knee", "left_foot"), ("right_knee", "right_foot"),
        ]

        def _draw_skel():
            skel_cv.delete("all")
            sel = self._selected_tracker.get()
            for a, b in edges:
                ax, ay, _ = nodes[a]
                bx, by, _ = nodes[b]
                skel_cv.create_line(ax, ay, bx, by, fill=BORDER, width=2)
            for key, (x, y, label) in nodes.items():
                is_sel = key == sel
                r = 10 if is_sel else 8
                skel_cv.create_oval(
                    x - r, y - r, x + r, y + r,
                    fill=ACCENT if is_sel else INPUT_BG,
                    outline="#ffffff" if is_sel else MUTED,
                    width=2 if is_sel else 1,
                )
                skel_cv.create_text(
                    x, y + 16, text=label,
                    fill=TEXT if is_sel else MUTED,
                    font=("Segoe UI", 7, "bold" if is_sel else "normal"),
                )

        def _select_node(key: str):
            self._selected_tracker.set(key)
            self._off_syncing = True
            for var, val in zip(self._off_vars, self._vrc_offsets[key]):
                var.set(val)
            self._off_syncing = False
            _draw_skel()

        def _on_skel_click(e):
            best_k, best_d = None, 1e9
            for key, (x, y, _) in nodes.items():
                d = (e.x - x) ** 2 + (e.y - y) ** 2
                if d < best_d:
                    best_k, best_d = key, d
            if best_k is not None and best_d <= 28 ** 2:
                _select_node(best_k)

        skel_cv.bind("<Button-1>", _on_skel_click)
        self._select_node_fn = _select_node
        _draw_skel()

        def _on_off_change(*_):
            if self._off_syncing:
                return
            try:
                self._vrc_offsets[self._selected_tracker.get()] = [float(v.get()) for v in self._off_vars]
            except Exception:
                pass

        for v in self._off_vars:
            v.trace_add("write", _on_off_change)

        f.section("Selected Tracker Offset")
        tk.Label(
            parent, textvariable=self._selected_tracker, bg=SURFACE, fg=ACCENT,
            font=("Segoe UI", 9, "bold"), anchor="w",
        ).grid(row=f.row, column=0, sticky="w", padx=14, pady=(0, 4))
        f.row += 1

        specs = [
            ("Offset X (right)", -0.5, 0.5, 0.01, "m", "{:.2f}", "Fine position offset along the X axis (left/right) for the selected tracker."),
            ("Offset Y (up)", -0.5, 0.5, 0.01, "m", "{:.2f}", "Fine position offset along the Y axis (up/down) for the selected tracker."),
            ("Offset Z (fwd)", -0.5, 0.5, 0.01, "m", "{:.2f}", "Fine position offset along the Z axis (forward/back) for the selected tracker."),
            ("Pitch", -45.0, 45.0, 1.0, "deg", "{:.0f}", "Fine pitch rotation offset (degrees) for the selected tracker."),
            ("Yaw", -180.0, 180.0, 1.0, "deg", "{:.0f}", "Fine yaw rotation offset (degrees) for the selected tracker."),
            ("Roll", -45.0, 45.0, 1.0, "deg", "{:.0f}", "Fine roll rotation offset (degrees) for the selected tracker."),
        ]
        for idx, (lbl, lo, hi, res, unit, fmt, tip) in enumerate(specs):
            f.slider(lbl, self._off_vars[idx], lo, hi, res, unit=unit, fmt=fmt, tip=tip)

        btn_row = tk.Frame(parent, bg=SURFACE)
        btn_row.grid(row=f.row, column=0, sticky="ew", padx=14, pady=(6, 14))
        btn_row.columnconfigure(0, weight=1)
        btn_row.columnconfigure(1, weight=1)

        def _reset_sel():
            key = self._selected_tracker.get()
            self._vrc_offsets[key] = [0.0] * 6
            _select_node(key)

        def _reset_all():
            for k in self._vrc_offsets:
                self._vrc_offsets[k] = [0.0] * 6
            _select_node(self._selected_tracker.get())

        rst_sel = tk.Button(
            btn_row, text="Reset Selected", command=_reset_sel, bg=INPUT_BG, fg=TEXT,
            relief="flat", font=("Segoe UI", 8), cursor="hand2", pady=5,
            highlightthickness=1, highlightbackground=BORDER,
        )
        rst_sel.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        attach_tooltip(rst_sel, "Zero out position and rotation offsets for the currently selected tracker.")

        rst_all = tk.Button(
            btn_row, text="Reset All", command=_reset_all, bg=INPUT_BG, fg=RED,
            relief="flat", font=("Segoe UI", 8), cursor="hand2", pady=5,
            highlightthickness=1, highlightbackground=BORDER,
        )
        rst_all.grid(row=0, column=1, sticky="ew", padx=(4, 0))
        attach_tooltip(rst_all, "Zero out per-tracker offsets for all trackers.")

    def _build_advanced_tab(self, parent: tk.Frame) -> None:
        f = _TabForm(parent)

        f.section("Latency & Scheduling")
        self.vrc_low_latency = tk.BooleanVar(value=False)
        f.check(
            "Skip preview frames for lower latency", self.vrc_low_latency,
            tip="Renders the GUI preview every 4th frame while still sending OSC every frame, reducing UI overhead.",
        )
        self.vrc_cam_drain = tk.BooleanVar(value=True)
        f.check(
            "Drain stale USB camera frames", self.vrc_cam_drain,
            tip="Flushes buffered camera frames before reading so inference always uses the newest frame.",
        )
        self.vrc_high_prio = tk.BooleanVar(value=True)
        f.check(
            "Prioritize GPU & CPU over VRChat", self.vrc_high_prio,
            tip="Sets high Windows CPU and D3D GPU scheduling priority so VRChat does not starve pose inference.",
        )

        self.vrc_target_fps = tk.IntVar(value=45)
        f.slider(
            "Target FPS (0 = uncapped)", self.vrc_target_fps, 0, 60, 5, unit="fps", fmt="{:d}",
            tip="Caps the tracking loop rate to keep GPU usage steady and leave headroom for VRChat. 0 runs uncapped.",
        )
        self.vrc_lead_ms = tk.DoubleVar(value=0.0)
        f.slider(
            "Velocity + accel prediction lead", self.vrc_lead_ms, 0.0, 40.0, 2.0, unit="ms", fmt="{:.0f}",
            tip="Extrapolates tracker positions slightly forward in time using filtered velocity and acceleration to offset camera/inference latency.",
        )
        self.vrc_accel_strength = tk.DoubleVar(value=0.0)
        f.slider(
            "Acceleration prediction strength", self.vrc_accel_strength, 0.0, 2.0, 0.1, fmt="{:.1f}",
            tip="Controls how strongly acceleration contributes to prediction lead, helping trackers follow speeding up and slowing down sooner.",
        )

    # ---------------- Settings ----------------
    SETTINGS_PATH = ROOT_DIR / "hmr_fbt_settings.json"
    _SETTING_VARS = (
        "model", "fit", "device", "gpu", "detector", "max_persons", "det_stride", "det_conf",
        "camera", "focal", "pose_filter", "pose_filter_strength", "vrc_deadzone_px",
        "mirror", "ovl_skeleton", "ovl_filtered_skeleton", "ovl_3d_skeleton", "ovl_boxes", "ovl_timings",
        "vrc_osc_enabled", "vrc_pitch", "vrc_roll", "vrc_yaw", "vrc_scale", "vrc_leg_scale",
        "vrc_knee_straighten", "vrc_off_x", "vrc_off_y", "vrc_off_z", "vrc_real_height",
        "vrc_head", "vrc_head_rot", "vrc_hips", "vrc_feet", "vrc_foot_rot",
        "vrc_knees", "vrc_chest", "vrc_elbows",
        "vrc_low_latency", "vrc_cam_drain", "vrc_high_prio", "vrc_target_fps", "vrc_lead_ms", "vrc_accel_strength",
    )

    def _snapshot_settings(self) -> dict:
        return {
            "vars": {k: getattr(self, k).get() for k in self._SETTING_VARS},
            "offsets": {k: list(v) for k, v in self._vrc_offsets.items()},
        }

    def _apply_settings_dict(self, data: dict) -> None:
        for k, val in data.get("vars", {}).items():
            if hasattr(self, k):
                try:
                    getattr(self, k).set(val)
                except Exception:
                    pass
        for k, vals in data.get("offsets", {}).items():
            if k in self._vrc_offsets and len(vals) == 6:
                self._vrc_offsets[k] = [float(x) for x in vals]
        if hasattr(self, "_select_node_fn"):
            self._select_node_fn(self._selected_tracker.get())

    def _save_settings(self) -> None:
        try:
            self.SETTINGS_PATH.write_text(json.dumps(self._snapshot_settings(), indent=2), encoding="utf-8")
            self.status.set("Settings saved")
        except Exception as e:
            self.status.set(f"Failed to save settings: {e}")

    def _load_settings(self) -> None:
        if not self.SETTINGS_PATH.exists():
            return
        try:
            data = json.loads(self.SETTINGS_PATH.read_text(encoding="utf-8"))
            self._apply_settings_dict(data)
        except Exception:
            pass

    def _reset_settings(self) -> None:
        self._apply_settings_dict(self._default_settings)
        try:
            if self.SETTINGS_PATH.exists():
                self.SETTINGS_PATH.unlink()
        except Exception:
            pass
        self.status.set("Settings reset to defaults")

    # ---------------- Pipeline & Runtime ----------------
    def _parse_focal(self) -> float | None:
        s = self.focal.get().strip()
        if not s:
            return None
        try:
            return float(s)
        except ValueError:
            raise ValueError("Focal length must be a number")

    def _current_pose_filter(self) -> tuple[str | None, float]:
        kind = self.pose_filter.get()
        strength = float(self.pose_filter_strength.get())
        if kind == "none" or strength <= 0.0:
            return None, strength
        return kind, strength

    def _bind_realtime_settings(self) -> None:
        for var in (self.pose_filter, self.pose_filter_strength,
                    self.det_conf, self.det_stride, self.max_persons, self.focal):
            var.trace_add("write", lambda *_: self._apply_realtime_settings())
        for var in (self.model, self.fit, self.device, self.gpu, self.detector):
            var.trace_add("write", lambda *_: self._schedule_model_reload())
        self.camera.trace_add("write", lambda *_: self._on_camera_change())
        self.vrc_high_prio.trace_add("write", lambda *_: self._apply_process_priority())
        self._apply_process_priority()

    def _apply_process_priority(self) -> None:
        if not sys.platform.startswith("win"):
            return
        try:
            import ctypes
            high = bool(self.vrc_high_prio.get())
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            proc = k32.GetCurrentProcess()
            k32.SetPriorityClass(proc, 0x00000080 if high else 0x00000020)
            gdi32 = ctypes.windll.gdi32
            gdi32.D3DKMTSetProcessSchedulingPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_int]
            gdi32.D3DKMTSetProcessSchedulingPriorityClass.restype = ctypes.c_int32
            if high:
                if gdi32.D3DKMTSetProcessSchedulingPriorityClass(proc, 4) != 0:
                    gdi32.D3DKMTSetProcessSchedulingPriorityClass(proc, 3)
            else:
                gdi32.D3DKMTSetProcessSchedulingPriorityClass(proc, 1)
        except Exception:
            pass

    def _on_camera_change(self) -> None:
        if self.process is not None:
            self._camera_dirty.set()

    def _start_calibration(self, mode: str = "stand") -> None:
        if self.process is None:
            self.status.set("Start tracking first, then calibrate")
            return
        self._calib_frames = []
        self._calib_prev_joints = None
        self._calib_mode = mode
        if mode == "toes":
            self._calib_waiting_tpose = False
            self._calibrating = True
            self.status.set("Calibrating leg scale: touch hands to feet for 15 frames...")
        else:
            self._calib_waiting_tpose = True
            self._calibrating = False
            self.status.set("Waiting for T-pose... Stand in view and hold both arms out")

    def _schedule_model_reload(self) -> None:
        if self.process is None or self._starting:
            return
        if self._reload_after_id is not None:
            self.after_cancel(self._reload_after_id)
        self._reload_after_id = self.after(200, self._start_model_reload)

    def _start_model_reload(self) -> None:
        self._reload_after_id = None
        if self.process is None or self._reloading_models:
            return
        self._reloading_models = True
        self.status.set("Reloading model...")
        threading.Thread(target=self._reload_models_worker, daemon=True).start()

    def _reload_models_worker(self) -> None:
        try:
            new_pipe = self.build_pipeline()
            if not self.stop_event.is_set() and self.process is not None:
                with self._pipeline_lock:
                    old_pipe = self.process
                    self.process = new_pipe
                if old_pipe is not None:
                    old_pipe.close()
                self.after(0, lambda: self.status.set("Tracking active"))
            else:
                new_pipe.close()
        except Exception as e:
            self.after(0, lambda e=e: self.status.set(f"Model reload failed: {e}"))
        finally:
            self._reloading_models = False

    def _apply_realtime_settings(self) -> None:
        pipeline = self.process
        if pipeline is None:
            return
        try:
            kind, strength = self._current_pose_filter()
            if kind is None:
                pipeline.hmr.pose_filter = None
            elif pipeline.hmr.pose_filter is not None and pipeline.hmr.pose_filter.kind == kind:
                pipeline.hmr.pose_filter.set_strength(strength)
            else:
                from instanthmr.smoothing import PoseFilter
                pipeline.hmr.pose_filter = PoseFilter(kind, strength=strength)
        except Exception:
            pass

        try:
            pipeline.detector.confidence = float(self.det_conf.get())
        except Exception:
            pass
        try:
            pipeline.detector_stride = max(0, int(self.det_stride.get()))
        except Exception:
            pass
        try:
            mp = max(1, int(self.max_persons.get()))
            if mp > pipeline.hmr.max_batch:
                self._schedule_model_reload()
            else:
                pipeline.detector.max_persons = mp
        except Exception:
            pass
        try:
            pipeline.hmr.focal = self._parse_focal()
        except Exception:
            pass
        try:
            if self._smoother is not None:
                if kind is None:
                    self._smoother = None
                else:
                    self._smoother.set_strength(strength)
        except Exception:
            pass

    def _resolve_device_id(self, device: str) -> int:
        if device == "cpu":
            return 0
        sel = self.gpu.get()
        if not sel or sel == AUTO_GPU_LABEL:
            return 0
        for g in self._gpus:
            if g["label"] == sel:
                if device == "directml":
                    return g["dxgi_index"]
                if device in ("tensorrt", "cuda"):
                    if g["cuda_index"] is None:
                        raise RuntimeError(
                            f"Selected GPU '{g['name']}' does not support CUDA. "
                            "Switch Inference backend to DirectML or select Auto / an NVIDIA GPU."
                        )
                    return g["cuda_index"]
                return 0
        return 0

    def _ensure_ort_runtime(self, device: str) -> None:
        """Ensure the matching ONNX Runtime package (DirectML vs CUDA/TensorRT) is available on sys.path."""
        ort_mod = sys.modules.get("onnxruntime")
        if device == "directml":
            if ort_mod is not None:
                if "DmlExecutionProvider" not in ort_mod.get_available_providers():
                    raise RuntimeError(
                        "Please save settings and restart HMR_FBT to switch from CUDA/TensorRT to DirectML."
                    )
                return
            if not (DML_ORT_DIR / "onnxruntime").exists():
                msg = "Installing DirectML runtime (one-time download)..."
                self.after(0, lambda: self.status.set(msg))
                self.after(0, lambda: self._show_message(msg))
                print(f"[DirectML] {msg}", flush=True)
                uv_exe = ROOT_DIR / ".tools" / "uv.exe"
                uv_cmd = str(uv_exe) if uv_exe.exists() else shutil.which("uv")
                if uv_cmd:
                    cmd = [
                        uv_cmd, "pip", "install", "--python", sys.executable,
                        "--target", str(DML_ORT_DIR), "--no-deps", "onnxruntime-directml",
                    ]
                else:
                    cmd = [
                        sys.executable, "-m", "pip", "install",
                        "--target", str(DML_ORT_DIR), "--no-deps", "onnxruntime-directml",
                    ]
                kwargs: dict = {"stdout": subprocess.PIPE, "stderr": subprocess.STDOUT, "text": True}
                if sys.platform.startswith("win"):
                    kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
                proc = subprocess.run(cmd, **kwargs)
                if proc.returncode != 0:
                    err = (proc.stdout or "").strip()
                    raise RuntimeError(
                        f"Failed to install onnxruntime-directml: {err.splitlines()[-1] if err else proc.returncode}"
                    )
                print("[DirectML] Runtime installed.", flush=True)
            dml_str = str(DML_ORT_DIR)
            if dml_str not in sys.path:
                sys.path.insert(0, dml_str)
        elif device in ("tensorrt", "cuda") and ort_mod is not None:
            if "CUDAExecutionProvider" not in ort_mod.get_available_providers():
                raise RuntimeError(
                    "Please save settings and restart HMR_FBT to switch from DirectML to CUDA/TensorRT."
                )

    def _ensure_trt_cache(self, model_path: Path, fit: int, focal: float | None, max_persons: int, device_id: int = 0) -> bool:
        """Build TensorRT engine cache in a subprocess so ONNX Runtime does not hold the GUI GIL."""
        trt_dir = (MODELS_DIR / "trt_cache" / model_path.stem) if fit else (MODELS_DIR / "trt_cache")
        if trt_dir.exists() and any(trt_dir.glob("*.engine")):
            return True

        msg = "Building TensorRT engine cache (first run may take 1-2 min)..."
        self.after(0, lambda: self.status.set(msg))
        self.after(0, lambda: self._show_message(msg))

        script = (
            "import sys; "
            f"sys.path.insert(0, {str(REPO_DIR)!r}); "
            "import onnxruntime as ort; "
            "ort.set_default_logger_severity(0); "
            "from instanthmr.inference import InstantHMR; "
            "print('[TensorRT] Initializing ONNX Runtime session...', flush=True); "
            f"hmr = InstantHMR({str(model_path)!r}, device='tensorrt', focal={focal!r}, max_batch={max_persons}, device_id={device_id}); "
            "print('[TensorRT] Warming up / building engine cache...', flush=True); "
            f"hmr.warmup({max_persons}); "
            "print('[TensorRT] Engine cache ready.', flush=True)"
        )
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        kwargs: dict = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "text": True,
            "bufsize": 1,
            "env": env,
        }
        if sys.platform.startswith("win"):
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

        print(f"[TensorRT] {msg}", flush=True)
        proc = subprocess.Popen([sys.executable, "-c", script], **kwargs)
        output_lines: list[str] = []

        def _drain_output() -> None:
            if proc.stdout is None:
                return
            for line in proc.stdout:
                output_lines.append(line)
                print(line, end="", flush=True)

        reader = threading.Thread(target=_drain_output, daemon=True)
        reader.start()

        while proc.poll() is None:
            if self.stop_event.is_set():
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                return False
            time.sleep(0.1)

        reader.join(timeout=2)
        if proc.returncode != 0:
            err = "".join(output_lines).strip()
            raise RuntimeError(err.splitlines()[-1] if err else f"TensorRT cache build failed (exit {proc.returncode})")
        return True

    def build_pipeline(self):
        from instanthmr import PosePipeline
        from instanthmr.detector import PersonDetector
        from instanthmr.inference import InstantHMR
        from instanthmr.models import resolve_model

        focal = self._parse_focal()
        pose_filter, strength = self._current_pose_filter()
        max_persons = int(self.max_persons.get())

        model_name = self.model.get()
        fit_val = int(self.fit.get())
        device = self.device.get()
        device_id = self._resolve_device_id(device)
        hmr_key = (model_name, fit_val, device, device_id, max_persons)
        if self._cached_hmr is None or self._cached_hmr_key != hmr_key:
            self._ensure_ort_runtime(device)
            model_path = resolve_model(model_name, fit_val)
            if device == "tensorrt":
                if not self._ensure_trt_cache(model_path, fit_val, focal, max_persons, device_id=device_id):
                    return None
            self._cached_hmr = InstantHMR(
                model_path,
                device=device, focal=focal, max_batch=max_persons, device_id=device_id,
            )
            self._cached_hmr.warmup(max_persons)
            self._cached_hmr_key = hmr_key

        det_key = (self.detector.get(),)
        if self._cached_detector is None or self._cached_det_key != det_key:
            self._cached_detector = PersonDetector(self.detector.get(), float(self.det_conf.get()), max_persons)
            self._cached_detector(np.zeros((288, 288, 3), np.uint8))
            self._cached_det_key = det_key

        return PosePipeline(
            model=self.model.get(), fit=int(self.fit.get()), device=self.device.get(),
            detector=self.detector.get(), det_confidence=float(self.det_conf.get()),
            max_persons=max_persons, detector_stride=int(self.det_stride.get()),
            focal=focal, pose_filter=pose_filter, pose_filter_strength=strength,
            async_detector=True, hmr=self._cached_hmr, detector_model=self._cached_detector,
            device_id=device_id,
        )

    def start(self) -> None:
        if self.process is not None or self._starting:
            return
        self._starting = True
        self._failed = False
        self._smoother = None
        self.stop_event.clear()
        self.start_btn.config(state="disabled", bg=INPUT_BG, fg=MUTED)
        self.stop_btn.config(state="normal", bg=RED, fg="#ffffff")
        self._stats_reset()
        self._set_state("loading")

        try:
            dev_id = self._resolve_device_id(self.device.get())
        except Exception:
            dev_id = 0
        models_cached = (
            self._cached_hmr is not None
            and self._cached_hmr_key == (self.model.get(), int(self.fit.get()), self.device.get(), dev_id, int(self.max_persons.get()))
            and self._cached_detector is not None
            and self._cached_det_key == (self.detector.get(),)
        )
        msg = "Opening camera..." if models_cached else "Loading models (first run downloads weights into models/)..."
        self.status.set(msg)
        self._show_message(msg)
        threading.Thread(target=self._worker_thread, daemon=True).start()

    def _worker_thread(self) -> None:
        try:
            pipeline = self.build_pipeline()
        except Exception as e:
            self.after(0, lambda e=e: self._fail(str(e)))
            self.after(0, self._stopped)
            return
        if pipeline is None or self.stop_event.is_set():
            self.after(0, self._stopped)
            return
        self.process = pipeline
        self._run(pipeline)

    def stop(self) -> None:
        self.stop_event.set()

    def _set_state(self, kind: str) -> None:
        states = {
            "idle": ("IDLE", MUTED, INPUT_BG),
            "loading": ("LOADING", AMBER, INPUT_BG),
            "running": ("LIVE", "#ffffff", GREEN),
            "error": ("ERROR", "#ffffff", RED),
        }
        label, fg, bg = states.get(kind, ("IDLE", MUTED, INPUT_BG))
        self.state_badge.config(text=label, fg=fg, bg=bg)

    def _stats_reset(self) -> None:
        self._fps_ts = []
        self._stats = {"det_ms": 0.0, "hmr_ms": 0.0, "persons": 0, "fps": 0.0}
        self.stats_label.config(text="")

    def _show_message(self, text: str, fg: str = MUTED) -> None:
        self._photo = None
        self._photo_size = None
        self.preview_label.config(image="", text=text, fg=fg, font=("Segoe UI", 11))

    # ---------------- Capture Loop ----------------
    def _run(self, pipeline) -> None:
        cap = _open_camera(int(self.camera.get()))
        try:
            self.after(0, lambda: self.status.set("Warming up camera..."))
            self.after(0, lambda: self._show_message("Warming up camera..."))

            warmup = 0
            while not self.stop_event.is_set():
                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0:
                    break
                warmup += 1
                if warmup > 200:
                    raise RuntimeError("Camera timed out. Close other apps using the camera and retry.")
                time.sleep(0.1)
            if self.stop_event.is_set():
                cap.release()
                return

            self.after(0, lambda: self._set_state("running"))
            self.after(0, lambda: self.status.set("Tracking active"))

            grabber = _CameraGrabber(cap, drain_var=self.vrc_cam_drain)
            last_seq = -1
            frame_i = 0
            last_frame_ts = time.perf_counter()
            try:
                while not self.stop_event.is_set():
                    if self._camera_dirty.is_set():
                        self._camera_dirty.clear()
                        grabber.stop()
                        cap.release()
                        cap = _open_camera(int(self.camera.get()))
                        grabber = _CameraGrabber(cap, drain_var=self.vrc_cam_drain)
                        last_seq = -1
                        last_frame_ts = time.perf_counter()
                        self.after(0, lambda: self.status.set("Switched camera"))
                        continue

                    bgr, seq = grabber.read_latest(last_seq)
                    if bgr is None:
                        if time.perf_counter() - last_frame_ts > 10.0:
                            raise RuntimeError("Camera stopped delivering frames.")
                        time.sleep(0.001)
                        continue

                    last_seq = seq
                    t_frame_start = time.perf_counter()
                    last_frame_ts = t_frame_start
                    frame_i += 1

                    if self.mirror.get():
                        bgr = cv2.flip(bgr, 1)
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

                    try:
                        now_ts = time.time()
                        with self._pipeline_lock:
                            active_pipe = self.process or pipeline
                            result = active_pipe(rgb, now_ts)
                        kind, strength = self._current_pose_filter()
                        if kind is not None and strength > 0.0:
                            if self._smoother is None or getattr(self._smoother, "kind", None) != kind:
                                from instanthmr.smoothing import TemporalSmoother
                                self._smoother = TemporalSmoother(fields=("cam_trans",), strength=strength, kind=kind)
                            result.persons = self._smoother(result.persons, now_ts)
                    except Exception as e:
                        raise RuntimeError(f"Pipeline error: {e}")

                    if result.persons:
                        from vrchat_osc import VRChatOSCStreamer, calibrate_from_joints, calibrate_touch_toes, extract_trackers
                        raw_j = result.persons[0].joints_3d_cam
                        self._last_raw_joints = raw_j

                        if self._calib_waiting_tpose:
                            ok_tp, hint = _detect_tpose(raw_j, self._calib_prev_joints)
                            self._calib_prev_joints = raw_j.copy()
                            if ok_tp:
                                self._calib_waiting_tpose = False
                                self._calibrating = True
                                self._calib_frames = []
                                self.after(0, lambda: self.status.set("T-pose detected! Hold still (0/15)..."))
                            elif frame_i % 8 == 0:
                                self.after(0, lambda h=hint: self.status.set(f"Waiting for T-pose: {h}"))
                        elif self._calibrating:
                            self._calib_frames.append(raw_j.copy())
                            if self._calib_mode == "stand" and len(self._calib_frames) % 3 == 0:
                                n_f = len(self._calib_frames)
                                self.after(0, lambda n=n_f: self.status.set(f"Calibrating T-pose ({n}/15)..."))
                            if len(self._calib_frames) >= 15:
                                frames = list(self._calib_frames)
                                mode = self._calib_mode
                                self._calibrating = False
                                self._calib_frames = []
                                if mode == "toes":
                                    ls = calibrate_touch_toes(frames, float(self.vrc_pitch.get()), float(self.vrc_roll.get()))
                                    self.after(0, lambda val=ls: (
                                        self.vrc_leg_scale.set(val),
                                        self.status.set(f"Calibrated leg scale: {val}"),
                                    ))
                                else:
                                    rh_s = self.vrc_real_height.get().strip()
                                    rh = float(rh_s) if rh_s else None
                                    pitch_d, roll_d, depth_d, sc = calibrate_from_joints(frames, real_height_m=rh)

                                    def _apply_cal(p=pitch_d, r=roll_d, d=depth_d, s=sc):
                                        self.vrc_pitch.set(p)
                                        self.vrc_roll.set(r)
                                        self.vrc_off_z.set(d)
                                        if s is not None:
                                            self.vrc_scale.set(s)
                                        self.status.set(
                                            f"Calibrated: pitch {p} deg, roll {r} deg, Z {d} m"
                                            + (f", scale {s}" if s else "")
                                        )

                                    self.after(0, _apply_cal)

                        self._last_vrc_trackers = extract_trackers(
                            raw_j,
                            pitch_deg=float(self.vrc_pitch.get()),
                            roll_deg=float(self.vrc_roll.get()),
                            yaw_deg=float(self.vrc_yaw.get()),
                            scale=float(self.vrc_scale.get()),
                            leg_scale=float(self.vrc_leg_scale.get()),
                            knee_straighten=float(self.vrc_knee_straighten.get()),
                            offset_xyz=(
                                float(self.vrc_off_x.get()),
                                float(self.vrc_off_y.get()),
                                float(self.vrc_off_z.get()),
                            ),
                            vertices_cam=result.persons[0].vertices_cam,
                        )
                        if self.vrc_osc_enabled.get():
                            if self._osc_streamer is None:
                                self._osc_streamer = VRChatOSCStreamer()
                            self._osc_streamer.send(
                                self._last_vrc_trackers,
                                head=bool(self.vrc_head.get()),
                                head_rot=bool(self.vrc_head_rot.get()),
                                hips=bool(self.vrc_hips.get()),
                                feet=bool(self.vrc_feet.get()),
                                foot_rot=bool(self.vrc_foot_rot.get()),
                                knees=bool(self.vrc_knees.get()),
                                chest=bool(self.vrc_chest.get()),
                                elbows=bool(self.vrc_elbows.get()),
                                lead_ms=float(self.vrc_lead_ms.get()),
                                accel_strength=float(self.vrc_accel_strength.get()),
                                timestamp=now_ts,
                                offsets={k: tuple(v) for k, v in self._vrc_offsets.items()},
                                deadzone_px=float(self.vrc_deadzone_px.get()),
                                focal_px=float(getattr(result.persons[0], "focal_length", 1081.37)),
                            )
                    else:
                        self._last_vrc_trackers = None

                    self._record_stats(result)
                    preview_stride = 4 if self.vrc_low_latency.get() else 1
                    if frame_i % preview_stride == 0:
                        self._draw_2d_overlay(bgr, result)
                        self._schedule_ui_update(bgr, result)

                    tfps = int(self.vrc_target_fps.get())
                    if tfps > 0:
                        rem = (1.0 / tfps) - (time.perf_counter() - t_frame_start)
                        if rem > 0.001:
                            time.sleep(rem)
            finally:
                grabber.stop()
        except Exception as e:
            self.after(0, lambda e=e: self._fail(str(e)))
        finally:
            cap.release()
            with self._pipeline_lock:
                if self.process is not None and self.process is not pipeline:
                    self.process.close()
            pipeline.close()
            self.after(0, self._stopped)

    def _draw_2d_overlay(self, bgr: np.ndarray, result) -> None:
        thick = max(2, round(min(bgr.shape[:2]) / 400))
        for p in result.persons:
            j = p.joints_2d
            x1, y1, x2, y2 = p.bbox.astype(int)
            if self.ovl_boxes.get():
                cv2.rectangle(bgr, (x1, y1), (x2, y2), (59, 130, 246), thick)
                cv2.putText(
                    bgr, f"{p.confidence:.2f}", (x1, max(0, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (59, 130, 246), 1, cv2.LINE_AA,
                )
            if self.ovl_skeleton.get():
                pts = j.astype(int)
                for a, b in BODY_EDGES:
                    if a < len(pts) and b < len(pts):
                        cv2.line(bgr, tuple(pts[a]), tuple(pts[b]), (250, 165, 96), thick, cv2.LINE_AA)
                for idx in BODY_JOINTS:
                    if idx < len(pts):
                        cv2.circle(bgr, tuple(pts[idx]), thick + 1, (250, 165, 96), -1, cv2.LINE_AA)
            if self.ovl_filtered_skeleton.get():
                j3 = getattr(p, "joints_3d_cam", None)
                f_px = float(getattr(p, "focal_length", 0.0) or 0.0)
                if j3 is not None and len(j3) > 0 and f_px > 1.0:
                    bh, bw = bgr.shape[:2]
                    z3 = np.maximum(j3[:, 2], 0.1)
                    u3 = np.round(f_px * (j3[:, 0] / z3) + bw * 0.5).astype(int)
                    v3 = np.round(f_px * (j3[:, 1] / z3) + bh * 0.5).astype(int)
                    for a, b in BODY_EDGES:
                        if a < len(u3) and b < len(u3):
                            cv2.line(bgr, (int(u3[a]), int(v3[a])), (int(u3[b]), int(v3[b])), (60, 160, 255), thick, cv2.LINE_AA)
                    for idx in BODY_JOINTS:
                        if idx < len(u3):
                            cv2.circle(bgr, (int(u3[idx]), int(v3[idx])), thick + 1, (80, 185, 255), -1, cv2.LINE_AA)

        if not self.ovl_timings.get():
            return
        is_async = self.process is not None and getattr(self.process, "async_detector", False)
        total = result.hmr_ms if is_async else (result.detector_ms + result.hmr_ms)
        fps = 1000.0 / total if total > 0 else 0.0
        det_tag = " (bg)" if is_async else ""
        lines = [
            f"det   {result.detector_ms:5.1f} ms{det_tag}",
            f"hmr   {result.hmr_ms:5.1f} ms",
            f"total {total:5.1f} ms ({fps:.0f} fps)",
        ]
        scale = max(0.5, min(bgr.shape[:2]) / 1200)
        line_h = int(22 * scale)
        panel = bgr.copy()
        cv2.rectangle(panel, (8, 8), (int(220 * scale) + 12, 16 + line_h * len(lines)), (15, 15, 18), -1)
        cv2.addWeighted(panel, 0.6, bgr, 0.4, 0, bgr)
        for k, line in enumerate(lines):
            cv2.putText(
                bgr, line, (14, 14 + line_h * (k + 1)), cv2.FONT_HERSHEY_SIMPLEX,
                scale * 0.58, (240, 240, 242), max(1, round(scale * 1.3)), cv2.LINE_AA,
            )

    def _record_stats(self, result) -> None:
        now = time.perf_counter()
        self._fps_ts.append(now)
        self._fps_ts = [t for t in self._fps_ts if now - t < 2.0]
        fps = len(self._fps_ts) / 2.0 if self._fps_ts else 0.0
        self._stats = {
            "det_ms": result.detector_ms,
            "hmr_ms": result.hmr_ms,
            "persons": len(result.persons),
            "fps": fps,
        }

    def _schedule_ui_update(self, bgr: np.ndarray, result) -> None:
        with self._ui_lock:
            self._pending_ui = (bgr, result)
            if not self._ui_scheduled:
                self._ui_scheduled = True
                self.after(0, self._flush_ui)

    def _flush_ui(self) -> None:
        with self._ui_lock:
            item = self._pending_ui
            self._pending_ui = None
            self._ui_scheduled = False
        if item is not None and not self.stop_event.is_set():
            bgr, result = item
            self._show_frame(bgr)
            if self.ovl_3d_skeleton.get():
                self._show_3d(result)
            else:
                self._draw_3d_empty()

    def _show_frame(self, bgr: np.ndarray) -> None:
        h, w = bgr.shape[:2]
        if self.preview_label.winfo_width() > 10:
            max_w = max(640, self.preview_label.winfo_width() - 6)
            if w > max_w:
                scale = max_w / w
                bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rh, rw = rgb.shape[:2]
        from PIL import Image, ImageTk
        pil_img = Image.fromarray(rgb)
        if self._photo is None or self._photo_size != (rw, rh):
            self._photo = ImageTk.PhotoImage(pil_img)
            self._photo_size = (rw, rh)
            self.preview_label.config(image=self._photo, text="")
        else:
            self._photo.paste(pil_img)
        self.stats_label.config(
            text=f"{self._stats['fps']:4.1f} fps  |  det {self._stats['det_ms']:4.1f} ms  |  "
                 f"hmr {self._stats['hmr_ms']:4.1f} ms  |  {self._stats['persons']}p"
        )

    # ---------------- 3D Preview ----------------
    def _update_3d_panel_visibility(self) -> None:
        if not hasattr(self, "_p3d_card"):
            return
        if self.ovl_3d_skeleton.get():
            self._preview_card.pack_configure(fill="x", expand=False)
            if self._right_pane.winfo_height() >= 200:
                self._preview_card.configure(height=int(self._right_pane.winfo_height() * 0.58))
            self._sash_h.pack(side="top", fill="x")
            self._p3d_card.pack(side="top", fill="both", expand=True)
        else:
            self._sash_h.pack_forget()
            self._p3d_card.pack_forget()
            self._preview_card.pack_configure(fill="both", expand=True)

    def _on_3d_resize(self) -> None:
        self.after(30, lambda: self._show_3d(self._last_3d_result) if self._last_3d_result is not None
                   else self._draw_3d_empty())

    def _draw_3d_empty(self) -> None:
        self.p3d_canvas.delete("all")
        self.p3d_canvas.update_idletasks()
        w = max(self.p3d_canvas.winfo_width(), 200)
        h = max(self.p3d_canvas.winfo_height(), 120)
        self.p3d_canvas.create_text(
            w // 2, h // 2, text="3D skeleton preview",
            fill=MUTED, font=("Segoe UI", 11),
        )

    def _show_3d(self, result) -> None:
        if result is None:
            self._draw_3d_empty()
            return
        self._last_3d_result = result
        c = self.p3d_canvas
        c.delete("all")
        w = max(c.winfo_width() - 4, 200)
        h = max(c.winfo_height() - 4, 80)
        c.create_rectangle(0, 0, w, h, fill=VIEWPORT_BG, outline="")

        if not result.persons:
            c.create_text(w // 2, h // 2, text="No person detected", fill=MUTED, font=("Segoe UI", 11))
            return

        for person_idx, p in enumerate(result.persons[:2]):
            self._draw_3d_person(c, p, w, h, person_idx, min(len(result.persons), 2))

    def _draw_3d_person(self, c: tk.Canvas, p, w: int, h: int, idx: int, n_persons: int) -> None:
        panel_w = w // n_persons
        x0 = panel_w * idx
        c.create_rectangle(x0, 0, x0 + panel_w, h, outline=BORDER, width=1)
        cx, cy = x0 + panel_w / 2, h / 2

        raw = []
        for j in p.joints_3d_cam:
            z = max(float(j[2]), 0.001)
            raw.append((float(j[0]) / z, float(j[1]) / z, z))
        if not raw:
            return

        rxs = [x for x, _, _ in raw]
        rys = [y for _, y, _ in raw]
        xmin, xmax = min(rxs), max(rxs)
        ymin, ymax = min(rys), max(rys)
        scale = min(max(panel_w - 40, 50) / max(xmax - xmin, 1e-3),
                    max(h - 40, 40) / max(ymax - ymin, 1e-3))

        pts = [
            (cx + (x - (xmin + xmax) / 2) * scale, cy + (y - (ymin + ymax) / 2) * scale, z)
            for x, y, z in raw
        ]
        zs = [z for _, _, z in pts]
        zmin, zmax = min(zs), max(zs)
        zspan = max(zmax - zmin, 0.001)

        for a, b in FULL_EDGES:
            if a >= len(pts) or b >= len(pts):
                continue
            ax, ay, az = pts[a]
            bx, by, bz = pts[b]
            t = ((az + bz) / 2 - zmin) / zspan
            c.create_line(ax, ay, bx, by, fill=_depth_color(t), width=max(1, int(3.5 - 2 * t)), capstyle="round")

        for x, y, z in pts:
            t = (z - zmin) / zspan
            r = max(2, 5 - 3 * t)
            c.create_oval(x - r, y - r, x + r, y + r, fill=_depth_color(t), outline="")

        c.create_text(
            x0 + 10, 8, text=f"Person {idx + 1} ({p.confidence:.2f})",
            fill=MUTED, font=("Segoe UI", 8), anchor="nw",
        )

    def _fail(self, message: str) -> None:
        self.stop_event.set()
        self._failed = True
        self._starting = False
        self._set_state("error")
        self.status.set(f"Error: {message}")
        self._show_message(message, fg=RED)
        self._draw_3d_empty()
        self._last_3d_result = None

    def _stopped(self) -> None:
        self.process = None
        self._starting = False
        if self.stop_event.is_set():
            self.start_btn.config(state="normal", bg=GREEN, fg="#ffffff")
            self.stop_btn.config(state="disabled", bg=INPUT_BG, fg=MUTED)
            if not self._failed:
                self._set_state("idle")
                self.status.set("Stopped")
        self._failed = False
        self._last_3d_result = None

    def _on_close(self) -> None:
        self.stop_event.set()
        self.destroy()

    def run(self) -> None:
        self.mainloop()


class _CameraGrabber:
    """Reads camera frames on a dedicated thread so cap.read() never stalls inference."""

    def __init__(self, cap, drain_var=None):
        self.cap = cap
        self.drain_var = drain_var
        self.lock = threading.Lock()
        self.frame = None
        self.seq = 0
        self.stopped = False
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self) -> None:
        while not self.stopped:
            if self.drain_var is not None and self.drain_var.get():
                for _ in range(3):
                    t0 = time.perf_counter()
                    if not self.cap.grab() or (time.perf_counter() - t0) > 0.002:
                        break
                ok, bgr = self.cap.retrieve()
            else:
                ok, bgr = self.cap.read()
            if ok and bgr is not None and bgr.size > 0:
                with self.lock:
                    self.frame = bgr
                    self.seq += 1
            else:
                time.sleep(0.005)

    def read_latest(self, last_seq: int):
        with self.lock:
            if self.seq == last_seq or self.frame is None:
                return None, last_seq
            return self.frame, self.seq

    def stop(self) -> None:
        self.stopped = True
        self.thread.join(timeout=1.0)


def _open_camera(index: int):
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if sys.platform.startswith("win") else [cv2.CAP_ANY]
    for backend in backends:
        cap = cv2.VideoCapture(index, backend) if backend != cv2.CAP_ANY else cv2.VideoCapture(index)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FPS, 60)
            return cap
        cap.release()
    return cv2.VideoCapture(index)


def _detect_tpose(
    joints_3d_cam: np.ndarray,
    prev_joints: np.ndarray | None = None,
    max_motion_m: float = 0.04,
) -> tuple[bool, str]:
    """Check if a 3D skeleton (70, 3) in OpenCV camera coords is holding a steady upright T-pose."""
    from vrchat_osc import JOINT_IDX
    j = np.asarray(joints_3d_cam, np.float32)
    if j.shape[0] < NUM_JOINTS:
        return False, "Incomplete skeleton"

    l_sh = j[JOINT_IDX["left_shoulder"]]
    r_sh = j[JOINT_IDX["right_shoulder"]]
    l_el = j[JOINT_IDX["left_elbow"]]
    r_el = j[JOINT_IDX["right_elbow"]]
    l_wr = j[JOINT_IDX["left_wrist"]]
    r_wr = j[JOINT_IDX["right_wrist"]]
    l_hip = j[JOINT_IDX["left_hip"]]
    r_hip = j[JOINT_IDX["right_hip"]]
    l_ank = j[JOINT_IDX["left_ankle"]]
    r_ank = j[JOINT_IDX["right_ankle"]]

    sh_mid = 0.5 * (l_sh + r_sh)
    hip_mid = 0.5 * (l_hip + r_hip)
    ank_mid = 0.5 * (l_ank + r_ank)

    torso_vec = hip_mid - sh_mid
    torso_len = float(np.linalg.norm(torso_vec))
    if torso_len < 0.28 or torso_vec[1] / torso_len < 0.82:
        return False, "Stand upright facing camera"

    leg_vec = ank_mid - hip_mid
    leg_len = float(np.linalg.norm(leg_vec))
    if leg_len < 0.40 or (leg_vec[1] / leg_len) < 0.80:
        return False, "Stand with legs straight"

    l_arm = l_wr - l_sh
    r_arm = r_wr - r_sh
    l_arm_len = float(np.linalg.norm(l_arm))
    r_arm_len = float(np.linalg.norm(r_arm))
    if l_arm_len < 0.32 or r_arm_len < 0.32:
        return False, "Extend both arms out"

    l_dir = l_arm / l_arm_len
    r_dir = r_arm / r_arm_len
    if abs(float(l_dir[1])) > 0.38 or abs(float(r_dir[1])) > 0.38:
        return False, "Raise arms horizontal (T-pose)"
    if float(np.dot(l_dir, r_dir)) > -0.70:
        return False, "Spread arms straight out (T-pose)"

    l_upper, l_fore = l_el - l_sh, l_wr - l_el
    r_upper, r_fore = r_el - r_sh, r_wr - r_el
    lu_n, lf_n = float(np.linalg.norm(l_upper)), float(np.linalg.norm(l_fore))
    ru_n, rf_n = float(np.linalg.norm(r_upper)), float(np.linalg.norm(r_fore))
    if min(lu_n, lf_n, ru_n, rf_n) < 0.12:
        return False, "Extend arms fully"
    if float(np.dot(l_upper / lu_n, l_fore / lf_n)) < 0.65 or float(np.dot(r_upper / ru_n, r_fore / rf_n)) < 0.65:
        return False, "Straighten elbows"

    if prev_joints is not None:
        prev = np.asarray(prev_joints, np.float32)
        core = [JOINT_IDX[n] for n in ("left_shoulder", "right_shoulder", "left_wrist", "right_wrist", "left_hip", "right_hip", "left_ankle", "right_ankle")]
        if float(np.mean(np.linalg.norm(j[core] - prev[core], axis=-1))) > max_motion_m:
            return False, "Hold still in T-pose..."

    return True, "T-pose detected"


def _depth_color(t: float) -> str:
    t = max(0.0, min(1.0, t))
    r = int(0x60 + (0x3B - 0x60) * t)
    g = int(0xA5 + (0x42 - 0xA5) * t)
    b = int(0xFA + (0x78 - 0xFA) * t)
    return f"#{r:02x}{g:02x}{b:02x}"


if __name__ == "__main__":
    App().run()
