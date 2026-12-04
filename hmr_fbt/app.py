"""Main application window, settings and the tracking pipeline lifecycle."""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import tkinter as tk
from tkinter import font as tkfont, ttk
from types import SimpleNamespace

import cv2
import numpy as np

from . import APP_VERSION, ROOT_DIR
from .camera import CameraGrabber, open_camera
from .depth import DepthSmoother, distance_report, measure_distance
from .footlock import FootLock
from .upright import HeadLead, UprightListener
from .runtime import ensure_migraphx_cache, ensure_ort_runtime, ensure_trt_cache, resolve_device_id
from .osc import VRChatOSCStreamer
from .steamvr import SteamVRStreamer
from .tabs import TabsMixin
from .ui import (
    TAB_IDLE, TAB_IDLE_TEXT,
    init_fonts,
    ACCENT, AMBER, BG, BORDER, MARGIN, SP_MD, SP_SM, SP_LG, SP_XS, FONT_BODY, FONT_BODY_BOLD, FONT_CAPTION_BOLD, FONT_LARGE, FONT_LARGE_BOLD,
    FONT_MONO, FONT_TITLE, GREEN, GREEN_HOVER, INPUT_BG, MUTED, RED, RED_HOVER, SURFACE, TEXT, VIEWPORT_BG,
    attach_tooltip, install_input_focus_rules, parse_number,
)
from .viewport import ViewportMixin


class App(TabsMixin, ViewportMixin, tk.Tk):
    def __init__(self):
        super().__init__()
        init_fonts(self)
        self.title(f"HMR_FBT v{APP_VERSION}")
        self._place_window(1280, 820, 1060, 680)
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
        self._calib_capture = None        # a CalibrationCapture while a calibration runs, read by the worker thread
        self._calib_mode = "stand"
        self._calib_last_msg = None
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
        self._focal_after_id = None
        self._depth_log = os.environ.get("HMRFBT_DEPTH_LOG") == "1"
        self._depth_log_time = 0.0
        self._reloading_models = False
        self._camera_dirty = threading.Event()
        self._worker = None
        self._osc_error = None
        self._streamer_mode = None
        self._steamvr_retry_at = 0.0  # monotonic time of the next allowed connection attempt
        self._steamvr_retry_reason = None
        self._rt = SimpleNamespace()

        self._build_ui()
        install_input_focus_rules(self)
        if "--log-trackers" in sys.argv[1:]:
            self.vrc_log_trackers.set(True)
        self._refresh_realtime()
        self._default_settings = self._snapshot_settings()
        self._load_settings()
        self._bind_realtime_settings()
        self._bind_autosave()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        if "--start" in sys.argv[1:]:    # start tracking right away, handy when launching from inside VR
            self.after(300, self.start)

    def _place_window(self, width: int, height: int, min_w: int, min_h: int) -> None:
        """Centre the window on screen, shrinking it to fit small displays."""
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        width, height = min(width, sw), min(height, sh - 60)
        self.minsize(min(min_w, width), min(min_h, height))
        self.geometry(f"{width}x{height}+{(sw - width) // 2}+{max(0, (sh - 60 - height) // 2)}")

    # ---------------- UI ----------------
    def _configure_styles(self) -> None:
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure(
            "App.TCombobox", fieldbackground=INPUT_BG, background=INPUT_BG,
            foreground=TEXT, arrowcolor=MUTED, bordercolor=BORDER,
            lightcolor=BORDER, darkcolor=BORDER, padding=(SP_SM, SP_XS),
        )
        style.map(
            "App.TCombobox",
            fieldbackground=[("readonly", INPUT_BG)],
            foreground=[("readonly", TEXT)],
            bordercolor=[("focus", ACCENT)],
        )
        style.configure(
            "App.TSpinbox", fieldbackground=INPUT_BG, background=INPUT_BG,
            foreground=TEXT, arrowcolor=MUTED, bordercolor=BORDER,
            lightcolor=BORDER, darkcolor=BORDER, padding=(SP_SM, SP_XS),
        )
        style.map("App.TSpinbox", bordercolor=[("focus", ACCENT)])
        # clam's notebook client draws a 2px border that insets the panels from the tabs; use a borderless one.
        if "Plain.Notebook.client" not in style.element_names():
            style.element_create("Plain.Notebook.client", "from", "default")
        style.layout("App.TNotebook", [("Plain.Notebook.client", {"sticky": "nswe"})])
        style.configure(
            "App.TNotebook", background=BG, borderwidth=0, tabmargins=(0, 0, 0, 0),
            bordercolor=BG, lightcolor=BG, darkcolor=BG,
        )
        style.configure(
            "App.TNotebook.Tab", background=TAB_IDLE, foreground=TAB_IDLE_TEXT,
            padding=(SP_SM, SP_SM), font=FONT_BODY_BOLD, borderwidth=0,
            bordercolor=BG, lightcolor=BG, darkcolor=BG,
        )
        style.map(
            "App.TNotebook.Tab",
            background=[("selected", SURFACE)],
            foreground=[("selected", TEXT)],
            expand=[("selected", (0, 0, 0, 0))],
            padding=[("selected", (SP_SM, SP_SM))],
            bordercolor=[("selected", SURFACE), ("!selected", TAB_IDLE)],
            lightcolor=[("selected", SURFACE), ("!selected", TAB_IDLE)],
            darkcolor=[("selected", SURFACE), ("!selected", TAB_IDLE)],
        )
        style.configure(
            "Vertical.TScrollbar", background=SURFACE, troughcolor=BG,
            bordercolor=BG, arrowcolor=MUTED, relief="flat",
        )

    def _connect_steamvr(self):
        """Connect to the SteamVR driver, retrying at most every two seconds.

        Each attempt checks the driver registration and the pipe. Retrying on
        every camera frame stalled tracking at a few frames per second.
        """
        now = time.monotonic()
        if now < self._steamvr_retry_at:
            raise RuntimeError(self._steamvr_retry_reason or "SteamVR tracker connection is still being retried.")
        self._steamvr_retry_at = now + 2.0
        try:
            target = SteamVRStreamer()
        except Exception as error:  # any failure must be reported, not masked as "pending"
            self._steamvr_retry_reason = f"{type(error).__name__}: {error}" if not isinstance(error, RuntimeError) else str(error)
            raise
        self._steamvr_retry_reason = None
        return target

    def _build_ui(self) -> None:
        self._configure_styles()

        # Header
        header = tk.Frame(self, bg=BG)
        header.grid(row=0, column=0, sticky="ew", padx=MARGIN, pady=(MARGIN, SP_MD))
        header.columnconfigure(1, weight=1)

        title_box = tk.Frame(header, bg=BG)
        title_box.grid(row=0, column=0, sticky="w")
        tk.Label(title_box, text="HMR_FBT", bg=BG, fg=TEXT, font=FONT_TITLE).pack(side="left", anchor="s")
        # Lift the subtitle by the descent difference so both texts share a baseline.
        lift = tkfont.nametofont(FONT_TITLE).metrics("descent") - tkfont.nametofont(FONT_BODY).metrics("descent")
        tk.Label(title_box, text="VRChat Full-Body Tracking · InstantHMR", bg=BG, fg=MUTED, font=FONT_BODY).pack(
            side="left", anchor="s", padx=(SP_MD, 0), pady=(0, max(0, lift))
        )

        right_hdr = tk.Frame(header, bg=BG)
        right_hdr.grid(row=0, column=1, sticky="e")
        self.stats_label = tk.Label(right_hdr, text="", bg=BG, fg=MUTED, font=FONT_MONO)
        self.stats_label.pack(side="left", padx=(0, SP_MD))
        self.state_badge = tk.Label(
            right_hdr, text="IDLE", bg=INPUT_BG, fg=MUTED,
            font=FONT_CAPTION_BOLD, padx=SP_MD, pady=SP_XS,
        )
        self.state_badge.pack(side="left")

        # Main body
        body = tk.Frame(self, bg=BG)
        body.grid(row=1, column=0, sticky="nsew", padx=MARGIN, pady=(0, SP_MD))

        tab_titles = ("Tracking", "Calibrate", "Offsets", "Advanced", "Console")
        tab_font = tkfont.nametofont(FONT_BODY_BOLD)
        # Wide enough for every tab label in full, whatever font the platform resolved to.
        sidebar_min = max(352, sum(tab_font.measure(t) + 2 * SP_SM + SP_SM for t in tab_titles))
        sidebar_wrap = tk.Frame(body, bg=BG, width=sidebar_min)
        sidebar_wrap.pack(side="left", fill="y")
        sidebar_wrap.pack_propagate(False)

        sash = tk.Frame(body, bg=BG, width=SP_SM, cursor="sb_h_double_arrow")
        sash.pack(side="left", fill="y")
        sash.pack_propagate(False)

        right = tk.Frame(body, bg=BG)
        right.pack(side="left", fill="both", expand=True)

        nb = ttk.Notebook(sidebar_wrap, style="App.TNotebook")
        nb.pack(fill="both", expand=True)

        scroll_canvases = set()

        def _wheel(event):
            """Scrolls the tab under the pointer, whichever control inside it has the pointer."""
            w = event.widget
            while w is not None and not isinstance(w, str) and w not in scroll_canvases:
                w = w.master
            if w is None or isinstance(w, str):
                return None
            if event.num in (4, 5):                                    # Tk 8.6 on X11
                step = -1 if event.num == 4 else 1
            else:
                step = -int(event.delta / 120) or (-1 if event.delta > 0 else 1)   # touchpads send small deltas
            w.yview_scroll(step, "units")
            return "break"

        for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.bind_all(seq, _wheel, add="+")
            self.bind_class("TCombobox", seq, _wheel)                 # scroll the tab, not the selected value

        def _make_tab(title: str):
            outer = tk.Frame(nb, bg=BG)
            nb.add(outer, text=title)
            cv = tk.Canvas(outer, bg=SURFACE, highlightthickness=0)
            sb = ttk.Scrollbar(outer, orient="vertical", command=cv.yview)
            inner = tk.Frame(cv, bg=SURFACE)
            win = cv.create_window((0, 0), window=inner, anchor="nw")
            cv.configure(yscrollcommand=sb.set)
            cv.pack(side="left", fill="both", expand=True)
            sb.pack(side="right", fill="y")
            cv.bind("<Configure>", lambda e, c=cv, w=win: c.itemconfigure(w, width=e.width))
            inner.bind("<Configure>", lambda e, c=cv: c.configure(scrollregion=c.bbox("all")))
            scroll_canvases.add(cv)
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

        tab_console = tk.Frame(nb, bg=SURFACE)
        nb.add(tab_console, text="Console")
        self._build_console_tab(tab_console)
        self.after(100, self._poll_console_logs)

        def _sash_start(e):
            sash.grab_set()
            sash.bind("<B1-Motion>", _sash_move)

        def _sash_move(e):
            body_w = max(body.winfo_width(), 1)
            new_w = max(sidebar_min, min(int(e.x_root - body.winfo_rootx()), int(body_w * 0.50), 520))
            sidebar_wrap.configure(width=new_w)

        def _sash_end(e):
            sash.grab_release()
            sash.unbind("<B1-Motion>")

        sash.bind("<ButtonPress-1>", _sash_start)
        sash.bind("<ButtonRelease-1>", _sash_end)

        # Calibration banner: shown above the camera preview only while calibrating, large enough to read from across the room
        self._calib_banner = tk.Frame(right, bg=ACCENT)
        self._calib_banner_text = tk.Label(
            self._calib_banner, bg=ACCENT, fg="#ffffff", font=FONT_TITLE, anchor="w", justify="left",
        )
        self._calib_banner_text.pack(side="left", fill="x", expand=True, padx=SP_LG, pady=SP_MD)
        self._calib_banner_cancel = tk.Button(
            self._calib_banner, text="Cancel", command=self._cancel_calibration, bg=SURFACE, fg=TEXT,
            activebackground=INPUT_BG, activeforeground=TEXT, font=FONT_BODY_BOLD, relief="flat",
            padx=SP_LG, pady=SP_SM, cursor="hand2", highlightthickness=0,
        )
        self._calib_banner_cancel.pack(side="right", padx=SP_LG)
        self._calib_banner_text.bind("<Configure>", lambda e: self._calib_banner_text.configure(wraplength=max(200, e.width - SP_LG)))
        self._calib_banner_hide_id = None

        # Right viewports
        preview_card = tk.Frame(right, bg=VIEWPORT_BG)
        preview_card.pack(side="top", fill="x")
        preview_card.pack_propagate(False)
        self.preview_label = tk.Label(
            preview_card, bg=VIEWPORT_BG, text="Camera preview",
            fg=MUTED, font=FONT_LARGE,
        )
        self.preview_label.pack(side="top", fill="both", expand=True)

        sash_h = tk.Frame(right, bg=BG, height=SP_SM, cursor="sb_v_double_arrow")
        sash_h.pack(side="top", fill="x")
        sash_h.pack_propagate(False)

        p3d_card = tk.Frame(right, bg=VIEWPORT_BG)
        p3d_card.pack(side="top", fill="both", expand=True)
        self.p3d_canvas = tk.Canvas(p3d_card, bg=VIEWPORT_BG, highlightthickness=0)
        self.p3d_canvas.pack(side="top", fill="both", expand=True)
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
        actions.grid(row=2, column=0, sticky="ew", padx=MARGIN, pady=(0, SP_MD))
        actions.columnconfigure(1, weight=1)

        self.start_btn = tk.Button(
            actions, text="Start Tracking", command=self._toggle_tracking, width=16,
            bg=GREEN, fg="#ffffff", activebackground=GREEN_HOVER, activeforeground="#ffffff",
            disabledforeground=MUTED, font=FONT_LARGE_BOLD, relief="flat", pady=SP_SM, cursor="hand2", highlightthickness=0,
        )
        self.start_btn.grid(row=0, column=0, sticky="w")
        attach_tooltip(self.start_btn, "Start or stop the camera capture, InstantHMR pose pipeline, and OSC output.")

        save_btn = tk.Button(
            actions, text="Save Settings", command=self._save_settings,
            bg=SURFACE, fg=TEXT, activebackground=INPUT_BG, activeforeground=TEXT,
            font=FONT_BODY, relief="flat", padx=SP_LG, pady=SP_SM, cursor="hand2", highlightthickness=0,
        )
        save_btn.grid(row=0, column=2, sticky="ns", padx=(0, SP_SM))
        attach_tooltip(save_btn, "Save all current settings and calibration values to hmr_fbt_settings.json.")

        reset_btn = tk.Button(
            actions, text="Reset Defaults", command=self._reset_settings,
            bg=SURFACE, fg=MUTED, activebackground=INPUT_BG, activeforeground=TEXT,
            font=FONT_BODY, relief="flat", padx=SP_LG, pady=SP_SM, cursor="hand2", highlightthickness=0,
        )
        reset_btn.grid(row=0, column=3, sticky="ns")
        attach_tooltip(reset_btn, "Restore all settings and calibration offsets to factory defaults.")

        # Status bar
        self.status = tk.StringVar(value="Ready")
        status_bar = tk.Frame(self, bg=SURFACE)
        status_bar.grid(row=3, column=0, sticky="ew")
        tk.Label(
            status_bar, textvariable=self.status, bg=SURFACE, fg=MUTED,
            font=FONT_BODY, anchor="w",
        ).pack(side="left", padx=MARGIN, pady=SP_SM)


    # ---------------- Settings ----------------
    SETTINGS_PATH = ROOT_DIR / "hmr_fbt_settings.json"
    _SETTING_VARS = (
        "model", "fit", "device", "gpu", "detector", "max_persons", "det_stride", "det_conf",
        "camera", "focal", "pose_filter", "pose_filter_strength", "vrc_deadzone_px",
        "mirror", "ovl_hide_camera", "ovl_skeleton", "ovl_filtered_skeleton", "ovl_3d_skeleton", "ovl_boxes", "ovl_timings",
        "steamvr_output", "vrc_pitch", "vrc_roll", "vrc_yaw", "vrc_scale", "vrc_leg_scale",
        "vrc_knee_straighten", "vrc_off_x", "vrc_off_y", "vrc_off_z", "vrc_real_height", "calib_forgiving",
        "vrc_head", "vrc_head_rot", "vrc_hips", "vrc_feet", "vrc_foot_rot", "vrc_depth_smooth", "vrc_depth_fit", "vrc_foot_lock", "vrc_head_lead",
        "vrc_knees", "vrc_chest", "vrc_elbows",
        "vrc_low_latency", "vrc_cam_drain", "vrc_high_prio", "vrc_target_fps", "vrc_lead_ms", "vrc_accel_strength",
    )

    # Settings the worker thread reads each frame, as a plain snapshot so it never touches Tk variables.
    _RT_FIELDS = {
        **dict.fromkeys((
            "mirror", "ovl_hide_camera", "ovl_skeleton", "ovl_filtered_skeleton", "ovl_boxes", "ovl_timings", "steamvr_output",
            "vrc_head", "vrc_head_rot", "vrc_hips", "vrc_feet", "vrc_foot_rot", "vrc_knees", "vrc_chest",
            "vrc_elbows", "vrc_low_latency", "vrc_cam_drain", "vrc_log_trackers", "vrc_depth_smooth", "vrc_depth_fit", "vrc_foot_lock", "vrc_head_lead",
        ), bool),
        **dict.fromkeys((
            "pose_filter_strength", "vrc_pitch", "vrc_roll", "vrc_yaw", "vrc_scale", "vrc_leg_scale",
            "vrc_knee_straighten", "vrc_off_x", "vrc_off_y", "vrc_off_z", "vrc_deadzone_px", "vrc_lead_ms",
            "vrc_accel_strength",
        ), float),
        "camera": int, "vrc_target_fps": int, "pose_filter": str, "focal": str,
        "vrc_real_height": lambda text: parse_number(text) if text.strip() else None,
    }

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

    def _save_settings(self, quiet: bool = False) -> None:
        try:
            self.SETTINGS_PATH.write_text(json.dumps(self._snapshot_settings(), indent=2), encoding="utf-8")
            if not quiet:
                self.status.set("Settings saved")
        except Exception as e:
            if not quiet:    # autosave skips a half-typed number and saves on the next change
                self.status.set(f"Failed to save settings: {e}")

    def _bind_autosave(self) -> None:
        """Save the settings half a second after the last change."""
        self._autosave_after_id = None
        for var in [getattr(self, name) for name in self._SETTING_VARS] + list(self._off_vars):
            var.trace_add("write", lambda *_: self._schedule_autosave())

    def _schedule_autosave(self) -> None:
        if self._autosave_after_id is not None:
            self.after_cancel(self._autosave_after_id)
        self._autosave_after_id = self.after(500, self._autosave)

    def _autosave(self) -> None:
        self._autosave_after_id = None
        self._save_settings(quiet=True)

    def _load_settings(self) -> None:
        if not self.SETTINGS_PATH.exists():
            return
        try:
            data = json.loads(self.SETTINGS_PATH.read_text(encoding="utf-8"))
            old_vars = data.get("vars", {})
            if "steamvr_output" not in old_vars and "vrc_osc_enabled" in old_vars:
                self.steamvr_output.set(not bool(old_vars["vrc_osc_enabled"]))
            self._apply_settings_dict(data)
        except Exception:
            pass

    def _reset_settings(self) -> None:
        self._apply_settings_dict(self._default_settings)
        if self._autosave_after_id is not None:    # keep the file deleted instead of autosaving the defaults
            self.after_cancel(self._autosave_after_id)
            self._autosave_after_id = None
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
            return parse_number(s)
        except ValueError:
            raise ValueError("Focal length must be a number")

    def _refresh_realtime(self) -> None:
        """Copy the realtime variables into the snapshot, keeping the last good value of any invalid field."""
        for name, convert in self._RT_FIELDS.items():
            try:
                setattr(self._rt, name, convert(getattr(self, name).get()))
            except Exception:
                pass

    def _current_pose_filter(self) -> tuple[str | None, float]:
        kind = self._rt.pose_filter
        strength = self._rt.pose_filter_strength
        if kind == "none" or strength <= 0.0:
            return None, strength
        return kind, strength

    def _bind_realtime_settings(self) -> None:
        self._refresh_realtime()
        for name in self._RT_FIELDS:
            getattr(self, name).trace_add("write", lambda *_: self._refresh_realtime())
        for var in (self.pose_filter, self.pose_filter_strength,
                    self.det_conf, self.det_stride, self.max_persons):
            var.trace_add("write", lambda *_: self._apply_realtime_settings())
        self.focal.trace_add("write", lambda *_: self._schedule_focal())
        for var in (self.model, self.fit, self.device, self.gpu, self.detector):
            var.trace_add("write", lambda *_: self._schedule_model_reload())
        self.camera.trace_add("write", lambda *_: self._on_camera_change())
        self.vrc_high_prio.trace_add("write", lambda *_: self._apply_process_priority())
        self.ovl_hide_camera.trace_add("write", lambda *_: self._blank_preview_if_hidden())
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
            self._calib_say("Start tracking first, then calibrate", "error")
            return
        from .calibration import CalibrationCapture, detect_touch_toes, detect_tpose

        self._calib_mode = mode
        # Forgiving: for noisy tracking (dim light, a weak camera), allow more movement and longer glitches, and capture longer
        tolerance = dict(max_drift_m=0.15, grace_s=1.0, smoothing=0.15, capture_s=2.0) if self.calib_forgiving.get() else {}
        self._calib_capture = (CalibrationCapture(detect_touch_toes, "Leg scale", **tolerance) if mode == "toes"
                               else CalibrationCapture(detect_tpose, "T-pose", **tolerance))
        if mode == "toes":
            self._calib_say("Leg scale: touch your feet with your hands (bending your knees is fine), then hold still")
        else:
            self._calib_say("Stand facing the camera and hold a T-pose (arms straight out to the sides)")

    def _cancel_calibration(self) -> None:
        self._calib_capture = None
        self._calib_say("Calibration cancelled", "error")

    def _calib_say(self, text: str, kind: str = "active") -> None:
        """Show a calibration prompt in the banner and the status bar. kind: active (waiting or capturing), done or error."""
        self.status.set(text)
        color = {"active": ACCENT, "done": GREEN, "error": AMBER}[kind]
        self._calib_banner.configure(bg=color)
        self._calib_banner_text.configure(text=text, bg=color)
        if kind == "active":
            self._calib_banner_cancel.pack(side="right", padx=SP_LG)
        else:
            self._calib_banner_cancel.pack_forget()
        if not self._calib_banner.winfo_ismapped():
            self._calib_banner.pack(side="top", fill="x", pady=(0, SP_SM), before=self._preview_card)
        if self._calib_banner_hide_id is not None:
            self.after_cancel(self._calib_banner_hide_id)
            self._calib_banner_hide_id = None
        if kind != "active":
            self._calib_banner_hide_id = self.after(6000, self._hide_calib_banner)

    def _hide_calib_banner(self) -> None:
        self._calib_banner_hide_id = None
        self._calib_banner.pack_forget()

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

    def _schedule_focal(self) -> None:
        if self._focal_after_id is not None:
            self.after_cancel(self._focal_after_id)
        self._focal_after_id = self.after(400, self._apply_focal)

    def _apply_focal(self) -> None:
        self._focal_after_id = None
        pipeline = self.process
        if pipeline is None:
            return
        try:
            pipeline.hmr.focal = self._parse_focal()
        except Exception:
            pass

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
            if self._cached_hmr_key is None or mp > self._cached_hmr_key[4]:
                self._schedule_model_reload()
            else:
                pipeline.detector.max_persons = mp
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

    def _notify(self, msg: str) -> None:
        self.after(0, lambda: self.status.set(msg))
        self.after(0, lambda: self._show_message(msg))

    def _download_progress(self, name: str):
        """A download callback that shows "Downloading the <name> model: x of y MB", at most four times a second."""
        last = [0.0]

        def report(done: int, total: int) -> None:
            now = time.perf_counter()
            if now - last[0] >= 0.25 or done >= total:
                last[0] = now
                self._notify(f"Downloading the {name} model: {done / 1e6:.0f} of {total / 1e6:.0f} MB")

        return report
    def build_pipeline(self):
        from instanthmr import PosePipeline
        from instanthmr.detector import make_detector
        from instanthmr.inference import InstantHMR, pre_turing_nvidia
        from instanthmr.models import resolve_model

        focal = self._parse_focal()
        pose_filter, strength = self._current_pose_filter()
        max_persons = int(self.max_persons.get())

        model_name = self.model.get()
        fit_val = int(self.fit.get())
        device = self.device.get()
        device_id = resolve_device_id(device, self.gpu.get(), self._gpus)
        hmr_key = (model_name, fit_val, device, device_id, max_persons)
        if device == "migraphx" or self._cached_hmr is None or self._cached_hmr_key != hmr_key:
            ensure_ort_runtime(device, self._notify)
            model_path = resolve_model(model_name, fit_val, progress=self._download_progress(model_name))
            if device == "migraphx" and not ensure_migraphx_cache(
                    model_path, self.detector.get(), float(self.det_conf.get()), focal, max_persons,
                    self._notify, self.stop_event, device_id=device_id):
                return None
        if self._cached_hmr is None or self._cached_hmr_key != hmr_key:
            if device == "tensorrt" and not pre_turing_nvidia():          # older GPUs run CUDA instead
                if not ensure_trt_cache(model_path, fit_val, focal, max_persons, self._notify, self.stop_event, device_id=device_id):
                    return None
            self._cached_hmr = InstantHMR(
                model_path,
                device=device, focal=focal, max_batch=max_persons, device_id=device_id,
            )
            self._cached_hmr.warmup(max_persons)
            self._cached_hmr_key = hmr_key

        det_key = (self.detector.get(), device, device_id)
        if self._cached_detector is None or self._cached_det_key != det_key:
            detector = make_detector(self.detector.get(), float(self.det_conf.get()), max_persons,
                                     device=device, device_id=device_id)
            detector(np.zeros((288, 288, 3), np.uint8))
            self._cached_detector, self._cached_det_key = detector, det_key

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
        self._set_run_button("loading")
        self._stats_reset()
        self._set_state("loading")

        try:
            dev_id = resolve_device_id(self.device.get(), self.gpu.get(), self._gpus)
        except Exception:
            dev_id = 0
        models_cached = (
            self._cached_hmr is not None
            and self._cached_hmr_key == (self.model.get(), int(self.fit.get()), self.device.get(), dev_id, int(self.max_persons.get()))
            and self._cached_detector is not None
            and self._cached_det_key == (self.detector.get(), self.device.get(), dev_id)
        )
        msg = "Opening camera..." if models_cached else "Loading models (first run downloads weights into models/)..."
        self.status.set(msg)
        self._show_message(msg)
        self._worker = threading.Thread(target=self._worker_thread, daemon=True)
        self._worker.start()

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
        self._starting = False
        self._run(pipeline)

    def stop(self) -> None:
        self.stop_event.set()

    def _toggle_tracking(self) -> None:
        if self.process is not None or self._starting:
            self.stop()
        else:
            self.start()

    def _set_run_button(self, kind: str) -> None:
        """Show the single start/stop button as idle, loading or running."""
        text, bg, fg, state = {
            "idle": ("Start Tracking", GREEN, "#ffffff", "normal"),
            "loading": ("Cancel", INPUT_BG, TEXT, "normal"),
            "running": ("Stop", RED, "#ffffff", "normal"),
        }[kind]
        hover = {"idle": GREEN_HOVER, "running": RED_HOVER}.get(kind, BORDER)
        self.start_btn.config(text=text, bg=bg, fg=fg, state=state, activebackground=hover)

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
        self.preview_label.config(image="", text=text, fg=fg, font=FONT_LARGE)

    # ---------------- Capture Loop ----------------
    def _run(self, pipeline) -> None:
        from .calibration import calibrate_from_joints, calibrate_touch_toes
        from .osc import VRChatOSCStreamer, extract_trackers
        from .steamvr import SteamVRStreamer
        from instanthmr.smoothing import TemporalSmoother

        rt = self._rt
        cap = grabber = None
        try:
            cap = open_camera(rt.camera)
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
                return

            self.after(0, lambda: self._set_state("running"))
            self.after(0, lambda: self._set_run_button("running"))
            self.after(0, lambda: self.status.set("Tracking active"))

            grabber = CameraGrabber(cap, drain=lambda: rt.vrc_cam_drain)
            last_seq = -1
            frame_i = 0
            depth = DepthSmoother()
            foot_lock = FootLock()
            head_lead, upright = HeadLead(), None
            last_frame_ts = time.perf_counter()
            try:
                while not self.stop_event.is_set():
                    if self._camera_dirty.is_set():
                        self._camera_dirty.clear()
                        grabber.stop()
                        cap = open_camera(rt.camera)
                        grabber = CameraGrabber(cap, drain=lambda: rt.vrc_cam_drain)
                        last_seq = -1
                        last_frame_ts = time.perf_counter()
                        self.after(0, lambda: self.status.set("Switched camera"))
                        continue

                    bgr, seq = grabber.read_latest(last_seq)
                    if bgr is None:
                        if time.perf_counter() - last_frame_ts > 10.0:
                            raise RuntimeError("Camera stopped delivering frames.")
                        grabber.wait_for_frame(last_seq, 0.05)
                        continue

                    last_seq = seq
                    t_frame_start = time.perf_counter()
                    last_frame_ts = t_frame_start
                    frame_i += 1

                    if rt.mirror:
                        bgr = cv2.flip(bgr, 1)
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

                    try:
                        now_ts = time.time()
                        with self._pipeline_lock:
                            active_pipe = self.process or pipeline
                            result = active_pipe(rgb, now_ts)
                        # Distance from the image: place each person where its skeleton projects onto
                        # the 2D joints, so walking toward or away from the camera moves in real metres.
                        if rt.vrc_depth_fit and result.persons:
                            result.persons = [measure_distance(p) for p in result.persons]
                        if self._depth_log and result.persons and time.perf_counter() - self._depth_log_time >= 1.0:
                            self._depth_log_time = time.perf_counter()
                            print(distance_report(result.persons[0], rt.focal), flush=True)
                        kind, strength = self._current_pose_filter()
                        if kind is not None and strength > 0.0:
                            smoother = self._smoother
                            if smoother is None or getattr(smoother, "kind", None) != kind:
                                smoother = self._smoother = TemporalSmoother(fields=("cam_trans",), strength=strength, kind=kind)
                            result.persons = smoother(result.persons, now_ts)
                        if rt.vrc_depth_smooth and result.persons:
                            result.persons[0] = depth(result.persons[0], now_ts)
                    except Exception as e:
                        raise RuntimeError(f"Pipeline error: {e}")

                    if result.persons:
                        person = result.persons[0]
                        raw_j = person.joints_3d_cam

                        capture = self._calib_capture
                        if capture is not None:
                            state, msg = capture.update(raw_j, time.perf_counter())
                            if state != "done":
                                if msg != self._calib_last_msg:
                                    self._calib_last_msg = msg
                                    self.after(0, lambda m=msg: self._calib_say(m))
                            elif self._calib_capture is capture:     # not cancelled meanwhile
                                frames = capture.frames
                                mode = self._calib_mode
                                self._calib_capture = None
                                self._calib_last_msg = None
                                if mode == "toes":
                                    ls = calibrate_touch_toes(frames, rt.vrc_pitch, rt.vrc_roll)
                                    self.after(0, lambda val=ls: (
                                        self.vrc_leg_scale.set(val),
                                        self._calib_say(f"Done: leg scale {val}. You can stand up.", "done"),
                                    ))
                                else:
                                    pitch_d, roll_d, depth_d, sc = calibrate_from_joints(frames, real_height_m=rt.vrc_real_height)

                                    def _apply_cal(p=pitch_d, r=roll_d, d=depth_d, s=sc):
                                        self._recenter_steamvr_output(notify=False)
                                        self.vrc_pitch.set(p)
                                        self.vrc_roll.set(r)
                                        self.vrc_off_z.set(d)
                                        if s is not None:
                                            self.vrc_scale.set(s)
                                        self._calib_say(
                                            f"Done: pitch {p} deg, roll {r} deg, Z {d} m"
                                            + (f", scale {s}" if s else ""),
                                            "done",
                                        )

                                    self.after(0, _apply_cal)

                        body_j, body_trans = raw_j, person.cam_trans
                        trackers = extract_trackers(
                            body_j,
                            pitch_deg=rt.vrc_pitch,
                            roll_deg=rt.vrc_roll,
                            yaw_deg=rt.vrc_yaw,
                            scale=rt.vrc_scale,
                            leg_scale=rt.vrc_leg_scale,
                            knee_straighten=rt.vrc_knee_straighten,
                            offset_xyz=(rt.vrc_off_x, rt.vrc_off_y, rt.vrc_off_z),
                            vertices_local=person.vertices_local,
                            cam_trans=body_trans,
                        )
                        if rt.vrc_head_lead:
                            if upright is None:
                                upright = UprightListener()
                                if upright.error:
                                    print(upright.error)
                            trackers = head_lead(trackers, upright.latest(), now_ts)
                        elif upright is not None:
                            upright.close()
                            upright, head_lead = None, HeadLead()
                        if rt.vrc_foot_lock:
                            trackers = foot_lock(trackers, now_ts)
                        try:
                            base_mode = "steamvr" if rt.steamvr_output else "osc"
                            if self._streamer_mode != base_mode:
                                if self._osc_streamer is not None and hasattr(self._osc_streamer, "close"):
                                    self._osc_streamer.close()
                                self._osc_streamer, self._streamer_mode = None, base_mode
                            if self._osc_streamer is None:
                                self._osc_streamer = self._connect_steamvr() if base_mode == "steamvr" else VRChatOSCStreamer()
                            self._osc_streamer.send(
                                trackers,
                                head=rt.vrc_head,
                                head_rot=rt.vrc_head_rot,
                                hips=rt.vrc_hips,
                                feet=rt.vrc_feet,
                                foot_rot=rt.vrc_foot_rot,
                                knees=rt.vrc_knees,
                                chest=rt.vrc_chest,
                                elbows=rt.vrc_elbows,
                                lead_ms=rt.vrc_lead_ms,
                                accel_strength=rt.vrc_accel_strength,
                                timestamp=now_ts,
                                offsets={k: tuple(v) for k, v in self._vrc_offsets.items()},
                                deadzone_px=rt.vrc_deadzone_px,
                                focal_px=float(getattr(person, "focal_length", 1081.37)),
                                log=rt.vrc_log_trackers,
                            )
                            self._osc_error = None
                        except Exception as e:
                            if str(e) != self._osc_error:
                                self._osc_error = str(e)
                                print(f"Tracker output failed: {e}")
                                if self._streamer_mode and self._streamer_mode.startswith("steamvr"):
                                    streamer = self._osc_streamer
                                    target = getattr(streamer, "target", streamer)
                                    if streamer is None or getattr(target, "connected", True) is False:
                                        # Not constructed yet, or the pipe dropped: rebuild on the next frame.
                                        if streamer is not None:
                                            streamer.close()
                                        self._osc_streamer, self._streamer_mode = None, None

                    self._record_stats(result)
                    preview_stride = 4 if rt.vrc_low_latency else 1
                    if frame_i % preview_stride == 0:
                        hidden = rt.ovl_hide_camera
                        view = np.zeros_like(bgr) if hidden else bgr    # a fresh black frame: no camera pixels reach the preview
                        self._draw_2d_overlay(view, result)
                        self._schedule_ui_update(view, result, hidden)

                    tfps = rt.vrc_target_fps
                    if tfps > 0:
                        rem = (1.0 / tfps) - (time.perf_counter() - t_frame_start)
                        if rem > 0.001:
                            time.sleep(rem)
            finally:
                grabber.stop()
                if self._osc_streamer is not None and hasattr(self._osc_streamer, "close"):
                    try:
                        self._osc_streamer.close()
                    except OSError:
                        pass
                self._osc_streamer, self._streamer_mode = None, None
                if upright is not None:
                    upright.close()
        except Exception as e:
            self.after(0, lambda e=e: self._fail(str(e)))
        finally:
            if grabber is None and cap is not None:
                cap.release()
            with self._pipeline_lock:
                if self.process is not None and self.process is not pipeline:
                    self.process.close()
            pipeline.close()
            self.after(0, self._stopped)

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
        if self._calib_capture is not None:
            self._cancel_calibration()
        self.process = None
        self._starting = False
        if self.stop_event.is_set():
            self._set_run_button("idle")
            if not self._failed:
                self._set_state("idle")
                self.status.set("Stopped")
        self._failed = False
        self._last_3d_result = None

    def _on_close(self) -> None:
        if self._autosave_after_id is not None:
            self.after_cancel(self._autosave_after_id)
            self._save_settings(quiet=True)
        self.stop_event.set()
        deadline = time.perf_counter() + 2.0
        while self._worker is not None and self._worker.is_alive() and time.perf_counter() < deadline:
            self.update()   # lets the worker's pending after() calls finish instead of blocking on this thread
            self._worker.join(0.02)
        self.destroy()

    def run(self) -> None:
        self.mainloop()

