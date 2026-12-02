"""Theme colours and reusable tkinter widgets."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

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


class Tooltip:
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
        Tooltip(w, text)


class TabForm:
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
