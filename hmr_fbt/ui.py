"""Theme colours and reusable tkinter widgets."""
from __future__ import annotations

import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk

BG = "#141416"
SURFACE = "#26262b"
TAB_IDLE = BG   # unselected tabs melt into the window; the selected one joins its panel
INPUT_BG = "#323238"
BORDER = "#3c3c44"
TEXT = "#f0f0f2"
MUTED = "#c0c0c8"      # secondary text: about 8:1 on the panels, clearly below TEXT
TAB_IDLE_TEXT = "#9a9aa4"   # dimmer than MUTED so the selected tab stands out, still above 5:1
ACCENT = "#3b82f6"
ACCENT_HOVER = "#2563eb"
GREEN = "#16a34a"
GREEN_HOVER = "#15803d"
RED = "#dc2626"
RED_HOVER = "#b91c1c"
AMBER = "#d97706"
VIEWPORT_BG = "#0b0b0d"

# Spacing scale: every gap, margin and padding in the app comes from these.
SP_XS, SP_SM, SP_MD, SP_LG, SP_XL = 4, 8, 12, 16, 24
MARGIN = SP_LG   # shared outer margin: header, body, action bar and status text
PAD = SP_MD      # inner padding of the sidebar tabs

# Type scale: sizes 8, 9, 11 and 17, with at most two weights per size. Named fonts, created by init_fonts().
FONT_CAPTION, FONT_CAPTION_BOLD = "HmrCaption", "HmrCaptionBold"
FONT_BODY, FONT_BODY_BOLD = "HmrBody", "HmrBodyBold"
FONT_LARGE, FONT_LARGE_BOLD = "HmrLarge", "HmrLargeBold"
FONT_TITLE, FONT_MONO = "HmrTitle", "HmrMono"

_SANS = ("Segoe UI", "SF Pro Text", "Helvetica Neue", "Noto Sans", "Cantarell", "DejaVu Sans", "Liberation Sans")
_MONO = ("Consolas", "SF Mono", "Menlo", "Noto Sans Mono", "DejaVu Sans Mono", "Liberation Mono")


_FONTS: list[tkfont.Font] = []


def _pick(installed: set[str], candidates: tuple[str, ...], fallback: str) -> str:
    return next((f for f in candidates if f in installed), tkfont.nametofont(fallback).actual("family"))


def init_fonts(root: tk.Misc) -> None:
    """Create the named fonts from the first installed family per platform, so no platform hits Tk's bitmap fallback."""
    installed = set(tkfont.families(root))
    sans, mono = _pick(installed, _SANS, "TkDefaultFont"), _pick(installed, _MONO, "TkFixedFont")
    title_family, title_weight = ("Segoe UI Semibold", "normal") if "Segoe UI Semibold" in installed else (sans, "bold")
    specs = {
        FONT_CAPTION: (sans, 8, "normal"), FONT_CAPTION_BOLD: (sans, 8, "bold"),
        FONT_BODY: (sans, 9, "normal"), FONT_BODY_BOLD: (sans, 9, "bold"),
        FONT_LARGE: (sans, 11, "normal"), FONT_LARGE_BOLD: (sans, 11, "bold"),
        FONT_TITLE: (title_family, 17, title_weight), FONT_MONO: (mono, 9, "normal"),
    }
    # Kept referenced: tkinter deletes a named font when its Font object is garbage collected.
    _FONTS[:] = [tkfont.Font(root, name=n, family=f, size=sz, weight=w) for n, (f, sz, w) in specs.items()]


def parse_number(text: str) -> float:
    """A number typed by a person: surrounding spaces and a decimal comma are fine. Raises ValueError otherwise."""
    return float(text.strip().replace(",", "."))


_TEXT_INPUTS = {"Entry", "TEntry", "Spinbox", "TSpinbox"}


def install_input_focus_rules(root: tk.Tk) -> None:
    """Text fields let go of focus on Enter, Escape or a click elsewhere, so a committed value looks committed."""

    def _is_input(w) -> bool:
        return isinstance(w, tk.Misc) and w.winfo_class() in _TEXT_INPUTS

    def _let_go(w) -> None:
        commit = getattr(w, "_commit_number", None)
        if commit is not None:
            commit()
        w.selection_clear()
        root.focus_set()

    def _release(e) -> None:
        if _is_input(e.widget):
            _let_go(e.widget)

    def _click(e) -> None:
        try:
            focused = root.focus_get()
        except (KeyError, tk.TclError):      # focus inside a ttk popdown has no tkinter widget
            return
        if _is_input(focused) and focused is not e.widget:
            _let_go(focused)

    def _focus_out(e) -> None:
        if _is_input(e.widget):
            e.widget.selection_clear()

    root.bind_all("<Return>", _release, add="+")
    root.bind_all("<KP_Enter>", _release, add="+")
    root.bind_all("<Escape>", _release, add="+")
    root.bind_all("<Button-1>", _click, add="+")
    root.bind_all("<FocusOut>", _focus_out, add="+")


def _bind_number_commit(widget: tk.Entry | ttk.Spinbox, optional: bool, on_bad=None) -> None:
    """On focus out, rewrite a decimal comma as a period and report whether the text is a valid number."""

    def _commit(_e=None) -> None:
        text = widget.get()
        fixed = text.strip().replace(",", ".")
        if fixed != text:
            widget.delete(0, "end")
            widget.insert(0, fixed)
        ok = optional and not fixed
        if not ok:
            try:
                parse_number(fixed)
                ok = True
            except ValueError:
                pass
        if on_bad is not None:
            on_bad(not ok)

    widget._commit_number = _commit    # also called directly: FocusOut is not delivered while the window lacks OS focus
    widget.bind("<FocusOut>", _commit, add="+")


def make_check(parent: tk.Misc, text: str, var: tk.BooleanVar) -> tk.Checkbutton:
    """Themed checkbox used in every tab."""
    return tk.Checkbutton(
        parent, text=text, variable=var, bg=SURFACE, fg=TEXT,
        selectcolor=INPUT_BG, activebackground=SURFACE, activeforeground=TEXT,
        font=FONT_BODY, cursor="hand2", anchor="w", highlightthickness=0,
    )


def make_button(parent: tk.Misc, text: str, command, fg: str = TEXT, bg: str = INPUT_BG,
                pady: int = SP_SM) -> tk.Button:
    """Themed flat secondary button used in every tab."""
    return tk.Button(
        parent, text=text, command=command, bg=bg, fg=fg,
        activebackground=BORDER, activeforeground=TEXT, relief="flat",
        font=FONT_BODY, cursor="hand2", padx=SP_MD, pady=pady, highlightthickness=0, bd=0,
    )


class Switch(tk.Canvas):
    """Small accessible two-state switch, with the right-hand state drawn in accent blue."""

    def __init__(self, parent: tk.Misc, var: tk.BooleanVar):
        super().__init__(parent, width=34, height=18, bg=SURFACE, highlightthickness=0,
                         cursor="hand2", takefocus=1)
        self.var = var
        var.trace_add("write", lambda *_: self._draw())
        self.bind("<Button-1>", lambda _e: self._toggle())
        self.bind("<space>", lambda _e: self._toggle())
        self._draw()

    def _toggle(self):
        self.var.set(not self.var.get())
        return "break"

    def _draw(self) -> None:
        self.delete("all")
        on = bool(self.var.get())
        self.create_rectangle(2, 3, 32, 15, fill=ACCENT if on else BORDER, width=0)
        x = 22 if on else 6
        self.create_rectangle(x, 5, x + 8, 13, fill="#ffffff", width=0)


class Slider(tk.Canvas):
    """Flat slider: filled track from the origin (zero when the range spans it) and a crisp bar thumb."""

    TRACK_H, THUMB_W, THUMB_H = 4, 4, 16

    def __init__(self, parent: tk.Misc, var: tk.Variable, from_: float, to: float, resolution: float):
        super().__init__(parent, height=self.THUMB_H, bg=SURFACE, highlightthickness=0, bd=0,
                         cursor="hand2", takefocus=1)
        self.var, self.lo, self.hi, self.step = var, float(from_), float(to), float(resolution)
        self.origin = 0.0 if self.lo < 0.0 < self.hi else self.lo
        self._hover = False
        var.trace_add("write", lambda *_: self._draw())
        self.bind("<Configure>", lambda _e: self._draw())
        self.bind("<Button-1>", self._on_pointer)
        self.bind("<B1-Motion>", self._on_pointer)
        self.bind("<Enter>", lambda _e: self._set_hover(True))
        self.bind("<Leave>", lambda _e: self._set_hover(False))
        self.bind("<Left>", lambda _e: self._nudge(-1))
        self.bind("<Right>", lambda _e: self._nudge(1))

    def _span(self) -> tuple[int, int]:
        half = self.THUMB_W // 2
        return half, max(self.winfo_width() - half, half + 1)

    def _value(self) -> float:
        try:
            return min(max(float(self.var.get()), self.lo), self.hi)
        except (tk.TclError, ValueError):
            return self.lo

    def _x_for(self, v: float) -> float:
        x0, x1 = self._span()
        return x0 + (v - self.lo) / (self.hi - self.lo) * (x1 - x0)

    def _set(self, v: float) -> None:
        v = min(max(round((v - self.lo) / self.step) * self.step + self.lo, self.lo), self.hi)
        self.var.set(int(round(v)) if isinstance(self.var, tk.IntVar) else round(v, 6))

    def _on_pointer(self, e) -> None:
        self.focus_set()
        x0, x1 = self._span()
        self._set(self.lo + (e.x - x0) / (x1 - x0) * (self.hi - self.lo))

    def _nudge(self, direction: int) -> None:
        self._set(self._value() + direction * self.step)

    def _set_hover(self, on: bool) -> None:
        self._hover = on
        self._draw()

    def _draw(self) -> None:
        self.delete("all")
        w, mid = self.winfo_width(), self.THUMB_H // 2
        ty = mid - self.TRACK_H // 2
        self.create_rectangle(0, ty, w, ty + self.TRACK_H, fill=BORDER, width=0)
        x, xo = round(self._x_for(self._value())), round(self._x_for(self.origin))
        self.create_rectangle(min(x, xo), ty, max(x, xo), ty + self.TRACK_H, fill=ACCENT, width=0)
        half = self.THUMB_W // 2
        self.create_rectangle(x - half, 0, x - half + self.THUMB_W, self.THUMB_H,
                              fill="#ffffff" if self._hover else TEXT, width=0)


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
            font=FONT_CAPTION, justify="left", wraplength=260, padx=SP_SM, pady=SP_XS,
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
        pad_top = SP_MD if self.row == 0 else SP_XL
        tk.Label(
            self.parent, text=title, bg=SURFACE, fg=MUTED,
            font=FONT_BODY_BOLD, anchor="w",
        ).grid(row=self.row, column=0, sticky="w", padx=PAD, pady=(pad_top, SP_XS))
        self.row += 1
        tk.Frame(self.parent, bg=BORDER, height=1).grid(
            row=self.row, column=0, sticky="ew", padx=PAD, pady=(0, SP_SM)
        )
        self.row += 1

    def combo(self, label: str, var: tk.Variable, values: list, tip: str | None = None) -> ttk.Combobox:
        lbl = tk.Label(
            self.parent, text=label, bg=SURFACE, fg=TEXT,
            font=FONT_BODY, anchor="w",
        )
        lbl.grid(row=self.row, column=0, sticky="w", padx=PAD, pady=(SP_SM, SP_XS))
        self.row += 1
        cb = ttk.Combobox(
            self.parent, textvariable=var, values=values, state="readonly",
            style="App.TCombobox", font=FONT_BODY,
        )
        cb.grid(row=self.row, column=0, sticky="ew", padx=PAD, pady=(0, SP_XS))
        self.row += 1
        attach_tooltip((lbl, cb), tip)
        return cb

    def spinbox(self, label: str, var: tk.Variable, from_: float, to: float,
                increment: float, tip: str | None = None) -> None:
        lbl = tk.Label(
            self.parent, text=label, bg=SURFACE, fg=TEXT,
            font=FONT_BODY, anchor="w",
        )
        lbl.grid(row=self.row, column=0, sticky="w", padx=PAD, pady=(SP_SM, SP_XS))
        self.row += 1
        sp = ttk.Spinbox(
            self.parent, textvariable=var, from_=from_, to=to, increment=increment,
            style="App.TSpinbox", font=FONT_BODY,
        )
        sp.grid(row=self.row, column=0, sticky="ew", padx=PAD, pady=(0, SP_XS))
        _bind_number_commit(sp, optional=False)
        self.row += 1
        attach_tooltip((lbl, sp), tip)

    def entry(self, label: str, var: tk.StringVar, tip: str | None = None, number: bool = False) -> None:
        """A text field; with number, an optional number that turns its border red when it is not one."""
        lbl = tk.Label(
            self.parent, text=label, bg=SURFACE, fg=TEXT,
            font=FONT_BODY, anchor="w",
        )
        lbl.grid(row=self.row, column=0, sticky="w", padx=PAD, pady=(SP_SM, SP_XS))
        self.row += 1
        ent = tk.Entry(
            self.parent, textvariable=var, bg=INPUT_BG, fg=TEXT, insertbackground=TEXT,
            font=FONT_BODY, relief="flat", highlightbackground=BORDER, highlightcolor=ACCENT, highlightthickness=1,
        )
        ent.grid(row=self.row, column=0, sticky="ew", padx=PAD, pady=(0, SP_XS), ipady=SP_XS)
        if number:
            _bind_number_commit(ent, optional=True, on_bad=lambda bad: ent.configure(highlightbackground=RED if bad else BORDER))
        self.row += 1
        attach_tooltip((lbl, ent), tip)

    def slider(self, label: str, var: tk.Variable, from_: float, to: float,
               resolution: float, unit: str = "", fmt: str = "{:.2f}", tip: str | None = None) -> None:
        hdr = tk.Frame(self.parent, bg=SURFACE)
        hdr.grid(row=self.row, column=0, sticky="ew", padx=PAD, pady=(SP_SM, 0))
        hdr.columnconfigure(0, weight=1)
        lbl = tk.Label(hdr, text=label, bg=SURFACE, fg=TEXT, font=FONT_BODY, anchor="w")
        lbl.grid(row=0, column=0, sticky="w")
        val_lbl = tk.Label(hdr, text="", bg=SURFACE, fg=MUTED, font=FONT_MONO, anchor="e")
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

        sc = Slider(self.parent, var, from_, to, resolution)
        sc.grid(row=self.row, column=0, sticky="ew", padx=PAD, pady=(SP_XS, SP_SM))
        self.row += 1
        attach_tooltip((hdr, lbl, val_lbl, sc), tip)

    def switch(self, label: str, left: str, right: str, var: tk.BooleanVar, tip: str) -> tk.Frame:
        """Two named choices, left for off and right for on. Returns the control row."""
        self.parent.columnconfigure(0, weight=1)
        row = tk.Frame(self.parent, bg=SURFACE)
        row.grid(row=self.row, column=0, sticky="ew", padx=PAD, pady=(SP_SM, SP_XS))
        self.row += 1
        text = tk.Label(self.parent, text=label, bg=SURFACE, fg=TEXT, font=FONT_BODY, anchor="w")
        text.grid(row=self.row, column=0, sticky="w", padx=PAD, pady=(0, SP_XS))
        self.row += 1
        left_label = tk.Label(row, text=left, bg=SURFACE, fg=TEXT, font=FONT_BODY)
        left_label.pack(side="left")
        left_label.bind("<Button-1>", lambda _e: var.set(False))
        sw = Switch(row, var)
        sw.pack(side="left", padx=SP_MD)
        right_label = tk.Label(row, text=right, bg=SURFACE, fg=TEXT, font=FONT_BODY)
        right_label.pack(side="left")
        right_label.bind("<Button-1>", lambda _e: var.set(True))
        attach_tooltip((text, left_label, sw, right_label), tip)
        return row

    def check(self, text: str, var: tk.BooleanVar, tip: str | None = None) -> None:
        chk = make_check(self.parent, text, var)
        chk.grid(row=self.row, column=0, sticky="w", padx=SP_SM, pady=SP_XS)
        self.row += 1
        attach_tooltip(chk, tip)

    def button(self, text: str, command, fg: str = TEXT, bg: str = INPUT_BG,
               pady: int = SP_SM, tip: str | None = None) -> tk.Button:
        btn = make_button(self.parent, text, command, fg=fg, bg=bg, pady=pady)
        btn.grid(row=self.row, column=0, sticky="ew", padx=PAD, pady=SP_XS)
        self.row += 1
        attach_tooltip(btn, tip)
        return btn
