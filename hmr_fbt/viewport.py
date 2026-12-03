"""Viewport mixin: 2D overlay, frame display and 3D skeleton panel."""
from __future__ import annotations

import tkinter as tk

import cv2
import numpy as np
from PIL import Image, ImageTk
from instanthmr.skeleton import SKELETON_EDGES

from .ui import BORDER, FONT_CAPTION, FONT_LARGE, MUTED, VIEWPORT_BG

BODY_EDGES = [
    (69, 5), (69, 6), (5, 9), (6, 10), (9, 10), (5, 7), (7, 62),
    (6, 8), (8, 41), (9, 11), (11, 13), (13, 17), (10, 12), (12, 14), (14, 20),
    (0, 69), (0, 5), (0, 6), (0, 3), (0, 4),
]
BODY_JOINTS = list(range(21)) + [41, 62] + list(range(63, 70))
FULL_EDGES = SKELETON_EDGES


class ViewportMixin:
    def _draw_2d_overlay(self, bgr: np.ndarray, result) -> None:
        rt = self._rt
        thick = max(2, round(min(bgr.shape[:2]) / 400))
        for p in result.persons:
            j = p.joints_2d
            x1, y1, x2, y2 = p.bbox.astype(int)
            if rt.ovl_boxes:
                cv2.rectangle(bgr, (x1, y1), (x2, y2), (59, 130, 246), thick)
                cv2.putText(
                    bgr, f"{p.confidence:.2f}", (x1, max(0, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (59, 130, 246), 1, cv2.LINE_AA,
                )
            if rt.ovl_skeleton:
                pts = j.astype(int)
                for a, b in BODY_EDGES:
                    if a < len(pts) and b < len(pts):
                        cv2.line(bgr, tuple(pts[a]), tuple(pts[b]), (250, 165, 96), thick, cv2.LINE_AA)
                for idx in BODY_JOINTS:
                    if idx < len(pts):
                        cv2.circle(bgr, tuple(pts[idx]), thick + 1, (250, 165, 96), -1, cv2.LINE_AA)
            if rt.ovl_filtered_skeleton:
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

        if not rt.ovl_timings:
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
        roi = bgr[8:16 + line_h * len(lines) + 1, 8:int(220 * scale) + 12 + 1]
        cv2.addWeighted(np.full_like(roi, (15, 15, 18)), 0.6, roi, 0.4, 0, roi)
        for k, line in enumerate(lines):
            cv2.putText(
                bgr, line, (14, 14 + line_h * (k + 1)), cv2.FONT_HERSHEY_SIMPLEX,
                scale * 0.58, (240, 240, 242), max(1, round(scale * 1.3)), cv2.LINE_AA,
            )
    def _schedule_ui_update(self, bgr: np.ndarray, result, hidden: bool = False) -> None:
        with self._ui_lock:
            self._pending_ui = (bgr, result, hidden)
            if not self._ui_scheduled:
                self._ui_scheduled = True
                self.after(0, self._flush_ui)

    def _flush_ui(self) -> None:
        with self._ui_lock:
            item = self._pending_ui
            self._pending_ui = None
            self._ui_scheduled = False
        if item is not None and not self.stop_event.is_set():
            bgr, result, hidden = item
            if hidden or not self.ovl_hide_camera.get():    # drops a camera frame queued just before the image was hidden
                self._show_frame(bgr)
            if self.ovl_3d_skeleton.get():
                self._show_3d(result)

    def _show_frame(self, bgr: np.ndarray) -> None:
        h, w = bgr.shape[:2]
        if self.preview_label.winfo_width() > 10 and self.preview_label.winfo_height() > 10:
            # fit the whole frame inside the panel, so a wide window doesn't cut off the bottom
            scale = min((self.preview_label.winfo_width() - 6) / w, (self.preview_label.winfo_height() - 6) / h)
            if scale < 1.0:
                bgr = cv2.resize(bgr, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rh, rw = rgb.shape[:2]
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

    def _blank_preview_if_hidden(self) -> None:
        """Paint the shown preview black at once when the camera image gets hidden, instead of on the next frame."""
        try:
            hide = self.ovl_hide_camera.get()
        except tk.TclError:
            return
        if hide and self._photo is not None and self._photo_size is not None:
            self._photo.paste(Image.new("RGB", self._photo_size))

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
            self._draw_3d_empty()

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
            fill=MUTED, font=FONT_LARGE,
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
            c.create_text(w // 2, h // 2, text="No person detected", fill=MUTED, font=FONT_LARGE)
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
            fill=MUTED, font=FONT_CAPTION, anchor="nw",
        )



def _depth_color(t: float) -> str:
    t = max(0.0, min(1.0, t))
    r = int(0x60 + (0x3B - 0x60) * t)
    g = int(0xA5 + (0x42 - 0xA5) * t)
    b = int(0xFA + (0x78 - 0xFA) * t)
    return f"#{r:02x}{g:02x}{b:02x}"
