"""Tab builder mixin for the sidebar notebook and console."""
from __future__ import annotations

import queue
import threading
import tkinter as tk
from tkinter import ttk

from . import CONSOLE_QUEUE
from .camera import list_cameras
from .steamvr_installer import find_native_driver, install_native_driver, is_registered, steamvr_running
from .runtime import AUTO_GPU_LABEL, DEVICES, RUNTIME_BY_LABEL, RUNTIME_LABELS, enumerate_gpus
from .runtime import default_device as default_device_for
from .ui import (
    ACCENT, BG, BORDER, PAD, SP_SM, SP_XS, FONT_BODY_BOLD, FONT_CAPTION, FONT_CAPTION_BOLD, FONT_MONO, INPUT_BG, MUTED, RED,
    SURFACE, TEXT, VIEWPORT_BG, TabForm, attach_tooltip, make_button, make_check,
)

MODELS = ["nano", "tiny", "small", "medium", "medium-commercial"]
DETECTORS = ["nano", "small", "medium", "base", "large"]
POSE_FILTERS = ["none", "adaptive-kalman", "one-euro", "alpha-beta"]
TRACKER_KEYS = (
    "head", "chest", "hips",
    "left_elbow", "right_elbow",
    "left_knee", "right_knee",
    "left_foot", "right_foot",
)


class TabsMixin:
    def _build_console_tab(self, parent: tk.Frame) -> None:
        toolbar = tk.Frame(parent, bg=SURFACE)
        toolbar.pack(fill="x", padx=PAD, pady=(PAD, SP_SM))

        self._console_autoscroll = tk.BooleanVar(value=True)
        make_check(toolbar, "Auto-scroll", self._console_autoscroll).pack(side="left")

        def _clear():
            self._console_text.configure(state="normal")
            self._console_text.delete("1.0", "end")
            self._console_text.configure(state="disabled")

        make_button(toolbar, "Clear", _clear, pady=SP_XS).pack(side="right")

        text_wrap = tk.Frame(parent, bg=BG)
        text_wrap.pack(fill="both", expand=True, padx=PAD, pady=(0, PAD))

        sb = ttk.Scrollbar(text_wrap, orient="vertical")
        self._console_text = tk.Text(
            text_wrap,
            bg=BG,
            fg=TEXT,
            insertbackground=TEXT,
            relief="flat",
            font=FONT_MONO,
            wrap="word",
            highlightthickness=0,
            bd=0,
            padx=SP_SM,
            pady=SP_SM,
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
                chunks.append(CONSOLE_QUEUE.get_nowait())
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

    def _camera_choices(self) -> list[str]:
        return [c["label"] for c in self._cameras]

    def _camera_label_for(self, index: int) -> str:
        """The dropdown label for a device index, even when the scan did not find that camera."""
        for cam in self._cameras:
            if cam["index"] == index:
                return cam["label"]
        return f"{index}: Camera {index}"

    @staticmethod
    def _camera_index_from_label(label: str) -> int | None:
        head, sep, _ = label.partition(":")
        return int(head) if sep and head.strip().isdigit() else None

    def _rescan_cameras(self) -> None:
        self._start_camera_scan()

    def _start_camera_scan(self) -> None:
        """Scan for cameras off the UI thread: probing backends on Windows can take a second or two."""
        def _work() -> None:
            found = list_cameras()
            try:
                self.after(0, lambda: self._apply_camera_scan(found))
            except (RuntimeError, tk.TclError):     # window closed while scanning
                pass

        threading.Thread(target=_work, daemon=True).start()

    def _apply_camera_scan(self, found: list[dict]) -> None:
        try:
            if not self.winfo_exists():
                return
        except tk.TclError:
            return
        self._cameras = found
        self._camera_combo.configure(values=self._camera_choices())
        self.camera_label.set(self._camera_label_for(self.camera.get()))

    def _build_tracking_tab(self, parent: tk.Frame) -> None:
        f = TabForm(parent)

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
        self._gpus = enumerate_gpus()
        default_device = default_device_for(self._gpus)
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
                "Hardware backend for InstantHMR. TensorRT is fastest on supported NVIDIA GPUs (builds a cache on first run); "
                "CUDA supports NVIDIA GPUs compatible with CUDA 12.8; DirectML supports AMD, Intel, and integrated GPUs on Windows; "
                "MIGraphX supports AMD GPUs on Linux (compiles for about a minute on first run); CPU runs without a GPU."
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

        f.section("Camera and filtering")
        self._cameras: list[dict] = []      # filled by the background scan so a slow backend cannot delay the window
        self.camera = tk.IntVar(value=0)
        self.camera_label = tk.StringVar(value="0: Camera 0")
        self._syncing_camera = False

        def _on_camera_var(*_):
            if self._syncing_camera:
                return
            self._syncing_camera = True
            try:
                self.camera_label.set(self._camera_label_for(self.camera.get()))
            finally:
                self._syncing_camera = False

        def _on_camera_label(*_):
            if self._syncing_camera:
                return
            self._syncing_camera = True
            try:
                index = self._camera_index_from_label(self.camera_label.get())
                if index is not None and index != self.camera.get():
                    self.camera.set(index)
            finally:
                self._syncing_camera = False

        self.camera.trace_add("write", _on_camera_var)
        self.camera_label.trace_add("write", _on_camera_label)
        self._camera_combo = f.combo(
            "Camera", self.camera_label, self._camera_choices(),
            tip="Webcam to use, listed with its device name where the system reports one. Changes take effect immediately.",
        )
        f.button(
            "Rescan cameras", self._rescan_cameras, pady=SP_XS,
            tip="Looks for cameras again and refreshes the list, for example after plugging one in or closing an app that held it open.",
        )
        self.after(50, self._start_camera_scan)
        self.focal = tk.StringVar(value="")
        f.entry(
            "Focal length (px, optional)", self.focal,
            tip="Camera focal length in pixels. It sets the reported distance from the camera: leave it "
                "blank and the app guesses from the frame size, which is often wrong by two times or more. "
                "Use the preset button or your camera's specification.",
            number=True,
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

        f.section("Preview overlays")
        self.ovl_hide_camera = tk.BooleanVar(value=False)
        f.check(
            "Hide camera image", self.ovl_hide_camera,
            tip="Shows the overlays on a black background instead of the camera image, for streaming or screen sharing. Tracking is unchanged.",
        )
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

    def _sync_steamvr_driver_controls(self) -> None:
        try:
            if not self.winfo_exists():
                return
            if is_registered():
                self._steamvr_install_button.pack_forget()
            elif not self._steamvr_installing:
                self._steamvr_install_button.pack(side="left", padx=(SP_SM, 0))
        except (RuntimeError, tk.TclError):
            pass

    def _install_steamvr_driver(self) -> None:
        if self._steamvr_installing:
            return
        self._steamvr_installing = True
        self._steamvr_install_button.configure(state="disabled")
        self.status.set("Installing the SteamVR driver...")
        print("Installing the HMR_FBT SteamVR driver for this Windows user...", flush=True)

        def _work() -> None:
            was_running = steamvr_running()
            try:
                install_native_driver()
                if not is_registered():
                    raise RuntimeError("SteamVR's driver list was not updated.")
                message = ("SteamVR driver installed, but SteamVR must be restarted to load it."
                           if was_running else "SteamVR driver installed. Start (or restart) SteamVR to load it.")
                self.after(0, lambda: self._steamvr_driver_installed(message))
            except Exception as error:
                self.after(0, lambda error=error: self._steamvr_driver_failed(str(error)))

        threading.Thread(target=_work, daemon=True).start()

    def _steamvr_driver_installed(self, message: str) -> None:
        self._steamvr_installing = False
        self._steamvr_install_button.configure(state="normal")
        self.status.set(message)
        print(message, flush=True)
        self._sync_steamvr_driver_controls()

    def _steamvr_driver_failed(self, message: str) -> None:
        self._steamvr_installing = False
        self._steamvr_install_button.configure(state="normal")
        self.status.set(f"SteamVR driver installation failed: {message}")
        print(f"SteamVR driver installation failed:\n{message}", flush=True)
        self._sync_steamvr_driver_controls()

    def _recenter_steamvr_output(self, notify: bool = True) -> None:
        streamer = self._osc_streamer
        target = getattr(streamer, "target", streamer)
        if (streamer is None or target is None or not (self._streamer_mode or "").startswith("steamvr")
                or not hasattr(target, "recenter")):
            # Say why there is no connection: the last output error is the useful part.
            reason = self._osc_error or "SteamVR hardware output is off or tracking is not running."
            if notify:
                self._calib_say(f"Cannot recenter SteamVR: {reason}", "error")
            return
        try:
            target.recenter()
            if notify:
                self._calib_say("SteamVR recenter requested; keep the headset on and tracking active", "done")
        except Exception as error:
            if notify:
                self._calib_say(f"SteamVR recenter failed: {error}", "error")

    def _build_calibrate_tab(self, parent: tk.Frame) -> None:
        f = TabForm(parent)

        f.section("Tracker output")
        self.steamvr_output = tk.BooleanVar(value=False)
        output_row = f.switch(
            "Output destination", "VRChat OSC", "SteamVR hardware", self.steamvr_output,
            tip="Off = OSC to VRChat at 127.0.0.1:9000. On = real SteamVR trackers through the bundled HMR_FBT native driver. "
                "Click Install driver if needed, then restart SteamVR. The headset supplies head tracking and anchors body space.",
        )
        self._steamvr_install_button = make_button(
            output_row, "Install driver", self._install_steamvr_driver, pady=SP_XS,
        )
        self._steamvr_install_button.pack(side="left", padx=(SP_SM, 0))
        attach_tooltip(self._steamvr_install_button,
                        "Builds and registers the bundled native driver for this Windows user. No VMT download or admin rights are needed. "
                        "Restart SteamVR after installation; this app never restarts it for you.")
        self._steamvr_recenter_button = f.button(
            "Recenter SteamVR body to headset", self._recenter_steamvr_output,
            tip="Anchors your current hips to the headset's current raw-space position and yaw. "
                "Stand naturally with the headset on and tracking active. Repeats automatically after a successful pose calibration.",
        )
        self._steamvr_installing = False
        self.after(50, self._sync_steamvr_driver_controls)

        f.section("Calibration")
        self.vrc_real_height = tk.StringVar(value="")
        f.entry(
            "Real height (m, optional)", self.vrc_real_height,
            tip="Your real-world standing height in meters (e.g. 1.75 or 1,75). Used during calibration to automatically compute body scale.",
            number=True,
        )
        f.button(
            "Calibrate Tilt, Scale & Depth (Stand Straight)",
            lambda: self._start_calibration("stand"), fg="#ffffff", bg=ACCENT,
            tip="Hold a T-pose facing the camera for about 2 seconds to automatically level camera pitch/roll, depth offset, and body scale.",
        )
        f.button(
            "Calibrate Leg Scale (Touch Toes)",
            lambda: self._start_calibration("toes"),
            tip="Bend down and touch your feet with your hands; bending your knees is fine. Capture starts once your hands are below your knees and you hold still.",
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

        f.section("Active trackers")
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
        f = TabForm(parent)
        f.section("Select tracker")

        self._vrc_offsets = {k: [0.0] * 6 for k in TRACKER_KEYS}
        self._selected_tracker = tk.StringVar(value="chest")
        self._off_vars = [tk.DoubleVar(value=0.0) for _ in range(6)]
        self._off_syncing = False

        skel_h = 248
        skel_cv = tk.Canvas(parent, bg=VIEWPORT_BG, height=skel_h, highlightthickness=0)
        skel_cv.grid(row=f.row, column=0, sticky="ew", padx=PAD, pady=(SP_XS, SP_SM))
        f.row += 1
        attach_tooltip(skel_cv, "Click any tracker node to fine-tune its individual position and rotation offset.")

        # (x offset from centre, y, label, label side); labels sit beside nodes so no bone crosses them.
        nodes = {
            "head": (0, 26, "Head", "w"),
            "chest": (0, 70, "Chest", "w"),
            "hips": (0, 124, "Hips", "w"),
            "left_elbow": (-64, 104, "L Elbow", "e"),
            "right_elbow": (64, 104, "R Elbow", "w"),
            "left_knee": (-30, 172, "L Knee", "e"),
            "right_knee": (30, 172, "R Knee", "w"),
            "left_foot": (-34, 222, "L Foot", "e"),
            "right_foot": (34, 222, "R Foot", "w"),
        }
        edges = [
            ("head", "chest"), ("chest", "hips"),
            ("chest", "left_elbow"), ("chest", "right_elbow"),
            ("hips", "left_knee"), ("hips", "right_knee"),
            ("left_knee", "left_foot"), ("right_knee", "right_foot"),
        ]

        def _node_xy(key: str) -> tuple[float, float]:
            dx, y, _, _ = nodes[key]
            return skel_cv.winfo_width() / 2 + dx, y

        def _draw_skel(_event=None):
            from PIL import Image, ImageDraw, ImageTk

            w = max(skel_cv.winfo_width(), 1)
            sel = self._selected_tracker.get()
            ss = 4    # supersampling factor: Tk canvas shapes are not anti-aliased
            img = Image.new("RGB", (w * ss, skel_h * ss), VIEWPORT_BG)
            draw = ImageDraw.Draw(img)
            for a, b in edges:
                (ax, ay), (bx, by) = _node_xy(a), _node_xy(b)
                draw.line((ax * ss, ay * ss, bx * ss, by * ss), fill=BORDER, width=2 * ss)
            for key in nodes:
                x, y = _node_xy(key)
                is_sel = key == sel
                r = (10 if is_sel else 8) * ss
                draw.ellipse(
                    (x * ss - r, y * ss - r, x * ss + r, y * ss + r),
                    fill=ACCENT if is_sel else INPUT_BG,
                    outline="#ffffff" if is_sel else MUTED, width=(2 if is_sel else 1) * ss,
                )
            skel_cv._photo = ImageTk.PhotoImage(img.resize((w, skel_h), Image.LANCZOS))
            skel_cv.delete("all")
            skel_cv.create_image(0, 0, image=skel_cv._photo, anchor="nw")
            for key, (_, _, label, side) in nodes.items():
                x, y = _node_xy(key)
                is_sel = key == sel
                gap = 16 if is_sel else 14
                skel_cv.create_text(
                    x + gap if side == "w" else x - gap, y, text=label, anchor=side,
                    fill=TEXT if is_sel else MUTED,
                    font=FONT_CAPTION_BOLD if is_sel else FONT_CAPTION,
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
            for key in nodes:
                x, y = _node_xy(key)
                d = (e.x - x) ** 2 + (e.y - y) ** 2
                if d < best_d:
                    best_k, best_d = key, d
            if best_k is not None and best_d <= 28 ** 2:
                _select_node(best_k)

        skel_cv.bind("<Button-1>", _on_skel_click)
        skel_cv.bind("<Configure>", _draw_skel)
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

        f.section("Selected tracker offset")
        tk.Label(
            parent, textvariable=self._selected_tracker, bg=SURFACE, fg=ACCENT,
            font=FONT_BODY_BOLD, anchor="w",
        ).grid(row=f.row, column=0, sticky="w", padx=PAD, pady=(0, SP_XS))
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
        btn_row.grid(row=f.row, column=0, sticky="ew", padx=PAD, pady=(SP_SM, PAD))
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
            relief="flat", font=FONT_CAPTION, cursor="hand2", pady=SP_XS,
            highlightthickness=1, highlightbackground=BORDER,
        )
        rst_sel.grid(row=0, column=0, sticky="ew", padx=(0, SP_XS))
        attach_tooltip(rst_sel, "Zero out position and rotation offsets for the currently selected tracker.")

        rst_all = tk.Button(
            btn_row, text="Reset All", command=_reset_all, bg=INPUT_BG, fg=RED,
            relief="flat", font=FONT_CAPTION, cursor="hand2", pady=SP_XS,
            highlightthickness=1, highlightbackground=BORDER,
        )
        rst_all.grid(row=0, column=1, sticky="ew", padx=(SP_XS, 0))
        attach_tooltip(rst_all, "Zero out per-tracker offsets for all trackers.")

    def _build_advanced_tab(self, parent: tk.Frame) -> None:
        f = TabForm(parent)

        f.section("Latency and scheduling")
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

        f.section("Tracking aids")
        self.vrc_depth_fit = tk.BooleanVar(value=True)
        f.check(
            "Measure distance from the image", self.vrc_depth_fit,
            tip="Places you where your skeleton projects onto the image, so steps toward or away "
                "from the camera have their real size. Needs the right Focal length. Off uses the "
                "pose model's own distance, which exaggerates that motion.",
        )
        self.vrc_depth_smooth = tk.BooleanVar(value=True)
        f.check(
            "Steady camera distance", self.vrc_depth_smooth,
            tip="Smooths only how far you are from the camera, the shakiest part of the pose model's output. Walking toward or away from the camera follows about one frame later.",
        )
        self.vrc_foot_lock = tk.BooleanVar(value=True)
        f.check(
            "Lock planted feet", self.vrc_foot_lock,
            tip="Holds a foot completely still while it stands on the ground and lets go as soon as it moves.",
        )
        self.vrc_head_lead = tk.BooleanVar(value=True)
        f.check(
            "Follow VRChat head height", self.vrc_head_lead,
            tip="Moves the upper body with your real head height from VRChat (OSC output on port 9001), so crouching and standing up don't wait for the camera. Learns your standing height after a second of standing.",
        )

        f.section("Calibration")
        self.calib_forgiving = tk.BooleanVar(value=False)
        f.check(
            "Forgiving calibration", self.calib_forgiving,
            tip="Turn on if calibration keeps restarting in dim light or with a weak camera. Allows more movement while holding the pose and captures for longer.",
        )

        f.section("Diagnostics")
        self.vrc_log_trackers = tk.BooleanVar(value=False)
        f.check(
            "Log sent tracker positions", self.vrc_log_trackers,
            tip="Prints the tracker positions sent to VRChat to the Console once a second. Also on at startup with --log-trackers.",
        )
