"""Moves the body with VRChat's head height before the camera sees a crouch or stand-up."""
from __future__ import annotations

import threading
import time

import numpy as np

# How much of the head's drop each tracker follows; feet stay where the camera has them
_FOLLOW = {"head": 1.0, "chest": 1.0, "hips": 1.0, "left_elbow": 1.0, "right_elbow": 1.0,
           "left_knee": 0.5, "right_knee": 0.5}


class UprightListener:
    """Listens on VRChat's OSC output port for the built-in Upright parameter."""

    def __init__(self, host: str = "127.0.0.1", port: int = 9001):
        self.value: float | None = None
        self.time = 0.0
        self.error: str | None = None
        self._server = None
        try:
            from pythonosc.dispatcher import Dispatcher
            from pythonosc.osc_server import BlockingOSCUDPServer
            d = Dispatcher()
            d.map("/avatar/parameters/Upright", self._on_upright)
            self._server = BlockingOSCUDPServer((host, port), d)
        except OSError as e:    # another OSC app already owns the port
            self.error = f"Can't listen on port {port} for VRChat's head height: {e}"
            return
        threading.Thread(target=self._server.serve_forever, name="upright-osc", daemon=True).start()

    def _on_upright(self, _addr, value, *_rest) -> None:
        self.value, self.time = float(value), time.time()

    def latest(self, max_age_s: float = 0.5) -> float | None:
        """The newest Upright value, or None when VRChat hasn't sent one lately."""
        return self.value if self.value is not None and time.time() - self.time < max_age_s else None

    def close(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None


class HeadLead:
    """Puts the upper body at the head height VRChat reports; the camera still decides the pose below the head."""

    def __init__(self, learn_rate: float = 0.05, max_shift_m: float = 0.45):
        self.learn_rate, self.max_shift_m = learn_rate, max_shift_m
        self.reset()

    def reset(self) -> None:
        self.stand_h: float | None = None    # camera eyes-above-feet height while standing, metres
        self.stand_u: float | None = None    # Upright while standing
        self._samples = 0
        self.shift = 0.0

    def __call__(self, trackers: dict[str, np.ndarray], upright: float | None, t: float) -> dict[str, np.ndarray]:
        # eye height, like the headset Upright comes from, so tipping the head down isn't read as a crouch
        eyes = trackers.get("eyes", trackers["head"])
        cam_h = float(eyes[1] - min(trackers["left_foot"][1], trackers["right_foot"][1]))
        if upright is None:
            self.shift = 0.0
            return trackers
        if upright > 0.9:    # standing: learn how tall the camera sees you and what Upright reads then
            k = 1.0 if self._samples == 0 else self.learn_rate
            self.stand_h = cam_h if self.stand_h is None else self.stand_h + (cam_h - self.stand_h) * k
            self.stand_u = upright if self.stand_u is None else self.stand_u + (upright - self.stand_u) * k
            self._samples += 1
        if self._samples < 30:
            self.shift = 0.0
            return trackers
        vrc_drop = (self.stand_u - upright) / self.stand_u * self.stand_h
        cam_drop = self.stand_h - cam_h
        # what VRChat's head already did that the camera hasn't seen, or sees too shallow in a deep crouch
        missing = vrc_drop - cam_drop
        # a big gap means they disagree for another reason (headset off, sitting at the desk): fade out
        fade = float(np.clip((self.max_shift_m - abs(missing)) / (0.5 * self.max_shift_m), 0.0, 1.0))
        self.shift = missing * fade
        out = dict(trackers)
        for key, follow in _FOLLOW.items():
            if key in out:
                p = np.array(out[key], np.float32)
                p[1] -= self.shift * follow
                out[key] = p
        return out
