"""Optional low-rate camera/inference interpolation for OSC or SteamVR tracker output."""
from __future__ import annotations

import copy
import threading
import time

from .osc import _format_log, _TRACKER_NAMES
from .steamvr import SteamVRStreamer


class PacketInterpolator:
    """Interpolate tracker packets using a measured-frame-delay playback clock.

    Positions move on straight segments. Each Euler component uses the shortest
    wrapped-angular path, without extrapolating beyond the latest measured pose.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._previous: tuple[float, dict] | None = None
        self._current: tuple[float, dict] | None = None
        self._delay = 0.0

    @property
    def delay_ms(self) -> float:
        """Current deliberate output delay in milliseconds, for diagnostics."""
        with self._lock:
            return self._delay * 1000.0

    def submit(self, poses: dict, timestamp: float) -> None:
        """Accept a newly measured packet, retaining its two most recent samples."""
        with self._lock:
            previous = self._current
            if previous is None or timestamp <= previous[0]:
                self._current = (timestamp, copy.deepcopy(poses))
            else:
                self._previous, self._current = previous, (timestamp, copy.deepcopy(poses))
                self._delay = min(0.25, max(0.001, timestamp - previous[0]))
            if self._previous is None:
                self._previous = self._current

    def sample(self, timestamp: float) -> dict | None:
        """Return one playback-time packet, clamped at the latest measured sample."""
        with self._lock:
            if self._current is None or self._previous is None:
                return None
            t0, a = self._previous
            t1, b = self._current
            alpha = min(1.0, max(0.0, (timestamp - self._delay - t0) / max(1e-9, t1 - t0)))
            output = {}
            for key in b:
                if key not in a:
                    output[key] = copy.deepcopy(b[key])
                    continue
                pose = {}
                for component in ("position", "rotation"):
                    start, end = a[key][component], b[key][component]
                    if component == "rotation":
                        delta = [(y - x + 180.0) % 360.0 - 180.0 for x, y in zip(start, end)]
                    else:
                        delta = [y - x for x, y in zip(start, end)]
                    pose[component] = [x + d * alpha for x, d in zip(start, delta)]
                    if component == "rotation":
                        pose[component] = [(angle + 180.0) % 360.0 - 180.0 for angle in pose[component]]
                output[key] = pose
            return output


class InterpolatingStreamer:
    """Decouple fixed-rate tracker output from slow camera or inference updates."""

    def __init__(self, target, fps: int, clock=time.time):
        if fps <= 0:
            raise ValueError("Interpolation FPS must be greater than zero")
        self.target, self.fps = target, fps
        self._clock = clock
        self._interpolator = PacketInterpolator()
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, name="tracker-interpolation", daemon=True)
        self._last_log = 0.0
        self._last_error = None
        self._log = False
        self._thread.start()

    def send(self, trackers: dict, *, log: bool = False, **options) -> None:
        """Submit one measured pose; the sender thread emits it at the selected FPS."""
        if self._stop_event.is_set():
            return
        timestamp = options.pop("timestamp", None)
        timestamp = self._clock() if timestamp is None else timestamp
        # Buffering and extrapolating in competing directions would create overshoot.
        options.update(lead_ms=0.0, accel_strength=0.0, log=False)
        packets = self.target.build_packets(trackers, **options)
        poses = {}
        for address, values in packets:
            tracker_id, component = address.split("/")[-2:]
            entry = poses.setdefault(tracker_id, {"position": [0.0] * 3, "rotation": [0.0] * 3})
            entry[component] = [float(value) for value in values]
        self._interpolator.submit(poses, timestamp)
        self._log = log

    def _emit(self, poses: dict) -> None:
        if isinstance(self.target, SteamVRStreamer):
            self.target.send_prepared(poses)
            return
        sent = {}
        for tracker_id, pose in poses.items():
            for component, values in pose.items():
                address = f"/tracking/trackers/{tracker_id}/{component}"
                self.target.client.send_message(address, values)
                if component == "position" and self._log:
                    sent[_TRACKER_NAMES[tracker_id]] = values
        if sent and self._log and time.monotonic() - self._last_log >= 1.0:
            self._last_log = time.monotonic()
            print(_format_log(sent), flush=True)

    def _run(self) -> None:
        next_send = time.perf_counter()
        while not self._stop_event.is_set():
            next_send = max(next_send, time.perf_counter())
            if self._stop_event.wait(max(0.0, next_send - time.perf_counter())):
                break
            poses = self._interpolator.sample(self._clock())
            if poses is not None:
                try:
                    self._emit(poses)
                    self._last_error = None
                except Exception as e:
                    if str(e) != self._last_error:
                        self._last_error = str(e)
                        print(f"Interpolated tracker output failed: {e}", flush=True)
            next_send += 1.0 / self.fps

    def close(self) -> None:
        """Stop the sender thread before disabling underlying SteamVR trackers."""
        self._stop_event.set()
        self._thread.join(timeout=2.0)
        if hasattr(self.target, "close"):
            self.target.close()
