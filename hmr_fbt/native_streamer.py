"""SteamVR output through the bundled native driver over a local named pipe."""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import math
import os
import struct
import sys
import threading

from .osc import VRChatOSCStreamer
from .steamvr_installer import find_native_driver, is_registered, steamvr_running

PIPE_NAME = r"\\.\pipe\hmr_fbt_trackers"
POSE, DISABLE, RECENTER = 1, 0, 2
PACKET = struct.Struct("<4sBBHI3d4dI")
assert PACKET.size == 72


def make_packet(command: int, tracker: int, position=(0.0, 0.0, 0.0),
                rotation=(1.0, 0.0, 0.0, 0.0), force: bool = False) -> bytes:
    """Encode one validated native protocol packet (HMR1, little endian)."""
    if command not in (POSE, DISABLE, RECENTER):
        raise ValueError("Unknown SteamVR tracker command")
    if (command == RECENTER and tracker != 0) or (command != RECENTER and not 1 <= tracker <= 8):
        raise ValueError("Invalid SteamVR tracker ID")
    if force and command != RECENTER:
        raise ValueError("Only a recenter can be forced")
    values = [*position, *rotation]
    if len(values) != 7 or not all(math.isfinite(value) for value in values):
        raise ValueError("Tracker poses must contain only finite values")
    if any(abs(value) > 100.0 for value in position):
        raise ValueError("Tracker position is outside the supported range")
    norm = math.fsum(value * value for value in rotation)
    if not 0.9 < norm < 1.1:
        raise ValueError("Tracker rotation must be a unit quaternion")
    data = bytearray(PACKET.pack(b"HMR1", 1, command, tracker, int(force), *position, *rotation, 0))
    checksum = 2166136261
    for value in data[:-4]:
        checksum = ((checksum ^ value) * 16777619) & 0xffffffff
    data[-4:] = struct.pack("<I", checksum)
    return bytes(data)


def _write_all(stream, data: bytes) -> None:
    view = memoryview(data)
    while view:
        written = stream.write(view)
        if written is None:
            return
        if written <= 0:
            raise OSError("SteamVR pipe stopped accepting tracker data")
        view = view[written:]


class SteamVRStreamer(VRChatOSCStreamer):
    """Feed body poses to real SteamVR generic_tracker devices through the bundled driver."""

    def __init__(self, host: str = "127.0.0.1", port: int = 39570, *,
                 pipe_name: str = PIPE_NAME, stream=None):
        # stream is a dependency seam for protocol tests; production always uses the pipe.
        super().__init__(host, port)
        self._stream = stream
        self._enabled: set[int] = set()
        self._pipe_lock = threading.RLock()
        self._head = None  # camera-space head pose of the latest body frame
        self._needs_recenter = True
        if stream is not None:
            return
        if find_native_driver() is None:
            raise RuntimeError("The HMR_FBT SteamVR driver has not been built. "
                               "Use Install driver in the Tracker output section.")
        if not is_registered():
            raise RuntimeError("The HMR_FBT SteamVR driver is not registered with SteamVR. "
                                "Click Install driver in the Tracker output section, then restart SteamVR.")
        if not steamvr_running():
            raise RuntimeError("SteamVR is not running. Start SteamVR, then restart tracking.")
        if not sys.platform.startswith("win"):
            raise RuntimeError("The native SteamVR driver requires Windows.")
        self._connect(pipe_name)

    def _connect(self, pipe_name: str) -> None:
        from ctypes import windll
        import msvcrt

        kernel = windll.kernel32
        kernel.WaitNamedPipeW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD]
        kernel.WaitNamedPipeW.restype = wintypes.BOOL
        kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                      ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
        kernel.CreateFileW.restype = wintypes.HANDLE
        if not kernel.WaitNamedPipeW(pipe_name, 150):
            raise RuntimeError("SteamVR's HMR_FBT driver is not accepting connections. Restart SteamVR "
                               "after installing the driver, then restart tracking.") from ctypes.WinError(ctypes.get_last_error())
        handle = kernel.CreateFileW(pipe_name, 0x40000000, 0, None, 3, 0, None)
        if handle == ctypes.c_void_p(-1).value:
            raise RuntimeError("Could not open SteamVR's HMR_FBT tracker pipe. "
                               "Restart SteamVR, then restart tracking.") from ctypes.WinError(ctypes.get_last_error())
        try:
            descriptor = msvcrt.open_osfhandle(handle, os.O_BINARY)
        except Exception:
            kernel.CloseHandle.argtypes = [wintypes.HANDLE]
            kernel.CloseHandle(handle)
            raise
        try:
            self._stream = open(descriptor, "r+b", buffering=0)
            _write_all(self._stream, b"HMRFBT1\n")
        except Exception:
            self.close()
            raise RuntimeError("SteamVR's HMR_FBT driver disconnected during connection. "
                               "Restart SteamVR, then restart tracking.") from None

    def _send(self, command: int, tracker: int, position=(0.0, 0.0, 0.0),
              rotation=(1.0, 0.0, 0.0, 0.0), force: bool = False) -> None:
        if self._stream is None:
            raise RuntimeError("SteamVR's HMR_FBT tracker connection is closed. Restart tracking.")
        try:
            _write_all(self._stream, make_packet(command, tracker, position, rotation, force))
        except OSError as error:
            self._close_locked()
            raise RuntimeError("SteamVR tracker connection lost. Restart SteamVR and restart tracking.") from error

    def send(self, trackers, **options) -> None:
        options.pop("log", False)
        options["head"] = "head" in trackers  # the head pose locates the camera on recenter; the HMD still drives head tracking
        options["head_rot"] = False
        poses: dict[str, dict[str, list[float]]] = {}
        for address, values in self.build_packets(trackers, **options):
            *_, tracker_id, component = address.split("/")
            pose = poses.setdefault(tracker_id, {})
            pose[component] = values
        self.send_prepared(poses)

    @staticmethod
    def _quaternion(rotation) -> tuple[float, float, float, float]:
        """Convert Unity YXZ Euler degrees to OpenVR's w,x,y,z quaternion."""
        pitch, yaw, roll = (math.radians(float(value)) for value in rotation)
        sx, cx = math.sin(pitch / 2), math.cos(pitch / 2)
        sy, cy = math.sin(yaw / 2), math.cos(yaw / 2)
        sz, cz = math.sin(roll / 2), math.cos(roll / 2)
        return (cy * cx * cz + sy * sx * sz, cy * sx * cz + sy * cx * sz,
                sy * cx * cz - cy * sx * sz, cy * cx * sz - sy * sx * cz)

    @staticmethod
    def _openvr(position) -> list[float]:
        """Camera poses are Unity (z forward); OpenVR is right-handed with z back."""
        return [float(position[0]), float(position[1]), -float(position[2])]

    def _remember_head(self, pose) -> None:
        if pose:
            self._head = self._openvr(pose["position"])

    def _log_depth(self, poses) -> None:
        """Opt-in check of what the app sends (set HMRFBT_DEPTH_LOG=1): camera-space motion per second."""
        import os
        import time
        if not getattr(self, "_depth_log", None):
            self._depth_log = os.environ.get("HMRFBT_DEPTH_LOG") == "1"
        if not self._depth_log or "1" not in poses:
            return
        now = time.monotonic()
        hips = [float(v) for v in poses["1"]["position"]]
        head = [float(v) for v in poses["head"]["position"]] if poses.get("head") else None
        if not hasattr(self, "_depth_last"):
            self._depth_last, self._depth_time = (hips, head), now
            return
        if now - self._depth_time < 1.0:
            return
        last_hips, last_head = self._depth_last
        seconds = now - self._depth_time
        move = " ".join(f"{name}{hips[i] - last_hips[i]:+.2f}" for i, name in enumerate("xyz"))
        print(f"Depth check: hips moved {move} m in {seconds:.1f} s (camera space; z is toward the camera)", flush=True)
        if head and last_head:
            slide = hips[2] - last_hips[2] - (head[2] - last_head[2])
            print(f"Depth check: hips slid {slide:+.2f} m along z relative to the head", flush=True)
        self._depth_last, self._depth_time = (hips, head), now

    def send_prepared(self, poses: dict[str, dict[str, list[float]]]) -> None:
        """Emit the latest body poses and explicitly disable every omitted tracker."""
        self._remember_head(poses.get("head"))
        with self._pipe_lock:
            live = set()
            for key, pose in poses.items():
                if key not in {"1", "2", "3", "4", "5", "6", "7", "8"}:
                    continue
                index = int(key) - 1
                rotation = pose.get("rotation") or [0.0, 0.0, 0.0]
                w, x, y, z = self._quaternion(rotation)
                self._send(POSE, index + 1, self._openvr(pose["position"]), (w, -x, -y, z))
                live.add(index)
            for index in range(8):
                if index not in live:
                    self._send(DISABLE, index + 1)
            self._enabled = live
            self._log_depth(poses)
            if self._needs_recenter and self._head is not None:
                self._needs_recenter = False  # anchor once, when the first body frame arrives
                self._send(RECENTER, 0, self._head)

    def recenter(self) -> None:
        """Re-anchor the body to where the headset is now, without restarting SteamVR."""
        if self._head is None:
            raise RuntimeError("No body pose yet. Start tracking with the camera seeing you, then recenter.")
        with self._pipe_lock:
            self._send(RECENTER, 0, self._head, force=True)

    @property
    def connected(self) -> bool:
        return self._stream is not None

    def _close_locked(self) -> None:
        stream, self._stream = self._stream, None
        if stream is None:
            return
        try:
            for index in self._enabled:
                try:
                    _write_all(stream, make_packet(DISABLE, index + 1))
                except OSError:
                    break
        finally:
            self._enabled.clear()
            try:
                stream.close()
            except OSError:
                pass

    def close(self) -> None:
        """Disable all eight trackers and close only our pipe, never SteamVR."""
        with self._pipe_lock:
            self._close_locked()