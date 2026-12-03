"""Webcam capture helpers."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2


class CameraGrabber:
    """Reads camera frames on a dedicated thread so cap.read() never stalls inference."""

    def __init__(self, cap, drain=lambda: False):
        self.cap = cap
        self.drain = drain
        self.cond = threading.Condition()
        self.frame = None
        self.seq = 0
        self.stopped = False
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self) -> None:
        while not self.stopped:
            if self.drain():
                for _ in range(3):
                    t0 = time.perf_counter()
                    if not self.cap.grab() or (time.perf_counter() - t0) > 0.002:
                        break
                ok, bgr = self.cap.retrieve()
            else:
                ok, bgr = self.cap.read()
            if ok and bgr is not None and bgr.size > 0:
                with self.cond:
                    self.frame = bgr
                    self.seq += 1
                    self.cond.notify_all()
            else:
                time.sleep(0.005)

    def read_latest(self, last_seq: int):
        with self.cond:
            if self.seq == last_seq or self.frame is None:
                return None, last_seq
            return self.frame, self.seq

    def wait_for_frame(self, last_seq: int, timeout: float) -> None:
        """Block until a frame newer than last_seq arrives or the timeout expires."""
        with self.cond:
            self.cond.wait_for(lambda: self.frame is not None and self.seq != last_seq, timeout)

    def stop(self) -> None:
        """Stop the read thread, then release the camera once nothing can still be reading it."""
        self.stopped = True
        self.thread.join(timeout=2.0)
        if not self.thread.is_alive():
            self.cap.release()


def _backends() -> list[int]:
    """OpenCV backends to try for this platform, best first."""
    if sys.platform.startswith("win"):
        return [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    if sys.platform.startswith("linux"):
        return [cv2.CAP_V4L2, cv2.CAP_ANY]
    return [cv2.CAP_ANY]


def open_camera(index: int):
    for backend in _backends():
        cap = cv2.VideoCapture(index, backend) if backend != cv2.CAP_ANY else cv2.VideoCapture(index)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FPS, 60)
            return cap
        cap.release()
    return cv2.VideoCapture(index)


def _v4l2_querycap(device: str) -> tuple[bool | None, str]:
    """(is a video capture node, card name) from VIDIOC_QUERYCAP; (None, "") when it cannot be queried.

    A UVC webcam exposes a second, metadata-only node next to the capture one; this is what tells them apart.
    Nothing is streamed: the node is opened read-only and closed straight away.
    """
    import struct

    try:
        import fcntl
    except ImportError:                     # not Linux
        return None, ""
    VIDIOC_QUERYCAP = 0x80685600            # _IOR('V', 0, struct v4l2_capability)
    CAP_VIDEO_CAPTURE, CAP_DEVICE_CAPS = 0x00000001, 0x80000000
    layout = "16s32s32sIII3I"               # driver, card, bus_info, version, capabilities, device_caps, reserved
    try:
        fd = os.open(device, os.O_RDONLY | os.O_NONBLOCK)
    except OSError:
        return None, ""
    try:
        buf = bytearray(struct.calcsize(layout))
        fcntl.ioctl(fd, VIDIOC_QUERYCAP, buf, True)
    except OSError:
        return None, ""
    finally:
        os.close(fd)
    _, card, _, _, capabilities, device_caps = struct.unpack(layout, buf)[:6]
    if capabilities & CAP_DEVICE_CAPS:
        capabilities = device_caps
    return bool(capabilities & CAP_VIDEO_CAPTURE), card.split(b"\0", 1)[0].decode(errors="replace").strip()


def _linux_cameras(base: Path = Path("/sys/class/video4linux")) -> list[dict]:
    """Capture devices from V4L2, in index order, with the card name the driver reports."""
    cams: list[dict] = []
    nodes: list[tuple[int, Path]] = []
    try:
        for path in base.glob("video[0-9]*"):
            suffix = path.name[5:]
            if suffix.isdigit():
                nodes.append((int(suffix), path))
    except OSError:
        return cams
    for index, node in sorted(nodes):
        try:
            sysfs_name = (node / "name").read_text().strip()
        except OSError:
            sysfs_name = ""
        capture, card = _v4l2_querycap(f"/dev/{node.name}")
        if capture is False:                # metadata or output-only node: not a camera
            continue
        cams.append({"index": index, "name": card or sysfs_name})
    return cams



_DSHOW_PROBE = r'''
"""Print the DirectShow video input devices as JSON, in the order OpenCV's DSHOW backend numbers them."""
import ctypes
import json
from ctypes import POINTER, byref, c_ubyte, c_ulong, c_ushort, c_void_p, c_wchar_p, WINFUNCTYPE

ole32 = ctypes.windll.ole32
oleaut = ctypes.windll.oleaut32
oleaut.SysFreeString.argtypes = [c_void_p]
oleaut.SysFreeString.restype = None


class GUID(ctypes.Structure):
    _fields_ = [("d1", c_ulong), ("d2", c_ushort), ("d3", c_ushort), ("d4", c_ubyte * 8)]


class VARIANT(ctypes.Structure):
    _fields_ = [("vt", c_ushort), ("r1", c_ushort), ("r2", c_ushort), ("r3", c_ushort),
                ("value", c_void_p), ("extra", c_void_p)]


def guid(text):
    parts = text.strip("{}").split("-")
    g = GUID(int(parts[0], 16), int(parts[1], 16), int(parts[2], 16))
    for i, b in enumerate(bytes.fromhex(parts[3] + parts[4])):
        g.d4[i] = b
    return g


def method(ptr, index, *signature):
    table = ctypes.cast(ptr, POINTER(POINTER(c_void_p)))[0]
    return WINFUNCTYPE(*signature)(table[index])


def release(ptr):
    if ptr and ptr.value:
        method(ptr, 2, c_ulong, c_void_p)(ptr)


def names():
    ole32.CoInitialize(None)
    factory = c_void_p()
    hr = ole32.CoCreateInstance(byref(guid("{62BE5D10-60EB-11D0-BD3B-00A0C911CE86}")), None, 1,
                                byref(guid("{29840822-5B84-11D0-BD3B-00A0C911CE86}")), byref(factory))
    if hr != 0 or not factory.value:
        return []
    enumerator = c_void_p()
    try:
        create = method(factory, 3, ctypes.c_long, c_void_p, POINTER(GUID), POINTER(c_void_p), c_ulong)
        if create(factory, byref(guid("{860BB310-5D01-11D0-BD3B-00A0C911CE86}")), byref(enumerator), 0) != 0:
            return []
        if not enumerator.value:            # S_FALSE: no device of this category
            return []
        out = []
        next_moniker = method(enumerator, 3, ctypes.c_long, c_void_p, c_ulong, POINTER(c_void_p), POINTER(c_ulong))
        while True:
            moniker, fetched = c_void_p(), c_ulong(0)
            if next_moniker(enumerator, 1, byref(moniker), byref(fetched)) != 0 or not fetched.value or not moniker.value:
                break
            bag = c_void_p()
            bind = method(moniker, 9, ctypes.c_long, c_void_p, c_void_p, c_void_p, POINTER(GUID), POINTER(c_void_p))
            if bind(moniker, None, None, byref(guid("{55272A00-42CB-11CE-8135-00AA004BB851}")), byref(bag)) == 0 and bag.value:
                var = VARIANT()
                read = method(bag, 3, ctypes.c_long, c_void_p, c_wchar_p, POINTER(VARIANT), c_void_p)
                if read(bag, c_wchar_p("FriendlyName"), byref(var), None) == 0 and var.vt == 8 and var.value:
                    out.append(ctypes.wstring_at(var.value))
                    oleaut.SysFreeString(c_void_p(var.value))
                release(bag)
            release(moniker)
        return out
    finally:
        release(enumerator)
        release(factory)


print(json.dumps(names()))
'''


def _dshow_camera_names() -> list[str]:
    """DirectShow video input devices, in enumeration order, which is what OpenCV's DSHOW backend indexes.

    Runs in a child process: this is raw COM, and a driver that misbehaves should not take the app with it.
    """
    try:
        run = subprocess.run(
            [sys.executable, "-c", _DSHOW_PROBE], capture_output=True, text=True, timeout=20,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if run.returncode == 0 and run.stdout.strip():
            names = json.loads(run.stdout)
            return [str(n).strip() for n in names if str(n).strip()]
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return []


def _windows_cameras(max_index: int) -> list[dict]:
    """Cameras in DirectShow order, so the names line up with the indexes open_camera() will use."""
    names = _dshow_camera_names()
    if names:
        return [{"index": i, "name": name} for i, name in enumerate(names)]
    return _probe_cameras(max_index, backend=cv2.CAP_DSHOW, miss_limit=2)



def _probe_cameras(max_index: int, backend: int | None = None, miss_limit: int | None = None) -> list[dict]:
    """Cameras found by opening each index once, for systems that report no device list."""
    cams: list[dict] = []
    misses = 0
    for index in range(max_index + 1):
        cap = cv2.VideoCapture(index, backend) if backend is not None else cv2.VideoCapture(index)
        opened = cap.isOpened()
        size = None
        if opened:
            w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            size = f"{w}x{h}" if w and h else None
        cap.release()
        if opened:
            misses = 0
            cams.append({"index": index, "name": "", "size": size})
        else:
            misses += 1
            if miss_limit is not None and misses >= miss_limit:
                break
    return cams


def list_cameras(max_index: int = 10) -> list[dict]:
    """Cameras the app can open, as `[{"index": int, "label": "0: Integrated Camera"}]`.

    Linux reads the device names from sysfs and Windows asks for the device names, so neither opens a
    camera; other platforms open each index briefly with the same backend open_camera() uses.
    """
    if sys.platform.startswith("linux"):
        cams = _linux_cameras()
    elif sys.platform.startswith("win"):
        cams = _windows_cameras(max_index)
    else:
        cams = _probe_cameras(max_index)
    for cam in cams:
        name = cam.get("name") or f"Camera {cam['index']}"
        size = f" ({cam['size']})" if cam.get("size") else ""
        cam["label"] = f"{cam['index']}: {name}{size}"
    return cams


