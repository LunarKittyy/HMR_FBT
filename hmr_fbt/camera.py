"""Webcam capture helpers."""
from __future__ import annotations

import sys
import threading
import time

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


def open_camera(index: int):
    if sys.platform.startswith("win"):
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    elif sys.platform.startswith("linux"):
        backends = [cv2.CAP_V4L2, cv2.CAP_ANY]
    else:
        backends = [cv2.CAP_ANY]
    for backend in backends:
        cap = cv2.VideoCapture(index, backend) if backend != cv2.CAP_ANY else cv2.VideoCapture(index)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FPS, 60)
            return cap
        cap.release()
    return cv2.VideoCapture(index)
