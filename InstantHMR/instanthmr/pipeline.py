"""Person detection followed by InstantHMR, with per-stage timings."""
from __future__ import annotations

import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .detector import PersonDetector
from .inference import DETECTOR_TO_GT_BOX, HMRPrediction, InstantHMR
from .models import DEFAULT_FIT, DEFAULT_MODEL, resolve_model
from .smoothing import PoseFilter, _iou

BODY_KEYPOINTS = list(range(21)) + [41, 62] + list(range(63, 70))


@dataclass
class FrameResult:
    persons: list[HMRPrediction]
    detector_ms: float
    hmr_ms: float


def _stabilize_boxes(prev_boxes: np.ndarray, next_boxes: np.ndarray) -> np.ndarray:
    """Deadband + damped EMA on (cx, cy, w, h) so skeleton-following crops stay sub-pixel steady."""
    p_cx = 0.5 * (prev_boxes[:, 0] + prev_boxes[:, 2])
    p_cy = 0.5 * (prev_boxes[:, 1] + prev_boxes[:, 3])
    p_w = prev_boxes[:, 2] - prev_boxes[:, 0]
    p_h = prev_boxes[:, 3] - prev_boxes[:, 1]

    n_cx = 0.5 * (next_boxes[:, 0] + next_boxes[:, 2])
    n_cy = 0.5 * (next_boxes[:, 1] + next_boxes[:, 3])
    n_w = next_boxes[:, 2] - next_boxes[:, 0]
    n_h = next_boxes[:, 3] - next_boxes[:, 1]

    dc = np.hypot(n_cx - p_cx, n_cy - p_cy)
    ds = np.maximum(np.abs(n_w - p_w), np.abs(n_h - p_h))
    ac = np.clip((dc - 1.5) / 12.0, 0.0, 0.40)
    as_ = np.clip((ds - 2.0) / 20.0, 0.0, 0.25)

    cx = p_cx + ac * (n_cx - p_cx)
    cy = p_cy + ac * (n_cy - p_cy)
    bw = p_w + as_ * (n_w - p_w)
    bh = p_h + as_ * (n_h - p_h)
    return np.stack([cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh], axis=1).astype(np.float32)


def keypoint_box(joints_2d: np.ndarray, w: int, h: int, pad: float = 0.15) -> np.ndarray:
    """A detector-like box from a person's 2D keypoints: their extent padded by `pad` of its size per side (the
    ground-truth box convention: on 3DPW the box's long side is 1.30x the keypoints' extent), shrunk to a
    detector's tighter framing, clipped to the frame."""
    k = joints_2d[BODY_KEYPOINTS]
    c, half = (k.min(0) + k.max(0)) / 2, (k.max(0) - k.min(0)) * (0.5 + pad) / DETECTOR_TO_GT_BOX
    return np.array([max(0.0, c[0] - half[0]), max(0.0, c[1] - half[1]),
                     min(float(w), c[0] + half[0]), min(float(h), c[1] + half[1])], np.float32)


class PosePipeline:
    """RF-DETR, then InstantHMR on every detected person.

    `model` is a released model name (nano, tiny, small, medium, medium-commercial) or an .onnx path; `fit` picks
    the network + kinematic-fit graph on 1 or 2 crops per person (0: the network alone). `detector_stride` > 1
    runs the detector every N frames; in between, each person's box follows its 2D keypoints of the previous
    frame. `pose_filter` ("one-euro" or "alpha-beta") filters each person's pose across frames.
    """

    def __init__(self, model: str | Path = DEFAULT_MODEL, fit: int = DEFAULT_FIT, device: str = "cuda",
                 detector: str = "medium", det_confidence: float = 0.5, max_persons: int = 4,
                 detector_stride: int = 1, focal: float | None = None, pose_filter: str | None = None,
                 pose_filter_strength: float | None = None, async_detector: bool = False,
                 hmr: InstantHMR | None = None, detector_model: PersonDetector | None = None,
                 device_id: int = 0):
        pf = PoseFilter(pose_filter, strength=pose_filter_strength) if pose_filter else None
        if hmr is not None:
            self.hmr = hmr
            self.hmr.focal = focal
            self.hmr.pose_filter = pf
        else:
            self.hmr = InstantHMR(resolve_model(model, fit), device=device, focal=focal, max_batch=max_persons,
                                  pose_filter=pf, device_id=device_id)
            self.hmr.warmup(max_persons)

        if detector_model is not None:
            self.detector = detector_model
            self.detector.confidence = det_confidence
            self.detector.max_persons = max_persons
        else:
            self.detector = PersonDetector(detector, det_confidence, max_persons,
                                           device_id if device in ("cuda", "tensorrt") else 0)
            self.detector(np.zeros((288, 288, 3), np.uint8))

        self.detector_stride = max(0, detector_stride)
        self.async_detector = async_detector
        self._frame = 0
        self._boxes = np.zeros((0, 4), np.float32)
        self._scores = np.zeros(0, np.float32)
        self._miss_counts: list[int] = []
        self._det_executor = ThreadPoolExecutor(max_workers=1) if async_detector else None
        self._det_future: Future | None = None
        self._last_det_ms = 0.0

    def close(self) -> None:
        if self._det_executor is not None:
            self._det_executor.shutdown(wait=False, cancel_futures=True)
            self._det_executor = None

    def _run_detector_timed(self, image_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        t0 = time.perf_counter()
        with self.detector.lock:
            boxes, scores = self.detector(image_rgb)
        return boxes, scores, (time.perf_counter() - t0) * 1000.0

    def _merge_detector_boxes(self, det_boxes: np.ndarray, det_scores: np.ndarray) -> None:
        """Smoothly reconcile detector boxes with tracked boxes to avoid crop jumps or flicker."""
        if len(self._boxes) == 0:
            self._boxes = det_boxes
            self._scores = det_scores
            self._miss_counts = [0] * len(det_boxes)
            return

        if len(det_boxes) == 0:
            kept_b, kept_s, kept_m = [], [], []
            for b, s, m in zip(self._boxes, self._scores, self._miss_counts):
                if m + 1 < 2:
                    kept_b.append(b)
                    kept_s.append(s)
                    kept_m.append(m + 1)
            self._boxes = np.array(kept_b, np.float32).reshape(-1, 4)
            self._scores = np.array(kept_s, np.float32)
            self._miss_counts = kept_m
            return

        pairs = sorted(((_iou(db, tb), di, ti) for di, db in enumerate(det_boxes)
                        for ti, tb in enumerate(self._boxes)), reverse=True)
        matched_det, matched_trk = {}, set()
        for score, di, ti in pairs:
            if score >= 0.3 and di not in matched_det and ti not in matched_trk:
                matched_det[di] = ti
                matched_trk.add(ti)

        new_boxes, new_scores, new_misses = [], [], []
        for ti, (tb, ts) in enumerate(zip(self._boxes, self._scores)):
            if ti in matched_trk:
                di = next(d for d, t in matched_det.items() if t == ti)
                iou = _iou(det_boxes[di], tb)
                # Only nudge the box if it drifted meaningfully; otherwise keep tracked box steady
                new_boxes.append(tb if iou >= 0.65 else (0.85 * tb + 0.15 * det_boxes[di]))
                new_scores.append(det_scores[di])
                new_misses.append(0)
            elif self._miss_counts[ti] + 1 < 2:
                new_boxes.append(tb)
                new_scores.append(ts)
                new_misses.append(self._miss_counts[ti] + 1)

        for di, (db, ds) in enumerate(zip(det_boxes, det_scores)):
            if di not in matched_det and len(new_boxes) < self.detector.max_persons:
                new_boxes.append(db)
                new_scores.append(ds)
                new_misses.append(0)

        self._boxes = np.array(new_boxes, np.float32).reshape(-1, 4)
        self._scores = np.array(new_scores, np.float32)
        self._miss_counts = new_misses

    def __call__(self, image_rgb: np.ndarray, timestamp: float | None = None) -> FrameResult:
        det_ms = 0.0
        if not self.async_detector:
            t0 = time.perf_counter()
            stride = max(1, self.detector_stride)
            if self._frame % stride == 0 or len(self._boxes) == 0:
                with self.detector.lock:
                    self._boxes, self._scores = self.detector(image_rgb)
            det_ms = (time.perf_counter() - t0) * 1000
        else:
            if self._det_future is not None and self._det_future.done():
                try:
                    det_boxes, det_scores, det_ms = self._det_future.result()
                    self._last_det_ms = det_ms
                    self._merge_detector_boxes(det_boxes, det_scores)
                except Exception:
                    pass
                self._det_future = None

            if self._frame == 0:
                det_boxes, det_scores, det_ms = self._run_detector_timed(image_rgb)
                self._last_det_ms = det_ms
                self._boxes, self._scores = det_boxes, det_scores
                self._miss_counts = [0] * len(det_boxes)
            elif self._det_future is None and self._det_executor is not None:
                need_det = (len(self._boxes) == 0) or (
                    self.detector_stride > 0 and self._frame % self.detector_stride == 0
                )
                if need_det:
                    self._det_future = self._det_executor.submit(self._run_detector_timed, image_rgb.copy())
            det_ms = self._last_det_ms

        t1 = time.perf_counter()
        persons = self.hmr.predict(image_rgb, self._boxes, self._scores, timestamp=timestamp)
        t2 = time.perf_counter()
        h, w = image_rgb.shape[:2]
        kpt_boxes = np.array([keypoint_box(p.joints_2d, w, h) for p in persons], np.float32).reshape(-1, 4)
        if len(kpt_boxes) == len(self._boxes) and len(kpt_boxes) > 0:
            self._boxes = _stabilize_boxes(self._boxes, kpt_boxes)
        else:
            self._boxes = kpt_boxes
        self._frame += 1
        return FrameResult(persons, det_ms, (t2 - t1) * 1000)
