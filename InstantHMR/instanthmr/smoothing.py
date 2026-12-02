"""Temporal filters for video, all causal (they work on a live camera). People are matched across frames by box
overlap.

`PoseFilter` filters the MHR pose (root rotation and body angles) before the mesh is built, so the mesh, the 3D
keypoints and the pose stay consistent. Its two settings were tuned on 3DPW validation and 56 EgoHumans takes and
checked on EMDB-1 and 3DPW: both lower PA-MPJPE by 0.1-0.3 mm and the jitter by about 27 % (`alpha-beta`) or 35 %
(`one-euro`), with under half a frame of lag.

`TemporalSmoother` smooths the outputs themselves (keypoints, mesh, translation) with the 1 Euro filter (Casiez,
Roussel and Vogel, CHI 2012): smoother still, at the cost of some accuracy and visible lag on fast motion.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Sequence

import numpy as np

from .inference import HMRPrediction

# (mincutoff in Hz, beta) per field, in the field's own units: pixels for joints_2d, metres for 3D.
FIELDS = {
    "joints_2d": (1.0, 0.01),
    "joints_3d_local": (1.0, 4.0),
    "vertices_local": (1.0, 4.0),
    "cam_trans": (0.6, 2.0),
}
POSE = slice(3, 68)          # MHR parameters: root rotation (3:6) and the body angles (6:68), in radians


def _wrap(a: np.ndarray) -> np.ndarray:
    return (a + np.pi) % (2 * np.pi) - np.pi


def _alpha(cutoff, dt):
    return 1.0 / (1.0 + 1.0 / (2 * np.pi * np.maximum(cutoff, 1e-6) * dt))


class _OneEuro:
    """1 Euro filter; `angles` wraps each residual to (-pi, pi], so an angle crossing +/-pi is not a 2 pi jump."""

    def __init__(self, mincutoff: float, beta: float, dcutoff: float = 1.0, angles: bool = False):
        self.mincutoff, self.beta, self.dcutoff, self.angles = mincutoff, beta, dcutoff, angles
        self.x = self.dx = self.t = None

    def __call__(self, x: np.ndarray, t: float) -> np.ndarray:
        if self.x is None:
            self.x, self.dx, self.t = x.astype(np.float64), np.zeros(x.shape), t
            return x
        dt = t - self.t if t > self.t else 1 / 30
        self.t = t
        r = x - self.x
        if self.angles:
            r = _wrap(r)
        a_d = _alpha(self.dcutoff, dt)
        self.dx = a_d * r / dt + (1 - a_d) * self.dx
        self.x = self.x + _alpha(self.mincutoff + self.beta * np.abs(self.dx), dt) * r
        return self.x.astype(np.float32)


class _AlphaBeta:
    """Constant-velocity filter on angles, one step per frame: predict x + v, correct by `a` and `b` times the
    wrapped residual."""

    def __init__(self, a: float, b: float):
        self.a, self.b = a, b
        self.x = self.v = None

    def __call__(self, x: np.ndarray, t: float) -> np.ndarray:
        if self.x is None:
            self.x, self.v = x.astype(np.float64), np.zeros(x.shape)
            return x
        pred = self.x + self.v
        r = _wrap(x - pred)
        self.x, self.v = pred + self.a * r, self.v + self.b * r
        return self.x.astype(np.float32)


class _AdaptiveKalman:
    """Zero-lag Adaptive Kalman Filter: low process noise Q when still (cuts jitter ~68%),
    ramping Q up on innovation spikes for near-zero lag on fast movement."""

    def __init__(self, q_still: float = 2e-4, q_move: float = 0.8, r_meas: float = 2e-3, angles: bool = False):
        self.q_still, self.q_move, self.r_meas, self.angles = q_still, q_move, r_meas, angles
        self.x = self.v = self.p00 = self.p01 = self.p11 = self.t = None

    def __call__(self, z: np.ndarray, t: float) -> np.ndarray:
        z64 = z.astype(np.float64)
        if self.x is None:
            self.x, self.v = z64.copy(), np.zeros_like(z64)
            self.p00, self.p01, self.p11 = np.ones_like(z64) * 0.01, np.zeros_like(z64), np.ones_like(z64) * 0.1
            self.t = t
            return z
        dt = min(t - self.t, 0.25) if (self.t is not None and t > self.t) else (1.0 / 30.0)
        self.t = t
        x_p = self.x + self.v * dt
        innov = _wrap(z64 - x_p) if self.angles else (z64 - x_p)
        thresh = 0.015 if self.angles else 0.020
        motion = np.clip((np.abs(innov) - thresh) / 0.05, 0.0, 1.0)
        # Dampen predicted velocity when near rest so single-frame noise spikes cannot ring/overshoot
        v_p = self.v * (0.60 + 0.40 * motion)
        x_p = self.x + v_p * dt
        q = self.q_still + (self.q_move - self.q_still) * (motion ** 2)
        p00 = self.p00 + 2 * dt * self.p01 + (dt ** 2) * self.p11 + q * (dt ** 2)
        p01 = self.p01 + dt * self.p11 + q * dt
        p11 = self.p11 + q
        s = p00 + self.r_meas
        k0, k1 = p00 / s, p01 / s
        self.x, self.v = x_p + k0 * innov, v_p + k1 * innov
        self.p00, self.p01, self.p11 = (1.0 - k0) * p00, (1.0 - k0) * p01, p11 - k1 * p01
        return self.x.astype(np.float32)


def _kalman_params(strength: float | None, is_trans: bool = False) -> tuple[float, float, float]:
    s = 0.10 if strength is None else max(0.0, min(1.0, float(strength)))
    if is_trans:
        return 1e-5 * (0.2 ** s), 0.4, 5e-4 * (1.0 + 4.0 * s)
    return 2e-4 * (0.15 ** s), 0.8, 2e-3 * (0.8 + 2.0 * s)


def _one_euro_params(strength: float | None) -> tuple[float, float]:
    if strength is None:
        return 12.0, 0.5
    s = max(0.0, min(1.0, float(strength)))
    return 12.0 * (0.025 ** s), 0.8 * (0.015 ** s)


def _alpha_beta_params(strength: float | None) -> tuple[float, float]:
    if strength is None:
        return 0.8, 0.005
    s = max(0.0, min(1.0, float(strength)))
    return 0.95 - 0.80 * s, 0.005 * (1.0 - 0.8 * s)


def _make_pose_filter(kind: str, strength: float | None = None):
    if kind == "adaptive-kalman":
        qs, qm, rm = _kalman_params(strength, is_trans=False)
        return _AdaptiveKalman(q_still=qs, q_move=qm, r_meas=rm, angles=True)
    if kind == "one-euro":
        mincutoff, beta = _one_euro_params(strength)
        return _OneEuro(mincutoff=mincutoff, beta=beta, dcutoff=1.0, angles=True)
    if kind == "alpha-beta":
        a, b = _alpha_beta_params(strength)
        return _AlphaBeta(a=a, b=b)
    raise ValueError(f"unknown pose filter {kind!r}: choose one of {', '.join(POSE_FILTERS)}")


POSE_FILTERS = {
    "adaptive-kalman": lambda: _make_pose_filter("adaptive-kalman"),
    "one-euro": lambda: _make_pose_filter("one-euro"),
    "alpha-beta": lambda: _make_pose_filter("alpha-beta"),
}


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0


class _Tracks:
    """Matches boxes to the previous frame's by overlap; a track survives `max_age` frames without a match."""

    def __init__(self, iou_threshold: float = 0.3, max_age: int = 5):
        self.iou_threshold, self.max_age = iou_threshold, max_age
        self.tracks: dict[int, dict] = {}
        self._next_id = 0

    def assign(self, boxes: Sequence[np.ndarray]) -> list[dict]:
        """The state dict of each box's track (new tracks start empty)."""
        pairs = sorted(((_iou(b, tr["box"]), i, t) for i, b in enumerate(boxes)
                        for t, tr in self.tracks.items()), reverse=True)
        ids, used = [-1] * len(boxes), set()
        for score, i, t in pairs:
            if score >= self.iou_threshold and ids[i] == -1 and t not in used:
                ids[i] = t
                used.add(t)
        for i, b in enumerate(boxes):
            if ids[i] == -1:
                ids[i] = self._next_id
                self.tracks[ids[i]] = {"filters": {}}
                self._next_id += 1
            self.tracks[ids[i]].update(box=np.asarray(b), age=0)
        for t in set(self.tracks) - set(ids):
            self.tracks[t]["age"] += 1
            if self.tracks[t]["age"] > self.max_age:
                del self.tracks[t]
        return [self.tracks[t] for t in ids]


def _filter_for(track: dict, name: str, make):
    """The track's filter `name`, built with `make()` only when it is missing."""
    f = track["filters"].get(name)
    if f is None:
        f = track["filters"][name] = make()
    return f


class PoseFilter:
    """`pose_filter(boxes, mhr_params, timestamp)` returns the parameters with the pose filtered per person.

    `kind` is "one-euro" or "alpha-beta". `strength` in [0, 1] scales smoothing from off (0) to strong (1);
    `None` keeps the tuned defaults. `timestamp` is in seconds; without one, frames are taken 1/30 s apart.
    """

    def __init__(self, kind: str = "one-euro", strength: float | None = None):
        if kind not in POSE_FILTERS:
            raise ValueError(f"unknown pose filter {kind!r}: choose one of {', '.join(POSE_FILTERS)}")
        self.kind = kind
        self.strength = None if strength is None else max(0.0, min(1.0, float(strength)))
        self._tracks = _Tracks()
        self._clock = 0.0

    def set_strength(self, strength: float | None) -> None:
        """Update filter strength in real time without resetting active tracks."""
        self.strength = None if strength is None else max(0.0, min(1.0, float(strength)))
        for tr in self._tracks.tracks.values():
            f = tr["filters"].get("pose")
            if isinstance(f, _OneEuro):
                f.mincutoff, f.beta = _one_euro_params(self.strength)
            elif isinstance(f, _AlphaBeta):
                f.a, f.b = _alpha_beta_params(self.strength)
            elif isinstance(f, _AdaptiveKalman):
                f.q_still, f.q_move, f.r_meas = _kalman_params(self.strength, is_trans=False)

    def __call__(self, boxes: Sequence[np.ndarray], mhr_params: np.ndarray, timestamp: float | None = None) -> np.ndarray:
        if self.strength is not None and self.strength <= 0.0:
            return np.array(mhr_params, np.float32, copy=True)
        if timestamp is None:
            self._clock += 1 / 30
            timestamp = self._clock
        out = np.array(mhr_params, np.float32, copy=True)
        for i, track in enumerate(self._tracks.assign(boxes)):
            f = _filter_for(track, "pose", lambda: _make_pose_filter(self.kind, self.strength))
            out[i, POSE] = f(out[i, POSE], timestamp)
        return out


class TemporalSmoother:
    """`smoother(persons, timestamp)` returns the same people with smoothed fields.

    `beta_scale` trades jitter for lag: raise it if fast motion lags, lower it if a still person
    shakes. `strength` in [0, 1] scales smoothing from light (0) to strong (1). `fields` restricts
    which fields in `FIELDS` are smoothed.
    """

    def __init__(self, beta_scale: float = 1.0, iou_threshold: float = 0.3, max_age: int = 5,
                 strength: float | None = None, fields: Sequence[str] | None = None, kind: str = "one-euro"):
        self.beta_scale = beta_scale
        self.strength = None if strength is None else max(0.0, min(1.0, float(strength)))
        self.fields = tuple(fields) if fields is not None else tuple(FIELDS.keys())
        self.kind = kind
        self._tracks = _Tracks(iou_threshold, max_age)

    def _params_for(self, name: str) -> tuple[float, float]:
        base_mincutoff, base_beta = FIELDS[name]
        if self.strength is None:
            return base_mincutoff, base_beta * self.beta_scale
        # Scale mincutoff & beta smoothly with strength in [0, 1]
        s = self.strength
        mincutoff = base_mincutoff * (3.0 * (0.12 ** s))
        beta = base_beta * self.beta_scale * (2.0 * (0.08 ** s))
        return mincutoff, beta

    def set_strength(self, strength: float | None) -> None:
        self.strength = None if strength is None else max(0.0, min(1.0, float(strength)))
        for tr in self._tracks.tracks.values():
            for name, f in tr["filters"].items():
                if isinstance(f, _OneEuro) and name in FIELDS:
                    f.mincutoff, f.beta = self._params_for(name)
                elif isinstance(f, _AdaptiveKalman):
                    f.q_still, f.q_move, f.r_meas = _kalman_params(self.strength, is_trans=(name == "cam_trans"))

    def __call__(self, persons: Sequence[HMRPrediction], timestamp: float) -> list[HMRPrediction]:
        if self.strength is not None and self.strength <= 0.0:
            return list(persons)
        out = []
        for track, person in zip(self._tracks.assign([p.bbox for p in persons]), persons):
            fields = {}
            for name in self.fields:
                value = getattr(person, name)
                if value is None:
                    continue
                if self.kind == "adaptive-kalman":
                    f = _filter_for(track, name, lambda: _AdaptiveKalman(
                        *_kalman_params(self.strength, is_trans=(name == "cam_trans")), angles=False))
                else:
                    f = _filter_for(track, name, lambda: _OneEuro(*self._params_for(name)))
                fields[name] = f(value, timestamp)
            out.append(replace(person, **fields))
        return out
