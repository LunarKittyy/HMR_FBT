"""Smooths only how far the body is from the camera, the noisiest part of the model's output."""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

# Torso and limb joints the 2D keypoints locate well; face and hand keypoints are noisier and are left out.
_FIT_JOINTS = ("left_shoulder", "right_shoulder", "left_hip", "right_hip", "left_knee", "right_knee",
               "left_ankle", "right_ankle", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "neck")
_MIN_DEPTH_M = 0.3
_MAX_DEPTH_M = 20.0
_MAX_ERROR_PX = 25.0  # a worse fit means the 2D joints and the skeleton disagree; keep the model's own position


def fit_camera_translation(joints_3d_local: np.ndarray, joints_2d: np.ndarray, focal_length: float,
                           image_shape: tuple[int, int]) -> tuple[np.ndarray | None, float]:
    """Solve where the camera sits relative to the body (OpenCV axes, metres) from the 2D joints.

    The pose model's own camera position is not metric: it exaggerates motion toward and away from the
    camera. The skeleton it builds has a real size, so the position that makes it project onto the 2D
    joints is a real distance: depth = focal length x body size / size in pixels. The result is right
    only when the focal length is right; a focal length twice too large doubles the distance.

    Each joint gives two linear equations in the translation, solved by least squares with Huber
    weights so a few misplaced keypoints do not pull the answer. Returns (translation, median error in
    pixels), or (None, inf) when the joints cannot be fitted.
    """
    from .osc import JOINT_IDX

    f = float(focal_length)
    if not (f > 1.0) or joints_3d_local is None or joints_2d is None:
        return None, math.inf
    try:
        local = np.asarray(joints_3d_local, np.float64)[[JOINT_IDX[name] for name in _FIT_JOINTS]]
        pixels = np.asarray(joints_2d, np.float64)[[JOINT_IDX[name] for name in _FIT_JOINTS]]
    except (KeyError, IndexError, TypeError):
        return None, math.inf
    if local.shape != (len(_FIT_JOINTS), 3) or pixels.shape != (len(_FIT_JOINTS), 2):
        return None, math.inf
    if not (np.all(np.isfinite(local)) and np.all(np.isfinite(pixels))):
        return None, math.inf

    h, w = image_shape[:2]
    rays = pixels - np.array([w / 2.0, h / 2.0])  # offsets from the principal point, in pixels
    x, y, z = local[:, 0], local[:, 1], local[:, 2]
    # f * (x + tx) = ray_x * (z + tz), and the same for y: linear in the translation.
    matrix = np.zeros((2 * len(z), 3))
    rhs = np.zeros(2 * len(z))
    matrix[0::2, 0], matrix[0::2, 2], matrix[1::2, 1], matrix[1::2, 2] = f, -rays[:, 0], f, -rays[:, 1]
    rhs[0::2], rhs[1::2] = rays[:, 0] * z - f * x, rays[:, 1] * z - f * y

    weights = np.ones(len(z))
    translation = np.zeros(3)
    error = math.inf
    for _ in range(6):
        # Scale each joint's two rows to pixel units at its current depth, with its Huber weight.
        scale = np.sqrt(weights) / (z + translation[2])
        rows = np.repeat(scale, 2)
        try:
            translation = np.linalg.lstsq(matrix * rows[:, None], rhs * rows, rcond=None)[0]
        except np.linalg.LinAlgError:
            return None, math.inf
        depth = z + translation[2]
        if np.any(depth <= 0.05):
            return None, math.inf
        projected = np.stack([f * (x + translation[0]) / depth, f * (y + translation[1]) / depth], axis=1)
        residual = np.linalg.norm(projected - rays, axis=1)
        weights = np.where(residual <= 4.0, 1.0, 4.0 / np.maximum(residual, 1e-6))
        error = float(np.median(residual))

    depth = float(np.median(z + translation[2]))
    if not np.all(np.isfinite(translation)) or not (_MIN_DEPTH_M <= depth <= _MAX_DEPTH_M) or error > _MAX_ERROR_PX:
        return None, math.inf
    return translation.astype(np.float32), error


def measure_distance(person, focal_length: float | None = None):
    """Return `person` placed at the distance the 2D joints imply, or unchanged when they do not fit.

    Uses the focal length the pose model was given. Applies to OSC and SteamVR alike, and before the
    temporal smoothing, so the smoothed positions are the measured ones.
    """
    if not hasattr(person, "joints_2d") or person.joints_2d is None:
        return person
    focal = person.focal_length if focal_length is None else focal_length
    translation, _ = fit_camera_translation(person.joints_3d_local, person.joints_2d, focal, person.image_shape)
    return person if translation is None else replace(person, cam_trans=translation)


def distance_report(person, focal_setting) -> str:
    """One line for the depth log: the measured distance and the focal length it rests on."""
    distance = float(np.linalg.norm(np.asarray(person.cam_trans, np.float64)))
    focal = float(person.focal_length)
    note = "" if focal_setting else "  (focal length assumed from the frame size; set Focal length for a true distance)"
    return f"Depth check: body {distance:.2f} m from the camera, focal {focal:.0f} px{note}"


class DepthSmoother:
    """One-euro filter on the camera-to-body distance; the body's direction from the camera is kept as is."""

    def __init__(self, mincutoff: float = 0.4, beta: float = 1.5, dcutoff: float = 1.0):
        self.mincutoff, self.beta, self.dcutoff = mincutoff, beta, dcutoff    # Hz, 1/m, Hz
        self.reset()

    def reset(self) -> None:
        self._d = self._dd = self._t = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, person, t: float):
        trans = np.asarray(person.cam_trans, np.float64)
        d = float(np.linalg.norm(trans))
        if d < 1e-3:
            return person
        if self._d is None or self._t is None or t <= self._t or t - self._t > 0.5:    # first frame or a long gap
            self._d, self._dd, self._t = d, 0.0, t
            return person
        dt = t - self._t
        self._t = t
        dd = (d - self._d) / dt
        self._dd += (dd - self._dd) * self._alpha(self.dcutoff, dt)
        self._d += (d - self._d) * self._alpha(self.mincutoff + self.beta * abs(self._dd), dt)
        return replace(person, cam_trans=(trans * (self._d / d)).astype(np.float32))
