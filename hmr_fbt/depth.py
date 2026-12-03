"""Smooths only how far the body is from the camera, the noisiest part of the model's output."""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np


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
