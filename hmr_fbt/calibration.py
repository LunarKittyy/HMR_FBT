"""T-pose detection and calibration from InstantHMR joints."""
from __future__ import annotations

import math

import numpy as np
from instanthmr.skeleton import NUM_JOINTS

from .osc import JOINT_IDX, rot_pitch_roll


def detect_tpose(
    joints_3d_cam: np.ndarray,
    prev_joints: np.ndarray | None = None,
    max_motion_m: float = 0.04,
) -> tuple[bool, str]:
    """Check if a 3D skeleton (70, 3) in OpenCV camera coords is holding a steady upright T-pose."""
    j = np.asarray(joints_3d_cam, np.float32)
    if j.shape[0] < NUM_JOINTS:
        return False, "Incomplete skeleton"

    l_sh = j[JOINT_IDX["left_shoulder"]]
    r_sh = j[JOINT_IDX["right_shoulder"]]
    l_el = j[JOINT_IDX["left_elbow"]]
    r_el = j[JOINT_IDX["right_elbow"]]
    l_wr = j[JOINT_IDX["left_wrist"]]
    r_wr = j[JOINT_IDX["right_wrist"]]
    l_hip = j[JOINT_IDX["left_hip"]]
    r_hip = j[JOINT_IDX["right_hip"]]
    l_ank = j[JOINT_IDX["left_ankle"]]
    r_ank = j[JOINT_IDX["right_ankle"]]

    sh_mid = 0.5 * (l_sh + r_sh)
    hip_mid = 0.5 * (l_hip + r_hip)
    ank_mid = 0.5 * (l_ank + r_ank)

    torso_vec = hip_mid - sh_mid
    torso_len = float(np.linalg.norm(torso_vec))
    if torso_len < 0.28 or torso_vec[1] / torso_len < 0.82:
        return False, "Stand upright facing camera"

    leg_vec = ank_mid - hip_mid
    leg_len = float(np.linalg.norm(leg_vec))
    if leg_len < 0.40 or (leg_vec[1] / leg_len) < 0.80:
        return False, "Stand with legs straight"

    l_arm = l_wr - l_sh
    r_arm = r_wr - r_sh
    l_arm_len = float(np.linalg.norm(l_arm))
    r_arm_len = float(np.linalg.norm(r_arm))
    if l_arm_len < 0.32 or r_arm_len < 0.32:
        return False, "Extend both arms out"

    l_dir = l_arm / l_arm_len
    r_dir = r_arm / r_arm_len
    if abs(float(l_dir[1])) > 0.38 or abs(float(r_dir[1])) > 0.38:
        return False, "Raise arms horizontal (T-pose)"
    if float(np.dot(l_dir, r_dir)) > -0.70:
        return False, "Spread arms straight out (T-pose)"

    l_upper, l_fore = l_el - l_sh, l_wr - l_el
    r_upper, r_fore = r_el - r_sh, r_wr - r_el
    lu_n, lf_n = float(np.linalg.norm(l_upper)), float(np.linalg.norm(l_fore))
    ru_n, rf_n = float(np.linalg.norm(r_upper)), float(np.linalg.norm(r_fore))
    if min(lu_n, lf_n, ru_n, rf_n) < 0.12:
        return False, "Extend arms fully"
    if float(np.dot(l_upper / lu_n, l_fore / lf_n)) < 0.65 or float(np.dot(r_upper / ru_n, r_fore / rf_n)) < 0.65:
        return False, "Straighten elbows"

    if prev_joints is not None:
        prev = np.asarray(prev_joints, np.float32)
        core = [JOINT_IDX[n] for n in ("left_shoulder", "right_shoulder", "left_wrist", "right_wrist", "left_hip", "right_hip", "left_ankle", "right_ankle")]
        if float(np.mean(np.linalg.norm(j[core] - prev[core], axis=-1))) > max_motion_m:
            return False, "Hold still in T-pose..."

    return True, "T-pose detected"


def calibrate_from_joints(joints_seq: list[np.ndarray], real_height_m: float | None = None) -> tuple[float, float, float, float | None]:
    """Estimate (pitch_deg, roll_deg, depth_offset, scale) from standing/T-pose joints_3d_cam frames."""
    j = np.median(np.stack([np.asarray(x, np.float32) for x in joints_seq], axis=0), axis=0)
    u = -j  # Unity coords before pitch/roll

    hip_r = u[JOINT_IDX["right_hip"]] - u[JOINT_IDX["left_hip"]]
    sh_r = u[JOINT_IDX["right_shoulder"]] - u[JOINT_IDX["left_shoulder"]]
    horiz = 0.5 * (hip_r + sh_r)
    roll_deg = -math.degrees(math.atan(float(horiz[1]) / float(horiz[0]))) if abs(float(horiz[0])) > 1e-6 else 0.0

    # Apply roll first, then measure forward/back pitch of the body axis (ankles -> shoulders)
    r_mat = rot_pitch_roll(0.0, roll_deg)
    u_r = u @ r_mat.T
    ankles = 0.5 * (u_r[JOINT_IDX["left_ankle"]] + u_r[JOINT_IDX["right_ankle"]])
    shoulders = 0.5 * (u_r[JOINT_IDX["left_shoulder"]] + u_r[JOINT_IDX["right_shoulder"]])
    up_vec = shoulders - ankles
    pitch_deg = math.degrees(math.atan2(-float(up_vec[2]), float(up_vec[1])))

    rot = rot_pitch_roll(pitch_deg, roll_deg)
    u_rot = u @ rot.T
    scale = None
    if real_height_m is not None and real_height_m > 0.5:
        ears_y = 0.5 * float(u_rot[JOINT_IDX["left_ear"], 1] + u_rot[JOINT_IDX["right_ear"], 1])
        ankles_y = 0.5 * float(u_rot[JOINT_IDX["left_ankle"], 1] + u_rot[JOINT_IDX["right_ankle"], 1])
        # Ears->ankles + ~0.18m (top of head + sole) approximates standing stature
        est_h = max(0.5, (ears_y - ankles_y) + 0.18)
        scale = max(0.5, min(1.5, round(float(real_height_m) / est_h, 2)))

    s_val = scale if scale is not None else 1.0
    head = 0.5 * (u_rot[JOINT_IDX["left_ear"]] + u_rot[JOINT_IDX["right_ear"]]) * s_val
    depth_offset = -float(head[2])

    return (
        max(-45.0, min(45.0, round(pitch_deg, 1))),
        max(-45.0, min(45.0, round(roll_deg, 1))),
        max(-2.0, min(2.0, round(depth_offset, 2))),
        scale,
    )


def calibrate_touch_toes(joints_seq: list[np.ndarray], pitch_deg: float = 0.0, roll_deg: float = 0.0) -> float:
    """Estimate leg_scale from frames where hands touch feet/toes; the knees may bend, only the contact matters."""
    j = np.median(np.stack([np.asarray(x, np.float32) for x in joints_seq], axis=0), axis=0)
    rot = rot_pitch_roll(pitch_deg, roll_deg)
    u = -j @ rot.T
    pelvis = 0.5 * (u[JOINT_IDX["left_hip"]] + u[JOINT_IDX["right_hip"]])
    l_hand = u[JOINT_IDX["left_wrist"]]
    r_hand = u[JOINT_IDX["right_wrist"]]
    l_foot = 0.5 * (u[JOINT_IDX["left_ankle"]] + u[JOINT_IDX["left_big_toe_tip"]])
    r_foot = 0.5 * (u[JOINT_IDX["right_ankle"]] + u[JOINT_IDX["right_big_toe_tip"]])
    d_hand = 0.5 * (float(np.linalg.norm(l_hand - pelvis)) + float(np.linalg.norm(r_hand - pelvis)))
    d_foot = 0.5 * (float(np.linalg.norm(l_foot - pelvis)) + float(np.linalg.norm(r_foot - pelvis)))
    if d_foot < 0.1:
        return 1.0
    return max(0.7, min(1.4, round(d_hand / d_foot, 2)))



def detect_touch_toes(
    joints_3d_cam: np.ndarray,
    prev_joints: np.ndarray | None = None,
    max_motion_m: float = 0.04,
) -> tuple[bool, str]:
    """Check if a 3D skeleton (70, 3) in OpenCV camera coords holds both wrists below the knees, steady."""
    j = np.asarray(joints_3d_cam, np.float32)
    if j.shape[0] < NUM_JOINTS:
        return False, "Incomplete skeleton"
    knees_y = 0.5 * float(j[JOINT_IDX["left_knee"], 1] + j[JOINT_IDX["right_knee"], 1])
    # OpenCV +Y points down, so a larger y is lower
    if min(float(j[JOINT_IDX["left_wrist"], 1]), float(j[JOINT_IDX["right_wrist"], 1])) < knees_y:
        return False, "Bend down and touch your feet with both hands"
    if prev_joints is not None:
        prev = np.asarray(prev_joints, np.float32)
        core = [JOINT_IDX[n] for n in ("left_wrist", "right_wrist", "left_hip", "right_hip", "left_ankle", "right_ankle")]
        if float(np.mean(np.linalg.norm(j[core] - prev[core], axis=-1))) > max_motion_m:
            return False, "Hold still with your hands on your feet..."
    return True, "Hands on feet detected"


_STEADY_JOINTS = [JOINT_IDX[n] for n in (
    "left_shoulder", "right_shoulder", "left_hip", "right_hip", "left_knee", "right_knee",
    "left_ankle", "right_ankle", "left_wrist", "right_wrist",
)]


class CalibrationCapture:
    """Waits for a pose held steady for hold_s, then captures capture_s of frames.

    Model jitter is tolerated: movement is measured on a smoothed pose, and a lost pose or movement past max_drift_m
    restarts the hold only once it lasts longer than grace_s.
    """

    def __init__(self, detect, label: str, hold_s: float = 1.0, capture_s: float = 1.0,
                 max_drift_m: float = 0.08, grace_s: float = 0.4, smoothing: float = 0.25):
        self.detect, self.label = detect, label
        self.hold_s, self.capture_s, self.max_drift_m, self.grace_s, self.smoothing = hold_s, capture_s, max_drift_m, grace_s, smoothing
        self._smooth: np.ndarray | None = None
        self._anchor: np.ndarray | None = None
        self._since = 0.0
        self._bad_since: float | None = None
        self.frames: list[np.ndarray] = []

    def _restart(self, t: float, reason: str) -> None:
        if self._anchor is not None:
            print(f"Calibration hold restarted: {reason}", flush=True)
        self._anchor, self.frames, self._bad_since = None, [], None
        self._since = t

    def update(self, joints_3d_cam: np.ndarray, t: float) -> tuple[str, str]:
        """Feed one frame at time t (seconds). Returns (state, message); state is waiting, holding, capturing or done."""
        j = np.asarray(joints_3d_cam, np.float32)
        self._smooth = j.copy() if self._smooth is None else self._smooth + (j - self._smooth) * self.smoothing
        ok, hint = self.detect(j)
        drift = 0.0
        if self._anchor is not None:
            drift = float(np.mean(np.linalg.norm(self._smooth[_STEADY_JOINTS] - self._anchor[_STEADY_JOINTS], axis=-1)))
        bad = (not ok) or drift > self.max_drift_m
        if bad:
            if self._bad_since is None:
                self._bad_since = t
            if self._anchor is None or t - self._bad_since > self.grace_s:
                if self._anchor is not None:
                    self._restart(t, f"pose lost ({hint})" if not ok else f"moved {drift * 100:.0f} cm")
                if not ok:
                    return "waiting", f"{self.label}: {hint}"
                self._anchor, self._since, self._bad_since = self._smooth.copy(), t, None
                return "holding", f"{self.label}: hold still..."
        else:
            self._bad_since = None
        if self._anchor is None:
            self._anchor, self._since = self._smooth.copy(), t
        held = t - self._since
        left = self.hold_s + self.capture_s - held
        if held >= self.hold_s and not bad:
            self.frames.append(j.copy())
        if left > 0 or len(self.frames) < 5:
            return ("capturing" if held >= self.hold_s else "holding"), f"{self.label}: hold still... {max(left, 0.0):.1f} s"
        return "done", f"{self.label}: captured"
