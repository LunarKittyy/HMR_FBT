"""VRChat FBT coordinate transform and tracker extraction from InstantHMR MHR70 joints."""
from __future__ import annotations

import math
import time

import numpy as np
from instanthmr import JOINT_NAMES
from pythonosc.udp_client import SimpleUDPClient

JOINT_IDX = {name: i for i, name in enumerate(JOINT_NAMES)}


def rot_pitch_roll(pitch_deg: float, roll_deg: float, yaw_deg: float = 0.0) -> np.ndarray:
    """3x3 rotation matrix for camera Pitch (X), Yaw (Y), Roll (Z) in Unity left-handed coords."""
    p = math.radians(pitch_deg)
    y = math.radians(yaw_deg)
    r = math.radians(roll_deg)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    cr, sr = math.cos(r), math.sin(r)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], np.float32)
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], np.float32)
    rz = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], np.float32)
    return ry @ rz @ rx


_CHEST_FRONT_V = 5692
_CHEST_BACK_V = 5760
_PELVIS_FRONT_V = 5718
_PELVIS_BACK_V = 5737


def apply_depth_divisor(joints_3d_cam: np.ndarray, cam_trans: np.ndarray | None,
                        divisor: float) -> tuple[np.ndarray, np.ndarray | None]:
    """Divide the camera's forward/back distance by `divisor`.

    The pose model's depth is not metric: it exaggerates motion along the camera axis while the
    sideways and vertical positions are close. Dividing the translation along the camera's
    optical axis scales that motion down and leaves x and y untouched. Applies to OSC and
    SteamVR alike. Recenter afterwards, since the body moves closer to the camera.
    """
    d = float(divisor)
    if not (d > 0.0) or abs(d - 1.0) < 1e-6:
        return np.asarray(joints_3d_cam, np.float32), cam_trans
    t = np.asarray(cam_trans, np.float32) if cam_trans is not None else None
    j = np.array(joints_3d_cam, np.float32, copy=True)
    if t is None:
        t = j.mean(axis=0)
    shift = float(t[2]) * (1.0 - 1.0 / d)
    j[:, 2] -= shift
    t = t.copy()
    t[2] -= shift
    return j, t


def extract_trackers(
    joints_3d_cam: np.ndarray,
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
    yaw_deg: float = 0.0,
    scale: float = 1.0,
    leg_scale: float = 1.0,
    knee_straighten: float = 0.0,
    offset_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
    vertices_local: np.ndarray | None = None,
    cam_trans: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Extract VRChat tracker positions and 3-DOF orientation vectors in Unity coords."""
    j = np.asarray(joints_3d_cam, np.float32)

    # OpenCV (+X right, +Y down, +Z forward) -> Unity front-facing (-X, -Y, -Z)
    rot = rot_pitch_roll(pitch_deg, roll_deg, yaw_deg)
    off_arr = np.array([float(offset_xyz[0]), float(offset_xyz[1]), float(offset_xyz[2])], np.float32)
    u = (-j @ rot.T) * float(scale) + off_arr

    pelvis = 0.5 * (u[JOINT_IDX["left_hip"]] + u[JOINT_IDX["right_hip"]])
    shoulders = 0.5 * (u[JOINT_IDX["left_shoulder"]] + u[JOINT_IDX["right_shoulder"]])
    neck = u[JOINT_IDX["neck"]]
    chest = 0.65 * shoulders + 0.35 * pelvis
    head = 0.5 * (u[JOINT_IDX["left_ear"]] + u[JOINT_IDX["right_ear"]])

    head_right = u[JOINT_IDX["right_ear"]] - u[JOINT_IDX["left_ear"]]
    head_fwd = u[JOINT_IDX["nose"]] - head
    head_up = np.cross(head_fwd, head_right)

    hips_right = u[JOINT_IDX["right_hip"]] - u[JOINT_IDX["left_hip"]]
    chest_right = u[JOINT_IDX["right_shoulder"]] - u[JOINT_IDX["left_shoulder"]]

    if vertices_local is not None and cam_trans is not None and len(vertices_local) > max(_CHEST_BACK_V, _PELVIS_BACK_V):
        # Index the four rows first so the full vertex array is never translated
        v = np.asarray(vertices_local[[_CHEST_FRONT_V, _CHEST_BACK_V, _PELVIS_FRONT_V, _PELVIS_BACK_V]] + cam_trans, np.float32)
        uv = (-v @ rot.T) * float(scale) + off_arr
        chest = 0.5 * (uv[0] + uv[1])
        pelvis = 0.5 * (uv[2] + uv[3])
        chest_fwd = uv[0] - uv[1]
        # Remove the ~2.9 deg neutral anatomical slope between sternum (5692) and upper spine (5760)
        chest_fwd[1] += 0.052 * float(np.linalg.norm(chest_fwd))
        chest_up = np.cross(chest_fwd, chest_right)
        hips_fwd = uv[2] - uv[3]
        hips_up = np.cross(hips_fwd, hips_right)
    else:
        hips_up = chest - pelvis
        chest_up = 0.5 * (neck + shoulders) - pelvis

    l_heel = u[JOINT_IDX["left_heel"]]
    l_big = u[JOINT_IDX["left_big_toe_tip"]]
    l_small = u[JOINT_IDX["left_small_toe_tip"]]
    l_fwd = 0.5 * (l_big + l_small) - l_heel
    l_right = l_big - l_small

    r_heel = u[JOINT_IDX["right_heel"]]
    r_big = u[JOINT_IDX["right_big_toe_tip"]]
    r_small = u[JOINT_IDX["right_small_toe_tip"]]
    r_fwd = 0.5 * (r_big + r_small) - r_heel
    r_right = r_small - r_big

    l_foot_pos = u[JOINT_IDX["left_ankle"]]
    r_foot_pos = u[JOINT_IDX["right_ankle"]]
    l_knee_pos = u[JOINT_IDX["left_knee"]]
    r_knee_pos = u[JOINT_IDX["right_knee"]]

    if knee_straighten > 0.0:
        ks = max(0.0, min(1.0, float(knee_straighten)))
        for hip_idx, knee_p, ankle_p in (
            (JOINT_IDX["left_hip"], l_knee_pos, l_foot_pos),
            (JOINT_IDX["right_hip"], r_knee_pos, r_foot_pos),
        ):
            hip_p = u[hip_idx]
            d_th = float(np.linalg.norm(knee_p - hip_p))
            d_sh = float(np.linalg.norm(ankle_p - knee_p))
            d_ha = float(np.linalg.norm(ankle_p - hip_p))
            if d_th + d_sh > 1e-4 and (d_ha / (d_th + d_sh)) > 0.90:
                line_pt = hip_p + (ankle_p - hip_p) * (d_th / (d_th + d_sh))
                knee_p[:] = knee_p + (line_pt - knee_p) * ks

    ls = float(leg_scale)
    if abs(ls - 1.0) > 1e-4:
        l_foot_pos = pelvis + (l_foot_pos - pelvis) * ls
        r_foot_pos = pelvis + (r_foot_pos - pelvis) * ls
        l_knee_pos = pelvis + (l_knee_pos - pelvis) * ls
        r_knee_pos = pelvis + (r_knee_pos - pelvis) * ls

    return {
        "head": head,
        "eyes": 0.5 * (u[JOINT_IDX["left_eye"]] + u[JOINT_IDX["right_eye"]]),
        "hips": pelvis,
        "chest": chest,
        "left_foot": l_foot_pos,
        "right_foot": r_foot_pos,
        "left_knee": l_knee_pos,
        "right_knee": r_knee_pos,
        "left_elbow": u[JOINT_IDX["left_elbow"]],
        "right_elbow": u[JOINT_IDX["right_elbow"]],
        "head_right": head_right,
        "head_up": head_up,
        "left_foot_dir": l_fwd,
        "left_foot_right": l_right,
        "right_foot_dir": r_fwd,
        "right_foot_right": r_right,
        "hips_right": hips_right,
        "hips_up": hips_up,
        "chest_right": chest_right,
        "chest_up": chest_up,
        "left_knee_right": hips_right,
        "left_knee_up": u[JOINT_IDX["left_hip"]] - u[JOINT_IDX["left_knee"]],
        "right_knee_right": hips_right,
        "right_knee_up": u[JOINT_IDX["right_hip"]] - u[JOINT_IDX["right_knee"]],
        "left_elbow_right": chest_right,
        "left_elbow_up": u[JOINT_IDX["left_shoulder"]] - u[JOINT_IDX["left_elbow"]],
        "right_elbow_right": chest_right,
        "right_elbow_up": u[JOINT_IDX["right_shoulder"]] - u[JOINT_IDX["right_elbow"]],
    }


def _basis_to_euler_deg(right: np.ndarray, up: np.ndarray) -> list[float]:
    """Unity left-handed basis (right, up) -> [pitch_x, yaw_y, roll_z] in degrees (YXZ)."""
    rn = float(np.linalg.norm(right))
    un = float(np.linalg.norm(up))
    if rn < 1e-6 or un < 1e-6:
        return [0.0, 0.0, 0.0]
    r = right / rn
    u = up / un
    f = np.cross(r, u)
    fn = float(np.linalg.norm(f))
    if fn < 1e-6:
        return [0.0, 0.0, 0.0]
    f = f / fn
    u = np.cross(f, r)
    # R columns: r, u, f -> YXZ Euler
    sp = max(-1.0, min(1.0, float(-f[1])))
    pitch = math.asin(sp)
    if math.cos(pitch) > 1e-4:
        yaw = math.atan2(float(f[0]), float(f[2]))
        roll = math.atan2(float(r[1]), float(u[1]))
    else:
        yaw = math.atan2(float(-r[2]), float(r[0]))
        roll = 0.0
    return [math.degrees(pitch), math.degrees(yaw), math.degrees(roll)]


def _dir_to_euler_deg(v: np.ndarray) -> list[float]:
    """Unity forward vector (x, y, z) -> [pitch_x, yaw_y, roll_z] in degrees."""
    fx, fy, fz = float(v[0]), float(v[1]), float(v[2])
    horiz = math.hypot(fx, fz)
    if horiz < 1e-6 and abs(fy) < 1e-6:
        return [0.0, 0.0, 0.0]
    yaw = math.degrees(math.atan2(fx, fz))
    pitch = math.degrees(math.atan2(-fy, horiz))
    return [pitch, yaw, 0.0]


def _foot_to_euler_deg(fwd: np.ndarray, right: np.ndarray) -> list[float]:
    """3-DOF foot sole orientation keeping heel->toe (fwd) as primary forward axis."""
    fn = float(np.linalg.norm(fwd))
    rn = float(np.linalg.norm(right))
    if fn < 1e-6:
        return [0.0, 0.0, 0.0]
    if rn < 1e-6:
        return _dir_to_euler_deg(fwd)
    f = fwd / fn
    up = np.cross(f, right / rn)
    un = float(np.linalg.norm(up))
    if un < 1e-4:
        return _dir_to_euler_deg(fwd)
    up = up / un
    r = np.cross(up, f)
    return _basis_to_euler_deg(r, up)


def _apply_pos_off(pos: np.ndarray, off: tuple[float, ...] | None) -> list[float]:
    if not off:
        return pos.tolist()
    return [float(pos[0]) + off[0], float(pos[1]) + off[1], float(pos[2]) + off[2]]


def _apply_rot_off(rot: list[float], off: tuple[float, ...] | None) -> list[float]:
    if not off:
        return rot
    return [rot[0] + off[3], rot[1] + off[4], rot[2] + off[5]]


class VRChatOSCStreamer:
    """Streams enabled InstantHMR trackers to VRChat OSC (127.0.0.1:9000)."""

    def __init__(self, host: str = "127.0.0.1", port: int = 9000):
        self.client = SimpleUDPClient(host, port)
        self._prev_pos: dict[str, np.ndarray] = {}
        self._vel: dict[str, np.ndarray] = {}
        self._acc: dict[str, np.ndarray] = {}
        self._prev_ts: float | None = None
        self._dz_pos: dict[str, np.ndarray] = {}
        self._dz_rot: dict[str, np.ndarray] = {}
        self._last_log = 0.0

    def _deadzone_pos(self, key: str, pos: list[float], dz_m: float) -> list[float]:
        p = np.asarray(pos, np.float32)
        if dz_m <= 0.0 or key not in self._dz_pos:
            self._dz_pos[key] = p
            return pos
        prev = self._dz_pos[key]
        dist = float(np.linalg.norm(p - prev))
        if dist <= dz_m:
            return prev.tolist()
        out = prev + (p - prev) * ((dist - dz_m) / dist)
        self._dz_pos[key] = out
        return out.tolist()

    def _deadzone_rot(self, key: str, rot: list[float], dz_deg: float) -> list[float]:
        r = np.asarray(rot, np.float32)
        if dz_deg <= 0.0 or key not in self._dz_rot:
            self._dz_rot[key] = r
            return rot
        prev = self._dz_rot[key]
        diff = ((r - prev + 180.0) % 360.0) - 180.0
        mag = float(np.linalg.norm(diff))
        if mag <= dz_deg:
            return prev.tolist()
        out = prev + diff * ((mag - dz_deg) / mag)
        self._dz_rot[key] = out
        return out.tolist()

    def _predict(self, trackers: dict[str, np.ndarray], ts: float, lead_ms: float, accel_strength: float = 0.0) -> dict[str, np.ndarray]:
        if lead_ms <= 0.0:
            self._prev_ts = ts
            self._prev_pos.clear()
            self._vel.clear()
            self._acc.clear()
            return trackers
        dt = (ts - self._prev_ts) if (self._prev_ts is not None and ts > self._prev_ts) else 0.0
        self._prev_ts = ts
        lead_s = min(0.05, max(0.0, lead_ms / 1000.0))
        acc_k = max(0.0, min(2.0, float(accel_strength)))
        out = dict(trackers)
        for k in ("head", "hips", "chest", "left_foot", "right_foot", "left_knee", "right_knee", "left_elbow", "right_elbow"):
            pos = trackers[k]
            if dt > 1e-4 and dt < 0.25 and k in self._prev_pos:
                inst_v = (pos - self._prev_pos[k]) / dt
                had_vel = k in self._vel
                prev_v = self._vel.get(k, inst_v)
                v = 0.4 * inst_v + 0.6 * prev_v
                self._vel[k] = v
                if acc_k > 0.0 and had_vel:
                    inst_a = np.clip((v - prev_v) / dt, -15.0, 15.0)
                    a = 0.3 * inst_a + 0.7 * self._acc.get(k, np.zeros(3, np.float32))
                    self._acc[k] = a
                else:
                    a = np.zeros(3, np.float32)
                speed = float(np.linalg.norm(v))
                amag = float(np.linalg.norm(a))
                gate = max(min(1.0, (speed - 0.08) / 0.18), min(1.0, (amag - 0.6) / 1.2), 0.0)
                if gate > 0.0:
                    delta = (v * lead_s + 0.5 * a * (lead_s * lead_s) * acc_k) * gate
                    out[k] = pos + np.clip(delta, -0.15, 0.15)
            self._prev_pos[k] = pos.copy()
        return out

    def build_packets(
        self,
        trackers: dict[str, np.ndarray],
        *,
        head: bool = True,
        head_rot: bool = True,
        hips: bool = True,
        feet: bool = True,
        foot_rot: bool = True,
        knees: bool = True,
        chest: bool = True,
        elbows: bool = False,
        lead_ms: float = 0.0,
        accel_strength: float = 0.0,
        timestamp: float | None = None,
        offsets: dict[str, tuple[float, float, float, float, float, float]] | None = None,
        deadzone_px: float = 0.0,
        focal_px: float = 1081.37,
    ) -> list[tuple[str, list[float]]]:
        """Apply prediction, offsets and deadzone and build OSC-compatible body poses."""
        if lead_ms > 0.0 and timestamp is not None:
            trackers = self._predict(trackers, timestamp, lead_ms, accel_strength=accel_strength)
        off = offsets or {}
        if deadzone_px > 0.0:
            approx_depth = max(1.5, float(np.linalg.norm(trackers["hips"])))
            dz_m = float(deadzone_px) * approx_depth / max(200.0, float(focal_px))
            dz_deg = float(deadzone_px) * 0.4
        else:
            dz_m = dz_deg = 0.0

        packets: list[tuple[str, list[float]]] = []

        def _out(address, values):
            packets.append((address, values))

        def _pos(key):
            return self._deadzone_pos(key, _apply_pos_off(trackers[key], off.get(key)), dz_m)

        def _rot(key, eul):
            return self._deadzone_rot(key, _apply_rot_off(eul, off.get(key)), dz_deg)

        if head:
            _out("/tracking/trackers/head/position", _pos("head"))
            if head_rot:
                cr = trackers["chest_right"]
                head_yaw = math.degrees(math.atan2(-float(cr[2]), float(cr[0]))) if (abs(float(cr[0])) + abs(float(cr[2]))) > 1e-5 else 0.0
                _out("/tracking/trackers/head/rotation", _rot("head", [0.0, head_yaw, 0.0]))
        if hips:
            _out("/tracking/trackers/1/position", _pos("hips"))
            _out("/tracking/trackers/1/rotation", _rot("hips", _basis_to_euler_deg(trackers["hips_right"], trackers["hips_up"])))
        if feet:
            _out("/tracking/trackers/2/position", _pos("left_foot"))
            _out("/tracking/trackers/3/position", _pos("right_foot"))
            if foot_rot:
                _out("/tracking/trackers/2/rotation", _rot("left_foot", _foot_to_euler_deg(trackers["left_foot_dir"], trackers["left_foot_right"])))
                _out("/tracking/trackers/3/rotation", _rot("right_foot", _foot_to_euler_deg(trackers["right_foot_dir"], trackers["right_foot_right"])))
        if knees:
            _out("/tracking/trackers/4/position", _pos("left_knee"))
            _out("/tracking/trackers/4/rotation", _rot("left_knee", _basis_to_euler_deg(trackers["left_knee_right"], trackers["left_knee_up"])))
            _out("/tracking/trackers/5/position", _pos("right_knee"))
            _out("/tracking/trackers/5/rotation", _rot("right_knee", _basis_to_euler_deg(trackers["right_knee_right"], trackers["right_knee_up"])))
        if chest:
            _out("/tracking/trackers/6/position", _pos("chest"))
            _out("/tracking/trackers/6/rotation", _rot("chest", _basis_to_euler_deg(trackers["chest_right"], trackers["chest_up"])))
        if elbows:
            _out("/tracking/trackers/7/position", _pos("left_elbow"))
            _out("/tracking/trackers/7/rotation", _rot("left_elbow", _basis_to_euler_deg(trackers["left_elbow_right"], trackers["left_elbow_up"])))
            _out("/tracking/trackers/8/position", _pos("right_elbow"))
            _out("/tracking/trackers/8/rotation", _rot("right_elbow", _basis_to_euler_deg(trackers["right_elbow_right"], trackers["right_elbow_up"])))
        return packets

    def prepared_poses(self, trackers: dict[str, np.ndarray], **options) -> dict[str, dict[str, list[float]]]:
        """Normalize OSC packets into stable per-tracker position and rotation maps."""
        options.update(head=False, head_rot=False)
        packets = dict(self.build_packets(trackers, **options))
        result = {str(i): {"position": [0.0] * 3, "rotation": [0.0] * 3} for i in range(1, 9)}
        for address, values in packets.items():
            _, _, _, tracker_id, component = address.split("/")
            result.setdefault(tracker_id, {"position": [0.0] * 3, "rotation": [0.0] * 3})[component] = values
        return result

    def send(self, trackers: dict[str, np.ndarray], *, log: bool = False, **options) -> None:
        """Stream tracker poses to VRChat; accepts the same options as build_packets()."""
        sent: dict[str, list[float]] = {}
        for address, values in self.build_packets(trackers, **options):
            self.client.send_message(address, values)
            if log and address.endswith("/position"):
                sent[_TRACKER_NAMES[address.split("/")[3]]] = values
        if sent and time.monotonic() - self._last_log >= 1.0:
            self._last_log = time.monotonic()
            print(_format_log(sent), flush=True)


_TRACKER_NAMES = {"head": "head", "1": "hips", "2": "left_foot", "3": "right_foot", "4": "left_knee",
                  "5": "right_knee", "6": "chest", "7": "left_elbow", "8": "right_elbow"}


def _format_log(sent: dict[str, list[float]]) -> str:
    """One console block of the positions sent to VRChat, in Unity metres, with heights relative to the hips tracker."""
    lines = ["Trackers sent (x, y, z in m; dy = height relative to hips):"]
    hips_y = sent["hips"][1] if "hips" in sent else None
    for name, (x, y, z) in sent.items():
        dy = f"  dy {y - hips_y:+.2f}" if hips_y is not None and name != "hips" else ""
        lines.append(f"  {name:<11} {x:+.2f} {y:+.2f} {z:+.2f}{dy}")
    return "\n".join(lines)
