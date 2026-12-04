"""Unit tests for tracker output selection and the native SteamVR protocol."""
import io
import struct
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from hmr_fbt.native_streamer import DISABLE, PIPE_NAME, POSE, RECENTER, make_packet
from hmr_fbt.osc import VRChatOSCStreamer
from hmr_fbt.steamvr import SteamVRStreamer


class DepthDivisor(unittest.TestCase):
    def test_divides_only_depth(self):
        from hmr_fbt.osc import apply_depth_divisor

        t = np.array([0.2, -0.1, 3.0], np.float32)
        j = t + np.random.default_rng(0).normal(size=(70, 3)).astype(np.float32) * 0.3
        j2, t2 = apply_depth_divisor(j, t, 2.0)
        np.testing.assert_allclose(t2, [0.2, -0.1, 1.5], atol=1e-6)
        np.testing.assert_allclose(j2[:, :2], j[:, :2])
        # bone lengths are untouched, only the distance to the camera changes
        np.testing.assert_allclose(j2 - t2, (j - t) * [1, 1, 1], atol=1e-6)

    def test_off_and_invalid(self):
        from hmr_fbt.osc import apply_depth_divisor

        j = np.ones((70, 3), np.float32)
        t = np.array([0.0, 0.0, 3.0], np.float32)
        _, t1 = apply_depth_divisor(j, t, 1.0)
        _, t0 = apply_depth_divisor(j, t, 0.0)
        self.assertIs(t1, t)
        self.assertIs(t0, t)


class Capture:
    def __init__(self, packets):
        self.packets = packets

    def send_message(self, address, values):
        self.packets.append((address, values))


class RecordingSteamVR(SteamVRStreamer):
    def __init__(self):
        # A BytesIO-like sink exercises the real packet encoder without SteamVR.
        super().__init__(stream=io.BytesIO())
        self.packets = []
        original = self._stream.write

        def record(data):
            written = original(data)
            self.packets.append(struct.unpack_from("<4sBBH", data))
            return written

        self._stream.write = record


class RecordingFull(RecordingSteamVR):
    def __init__(self):
        super().__init__()
        self.full = []
        original = self._stream.write

        def record(data):
            written = original(data)
            self.full.append(struct.unpack("<4sBBHI3d4dI", data))
            return written

        self._stream.write = record


def pose(x, rotation=0.0):
    return {"1": {"position": [x, 0.0, 0.0], "rotation": [0.0, rotation, 0.0]}}


class OutputCompatibilityTests(unittest.TestCase):
    @staticmethod
    def trackers():
        names = ("head", "eyes", "hips", "chest", "left_foot", "right_foot", "left_knee",
                 "right_knee", "left_elbow", "right_elbow", "hips_right", "hips_up", "chest_right", "chest_up",
                 "left_foot_dir", "left_foot_right", "right_foot_dir", "right_foot_right", "left_knee_right",
                 "left_knee_up", "right_knee_right", "right_knee_up", "left_elbow_right", "left_elbow_up",
                 "right_elbow_right", "right_elbow_up", "head_right", "head_up")
        return {key: np.array([0.0, 1.0, 0.0] if key.endswith("_up") else [1.0, 0.0, 0.0], np.float32)
                for key in names}

    def test_original_osc_output_is_unchanged(self):
        packets = []
        with patch("hmr_fbt.osc.SimpleUDPClient", return_value=Capture(packets)):
            streamer = VRChatOSCStreamer()
            streamer.send(self.trackers(), head=True, head_rot=True, elbows=True)
        self.assertEqual(len(packets), 18)  # all nine pose targets, position and rotation
        self.assertEqual(packets[0][0], "/tracking/trackers/head/position")
        self.assertEqual(packets[1][0], "/tracking/trackers/head/rotation")
        self.assertEqual(packets[-1][0], "/tracking/trackers/8/rotation")
        self.assertEqual(packets[2][1], [1.0, 0.0, 0.0])

    def test_native_driver_maps_eight_body_trackers_and_ignores_head(self):
        streamer = RecordingSteamVR()
        streamer.send(self.trackers(), head=True, head_rot=True, elbows=True)
        commands = [(command, tracker) for _, _, command, tracker in streamer.packets]
        poses = sorted(tracker for command, tracker in commands if command == POSE)
        self.assertEqual(poses, list(range(1, 9)))  # eight body trackers; SteamVR owns the HMD
        self.assertEqual(sorted(tracker for command, tracker in commands if command == POSE), list(range(1, 9)))
        self.assertFalse(any(tracker == 0 for command, tracker in commands if command == POSE))  # SteamVR owns the HMD
        self.assertEqual(sum(1 for command, tracker in commands if command == RECENTER), 1)  # anchors once on the first frame
        streamer.send({"hips": np.array([1.0, 0.0, 0.0], np.float32),
                       "hips_right": np.array([1.0, 0.0, 0.0], np.float32),
                       "hips_up": np.array([0.0, 1.0, 0.0], np.float32)},
                      hips=True, feet=False, knees=False, chest=False, elbows=False)
        disabled = [(c, t) for _, _, c, t in streamer.packets if c == DISABLE]
        self.assertEqual(sorted(disabled), [(DISABLE, t) for t in range(2, 9)])  # omitted trackers disabled
        streamer.recenter()
        self.assertEqual(streamer.packets[-1][2:4], (RECENTER, 0))
        self.assertEqual(sum(1 for p in streamer.packets if p[2:] == (RECENTER, 0)), 2)  # one automatic, one manual
        streamer.close()

    def test_poses_are_converted_to_openvr_and_camera_is_located_from_head(self):
        # Unity is left-handed with z forward. Sending it unflipped is a mirror image.
        streamer = RecordingFull()
        head = {"position": [0.0, -0.8, 2.0], "rotation": [0.0, 0.0, 0.0]}
        streamer.send_prepared({"head": head, "1": {"position": [0.0, -0.9, 2.0], "rotation": [0.0, 90.0, 0.0]}})
        pose = next(p for p in streamer.full if p[2] == POSE)
        self.assertEqual(pose[3], 1)
        self.assertAlmostEqual(pose[7], -2.0)  # 2 m in front of the camera is now -z
        self.assertAlmostEqual(pose[8], 0.70710678, places=5)  # w
        self.assertAlmostEqual(pose[10], -0.70710678, places=5)  # y negated, not mirrored
        recenter = [p for p in streamer.full if p[2] == RECENTER]
        self.assertEqual(recenter[0][4], 0)  # automatic
        streamer.recenter()
        forced = streamer.full[-1]
        self.assertEqual((forced[2], forced[4]), (RECENTER, 1))  # the user's recenter always re-anchors
        self.assertAlmostEqual(recenter[0][7], -2.0)  # the camera-space head pose locates the camera

    def test_packet_encoder_rejects_invalid_poses(self):
        self.assertEqual(len(make_packet(POSE, 1)), 72)
        with self.assertRaises(ValueError):
            make_packet(POSE, 0)
        with self.assertRaises(ValueError):
            make_packet(POSE, 9)
        with self.assertRaises(ValueError):
            make_packet(POSE, 1, position=(float("nan"), 0.0, 0.0))
        with self.assertRaises(ValueError):
            make_packet(POSE, 1, rotation=(0.0, 0.0, 0.0, 0.0))

    def test_unregistered_driver_has_an_actionable_error(self):
        # A built-but-unregistered driver is the case that silently produced no trackers.
        with (patch("hmr_fbt.native_streamer.find_native_driver", return_value=Path("C:/hmrfbt")),
              patch("hmr_fbt.native_streamer.is_registered", return_value=False),
              self.assertRaisesRegex(RuntimeError, "not registered with SteamVR")):
            SteamVRStreamer()

    def test_stopped_steamvr_has_an_actionable_error(self):
        with (patch("hmr_fbt.native_streamer.find_native_driver", return_value=Path("C:/hmrfbt")),
              patch("hmr_fbt.native_streamer.is_registered", return_value=True),
              patch("hmr_fbt.native_streamer.steamvr_running", return_value=False),
              self.assertRaisesRegex(RuntimeError, "SteamVR is not running")):
            SteamVRStreamer()


if __name__ == "__main__":
    unittest.main()
