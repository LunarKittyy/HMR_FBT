"""Unit tests for tracker output selection and low-rate camera interpolation."""
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from hmr_fbt.interpolation import InterpolatingStreamer, PacketInterpolator
from hmr_fbt.osc import VRChatOSCStreamer
from hmr_fbt.steamvr import SteamVRStreamer


class Capture:
    def __init__(self, packets):
        self.packets = packets

    def send_message(self, address, values):
        self.packets.append((address, values))


class RecordingVRChat(VRChatOSCStreamer):
    def __init__(self):
        self.packets = []
        self.options = []
        self.client = Capture(self.packets)

    def build_packets(self, trackers, **options):
        self.options.append(options)
        return [
            ("/tracking/trackers/1/position", [trackers["distance"], 1.0, 2.0]),
            ("/tracking/trackers/1/rotation", [0.0, 10.0, 0.0]),
        ]


class RecordingSteamVR(SteamVRStreamer):
    def __init__(self):
        # No driver or native SteamVR connection used in this isolated unit test.
        self.packets = []
        self.client = Capture(self.packets)
        self._enabled = {}


def pose(x, rotation=0.0):
    return {"1": {"position": [x, 0.0, 0.0], "rotation": [0.0, rotation, 0.0]}}


class PacketInterpolatorTests(unittest.TestCase):
    def test_first_sample_then_linear_midpoint_and_no_extrapolation(self):
        interp = PacketInterpolator()
        self.assertIsNone(interp.sample(0.0))
        first = pose(0.0, 170.0)
        interp.submit(first, 0.0)
        initial = interp.sample(0.01)
        initial["1"]["position"][0] = 999.0
        self.assertEqual(first["1"]["position"][0], 0.0)  # no shared mutable pose
        interp.submit(pose(1.0, -170.0), 0.1)
        middle = interp.sample(0.15)
        self.assertAlmostEqual(middle["1"]["position"][0], 0.5)
        self.assertAlmostEqual(abs(middle["1"]["rotation"][1]), 180.0)
        self.assertEqual(interp.sample(2.0), pose(1.0, -170.0))
        self.assertAlmostEqual(interp.delay_ms, 100.0)

    def test_dropout_caps_delay_and_preserves_keys(self):
        interp = PacketInterpolator()
        interp.submit(pose(0.0), 0.0)
        interp.submit(pose(1.0), 0.06)
        interp.submit(pose(2.0), 10.0)
        self.assertEqual(interp.delay_ms, 250.0)
        sample = interp.sample(10.0)
        self.assertEqual(set(sample), {"1"})
        self.assertLessEqual(sample["1"]["position"][0], 2.0)


class InterpolatingStreamerTests(unittest.TestCase):
    def test_a_worker_produces_more_than_the_camera_rate(self):
        target = RecordingVRChat()
        streamer = InterpolatingStreamer(target, 60)
        try:
            streamer.send({"distance": 0.0}, timestamp=100.0, lead_ms=40.0)
            streamer.send({"distance": 1.0}, timestamp=100.1, accel_strength=2.0)
            time.sleep(0.22)
        finally:
            streamer.close()
        self.assertGreaterEqual(len(target.packets), 6)  # two measured frames, >= 3 intervals
        self.assertFalse(streamer._thread.is_alive())
        self.assertTrue(all(options["lead_ms"] == 0.0 for options in target.options))
        self.assertTrue(all(options["accel_strength"] == 0.0 for options in target.options))

    def test_prepared_packets_route_only_to_the_selected_backend(self):
        packet = pose(0.5)
        head = {"position": [0.0, 1.7, 0.0], "rotation": [0.0, 0.0, 0.0]}
        packet["head"] = head
        vrc = RecordingVRChat()
        osc = InterpolatingStreamer(vrc, 60)
        try:
            osc._emit(packet)
        finally:
            osc.close()
        self.assertEqual(len(vrc.packets), 4)
        self.assertEqual(vrc.packets[0], ("/tracking/trackers/1/position", [0.5, 0.0, 0.0]))
        self.assertTrue(any("head" in address for address, _ in vrc.packets))

        hardware = RecordingSteamVR()
        steam = InterpolatingStreamer(hardware, 60)
        try:
            steam._emit(packet)
            steam._interpolator.submit({}, time.time())  # all body checkboxes off
            time.sleep(0.04)
        finally:
            steam.close()
        self.assertEqual(steam.target._enabled, {})
        self.assertTrue(hardware.packets)
        self.assertTrue(all(address == "/VMT/Room/UEuler" for address, _ in hardware.packets))
        self.assertEqual(hardware.packets[0][1][0], 0)
        self.assertEqual(hardware.packets[0][1][3], 0.5)
        self.assertEqual(hardware.packets[-1][1][1], 0)  # shutdown disables the device
        self.assertFalse(steam._thread.is_alive())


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

    def test_native_driver_maps_ninetrackers_without_ahead_tracker(self):
        packets = []
        with (patch("hmr_fbt.steamvr.find_vmt_driver", return_value=Path("C:/vmt")),
              patch("hmr_fbt.steamvr.steamvr_running", return_value=True),
              patch("hmr_fbt.osc.SimpleUDPClient", return_value=Capture(packets))):
            streamer = SteamVRStreamer()
            streamer.send(self.trackers(), head=True, head_rot=True, elbows=True)
            self.assertEqual(len(packets), 8)  # eight body trackers; SteamVR owns the HMD
            self.assertEqual([values[0] for _, values in packets], list(range(8)))
            self.assertTrue(all(address == "/VMT/Room/UEuler" for address, _ in packets))
            streamer.close()
        self.assertTrue(all(values[1] == 0 for _, values in packets[-8:]))

    def test_stopped_steamvr_has_an_actionable_error(self):
        with (patch("hmr_fbt.steamvr.find_vmt_driver", return_value=Path("C:/vmt")),
              patch("hmr_fbt.steamvr.steamvr_running", return_value=False),
              self.assertRaisesRegex(RuntimeError, "SteamVR is not running")):
            SteamVRStreamer()


if __name__ == "__main__":
    unittest.main()
