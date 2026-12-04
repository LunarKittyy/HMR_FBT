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


class MeasureDistance(unittest.TestCase):
    """The camera position solved from the skeleton and the 2D joints, in metres for a known focal length."""
    FOCAL = 1081.37
    SHAPE = (1080, 1920)

    @staticmethod
    def scene(focal=FOCAL, translation=(0.12, -0.35, 2.6)):
        # A standing body about 1.7 m tall, in the body frame; hips near the origin.
        rng = np.random.default_rng(1)
        local = rng.normal(size=(70, 3)).astype(np.float64) * [0.2, 0.5, 0.1]
        local[:, 1] += np.linspace(0.75, -0.85, 70)  # head high, feet low
        local[:, 0] = np.where(np.arange(70) % 2, np.abs(local[:, 0]) + 0.12, -np.abs(local[:, 0]) - 0.12)
        t = np.asarray(translation, np.float64)
        depth = local[:, 2] + t[2]
        h, w = MeasureDistance.SHAPE
        pixels = np.stack([focal * (local[:, 0] + t[0]) / depth + w / 2,
                           focal * (local[:, 1] + t[1]) / depth + h / 2], axis=1)
        return local.astype(np.float32), pixels, t

    def test_recovers_the_true_position_of_a_projected_skeleton(self):
        from hmr_fbt.depth import fit_camera_translation

        local, pixels, truth = self.scene()
        translation, error = fit_camera_translation(local, pixels, self.FOCAL, self.SHAPE)
        self.assertLess(error, 1e-3)
        np.testing.assert_allclose(translation, truth, atol=1e-6)

    def test_a_real_step_is_a_step_of_that_size(self):
        # Walking 30 cm toward the camera moves the solved position by 30 cm, with the body unchanged.
        from hmr_fbt.depth import fit_camera_translation

        near = fit_camera_translation(*self.scene(translation=(0.0, -0.35, 2.6))[:2], self.FOCAL, self.SHAPE)[0]
        far = fit_camera_translation(*self.scene(translation=(0.0, -0.35, 2.9))[:2], self.FOCAL, self.SHAPE)[0]
        self.assertAlmostEqual(float(far[2] - near[2]), 0.3, places=5)

    def test_distance_scales_with_the_focal_length(self):
        # A focal length two times too large reports twice the distance: it must be set for the camera.
        from hmr_fbt.depth import fit_camera_translation

        local, pixels, _ = self.scene(focal=2000.0)
        translation, _ = fit_camera_translation(local, pixels, 4000.0, self.SHAPE)
        self.assertAlmostEqual(float(translation[2]), 5.2, delta=0.05)

    def test_survives_keypoint_noise_and_a_few_wrong_keypoints(self):
        from hmr_fbt.depth import fit_camera_translation

        local, pixels, truth = self.scene()
        rng = np.random.default_rng(3)
        noisy = pixels + rng.normal(size=pixels.shape) * 1.0
        noisy[[3, 9, 11]] += [90.0, -120.0]
        translation, _ = fit_camera_translation(local, noisy, self.FOCAL, self.SHAPE)
        np.testing.assert_allclose(translation, truth, atol=0.03)

    def test_refuses_joints_that_do_not_match_the_skeleton(self):
        from hmr_fbt.depth import fit_camera_translation
        from hmr_fbt.osc import JOINT_IDX

        local, pixels, _ = self.scene()
        # A left-right mirrored skeleton: no camera position projects onto it, since x does not depend on distance.
        mirrored = pixels.copy()
        mirrored[:, 0] = 2.0 * pixels[:, 0].mean() - mirrored[:, 0]
        self.assertIsNone(fit_camera_translation(local, mirrored, self.FOCAL, self.SHAPE)[0])
        self.assertIsNone(fit_camera_translation(local, pixels, 0.0, self.SHAPE)[0])
        self.assertIsNone(fit_camera_translation(local, pixels, float("nan"), self.SHAPE)[0])
        broken = pixels.copy()
        broken[JOINT_IDX["left_hip"]] = np.nan
        self.assertIsNone(fit_camera_translation(local, broken, self.FOCAL, self.SHAPE)[0])

    def test_person_is_moved_and_the_rest_of_it_is_kept(self):
        from dataclasses import replace

        from instanthmr import HMRPrediction
        from hmr_fbt.depth import distance_report, measure_distance

        local, pixels, _ = self.scene()
        person = HMRPrediction(
            bbox=np.zeros(4), confidence=1.0, joints_2d=pixels, joints_3d_local=local, cam_trans=np.array([0, 0, 9.0]),
            mhr_params=np.zeros(204), shape_params=np.zeros(45), focal_length=self.FOCAL,
            image_shape=self.SHAPE, vertices_local=np.zeros((1, 3)),
        )
        moved = measure_distance(person)
        self.assertAlmostEqual(float(moved.cam_trans[2]), 2.6, places=4)
        np.testing.assert_array_equal(moved.joints_3d_local, person.joints_3d_local)
        np.testing.assert_array_equal(person.cam_trans, [0, 0, 9.0])
        self.assertIn("2.63 m from the camera", distance_report(moved, "1081.37"))
        self.assertIn("focal 1081 px", distance_report(moved, ""))
        self.assertIn("set Focal length", distance_report(moved, ""))
        self.assertNotIn("assumed", distance_report(moved, "1081.37"))
        without_2d = replace(person, joints_2d=None)
        self.assertIs(measure_distance(without_2d), without_2d)


class DriverValidation(unittest.TestCase):
    def test_dll_without_the_entry_point_is_not_an_installed_driver(self):
        # Such a DLL made SteamVR skip the driver with no visible error.
        import tempfile

        from hmr_fbt import steamvr_installer as installer

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "bin" / "win64").mkdir(parents=True)
            (root / "driver.vrdrivermanifest").write_text('{"name": "hmrfbt"}', encoding="utf-8")
            dll = root / "bin" / "win64" / "driver_hmrfbt.dll"
            dll.write_bytes(b"MZ" + b"\0" * 64)
            self.assertFalse(installer._valid_driver(root))
            dll.write_bytes(b"MZ" + b"HmdDriverFactory\0" + b"\0" * 64)
            self.assertTrue(installer._valid_driver(root))
            (root / "driver.vrdrivermanifest").write_text('{"name": "other"}', encoding="utf-8")
            self.assertFalse(installer._valid_driver(root))

    def test_bundled_driver_is_loadable_by_steamvr(self):
        from hmr_fbt import steamvr_installer as installer

        self.assertTrue(installer._valid_driver(installer.SOURCE_DIR), "the bundled driver DLL is missing or broken")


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
