# Architecture

For contributors. The app is the `hmr_fbt` package. `InstantHMR/` is vendored upstream code with local changes (adaptive Kalman filter).

## Data flow

From camera frame to the selected tracker output:

1. A camera thread reads frames from OpenCV (`DSHOW`, then `MSMF`, then the default backend on Windows) and holds only the newest one. With **Drain stale USB camera frames** on, it discards up to three queued frames per read.
2. The capture loop takes the newest unseen frame, mirrors it if **Mirror camera feed** is on, and converts BGR to RGB.
3. `PosePipeline` (InstantHMR) runs the RF-DETR person detector, then the pose model. It returns for each person 3D joints in camera space, mesh vertices, 2D joints, a box and a confidence. The detector runs in a separate thread. It runs in PyTorch on NVIDIA GPUs and on ONNX Runtime with the selected backend everywhere else, from an ONNX file exported once into `models/rfdetr/`. Pose parameters pass through the selected pose filter.
4. With **Measure distance from the image** on, `fit_camera_translation` in `depth.py` solves for each person's camera position from the skeleton and the 2D joints the model also predicts, using the focal length (`measure_distance`). The pose model's own position is not metric; this one is, provided the focal length is right. A poor fit keeps the model's own position. The app then smooths each person's camera translation (`cam_trans`) with a `TemporalSmoother` of the same filter kind.
5. If a calibration is running, the raw joints are collected or checked for a T-pose.
6. `extract_trackers` turns the first person's joints into tracker positions and orientation vectors in Unity coordinates. It applies camera pitch, roll and yaw, body scale, global offsets, Straight-leg assist and Leg scale, and uses mesh vertices for chest and hips orientation.
7. `VRChatOSCStreamer.send` applies prediction, the per-tracker offsets and the deadzone, converts the vectors to Euler angles and sends OSC messages to VRChat. Alternatively, `SteamVRStreamer` reuses the same preparation path and sends the body poses to the bundled HMR_FBT native SteamVR driver over a local named pipe. That driver creates actual `generic_tracker` devices, independent of OSC.
8. The loop draws overlays on the frame and hands it to the UI thread. If **Target FPS** is set, it sleeps for the rest of the frame time.

## Modules

The module list follows the package layout. Responsibilities are described from the original single-file code that was split into it.

| Module | Role |
| :--- | :--- |
| `__init__.py` | Paths, model cache locations, the InstantHMR import path and the console queue. |
| `__main__.py` | Entry point for `python -m hmr_fbt`; sends stdout and stderr to the Console tab. |
| `app.py` | Main window, pipeline construction, tracking loop, start and stop, settings, process priority. |
| `tabs.py` | Builds the Tracking, Calibrate, Offsets, Advanced and Console tabs. |
| `viewport.py` | Camera feed overlays and the 3D skeleton view. |
| `ui.py` | Theme colors, tooltips and the form helper used by the tabs. |
| `runtime.py` | GPU listing, default backend, ONNX Runtime selection (including the DirectML install), TensorRT and MIGraphX first builds. |
| `camera.py` | Camera opening and the threaded frame grabber. |
| `calibration.py` | T-pose detection and the pitch, roll, depth, scale and leg scale estimates. |
| `osc.py` | Tracker extraction, prediction, deadzone and the VRChat OSC sender. |
| `depth.py` | Distance from the image (`fit_camera_translation`, `measure_distance`) and the camera-distance smoother. |
| `native_streamer.py` | The native driver's wire protocol and the streamer that feeds it over the named pipe. |
| `steamvr_installer.py` | Finds, builds, registers and unregisters the bundled driver for the current Windows user. |
| `steamvr.py` | Native SteamVR hardware output: re-exports the streamer and the installer checks. |

## Threads

| Thread | Job |
| :--- | :--- |
| Tk main thread | All widgets, preview drawing, console polling every 100 ms. |
| Worker thread | Builds the pipeline, then runs the capture loop until stop. |
| Camera grabber thread | Reads frames continuously so a slow inference never blocks the camera. |
| Detector thread | One worker that runs RF-DETR while the pose model processes the previous frame (async detector). |
| Model reload thread | Builds a new pipeline after a model setting changes, then swaps it in under a lock. |
| TensorRT and MIGraphX build subprocess | A separate Python process builds the engine cache, or compiles the models for MIGraphX on their first use, so it does not hold the GUI's GIL. A reader thread forwards its output to the console. |

The capture loop sends updates to the UI with `after(0, ...)`. The preview uses a single pending slot guarded by a lock, and only the latest frame is drawn.

## Smoothing and prediction

| Stage | Where | Notes |
| :--- | :--- | :--- |
| Pose filter | InstantHMR `PoseFilter` | Filters pose parameters per tracked person. Kinds are adaptive-kalman, one-euro and alpha-beta. |
| Translation filter | `TemporalSmoother` in the app | Filters `cam_trans` after the pipeline and after the distance is measured from the image. |
| Prediction | `VRChatOSCStreamer._predict` | Runs on head, hips, chest, feet, knees and elbows positions. Velocity is blended with the previous one (0.4 new, 0.6 old). Acceleration is added when its strength is above 0. The lead is capped at 50 ms and each position change at 0.15 m. A speed and acceleration gate leaves slow movement unchanged. |
| Deadzone | `VRChatOSCStreamer._deadzone_pos` and `_deadzone_rot` | Holds the last sent value until the change exceeds the deadzone, then moves by the excess. The pixel value converts to meters using the hips distance (at least 1.5 m) and the focal length, and to degrees at 0.4 deg per pixel. |

Order inside `send`: prediction, then per-tracker offsets, then the deadzone, then the OSC message.

## Changing things

- Settings: every setting variable is listed in `App._SETTING_VARS` (`hmr_fbt/app.py`) and stored in `hmr_fbt_settings.json` under `vars`, with per-tracker offsets under `offsets`. A new setting needs adding to that list to be saved.
- Trackers: add the new tracker keys to `extract_trackers`, `VRChatOSCStreamer.send` and the Offsets tab node list.
