# Architecture

For contributors. The app is the `hmr_fbt` package. `InstantHMR/` is vendored upstream code with local changes (adaptive Kalman filter).

## Data flow

From camera frame to the selected tracker output:

1. A camera thread reads frames from OpenCV (`DSHOW`, then `MSMF`, then the default backend on Windows) and holds only the newest one. With **Drain stale USB camera frames** on, it discards up to three queued frames per read.
2. The capture loop takes the newest unseen frame, mirrors it if **Mirror camera feed** is on, and converts BGR to RGB.
3. `PosePipeline` (InstantHMR) runs the RF-DETR person detector, then the pose model. It returns for each person 3D joints in camera space, mesh vertices, 2D joints, a box and a confidence. The detector runs in a separate thread. It runs in PyTorch on NVIDIA GPUs and on ONNX Runtime with the selected backend everywhere else, from an ONNX file exported once into `models/rfdetr/`. Pose parameters pass through the selected pose filter.
4. The app smooths each person's camera translation (`cam_trans`) with a `TemporalSmoother` of the same filter kind.
5. If a calibration is running, the raw joints are collected or checked for a T-pose.
6. `extract_trackers` turns the first person's joints into tracker positions and orientation vectors in Unity coordinates. It applies camera pitch, roll and yaw, body scale, global offsets, Straight-leg assist and Leg scale, and uses mesh vertices for chest and hips orientation.
7. `VRChatOSCStreamer.send` applies prediction, the per-tracker offsets and the deadzone, converts the vectors to Euler angles and sends OSC messages to VRChat. Alternatively, `SteamVRStreamer` reuses the same preparation path and sends the body poses to the installed Virtual Motion Tracker (`00vmt`) native SteamVR driver on UDP port 39570 (`/VMT/Room/UEuler`). That driver creates actual `generic_tracker` devices, independent of OSC.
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
| `steamvr.py` | Native SteamVR hardware output and cleanup through VMT. |
| `interpolation.py` | Experimental fixed-rate interpolation, shared by both tracker outputs. |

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
| Experimental interpolation | `interpolation.py` | Optional fixed-rate sender thread. Buffers complete tracker packets after prediction, offsets and deadzone, then interpolates positions and shortest-path Euler angles one measured-frame interval behind the latest sample. It disables extrapolating prediction while enabled to avoid competing leads. |
| Translation filter | `TemporalSmoother` in the app | Filters `cam_trans` after the pipeline. |
| Prediction | `VRChatOSCStreamer._predict` | Runs on head, hips, chest, feet, knees and elbows positions. Velocity is blended with the previous one (0.4 new, 0.6 old). Acceleration is added when its strength is above 0. The lead is capped at 50 ms and each position change at 0.15 m. A speed and acceleration gate leaves slow movement unchanged. |
| Deadzone | `VRChatOSCStreamer._deadzone_pos` and `_deadzone_rot` | Holds the last sent value until the change exceeds the deadzone, then moves by the excess. The pixel value converts to meters using the hips distance (at least 1.5 m) and the focal length, and to degrees at 0.4 deg per pixel. |

Order inside `send`: prediction, then per-tracker offsets, then the deadzone, then the OSC message.

## Changing things

- Settings: every setting variable is listed in `App._SETTING_VARS` (`hmr_fbt/app.py`) and stored in `hmr_fbt_settings.json` under `vars`, with per-tracker offsets under `offsets`. A new setting needs adding to that list to be saved.
- Trackers: add the new tracker keys to `extract_trackers`, `VRChatOSCStreamer.send` and the Offsets tab node list.
