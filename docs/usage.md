# Usage

The window has a sidebar with five tabs (Tracking, Calibrate, Offsets, Advanced, Console), a camera feed and a 3D skeleton view on the right, an action bar, and a status bar. Hover any control for its tooltip. Drag the divider between the sidebar and the views to resize the sidebar. Text and number fields take a value when you press Enter or click elsewhere, and then lose their cursor and selection.

## Calibrate first

Start tracking first. Pressing a calibration button while stopped shows "Start tracking first, then calibrate".

While a calibration runs, a large banner above the camera feed shows what to do next, readable from where you stand. Its **Cancel** button stops the calibration. The banner turns green with the result when it finishes and hides after a few seconds.

### Pitch, roll, scale and depth

1. Set the camera so your full body is in view, with your feet visible.
2. Optionally enter **Real height (m)** in the **Calibrate** tab.
3. Click **Calibrate Tilt, Scale & Depth (Stand Straight)**. The banner shows the T-pose instructions.
4. Stand upright facing the camera with straight legs, and hold both arms straight out to the sides at shoulder height. The banner names what is missing, for example "Raise arms horizontal (T-pose)" or "Straighten elbows".
5. When the banner reads "T-pose: hold still...", hold still. A countdown of about 2 seconds runs (1 second to settle, then 1 second of capture). Moving more than about 8 cm or leaving the pose for longer than 0.4 s restarts the count. Brief tracking jitter does not. The Console gives the reason for each restart.
6. The app then sets Camera pitch, Camera roll and Global offset Z (limits: pitch and roll within 45 deg, offset within 2 m). If you entered a height, it also sets Body scale (limits 0.5 to 1.5). The banner shows the values.

Yaw is not calibrated. Set **Camera yaw** by hand.

### Leg scale

1. Run the pitch, roll, scale and depth calibration first. The leg scale uses the current pitch and roll.
2. Click **Calibrate Leg Scale (Touch Toes)**. The banner shows the touch toes instructions.
3. Bend down and touch your feet with your hands. Bent knees are fine. The calibration compares your hands with where the model puts your feet. Only the contact matters. Once both hands are below your knees, hold still for the same 2 second countdown. Moving restarts it. Bending down fast or slowly gives the same result. Only the held position is captured.
4. The app sets **Leg scale** (limits 0.7 to 1.4) and the banner shows the value.

The results are saved as soon as they are set.

## Every control

The rest of this page is reference. Skip it until you need a specific setting.

## Header and action bar

| Element | What it does |
| :--- | :--- |
| State badge | `IDLE`, `LOADING`, `LIVE` or `ERROR`. |
| Stats text | Frame rate, detector time, InstantHMR time and the number of people found. |
| Start Tracking / Stop | One button. Green **Start Tracking** starts the camera, the pose pipeline and OSC output and shows **Cancel** while it starts (click it to abort). Red **Stop** then stops tracking and releases the camera. Start the app with `--start` to begin tracking as soon as it opens. |
| Save Settings | Writes all settings, calibration values and per-tracker offsets to `hmr_fbt_settings.json` right away. The app also saves them half a second after any change and when it closes. Settings load from that file on the next start. |
| Reset Defaults | Restores every setting and offset to its default and deletes `hmr_fbt_settings.json`. |
| Status bar | Current step or error message. |

## Tracking tab

Most controls take effect while tracking. Changing Pose model, Kinematic fit crops, Inference backend, GPU or RF-DETR variant reloads the models and shows "Reloading model..." in the status bar.

### Model

| Control | Values | Effect |
| :--- | :--- | :--- |
| Pose model | nano, tiny, small, medium, medium-commercial | InstantHMR backbone size. Medium is the most accurate, nano and tiny run faster. Medium-commercial has the lowest accuracy. |
| Kinematic fit crops | 0, 1, 2 | Refines the 3D pose with an analytical kinematic fit. 2 is the most accurate, 0 turns the fit off for speed. |
| Inference backend | TensorRT (NVIDIA), CUDA (NVIDIA), DirectML (any GPU), CPU (slow) | Hardware backend. Default is TensorRT with an NVIDIA GPU present and DirectML otherwise. TensorRT builds an engine cache on first use. NVIDIA GPUs older than the RTX 20 series run CUDA, because TensorRT 10 does not support them. CUDA needs an NVIDIA GPU supported by CUDA 12.8. DirectML covers AMD, Intel and integrated GPUs. |
| GPU | Auto or a listed GPU | Chooses the GPU for inference. The list shows the GPUs the app found, with memory size: DXGI on Windows, `nvidia-smi` and `/sys/class/drm` on Linux. Auto uses device 0. |

### Detector

| Control | Range | Effect |
| :--- | :--- | :--- |
| RF-DETR variant | nano, small, medium, base, large | Person detector size. Nano is fastest and usually enough for one person. |
| Max persons | 1 to 8 | People tracked per frame. Use 1 for solo use. Only the first person is sent over OSC. |
| Detector stride (0 = lock-on) | 0 to 60 | Frames between detector runs. 0 locks onto the person using keypoints until they are lost. |
| Confidence threshold | 0.1 to 0.95 | Minimum detection confidence. Lower it if tracking drops in dim light. |

### Camera and filtering

| Control | Range | Effect |
| :--- | :--- | :--- |
| Camera | Auto-detected list | Webcam to use, listed with its device name: on Linux from `/sys/class/video4linux`, on Windows from the DirectShow device list, in the same order OpenCV numbers them, so the name shown is the camera that opens. Virtual cameras (OBS, phone camera apps, NVIDIA Broadcast, Quest link) are listed too. Changing it while tracking switches camera immediately. **Rescan cameras** refreshes the list after plugging a camera in or starting the app that provides a virtual camera. |
| Focal length (px, optional) | number or blank | Camera focal length in pixels. It sets the reported distance from the camera. Blank estimates it from the frame size, which is often wrong by two times or more and makes forward and back steps too large or too small. A non-number gives "Focal length must be a number". |
| Pose filter | none, adaptive-kalman, one-euro, alpha-beta | Temporal smoothing of joint angles and translation. Default is adaptive-kalman. |
| Filter strength | 0 to 1 | Smoothing amount. 0 turns filtering off. Default 0.10. |
| Pixel deadzone | 0 to 8 px | Ignores tracker movement smaller than this radius, scaled by depth and focal length. Keeps limbs still while idle. Default 1.5. |

### Preview overlays

| Control | Effect |
| :--- | :--- |
| Hide camera image | Draws the overlays on a black background instead of the camera image, for streaming or screen sharing. The camera image is never shown while this is on. Tracking is unchanged. |
| Mirror camera feed | Flips the image horizontally before inference. |
| 2D skeleton overlay (Blue) | Draws the raw 2D keypoints on the camera feed. |
| Filtered skeleton overlay (Orange) | Projects the filtered 3D skeleton, the one sent to VRChat, onto the camera feed. |
| 3D skeleton preview | Shows the 3D skeleton view. Unchecking it hides the view and enlarges the camera feed. |
| Detection bounding boxes | Draws person boxes with confidence scores. |
| Latency overlay | Shows detector, InstantHMR and total frame time in the top-left corner of the camera feed. |

## Calibrate tab

### Tracker output

| Control | Effect |
| :--- | :--- |
| Output destination | Left selects VRChat OSC at `127.0.0.1:9000` (default). Right selects native SteamVR generic trackers, provided by the HMR_FBT driver bundled in `steamvr_driver/`. |
| Head position / Head yaw alignment | VRChat alignment aids only. SteamVR continues to obtain head tracking from your headset. |
| Install driver | Builds the bundled driver if needed and registers it for this Windows user. No admin rights are needed. Restart SteamVR afterwards; the app never restarts it for you. |
| Recenter SteamVR body to headset | Anchors your current hips to the headset's current position and yaw. It also happens automatically on the first frame and after a pose calibration. |

For SteamVR hardware mode, click **Install driver** once, restart SteamVR, then switch the output. The driver assigns the body roles (hips, feet, knees, chest, elbows) itself, so there is nothing to assign in SteamVR. Each body checkbox controls the corresponding tracker. The headset supplies head tracking. This mode does not send VRChat OSC. Stopping tracking or switching back to OSC disables the virtual trackers; it does not close SteamVR.

### Calibration

| Control | Effect |
| :--- | :--- |
| Real height (m, optional) | Your standing height in metres, for example 1.75 (a comma, 1,75, works too). Used by the stand calibration to set Body scale. A border turns red when the text is not a number. |
| Calibrate Tilt, Scale & Depth (Stand Straight) | Sets Camera pitch, Camera roll and Global offset Z, and Body scale if a height is entered. Needs a T-pose, see below. |
| Calibrate Leg Scale (Touch Toes) | Sets Leg scale from a pose with hands on feet. |
| Focal preset button | Fills the focal length field with 1081.37 px, the color camera value of a depth camera used as a webcam. |

### Alignment

| Control | Range | Effect |
| :--- | :--- | :--- |
| Camera pitch | -45 to 45 deg | Compensates for upward or downward webcam tilt. |
| Camera roll | -45 to 45 deg | Compensates for sideways webcam tilt. |
| Camera yaw | -180 to 180 deg | Rotates the tracking playspace horizontally to match your VR playspace facing direction. |
| Body scale | 0.5 to 1.5 | Multiplies all tracker positions relative to the origin. |
| Leg scale | 0.7 to 1.4 | Scales knee and foot distances from the hips to match the avatar's legs. |
| Straight-leg assist | 0 to 1 | Pulls knee trackers toward the hip to ankle line when the legs are nearly straight, to prevent false knee bending. |
| Global offset X (right) | -2 to 2 m | Shifts all trackers left or right. |
| Global offset Y (up) | -2 to 2 m | Shifts all trackers up or down. |
| Global offset Z (fwd) | -2 to 2 m | Shifts all trackers forward or back. |

### Active trackers

| Checkbox | Default | Effect |
| :--- | :--- | :--- |
| Head position | on | Sends the head position so VRChat can align camera-space tracking with your headset. |
| Head yaw alignment | off | Sends a head yaw derived from the chest, for automatic playspace orientation alignment. |
| Chest | on | Tracker 6. |
| Hips | on | Tracker 1. |
| Left / Right knee | on | Trackers 4 and 5. |
| Left / Right foot | on | Trackers 2 and 3. |
| Foot rotation | on | Sends foot orientation in addition to foot position. |
| Left / Right elbow | off | Trackers 7 and 8. |

## Offsets tab

Fine-tunes one tracker at a time. Click a node on the small body diagram (Head, Chest, Hips, L/R Elbow, L/R Knee, L/R Foot) to select it. The selected tracker's name appears below the diagram, and the six sliders edit its offsets.

| Slider | Range | Effect |
| :--- | :--- | :--- |
| Offset X (right) | -0.5 to 0.5 m | Position offset, left or right. |
| Offset Y (up) | -0.5 to 0.5 m | Position offset, up or down. |
| Offset Z (fwd) | -0.5 to 0.5 m | Position offset, forward or back. |
| Pitch | -45 to 45 deg | Rotation offset. |
| Yaw | -180 to 180 deg | Rotation offset. |
| Roll | -45 to 45 deg | Rotation offset. |

**Reset Selected** zeroes the selected tracker's offsets. **Reset All** zeroes all of them. Offsets are saved like every other setting.

## Advanced tab

| Control | Default | Effect |
| :--- | :--- | :--- |
| Skip preview frames for lower latency | off | Draws the preview every 4th frame. OSC is still sent every frame. |
| Drain stale USB camera frames | on | Discards buffered camera frames so inference uses the newest one. |
| Prioritize GPU & CPU over VRChat | on | Raises the Windows CPU and GPU scheduling priority of HMR_FBT so VRChat does not starve inference. |
| Target FPS (0 = uncapped) | 45 | Caps the tracking loop, 0 to 60 in steps of 5. Keeps GPU load steady and leaves room for VRChat. |
| Velocity + accel prediction lead | 0 ms | 0 to 40 ms. Extrapolates tracker positions forward using velocity and acceleration to offset latency. 0 turns prediction off. |
| Acceleration prediction strength | 0.0 | 0 to 2. How much acceleration contributes to the prediction lead. |
| Measure distance from the image | on | Places you where your skeleton projects onto the camera image, so steps toward or away from the camera have their real size in both outputs. It needs the right focal length: a focal length two times too large reports twice the distance. Off uses the pose model's own distance, which exaggerates forward and back motion. To check it, measure your distance from the camera with a tape and compare it with the "Depth check" line. |
| Steady camera distance | on | Smooths only your distance from the camera, which is the shakiest part of the model's output. Walking toward or away from the camera follows about one frame later. |
| Lock planted feet | on | Holds a foot still while it stands on the ground. It lets go once the foot moves faster than 0.35 m/s or 3 cm away, then catches up with the camera within a frame or two. |
| Follow VRChat head height | on | Reads VRChat's `Upright` parameter from its OSC output on port 9001 and moves the head, chest, hips and elbows (and the knees halfway) to your real head height, so crouching and standing up don't wait for the camera. It learns your standing height after about a second of standing and fades out when VRChat and the camera disagree by more than about 25 cm. Another OSC app on port 9001 keeps it from working. |
| Forgiving calibration | off | For noisy tracking, like dim light or a weak camera. The calibration hold allows about 15 cm of movement instead of 8 cm and ignores glitches up to 1 s instead of 0.4 s. It captures for 2 s instead of 1 s. |
| Log sent tracker positions | off | Prints the tracker positions sent to VRChat to the Console once a second, with each tracker's height relative to the hips. Not saved; start the app with `--log-trackers` to turn it on from the start. |

## Console tab

Shows the text the app and its libraries print (model downloads, TensorRT build output, errors). **Auto-scroll** scrolls to the newest line. **Clear** empties the view. The tab keeps the last 5000 lines.

## Trackers and OSC addresses

All messages go to `127.0.0.1:9000` as UDP OSC. Positions are three floats in meters (Unity axes: X right, Y up, Z forward). Rotations are three floats in degrees: pitch, yaw, roll. Messages are sent once per processed frame while a person is detected, and nothing is sent when nobody is in view.

| VRChat tracker | Body part | Position address | Rotation address | Enabled by |
| :--- | :--- | :--- | :--- | :--- |
| head | Head | `/tracking/trackers/head/position` | `/tracking/trackers/head/rotation` (yaw only) | Head position, Head yaw alignment |
| 1 | Hips | `/tracking/trackers/1/position` | `/tracking/trackers/1/rotation` | Hips |
| 2 | Left foot | `/tracking/trackers/2/position` | `/tracking/trackers/2/rotation` | Left / Right foot, Foot rotation |
| 3 | Right foot | `/tracking/trackers/3/position` | `/tracking/trackers/3/rotation` | Left / Right foot, Foot rotation |
| 4 | Left knee | `/tracking/trackers/4/position` | `/tracking/trackers/4/rotation` | Left / Right knee |
| 5 | Right knee | `/tracking/trackers/5/position` | `/tracking/trackers/5/rotation` | Left / Right knee |
| 6 | Chest | `/tracking/trackers/6/position` | `/tracking/trackers/6/rotation` | Chest |
| 7 | Left elbow | `/tracking/trackers/7/position` | `/tracking/trackers/7/rotation` | Left / Right elbow |
| 8 | Right elbow | `/tracking/trackers/8/position` | `/tracking/trackers/8/rotation` | Left / Right elbow |

The head tracker has a position only unless Head yaw alignment is on. Its rotation carries a yaw from the chest orientation, with pitch and roll at 0. Feet send a rotation only when Foot rotation is on.
