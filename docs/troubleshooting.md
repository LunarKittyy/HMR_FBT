# Troubleshooting

Messages appear in the status bar and in the camera feed area. See the Console tab for more detail.

## Startup and setup

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| Console shows "Setup failed: ..." and waits for a key | A setup step failed, for example no network for the uv or PyTorch download, or a failed pip install. | Fix the cause named in the message and run `HMR_FBT.exe` again. To redo setup from scratch, delete `.venv\`. |
| Error dialog when starting `HMR_FBT.exe` | The launcher could not find the app files next to itself, or could not start the app. | Keep `HMR_FBT.exe` in the repository folder next to `hmr_fbt\`, `InstantHMR\` and `requirements.txt`. |
| "requirements.txt not found" in the setup console | `requirements.txt` is missing from the folder. | Restore it next to `HMR_FBT.exe`. |
| "GUI is still starting in the background..." | No window titled "HMR_FBT" appeared in 60 seconds. | Wait. If no window opens, run from source (see [setup](setup.md)) and read the output. |

## Models and backends

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| Status "Building TensorRT engine cache (first run may take 1-2 min)..." for a long time | TensorRT builds an engine for each new pose model and fit combination. | Wait. The build runs once and is cached in `models\trt_cache\`. Stop cancels it. |
| Console shows "TensorRT 10 does not support NVIDIA GPUs older than Turing; using CUDA." | The NVIDIA GPU is older than the RTX 20 series. | Nothing to fix. The app runs CUDA, which works on these GPUs. Pick CUDA as the backend to hide the message. |
| Error "Selected GPU '...' does not support CUDA. Switch Inference backend to DirectML or select Auto / an NVIDIA GPU." | TensorRT or CUDA is selected with a non-NVIDIA GPU in the **GPU** list. | Set **Inference backend** to DirectML, or set **GPU** to Auto or an NVIDIA GPU. |
| Inference runs on the wrong GPU, for example the integrated one | **GPU** is on Auto, which uses device 0. | Pick the GPU you want in the **GPU** list. |
| Error "Please save settings and restart HMR_FBT to switch from CUDA/TensorRT to DirectML." (or the reverse) | The two backends use different ONNX Runtime packages and only one can be loaded per session. | Click **Save Settings**, close the app and start it again. |
| "Installing DirectML runtime (one-time download)..." then "Failed to install onnxruntime-directml: ..." | The DirectML package in `.dml_ort\` was missing and the automatic install failed, for example without network access. | Fix the network and start tracking again, or reinstall as in [setup](setup.md). |
| "Model reload failed: ..." | Changing a model setting while tracking failed to build the new pipeline. | Read the message, set a working value and wait for "Tracking active". |
| Status "Preparing the models for your GPU (first time only, can take a few minutes)..." with MIGraphX | MIGraphX compiles each pose model and detector for the GPU on its first use. | Wait for the first start to finish. Later starts load the compiled programs from `models/migraphx_cache/`. Stop cancels it. |
| Error "MIGraphX needs onnxruntime-migraphx and the system MIGraphX package" | The MIGraphX backend is selected but `onnxruntime-migraphx` or the system MIGraphX library is missing. | Run `./run.sh` again: it installs `onnxruntime-migraphx` when the venv predates it. If that fails, your distribution is older than glibc 2.34, so use CPU. The system library comes from ROCm 7.1, see [setup](setup.md#linux). |
| Console shows "The small detector does not run correctly on this GPU with DirectML; running it on the CPU." | A test run of that detector in a separate process failed on this GPU, and the app uses the CPU for it. The result is stored in `models/rfdetr/gpu_probe.json`. | Choose another RF-DETR variant. To test again after a driver update, delete `gpu_probe.json`. |
| Slow frame rate | Heavy model, backend or GPU. | Use the Latency overlay to see detector and InstantHMR time. Try a smaller Pose model, Kinematic fit crops 0 or 1, a faster backend, or enable **Skip preview frames for lower latency**. |

## Camera

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| Error "Camera timed out. Close other apps using the camera and retry." | No frame arrived in about 20 seconds after opening the camera. | Close other apps using the camera, pick another entry in **Camera** (and click **Rescan cameras**), and click **Start Tracking** again. |
| Error "Camera stopped delivering frames." | No new frame for 10 seconds while tracking. | Reconnect the camera and restart tracking. |
| Error "SteamVR's HMR_FBT driver is not accepting connections" or no HMR_FBT trackers appear | SteamVR is running but did not load the driver: it was installed or rebuilt after SteamVR started, or the DLL is not loadable. | Restart SteamVR, then restart tracking. If it persists, click **Install driver** (it rebuilds a broken DLL), then restart SteamVR. SteamVR's log is `Steam\logs\vrserver.txt`; look for `Loaded server driver hmrfbt`. |
| Steps toward or away from the camera are too large or too small | The **Focal length** is wrong or blank, so the measured distance is wrong by the same factor. | Enter the camera's focal length in pixels (1081.37 for the Kinect v2 at 1080p). Measure your distance from the camera and compare it with the "Depth check" line, printed once a second when the app is started with `HMRFBT_DEPTH_LOG=1`. If the reported distance is two times too large, halve the focal length. |
| Camera feed is the wrong way round | **Mirror camera feed** setting. | Toggle it. |
| Frames lag behind real movement | Buffered camera frames. | Keep **Drain stale USB camera frames** on, lower **Target FPS** if the GPU is saturated. |

## Calibration

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| "Start tracking first, then calibrate" | A calibration button was clicked while tracking is stopped. | Click **Start Tracking** first. |
| Status stays on "Waiting for T-pose: ..." | The pose does not meet the T-pose checks. | Follow the hint in the status bar. Stand upright, keep legs straight, arms straight out at shoulder height, and have your whole body in view. |
| The calibration countdown keeps restarting | The body moved more than about 8 cm since the hold began, or the pose was lost, for longer than 0.4 s. The Console prints the reason for each restart. | Hold still until the countdown completes. For touch toes, keep both hands below your knees. In dim light or with a weak camera, turn on **Forgiving calibration** in the Advanced tab. |
| Leg scale looks wrong | Leg scale uses the current pitch and roll. | Run the stand calibration first, then the touch toes calibration. |

## Trackers

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| Nothing moves in VRChat | OSC off in VRChat, **Stream OSC to 127.0.0.1:9000** off, or no person detected (nothing is sent then). | Turn OSC on in the VRChat Action Menu, check the checkbox, and make sure the skeleton shows on the camera feed. |
| Trackers face the wrong way (rotated) | The camera yaw does not match your playspace. | Set **Camera yaw**, or turn on **Head yaw alignment** while facing forward for a moment. Fix single trackers with the Yaw slider in the **Offsets** tab. |
| Whole body tilted or floating | Camera pitch or roll. | Run the stand calibration, or set **Camera pitch** and **Camera roll** by hand. |
| Body too big or too small | Body scale. | Enter **Real height (m)** and run the stand calibration, or set **Body scale**. |
| Body too far forward or back, or too high or low | Global offsets. | Run the stand calibration for Z, or set **Global offset X**, **Y** and **Z**. |
| One tracker offset from the body | That tracker's position or rotation. | Select it in the **Offsets** tab and adjust the sliders. **Reset Selected** undoes it. |
| Legs bend when you stand straight | Knee estimate. | Raise **Straight-leg assist**. |
| Feet too far from or too close to the hips | Leg proportions. | Run the touch toes calibration, or set **Leg scale**. |
| Trackers bunched together in VRChat while the 3D view looks right | The positions sent differ from what VRChat shows. | Turn on **Log sent tracker positions** (Advanced tab) and check the Console: standing, feet should be about 0.8 to 1 m below the hips (dy). If they are, the cause is on the VRChat side, so recalibrate there. |

## Jitter and latency

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| Trackers shake while you stand still | Pose noise. | Keep **Pose filter** on adaptive-kalman, raise **Filter strength**, or raise **Pixel deadzone**. |
| Trackers feel laggy or move late | Filtering or inference latency. | Lower **Filter strength** or **Pixel deadzone**, or set **Velocity + accel prediction lead** to a few ms. Raise **Target FPS** if the GPU has room. |
| Trackers overshoot on fast moves | Prediction too strong. | Lower the prediction lead or **Acceleration prediction strength**. |
| Tracking drops in dim light | Detections below the threshold. | Lower **Confidence threshold**, or light the room better. |
| VRChat frame rate drops | The GPU is shared. | Lower **Target FPS**, use a smaller Pose model, and keep **Prioritize GPU & CPU over VRChat** on. |
