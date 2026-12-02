# Setup

## What first launch does

`HMR_FBT.exe` checks for `.venv\Scripts\pythonw.exe` and the marker file `.venv\.hmr_fbt_ready`. If either is missing it opens a console window titled "HMR_FBT First-Time Setup" and runs these steps:

1. Finds `uv`. It uses `.tools\uv.exe` if present, then `uv.exe` on `PATH`, and otherwise downloads the latest uv release zip from GitHub into `.tools\`.
2. Creates `.venv` with Python 3.12 using uv, unless `.venv\Scripts\python.exe` exists.
3. Installs `torch` and `torchvision` from the PyTorch CUDA 12.8 wheel index.
4. Installs `requirements.txt`.
5. Installs `onnxruntime-directml` without dependencies into `.dml_ort\`.
6. Starts the app with `pythonw -m hmr_fbt`, waits up to 60 seconds for a window titled "HMR_FBT", writes the marker file, and closes the console.

If a step fails, the console prints "Setup failed:" with the reason and waits for a key press. Later launches skip setup and start the app directly.

## Where files go

All paths are relative to the folder that contains `HMR_FBT.exe`.

| Path | Contents |
| :--- | :--- |
| `.venv/` | Python 3.12 environment. `.venv\.hmr_fbt_ready` marks a finished setup. |
| `.tools/` | `uv.exe`, only if uv was not found on `PATH`. |
| `.dml_ort/` | `onnxruntime-directml` package, loaded when the DirectML backend is chosen. |
| `models/` | Downloaded weights and caches: `rfdetr/`, `hf_cache/`, `torch/`, and `trt_cache/` for TensorRT engines. |
| `hmr_fbt_settings.json` | Saved settings, written by **Save Settings**. |

TensorRT engines are built per pose model in `models/trt_cache/`. Switching Pose model or Kinematic fit crops to a combination not seen before triggers a new build.

## Backend runtimes

The DirectML runtime and the CUDA or TensorRT runtime are different ONNX Runtime packages, and the app can load only one of them per run. The first model load fixes the choice. Switching between DirectML and CUDA or TensorRT afterward shows "Please save settings and restart HMR_FBT to switch ..." and needs a restart. If `.dml_ort/` is missing when DirectML is selected, the app installs it then and shows "Installing DirectML runtime (one-time download)...".

## Reset

| To reset | Do this |
| :--- | :--- |
| Settings and calibration | Click **Reset Defaults**, or delete `hmr_fbt_settings.json`. |
| TensorRT engines | Delete `models\trt_cache\`. They rebuild on the next start. |
| Downloaded weights | Delete `models\`. They download again. |
| DirectML runtime | Delete `.dml_ort\`. It reinstalls when DirectML is selected, or on the next first-time setup. |
| Whole install (re-run setup) | Delete `.venv\`. The next launch runs first-time setup again. |
| uv | Delete `.tools\`. |

## Running from source

Needs Python 3.12 and [uv](https://docs.astral.sh/uv/). From the repository root in PowerShell:

```powershell
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
uv pip install --python .venv\Scripts\python.exe --target .dml_ort --no-deps onnxruntime-directml
.venv\Scripts\python.exe -m hmr_fbt
```

Skip the last install line if you do not use DirectML. Run `pythonw` in place of `python` to run without a console window. Output then appears only in the app's Console tab.

## Other platforms

The launcher and the first-time setup are Windows only. The Python app is written with some guards for other systems, but the repository does not test or document a Linux or macOS setup.

- `requirements.txt` selects `onnxruntime-gpu` and `tensorrt-cu12` on every system except macOS, where it selects plain `onnxruntime` and no TensorRT.
- GPU listing, process priority and camera backend selection are Windows specific. Elsewhere the GPU list is empty (only Auto), the priority option does nothing, and the default camera backend is used.
- The default Inference backend is TensorRT on any system that is not Windows. Choose a backend that is installed on your system.
- The DirectML runtime installer in the app is written for Windows and uses `uv.exe` from `.tools`, or `uv` from `PATH`.
