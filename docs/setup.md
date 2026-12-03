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
| `models/` | Downloaded weights and caches: `rfdetr/` (detector weights, their ONNX exports and `gpu_probe.json`), `hf_cache/`, `torch/`, `trt_cache/` for TensorRT engines and `migraphx_cache/` for MIGraphX. |
| `hmr_fbt_settings.json` | Saved settings, written automatically after each change and by **Save Settings**. |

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

## Linux

`run.sh` sets up `.venv` on the first run and starts the app on every run. It needs [uv](https://docs.astral.sh/uv/) and your distribution's Python 3.11 or newer with Tk (`python3-tkinter` or `python3-tk`). The venv uses the system Python because the Python builds that uv downloads have a Tk without proper fonts.

```bash
./run.sh
```

Setup picks the packages from the GPU vendor in `/sys/class/drm`. Set `HMR_GPU=nvidia`, `amd` or `cpu` to choose yourself. Delete `.venv/` to run setup again.

| GPU | PyTorch | ONNX Runtime | Default backend |
| :--- | :--- | :--- | :--- |
| NVIDIA | CUDA 12.8 wheels | `onnxruntime-gpu` and TensorRT | TensorRT |
| AMD | CPU wheels, used only to export the detector | `onnxruntime-migraphx` | MIGraphX |
| None | CPU wheels | `onnxruntime` | CPU |

MIGraphX also needs the system MIGraphX library from ROCm 7.1. On Nobara it is the `migraphx` package; other distributions get it from AMD's ROCm repository. The first start with each model compiles it for the GPU, which takes about a minute per model. The compiled programs are cached in `models/migraphx_cache/`, and later starts take a few seconds. `onnxruntime-migraphx` is published as `manylinux_2_34` wheels only, so it needs x86_64 Linux with glibc 2.34 or newer (Ubuntu 22.04 and up); on older distributions `run.sh` installs the CPU runtime instead and says so. Unlike the other backends there is no 1.26 build, so it is installed unpinned.

On Linux the GPU list shows the NVIDIA cards from `nvidia-smi` and the other GPUs from `/sys/class/drm`, with the index each backend uses. The process priority option has no effect. Cameras open through V4L2 and are listed by their V4L2 name; on Windows they come from the DirectShow device list, so the names and the indexes agree. Virtual cameras (v4l2loopback on Linux, OBS, phone camera apps, Quest link on Windows) are listed and usually sit at a higher index. A virtual camera whose app is not running stays in the list but fails to open until that app starts.

macOS is not tested. `requirements.txt` installs plain `onnxruntime` there.
