# HMR_FBT

This was practically 100% vibe-coded, don't ask me question about this 'cause idk what's going on. Ask gemini because it wrote it.
>it works on my end


Live webcam full-body tracking for VRChat powered by [InstantHMR](InstantHMR/README.md) and RF-DETR, streaming 6-DOF tracker positions and rotations over VRChat OSC (`127.0.0.1:9000`).

## Quick Start

1. Run `HMR_FBT.exe`.
   - On first launch, it automatically downloads `uv`, sets up an isolated Python 3.12 virtual environment in `.venv/`, and installs all required dependencies (no pre-installed Python needed).
2. Click **Start Tracking**.
   - Model weights and TensorRT engine caches are stored locally inside `models/`.
3. Enable OSC in VRChat, stand straight in view of your camera, and click **Calibrate Tilt, Scale & Depth** in the **Calibrate** tab.

## Building `HMR_FBT.exe` from Source

The launcher source is in [`launcher/HMRFBTLauncher.cs`](launcher/HMRFBTLauncher.cs) and compiles with the built-in Windows .NET Framework C# compiler:

```powershell
powershell -ExecutionPolicy Bypass -File launcher\build.ps1
```

## License

- **HMR_FBT** (`hmr_fbt_gui.py`, `vrchat_osc.py`, `launcher/`, `HMR_FBT.exe`) is licensed for **non-commercial use only** — see [`LICENSE`](LICENSE).
- **InstantHMR** (`InstantHMR/`) is licensed under Apache 2.0 ([`InstantHMR/LICENSE`](InstantHMR/LICENSE)), and its model weights are governed by the SAM License ([`InstantHMR/LICENSE-SAM`](InstantHMR/LICENSE-SAM)).

