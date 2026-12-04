# HMR_FBT

This was practically 100% vibe-coded, don't ask me question about this 'cause idk what's going on. Ask gemini because it wrote it.
>it works on my machine


Live webcam full-body tracking for VR powered by [InstantHMR](InstantHMR/README.md) and RF-DETR, streaming 6-DOF tracker positions and rotations over OSC (`127.0.0.1:9000`) or as native SteamVR trackers through the separately installed Virtual Motion Tracker driver.
(using a kinect v2 as a camera, but you don't need to. it's just that it's the best webcam I currently have)

Roadmap
<table>
  <thead>
    <tr>
      <th align="left">Feature</th>
      <th align="center">Priority</th>
      <th align="left">Status</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b>General GPU support with DirectML</b></td>
      <td align="center"><code>Medium</code></td>
      <td>🟢 Done</td>
    </tr>
    <tr>
      <td><b>AMD NPU support</b></td>
      <td align="center"><code>High</code></td>
      <td>❌ PITA to install</td>
    </tr>
    <tr>
      <td><b>Phone NPU support</b></td>
      <td align="center"><code>Low</code></td>
      <td>❌ Failed <i>(my phone isn't good enough)</i></td>
    </tr>
    <tr>
      <td><b>Multi-camera setup</b></td>
      <td align="center"><code>Medium</code></td>
      <td>🟡 Stalled</td>
    </tr>
    <tr>
      <td><b>Resolve jitter</b></td>
      <td align="center"><code>Low</code></td>
      <td>🟢 Good enough</td>
    </tr>
    <tr>
      <td><b>Better GUI</b></td>
      <td align="center"><code>Low</code></td>
      <td>🟢 Done</td>
    </tr>
    <tr>
      <td><b>Spoof as hardware trackers</b></td>
      <td align="center"><code>Medium</code></td>
      <td>🟢 Windows only + needs camera focal length</td>
    </tr>
    <tr>
      <td><b>Train ML model to refine raw instantHMR</b></td>
      <td align="center"><code>Medium</code></td>
      <td>🟡 Stalled</td>
    </tr>
  </tbody>
</table>

## Requirements

- Windows 10/11 or Linux ([Linux setup](docs/setup.md#linux)) and a webcam
- A GPU: NVIDIA for TensorRT/CUDA, any DirectX 12 GPU for DirectML, AMD on Linux for MIGraphX (CPU works but is slow)
- VRChat with OSC enabled (Action Menu > Options > OSC > Enabled)

## Quick Start

1. Download `HMR_FBT.zip` from [Releases](../../releases) (the `rolling` prerelease is always the latest commit, for testing), unzip it, and run `HMR_FBT.exe`.
   - On first launch, it automatically downloads `uv`, sets up an isolated Python 3.12 virtual environment in `.venv/`, and installs all required dependencies (no pre-installed Python needed).
2. Click **Start Tracking**.
   - Model weights and TensorRT engine caches are stored locally inside `models/`.
3. Make sure OSC is enabled in VRChat, stand in view of your camera, and click **Calibrate Tilt, Scale & Depth** in the **Calibrate** tab. Then hold a T-pose (arms straight out) until it finishes.
4. If trackers are rotated (yaw), you can use the offset tab to fix that, or look forward and enable head yaw alignment for a second.

## Docs

- [Usage](docs/usage.md): every tab and control, calibration, OSC addresses
- [Setup](docs/setup.md): what first launch does, where files go, running from source
- [Architecture](docs/architecture.md): how it works, for contributors
- [Troubleshooting](docs/troubleshooting.md)
- [Maintaining](docs/maintaining.md): CI, releases, where to change what

## Building `HMR_FBT.exe` from Source

The launcher source is in [`launcher/HMRFBTLauncher.cs`](launcher/HMRFBTLauncher.cs) and compiles with the built-in Windows .NET Framework C# compiler:

```powershell
powershell -ExecutionPolicy Bypass -File launcher\build.ps1
```

CI ([`.github/workflows/build.yml`](.github/workflows/build.yml)) builds it on every push, updates the `rolling` prerelease from `main`, and publishes a release for every `v*` tag.

## License

- **HMR_FBT** (`hmr_fbt/`, `launcher/`, `HMR_FBT.exe`) is licensed for **non-commercial use only** — see [`LICENSE`](LICENSE).
- **InstantHMR** (`InstantHMR/`) is licensed under Apache 2.0 ([`InstantHMR/LICENSE`](InstantHMR/LICENSE)), and its model weights are governed by the SAM License ([`InstantHMR/LICENSE-SAM`](InstantHMR/LICENSE-SAM)).

