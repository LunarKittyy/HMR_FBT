# Maintaining

For whoever looks after the repo. Short answers to "how do I...".

## What CI does

CI is GitHub running [`.github/workflows/build.yml`](../.github/workflows/build.yml) for you on a Windows machine.

| When | What happens |
| :--- | :--- |
| Any push or pull request | Builds `HMR_FBT.exe`, zips it with the code as `HMR_FBT.zip`. Download it from the run's page under **Artifacts**. |
| Push to `main` | Same, then replaces the **rolling** prerelease with this build. Testers always find the newest build there. |
| Push a tag starting with `v` | Same, then makes a normal release with that name. |

See runs in the repo's **Actions** tab. A red cross means the build failed; click it to read why.

## Make a release

```bash
git tag v0.3.0
git push origin v0.3.0
```

A few minutes later the release shows up under **Releases** with `HMR_FBT.zip` attached and notes listing the commits since the last tag.

## Why the zip and not the exe alone

The exe only sets up Python and starts the app. It needs `hmr_fbt/`, `InstantHMR/` and `requirements.txt` next to it. Releases ship the whole folder for that reason.

## Where to change things

| You want to change | Look in |
| :--- | :--- |
| A button, slider or tab | `hmr_fbt/tabs.py` |
| What happens each frame | `hmr_fbt/app.py` (`_run`) |
| Tracker positions or rotations sent to VRChat | `hmr_fbt/osc.py` |
| Calibration | `hmr_fbt/calibration.py` |
| GPU and runtime choice | `hmr_fbt/runtime.py` |
| Jitter filters | `InstantHMR/instanthmr/smoothing.py` |
| First-time setup (what gets installed) | `launcher/HMRFBTLauncher.cs` and `requirements.txt` |

The full map is in [architecture.md](architecture.md).

## Run it without the exe

From the repo folder, using the `.venv` the exe made:

```powershell
.venv\Scripts\python -m hmr_fbt
.venv\Scripts\python -m unittest discover -s tests -v
```

Errors print straight to the terminal, which is handier than the Console tab when something crashes at startup.
