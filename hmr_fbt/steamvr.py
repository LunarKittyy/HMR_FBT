"""SteamVR generic trackers through the installed Virtual Motion Tracker (VMT) driver.

VMT is a separate, native SteamVR driver. It is not bundled with this project.
https://github.com/gpsnmeajp/VirtualMotionTracker
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from .osc import VRChatOSCStreamer

# Keep body assignments stable so a saved game binding does not follow UI ordering.
_VMT_INDEX = {"1": 0, "2": 1, "3": 2, "4": 3, "5": 4, "6": 5, "7": 6, "8": 7}


def find_vmt_driver() -> Path | None:
    """Find the native VMT manifest in SteamVR or a registered external driver."""
    roots: list[Path] = []
    if sys.platform.startswith("win"):
        for variable in ("ProgramFiles(x86)", "ProgramFiles"):
            if value := os.environ.get(variable):
                roots.append(Path(value) / "Steam/steamapps/common/SteamVR/drivers/00vmt")
        config = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData/Local"))) / "openvr/openvrpaths.vrpath"
        try:
            for entry in json.loads(config.read_text(encoding="utf-8")).get("external_drivers", []):
                roots.append(Path(entry.rstrip("/\\")) / "00vmt")
                roots.append(Path(entry))
        except (OSError, ValueError, TypeError):
            pass
    return next((root for root in roots if (root / "driver.vrdrivermanifest").is_file()), None)


def steamvr_running() -> bool:
    """Check for SteamVR's server without launching or changing Steam processes."""
    if not sys.platform.startswith("win"):
        return False
    try:
        result = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq vrserver.exe", "/FO", "CSV", "/NH"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
            timeout=2, creationflags=subprocess.CREATE_NO_WINDOW, check=False,
        )
        return result.returncode == 0 and any(line.lower().startswith('"vrserver.exe"') for line in result.stdout.splitlines())
    except (OSError, subprocess.SubprocessError):
        return False


class SteamVRStreamer(VRChatOSCStreamer):
    """Send the same body poses to real SteamVR generic_tracker devices, not VRChat OSC.

    Head data remains a VRChat alignment aid: the headset supplies SteamVR's head.
    VMT uses the same Unity left-handed position and Euler conventions as VRChat.
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 39570):
        if find_vmt_driver() is None:
            raise RuntimeError(
                "Virtual Motion Tracker (VMT) is not installed. Install it, restart SteamVR, "
                "then select SteamVR hardware again: https://github.com/gpsnmeajp/VirtualMotionTracker"
            )
        if not steamvr_running():
            raise RuntimeError("SteamVR is not running. Start SteamVR; its VMT driver will receive the virtual trackers.")
        super().__init__(host, port)
        self._enabled: dict[str, list[float]] = {}

    def send(self, trackers, **options) -> None:
        """Feed enabled body trackers to VMT's native SteamVR driver on UDP port 39570."""
        options.pop("log", False)  # the VRChat-specific position log is left to OSC mode
        packets = self.prepared_poses(trackers, **options)
        self.send_prepared(packets)

    def send_prepared(self, poses: dict[str, dict[str, list[float]]]) -> None:
        """Emit already filtered or interpolated poses; disables active trackers omitted here."""
        live: dict[str, list[float]] = {}
        for tracker_id, index in _VMT_INDEX.items():
            if tracker_id not in poses:
                continue
            pose = poses[tracker_id]
            values = [index, 1, 0.0, *pose["position"], *pose["rotation"]]
            self.client.send_message("/VMT/Room/UEuler", values)
            live[tracker_id] = values
        for key, values in self._enabled.items():
            if key not in live:
                disabled = values.copy()
                disabled[1] = 0
                self.client.send_message("/VMT/Room/UEuler", disabled)
        self._enabled = live

    def close(self) -> None:
        """Disable the virtual hardware as soon as tracking stops, without killing SteamVR."""
        for values in self._enabled.values():
            disabled = values.copy()
            disabled[1] = 0
            self.client.send_message("/VMT/Room/UEuler", disabled)
        self._enabled.clear()
