"""Per-user registration of the bundled native SteamVR driver."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

from . import ROOT_DIR

DRIVER_NAME = "hmrfbt"
SOURCE_DIR = ROOT_DIR / "steamvr_driver" / DRIVER_NAME


def _valid_driver(root: Path) -> bool:
    """True when the folder holds our manifest and a DLL that SteamVR can load.

    A DLL without the HmdDriverFactory entry point exists but makes SteamVR skip the driver
    silently, so it does not count.
    """
    try:
        manifest = json.loads((root / "driver.vrdrivermanifest").read_text(encoding="utf-8"))
        dll = root / "bin" / "win64" / "driver_hmrfbt.dll"
        return (manifest.get("name") == DRIVER_NAME and dll.is_file()
                and b"HmdDriverFactory" in dll.read_bytes())
    except (OSError, ValueError, TypeError):
        return False


def _driver_registry() -> tuple[Path, list[str]]:
    """Return SteamVR's per-user driver registry path and its external driver list."""
    config = Path(os.environ["LOCALAPPDATA"]) / "openvr" / "openvrpaths.vrpath"
    try:
        data = json.loads(config.read_text(encoding="utf-8")) if config.is_file() else {}
        if not isinstance(data, dict):
            raise ValueError("SteamVR's driver registry must contain a JSON object")
        drivers = data.get("external_drivers", [])
        if not isinstance(drivers, list) or not all(isinstance(entry, str) for entry in drivers):
            raise ValueError("SteamVR's external_drivers entry is invalid")
    except ValueError:
        raise
    except (OSError, TypeError) as error:
        raise ValueError(f"Could not read SteamVR's driver registry: {error}") from error
    return config, list(drivers)


def find_native_driver() -> Path | None:
    """Return the bundled driver folder when its manifest and DLL are present.

    This says nothing about whether SteamVR has been told to load it; use
    is_registered() for that.
    """
    if not sys.platform.startswith("win"):
        return None
    return SOURCE_DIR if _valid_driver(SOURCE_DIR) else None


def is_registered() -> bool:
    """True when SteamVR's driver registry points at a usable HMR_FBT driver."""
    if not sys.platform.startswith("win"):
        return False
    try:
        _, drivers = _driver_registry()
    except ValueError:
        return False
    for entry in drivers:
        root = Path(entry)
        if root.name != DRIVER_NAME:
            root = root / DRIVER_NAME
        if _valid_driver(root):
            return True
    return False


def steamvr_running() -> bool:
    """Inspect the SteamVR server without starting, stopping or restarting it."""
    if not sys.platform.startswith("win"):
        return False
    try:
        result = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq vrserver.exe", "/FO", "CSV", "/NH"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=2,
            creationflags=subprocess.CREATE_NO_WINDOW, check=False,
        )
        return result.returncode == 0 and any(line.lower().startswith('"vrserver.exe"') for line in result.stdout.splitlines())
    except (OSError, subprocess.SubprocessError):
        return False


def install_native_driver() -> Path:
    """Build if necessary and register only this driver; never restart SteamVR."""
    if not sys.platform.startswith("win"):
        raise RuntimeError("The bundled SteamVR driver requires 64-bit Windows.")
    if not (SOURCE_DIR / "driver.vrdrivermanifest").is_file():
        raise RuntimeError("The bundled HMR_FBT SteamVR driver is missing from steamvr_driver/hmrfbt.")
    if not _valid_driver(SOURCE_DIR):
        try:
            result = subprocess.run(
                ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                 str(ROOT_DIR / "steamvr_driver" / "build.ps1")], cwd=ROOT_DIR,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=240,
                creationflags=subprocess.CREATE_NO_WINDOW, check=False,
            )
        except (OSError, subprocess.SubprocessError) as error:
            raise RuntimeError(f"Could not build the SteamVR driver: {error}") from error
        if result.returncode != 0:
            detail = "\n".join(result.stdout.strip().splitlines()[-20:])
            raise RuntimeError(f"SteamVR driver build failed (Visual Studio C++ is required):\n{detail}")
        if not _valid_driver(SOURCE_DIR):
            raise RuntimeError("The SteamVR driver build finished without producing a usable DLL.")
    target = str(SOURCE_DIR.resolve())
    config = Path(os.environ["LOCALAPPDATA"]) / "openvr" / "openvrpaths.vrpath"
    try:
        data = json.loads(config.read_text(encoding="utf-8")) if config.is_file() else {}
        if not isinstance(data, dict):
            raise ValueError("SteamVR's driver registry must contain a JSON object")
        drivers = data.get("external_drivers", [])
        if not isinstance(drivers, list) or not all(isinstance(entry, str) for entry in drivers):
            raise ValueError("SteamVR's external_drivers entry is invalid")
        if target not in drivers:
            config.parent.mkdir(parents=True, exist_ok=True)
            backup = config.with_name("openvrpaths.vrpath.hmrfbt-backup")
            if config.is_file() and not backup.exists():
                backup.write_bytes(config.read_bytes())
            data["external_drivers"] = [*drivers, target]
            temporary = config.with_name("openvrpaths.vrpath.hmrfbt-tmp")
            temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
            temporary.replace(config)
    except (OSError, ValueError, TypeError) as error:
        raise RuntimeError(f"Could not register the SteamVR driver for this Windows user: {error}") from error
    return SOURCE_DIR


def uninstall_native_driver() -> bool:
    """Remove only this app's registry entry; leave files and other drivers untouched."""
    if not sys.platform.startswith("win"):
        return False
    config = Path(os.environ["LOCALAPPDATA"]) / "openvr" / "openvrpaths.vrpath"
    try:
        data = json.loads(config.read_text(encoding="utf-8"))
        drivers = data.get("external_drivers", [])
        if not isinstance(drivers, list):
            return False
        target = str(SOURCE_DIR.resolve()).casefold()
        remaining = []
        removed = False
        for entry in drivers:
            root = Path(entry)
            ours = str(root.resolve()).casefold() == target or root.name == DRIVER_NAME
            if ours:
                removed = True
            else:
                remaining.append(entry)
        if removed:
            data["external_drivers"] = remaining
            temporary = config.with_name("openvrpaths.vrpath.hmrfbt-tmp")
            temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
            temporary.replace(config)
        return removed
    except (OSError, ValueError, TypeError, AttributeError):
        return False