"""GPU enumeration, ONNX Runtime install and TensorRT cache build."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable

from . import MODELS_DIR, REPO_DIR, ROOT_DIR

DEVICES = ["tensorrt", "cuda", "directml" if sys.platform.startswith("win") else "migraphx", "cpu"]
RUNTIME_LABELS = {
    "tensorrt": "TensorRT (NVIDIA)",
    "cuda": "CUDA (NVIDIA)",
    "directml": "DirectML (any GPU)",
    "migraphx": "MIGraphX (AMD)",
    "cpu": "CPU (slow)",
}
RUNTIME_BY_LABEL = {v: k for k, v in RUNTIME_LABELS.items()}
AUTO_GPU_LABEL = "Auto (Default GPU)"
DML_ORT_DIR = ROOT_DIR / ".dml_ort"


def default_device(gpus: list[dict]) -> str:
    """TensorRT on NVIDIA (CUDA before Turing), DirectML for other GPUs on Windows; elsewhere whichever onnxruntime build is installed."""
    if sys.platform.startswith("win"):
        if not any(g["vendor_id"] == 0x10DE for g in gpus):
            return "directml"
        from instanthmr.inference import pre_turing_nvidia

        return "cuda" if pre_turing_nvidia() else "tensorrt"
    from importlib.metadata import PackageNotFoundError, version

    # On Linux the installed onnxruntime build decides, preferring the one that matches the GPUs present.
    has_nvidia = any(g.get("vendor_id") == 0x10DE for g in gpus)
    has_amd = any(g.get("vendor_id") == 0x1002 for g in gpus)
    fallback = None
    for dist, device, wanted in (("onnxruntime-migraphx", "migraphx", has_amd),
                                 ("onnxruntime-gpu", "tensorrt", has_nvidia)):
        try:
            version(dist)
        except PackageNotFoundError:
            continue
        if wanted:
            return device
        fallback = fallback or device
    return fallback or "cpu"


def enumerate_gpus() -> list[dict]:
    """Hardware GPUs that can run inference: DXGI on Windows, nvidia-smi plus /sys/class/drm on Linux."""
    try:
        if sys.platform.startswith("win"):
            return _enumerate_gpus_windows()
        if sys.platform.startswith("linux"):
            return _enumerate_gpus_linux()
    except Exception:
        pass
    return []


def _enumerate_gpus_windows() -> list[dict]:
    """Enumerate hardware GPUs via DXGI on Windows (for DirectML and CUDA device selection)."""
    try:
        import ctypes
        import ctypes.wintypes as wt

        class LUID(ctypes.Structure):
            _fields_ = [("LowPart", wt.DWORD), ("HighPart", wt.LONG)]

        class DXGI_ADAPTER_DESC1(ctypes.Structure):
            _fields_ = [
                ("Description", wt.WCHAR * 128),
                ("VendorId", wt.UINT),
                ("DeviceId", wt.UINT),
                ("SubSysId", wt.UINT),
                ("Revision", wt.UINT),
                ("DedicatedVideoMemory", ctypes.c_size_t),
                ("DedicatedSystemMemory", ctypes.c_size_t),
                ("SharedSystemMemory", ctypes.c_size_t),
                ("AdapterLuid", LUID),
                ("Flags", wt.UINT),
            ]

        class GUID(ctypes.Structure):
            _fields_ = [
                ("Data1", wt.DWORD),
                ("Data2", wt.WORD),
                ("Data3", wt.WORD),
                ("Data4", wt.BYTE * 8),
            ]

        iid = GUID(0x770AAE78, 0xF26F, 0x4DBA, (wt.BYTE * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87))
        factory = ctypes.c_void_p()
        if ctypes.windll.dxgi.CreateDXGIFactory1(ctypes.byref(iid), ctypes.byref(factory)) != 0:
            return []

        vtbl = ctypes.cast(ctypes.cast(factory, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
        enum_adapters1 = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, wt.UINT, ctypes.POINTER(ctypes.c_void_p))(vtbl[12])
        release_factory = ctypes.WINFUNCTYPE(wt.ULONG, ctypes.c_void_p)(vtbl[2])

        gpus: list[dict] = []
        seen_hw: set[tuple] = set()
        cuda_idx = 0
        idx = 0
        try:
            while True:
                adapter = ctypes.c_void_p()
                if enum_adapters1(factory, idx, ctypes.byref(adapter)) != 0:
                    break
                avtbl = ctypes.cast(ctypes.cast(adapter, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
                get_desc1 = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(DXGI_ADAPTER_DESC1))(avtbl[10])
                release_adapter = ctypes.WINFUNCTYPE(wt.ULONG, ctypes.c_void_p)(avtbl[2])
                desc = DXGI_ADAPTER_DESC1()
                hr = get_desc1(adapter, ctypes.byref(desc))
                release_adapter(adapter)
                if hr == 0 and (desc.Flags & 2) == 0:
                    name = desc.Description.strip()
                    vram_mb = int(desc.DedicatedVideoMemory // (1024 * 1024))
                    # Deduplicate virtual display adapters (e.g. Meta/Parsec) that mirror the same physical GPU.
                    hw_key = (int(desc.VendorId), int(desc.DeviceId), int(desc.SubSysId), name, vram_mb)
                    if hw_key not in seen_hw:
                        seen_hw.add(hw_key)
                        is_nvidia = desc.VendorId == 0x10DE
                        c_idx = cuda_idx if is_nvidia else None
                        if is_nvidia:
                            cuda_idx += 1
                        mem_str = f" ({vram_mb / 1024:.1f} GB)" if vram_mb >= 1024 else (f" ({vram_mb} MB)" if vram_mb > 0 else "")
                        gpus.append({
                            "index": idx,
                            "dxgi_index": idx,
                            "cuda_index": c_idx,
                            "migraphx_index": None,
                            "name": name,
                            "vendor_id": int(desc.VendorId),
                            "vram_mb": vram_mb,
                            "label": f"{idx}: {name}{mem_str}",
                        })
                idx += 1
        finally:
            release_factory(factory)
        return gpus
    except Exception:
        return []


_LINUX_VENDORS = {0x10DE: "NVIDIA", 0x1002: "AMD", 0x8086: "Intel"}


def _linux_nvidia_gpus() -> list[dict]:
    """NVIDIA GPUs from nvidia-smi: its index is the CUDA device index PyTorch and onnxruntime use."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        ).stdout
    except (OSError, subprocess.SubprocessError):       # no nvidia-smi on an AMD or Intel machine
        return []
    gpus: list[dict] = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2 or not parts[0].isdigit():
            continue
        try:
            vram_mb = int(float(parts[2])) if len(parts) > 2 and parts[2] else 0
        except ValueError:
            vram_mb = 0
        gpus.append({
            "cuda_index": int(parts[0]), "migraphx_index": None, "name": parts[1],
            "vendor_id": 0x10DE, "vram_mb": vram_mb,
        })
    return gpus


def _linux_pci_id(dev: Path) -> str:
    """PCI vendor:device id from the sysfs uevent, so an unnamed card still says which one it is."""
    try:
        for line in (dev / "uevent").read_text().splitlines():
            if line.startswith("PCI_ID="):
                return line.split("=", 1)[1].strip()
    except OSError:
        pass
    return ""


def _linux_drm_gpus(base: Path = Path("/sys/class/drm")) -> list[dict]:
    """AMD and Intel GPUs from /sys/class/drm, which is what the MIGraphX and OpenCL runtimes number."""
    gpus: list[dict] = []
    cards: list[tuple[int, Path]] = []
    try:
        for path in base.glob("card[0-9]*"):
            suffix = path.name[4:]
            if suffix.isdigit():                      # skip card0-DP-1 style connector entries
                cards.append((int(suffix), path))
    except OSError:
        return gpus
    for _, card in sorted(cards):
        dev = card / "device"
        try:
            vendor_id = int((dev / "vendor").read_text().strip(), 16)
        except (OSError, ValueError):
            continue
        if vendor_id not in _LINUX_VENDORS:
            continue
        name = ""
        for field in ("product_name", "name"):    # amdgpu exposes product_name; not every driver does
            try:
                name = (dev / field).read_text().strip()
            except OSError:
                name = ""
            if name:
                break
        vram_mb = 0
        try:
            vram_mb = int((dev / "mem_info_vram_total").read_text().strip()) // (1024 * 1024)
        except (OSError, ValueError):
            pass
        pci = _linux_pci_id(dev)
        gpus.append({
            "cuda_index": None, "migraphx_index": None,
            "name": name or f"{_LINUX_VENDORS[vendor_id]} GPU" + (f" ({pci.lower()})" if pci else ""),
            "vendor_id": vendor_id, "vram_mb": vram_mb,
        })
    return gpus


def _enumerate_gpus_linux() -> list[dict]:
    """NVIDIA from nvidia-smi, other GPUs from sysfs, numbered by list position for the GPU dropdown."""
    gpus = _linux_nvidia_gpus()
    drm = _linux_drm_gpus()
    if gpus:                                      # nvidia-smi already lists the NVIDIA cards
        drm = [g for g in drm if g["vendor_id"] != 0x10DE]
    gpus.extend(drm)
    amd_index = 0
    for pos, g in enumerate(gpus):
        if g["vendor_id"] == 0x1002:              # ROCm numbers the AMD cards 0..n
            g["migraphx_index"] = amd_index
            amd_index += 1
        g["index"] = pos
        vram_mb = g["vram_mb"]
        mem_str = f" ({vram_mb / 1024:.1f} GB)" if vram_mb >= 1024 else (f" ({vram_mb} MB)" if vram_mb > 0 else "")
        g["label"] = f"{pos}: {g['name']}{mem_str}"
    return gpus


def resolve_device_id(device: str, selection: str, gpus: list[dict]) -> int:
    if device == "cpu":
        return 0
    sel = selection
    if not sel or sel == AUTO_GPU_LABEL:
        return 0
    for g in gpus:
        if g["label"] == sel:
            if device == "directml":
                return g.get("dxgi_index", 0)
            if device in ("tensorrt", "cuda"):
                if g.get("cuda_index") is None:
                    others = "DirectML" if sys.platform.startswith("win") else "MIGraphX"
                    raise RuntimeError(
                        f"Selected GPU '{g['name']}' does not support CUDA. "
                        f"Switch Inference backend to {others} or select Auto / an NVIDIA GPU."
                    )
                return g["cuda_index"]
            if device == "migraphx":
                if g.get("migraphx_index") is None:
                    raise RuntimeError(
                        f"Selected GPU '{g['name']}' is not an AMD GPU. "
                        "MIGraphX needs an AMD GPU: select Auto, pick an AMD GPU, or use the CPU backend."
                    )
                return g["migraphx_index"]
            return 0
    return 0



def ensure_ort_runtime(device: str, notify: Callable[[str], None]) -> None:
    """Ensure the matching ONNX Runtime package (DirectML vs CUDA/TensorRT) is available on sys.path."""
    ort_mod = sys.modules.get("onnxruntime")
    if device == "directml":
        if ort_mod is not None:
            if "DmlExecutionProvider" not in ort_mod.get_available_providers():
                raise RuntimeError(
                    "Please save settings and restart HMR_FBT to switch from CUDA/TensorRT to DirectML."
                )
            return
        if not (DML_ORT_DIR / "onnxruntime").exists():
            msg = "Installing DirectML runtime (one-time download)..."
            notify(msg)
            print(f"[DirectML] {msg}", flush=True)
            uv_exe = ROOT_DIR / ".tools" / "uv.exe"
            uv_cmd = str(uv_exe) if uv_exe.exists() else shutil.which("uv")
            if uv_cmd:
                cmd = [
                    uv_cmd, "pip", "install", "--python", sys.executable,
                    "--target", str(DML_ORT_DIR), "--no-deps", "onnxruntime-directml",
                ]
            else:
                cmd = [
                    sys.executable, "-m", "pip", "install",
                    "--target", str(DML_ORT_DIR), "--no-deps", "onnxruntime-directml",
                ]
            kwargs: dict = {"stdout": subprocess.PIPE, "stderr": subprocess.STDOUT, "text": True}
            if sys.platform.startswith("win"):
                kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
            proc = subprocess.run(cmd, **kwargs)
            if proc.returncode != 0:
                err = (proc.stdout or "").strip()
                raise RuntimeError(
                    f"Failed to install onnxruntime-directml: {err.splitlines()[-1] if err else proc.returncode}"
                )
            print("[DirectML] Runtime installed.", flush=True)
        dml_str = str(DML_ORT_DIR)
        if dml_str not in sys.path:
            sys.path.insert(0, dml_str)
    elif device == "migraphx":
        import onnxruntime

        if "MIGraphXExecutionProvider" not in onnxruntime.get_available_providers():
            raise RuntimeError("MIGraphX needs onnxruntime-migraphx and the system MIGraphX package: see docs/setup.md.")
    elif device in ("tensorrt", "cuda") and ort_mod is not None:
        if "CUDAExecutionProvider" not in ort_mod.get_available_providers():
            raise RuntimeError(
                "Please save settings and restart HMR_FBT to switch from DirectML to CUDA/TensorRT."
            )


def ensure_trt_cache(
    model_path: Path, fit: int, focal: float | None, max_persons: int,
    notify: Callable[[str], None], stop_event: threading.Event, device_id: int = 0,
) -> bool:
    """Build TensorRT engine cache in a subprocess so ONNX Runtime does not hold the GUI GIL."""
    trt_dir = (MODELS_DIR / "trt_cache" / model_path.stem) if fit else (MODELS_DIR / "trt_cache")
    if trt_dir.exists() and any(trt_dir.glob("*.engine")):
        return True

    msg = "Building TensorRT engine cache (first run may take 1-2 min)..."
    notify(msg)

    script = (
        "import sys; "
        f"sys.path.insert(0, {str(REPO_DIR)!r}); "
        "import onnxruntime as ort; "
        "ort.set_default_logger_severity(0); "
        "from instanthmr.inference import InstantHMR; "
        "print('[TensorRT] Initializing ONNX Runtime session...', flush=True); "
        f"hmr = InstantHMR({str(model_path)!r}, device='tensorrt', focal={focal!r}, max_batch={max_persons}, device_id={device_id}); "
        "print('[TensorRT] Warming up / building engine cache...', flush=True); "
        f"hmr.warmup({max_persons}); "
        "print('[TensorRT] Engine cache ready.', flush=True)"
    )
    print(f"[TensorRT] {msg}", flush=True)
    return _run_build_script(script, "TensorRT cache build", stop_event)


def _run_build_script(script: str, label: str, stop_event: threading.Event) -> bool:
    """Run `script` in a child Python, echoing its output; False if `stop_event` cut it short."""
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    kwargs: dict = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "text": True,
        "bufsize": 1,
        "env": env,
    }
    if sys.platform.startswith("win"):
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

    proc = subprocess.Popen([sys.executable, "-c", script], **kwargs)
    output_lines: list[str] = []

    def _drain_output() -> None:
        if proc.stdout is None:
            return
        for line in proc.stdout:
            output_lines.append(line)
            print(line, end="", flush=True)

    reader = threading.Thread(target=_drain_output, daemon=True)
    reader.start()

    while proc.poll() is None:
        if stop_event.is_set():
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
            return False
        time.sleep(0.1)

    reader.join(timeout=2)
    if proc.returncode != 0:
        err = "".join(output_lines).strip()
        raise RuntimeError(err.splitlines()[-1] if err else f"{label} failed (exit {proc.returncode})")
    return True


def ensure_migraphx_cache(
    model_path: Path, detector: str, det_conf: float, focal: float | None, max_persons: int,
    notify: Callable[[str], None], stop_event: threading.Event, device_id: int = 0,
) -> bool:
    """Compile the pose model and detector for MIGraphX in a child process on first use, so the GUI keeps running."""
    cache = MODELS_DIR / "migraphx_cache"
    cache.mkdir(parents=True, exist_ok=True)
    markers = [cache / f"{model_path.stem}-b{max_persons}-gpu{device_id}.ready",
               cache / f"rfdetr-{detector}-b{max_persons}-gpu{device_id}.ready"]
    if all(m.exists() for m in markers):    # a marker per model, detector, batch size and GPU
        return True

    msg = "Preparing the models for your GPU (first time only, can take a few minutes)..."
    notify(msg)
    script = (
        "import sys; "
        f"sys.path.insert(0, {str(REPO_DIR)!r}); "
        "import numpy as np; "
        "from pathlib import Path; "
        "from instanthmr.inference import InstantHMR; "
        "from instanthmr.detector import make_detector; "
        "print('[MIGraphX] Compiling the pose model...', flush=True); "
        f"hmr = InstantHMR({str(model_path)!r}, device='migraphx', focal={focal!r}, max_batch={max_persons}, device_id={device_id}); "
        f"hmr.warmup({max_persons}); "
        "print('[MIGraphX] Compiling the detector...', flush=True); "
        f"det = make_detector({detector!r}, {det_conf!r}, {max_persons}, device='migraphx', device_id={device_id}); "
        "det(np.zeros((288, 288, 3), np.uint8)); "
        f"[Path(m).touch() for m in {[str(m) for m in markers]!r}]; "
        "print('[MIGraphX] Models ready.', flush=True)"
    )
    print(f"[MIGraphX] {msg}", flush=True)
    return _run_build_script(script, "MIGraphX model build", stop_event)
