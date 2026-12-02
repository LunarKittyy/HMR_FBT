"""GPU enumeration, ONNX Runtime install and TensorRT cache build."""
from __future__ import annotations

import functools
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


@functools.lru_cache(maxsize=None)
def pre_turing_nvidia() -> bool:
    """True when an NVIDIA GPU here is older than Turing (compute capability below 7.5), from nvidia-smi."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=10, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
        return any(float(v) < 7.5 for v in out.split())
    except (OSError, ValueError, subprocess.SubprocessError):
        return False


def effective_device(device: str) -> str:
    """The backend that actually runs: DirectML in place of TensorRT and CUDA on NVIDIA GPUs older than Turing."""
    # TensorRT 10 refuses them, and the CUDA libraries bundled with PyTorch have no kernels for them
    if device in ("tensorrt", "cuda") and sys.platform.startswith("win") and pre_turing_nvidia():
        return "directml"
    return device


def default_device(gpus: list[dict]) -> str:
    """TensorRT on NVIDIA (DirectML before Turing), DirectML for other GPUs on Windows; elsewhere whichever onnxruntime build is installed."""
    if sys.platform.startswith("win"):
        return effective_device("tensorrt") if any(g["vendor_id"] == 0x10DE for g in gpus) else "directml"
    from importlib.metadata import PackageNotFoundError, version

    for dist, device in (("onnxruntime-migraphx", "migraphx"), ("onnxruntime-gpu", "tensorrt")):
        try:
            version(dist)
            return device
        except PackageNotFoundError:
            pass
    return "cpu"


def enumerate_gpus() -> list[dict]:
    """Enumerate hardware GPUs via DXGI on Windows (for DirectML and CUDA device selection)."""
    if not sys.platform.startswith("win"):
        return []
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
                            "dxgi_index": idx,
                            "cuda_index": c_idx,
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


def resolve_device_id(device: str, selection: str, gpus: list[dict]) -> int:
    if device == "cpu":
        return 0
    sel = selection
    if not sel or sel == AUTO_GPU_LABEL:
        return 0
    for g in gpus:
        if g["label"] == sel:
            if device == "directml":
                return g["dxgi_index"]
            if device in ("tensorrt", "cuda"):
                if g["cuda_index"] is None:
                    raise RuntimeError(
                        f"Selected GPU '{g['name']}' does not support CUDA. "
                        "Switch Inference backend to DirectML or select Auto / an NVIDIA GPU."
                    )
                return g["cuda_index"]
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

    print(f"[TensorRT] {msg}", flush=True)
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
        raise RuntimeError(err.splitlines()[-1] if err else f"TensorRT cache build failed (exit {proc.returncode})")
    return True
