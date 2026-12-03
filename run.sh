#!/usr/bin/env bash
# Linux launcher: sets up .venv on the first run, then starts HMR_FBT. Set HMR_GPU=nvidia, amd or cpu to override detection.
set -euo pipefail
cd "$(dirname "$0")"

PY=.venv/bin/python

detect_gpu() {
    local gpu="${HMR_GPU:-}"
    if [ -z "$gpu" ]; then
        local vendors
        vendors="$(cat /sys/class/drm/card*/device/vendor 2>/dev/null || true)"
        if grep -q 0x10de <<<"$vendors"; then gpu=nvidia
        elif grep -q 0x1002 <<<"$vendors"; then gpu=amd
        else gpu=cpu; fi
    fi
    echo "$gpu"
}

# The ONNX Runtime execution providers in .venv, empty when onnxruntime is not installed yet.
ort_providers() {
    "$PY" -c 'import onnxruntime; print(" ".join(onnxruntime.get_available_providers()))' 2>/dev/null || true
}

has_migraphx() {
    case " $(ort_providers) " in *" MIGraphXExecutionProvider "*) return 0 ;; esac
    return 1
}

MIGRAPHX_TRIED=0
install_migraphx() {
    # onnxruntime-migraphx is a full ONNX Runtime build (not a plugin), so exactly one may live in the venv:
    # it replaces any CPU/GPU build installed earlier. There is no 1.26 build of it, which is why it is
    # installed unpinned while the other backends stay on 1.26.
    MIGRAPHX_TRIED=1
    uv pip uninstall --python "$PY" onnxruntime onnxruntime-gpu onnxruntime-directml >/dev/null 2>&1 || true
    if uv pip install --python "$PY" onnxruntime-migraphx; then
        return 0
    fi
    echo "onnxruntime-migraphx could not be installed: it ships manylinux_2_34 wheels only, so it needs"
    echo "x86_64 Linux with glibc 2.34 or newer (Ubuntu 22.04 and up). Installing the CPU runtime instead."
    uv pip install --python "$PY" "onnxruntime==1.26.*"
    return 1
}

gpu="$(detect_gpu)"

if [ ! -f .venv/.hmr_fbt_ready ]; then
    command -v uv >/dev/null || { echo "uv is needed for the first-time setup: https://docs.astral.sh/uv/"; exit 1; }
    python3 -c "import sys; assert sys.version_info >= (3, 11)" 2>/dev/null || { echo "Python 3.11 or newer is needed."; exit 1; }
    python3 -c "import tkinter" 2>/dev/null || { echo "Python's Tk is missing: install your distribution's python3-tkinter package."; exit 1; }

    echo "First-time setup for GPU type: $gpu"

    uv venv --allow-existing --python "$(command -v python3)" .venv    # the system Python: its Tk renders proper fonts

    # requirements.txt minus the GPU-specific ONNX Runtime and TensorRT lines: this script installs those itself.
    req_common="$(mktemp)"
    trap 'rm -f "$req_common"' EXIT
    grep -vE '^(onnxruntime|tensorrt)' requirements.txt > "$req_common"

    case "$gpu" in
        nvidia)
            uv pip install --python "$PY" torch torchvision --index-url https://download.pytorch.org/whl/cu128
            uv pip install --python "$PY" -r requirements.txt ;;
        amd)
            ldconfig -p | grep libmigraphx_c.so >/dev/null ||
                echo "Note: the MIGraphX backend needs your distribution's migraphx package (ROCm 7.1). Without it, use CPU."
            uv pip install --python "$PY" torch torchvision --index-url https://download.pytorch.org/whl/cpu
            uv pip install --python "$PY" -r "$req_common"
            install_migraphx || true ;;
        cpu)
            uv pip install --python "$PY" torch torchvision --index-url https://download.pytorch.org/whl/cpu
            uv pip install --python "$PY" -r "$req_common" "onnxruntime==1.26.*" ;;
        *) echo "HMR_GPU must be nvidia, amd or cpu"; exit 1 ;;
    esac
    touch .venv/.hmr_fbt_ready
    echo "Runtime installed: $(ort_providers)"
fi

# Repair a venv that does not match the GPU: the marker is only written once, so a venv made before the
# MIGraphX backend existed would otherwise keep running on the CPU for ever.
if [ "$gpu" = amd ] && [ "$MIGRAPHX_TRIED" = 0 ] && ! has_migraphx; then
    command -v uv >/dev/null || { echo "MIGraphX runtime missing from .venv and uv is not on PATH, so it cannot be installed."; exit 1; }
    echo "The MIGraphX runtime is missing from .venv (this venv predates it). Installing onnxruntime-migraphx..."
    install_migraphx || true
fi

exec "$PY" -m hmr_fbt "$@"

