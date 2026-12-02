#!/usr/bin/env bash
# Linux launcher: sets up .venv on the first run, then starts HMR_FBT. Set HMR_GPU=nvidia, amd or cpu to override detection.
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -f .venv/.hmr_fbt_ready ]; then
    command -v uv >/dev/null || { echo "uv is needed for the first-time setup: https://docs.astral.sh/uv/"; exit 1; }
    python3 -c "import sys; assert sys.version_info >= (3, 11)" 2>/dev/null || { echo "Python 3.11 or newer is needed."; exit 1; }
    python3 -c "import tkinter" 2>/dev/null || { echo "Python's Tk is missing: install your distribution's python3-tkinter package."; exit 1; }

    gpu="${HMR_GPU:-}"
    if [ -z "$gpu" ]; then
        vendors="$(cat /sys/class/drm/card*/device/vendor 2>/dev/null || true)"
        if grep -q 0x10de <<<"$vendors"; then gpu=nvidia; elif grep -q 0x1002 <<<"$vendors"; then gpu=amd; else gpu=cpu; fi
    fi
    echo "First-time setup for GPU type: $gpu"

    uv venv --allow-existing --python "$(command -v python3)" .venv    # the system Python: its Tk renders proper fonts
    common="$(grep -vE '^(onnxruntime|tensorrt)' requirements.txt)"
    case "$gpu" in
        nvidia)
            uv pip install --python .venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cu128
            uv pip install --python .venv/bin/python -r requirements.txt ;;
        amd)
            ldconfig -p | grep libmigraphx_c.so >/dev/null ||
                echo "Note: the MIGraphX backend needs your distribution's migraphx package (ROCm 7.1). Without it, use CPU."
            uv pip install --python .venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cpu
            uv pip install --python .venv/bin/python -r <(echo "$common") onnxruntime-migraphx ;;
        cpu)
            uv pip install --python .venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cpu
            uv pip install --python .venv/bin/python -r <(echo "$common") "onnxruntime==1.26.*" ;;
        *) echo "HMR_GPU must be nvidia, amd or cpu"; exit 1 ;;
    esac
    touch .venv/.hmr_fbt_ready
fi

exec .venv/bin/python -m hmr_fbt "$@"
