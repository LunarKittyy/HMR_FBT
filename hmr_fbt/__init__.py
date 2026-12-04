"""HMR_FBT: live full-body tracking GUI and VRChat OSC streamer powered by InstantHMR."""
import os
import queue
import sys
from pathlib import Path

APP_VERSION = "0.3.0"
ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
REPO_DIR = ROOT_DIR / "InstantHMR"

# pythonw.exe on Windows leaves sys.stdout/sys.stderr as None; libraries such as
# tqdm and huggingface_hub call .write() on them during model downloads/loading.
CONSOLE_QUEUE: queue.Queue[str] = queue.Queue(maxsize=4096)

os.environ.setdefault("RF_HOME", str(MODELS_DIR / "rfdetr"))
os.environ.setdefault("HF_HOME", str(MODELS_DIR / "hf_cache"))
os.environ.setdefault("TORCH_HOME", str(MODELS_DIR / "torch"))

if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))
