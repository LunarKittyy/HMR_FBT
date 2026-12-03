"""RF-DETR person detector."""
from __future__ import annotations

import logging
import threading
import warnings

import cv2
import numpy as np
from PIL import Image

VARIANTS = {"nano": "RFDETRNano", "small": "RFDETRSmall", "medium": "RFDETRMedium",
            "base": "RFDETRBase", "large": "RFDETRLarge"}
COCO_PERSON = 1


def _torch_device(torch, index: int = 0) -> str:
    """CUDA only when this torch build ships kernels for the GPU (e.g. cu128 wheels skip pre-Turing cards), else CPU."""
    if not torch.cuda.is_available() or index >= torch.cuda.device_count():
        return "cpu"
    if torch.version.hip:                                    # ROCm build: arch names are gfx targets
        arch = torch.cuda.get_device_properties(index).gcnArchName.split(":")[0]
        if arch in torch.cuda.get_arch_list():
            return f"cuda:{index}"
        print(f"PyTorch has no kernels for this GPU ({arch}); running the person detector on CPU.")
        return "cpu"
    major, minor = torch.cuda.get_device_capability(index)
    for arch in torch.cuda.get_arch_list():
        kind, _, cc = arch.partition("_")
        if not cc.isdigit():
            continue
        a_major, a_minor = int(cc[:-1]), int(cc[-1])
        if (kind == "sm" and a_major == major and a_minor <= minor) or (kind == "compute" and (a_major, a_minor) <= (major, minor)):
            return f"cuda:{index}"
    print(f"PyTorch has no kernels for this GPU (sm_{major}{minor}); running the person detector on CPU.")
    return "cpu"


class PersonDetector:
    """Returns `(boxes (N, 4) x1 y1 x2 y2, scores (N,))` for the people in an RGB frame, best first."""

    def __init__(self, variant: str = "medium", confidence: float = 0.5, max_persons: int = 4, device_id: int = 0):
        import os
        from .models import MODELS_DIR

        rf_dir = MODELS_DIR / "rfdetr"
        rf_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("RF_HOME", str(rf_dir))
        os.environ.setdefault("TORCH_HOME", str(MODELS_DIR / "torch"))

        import rfdetr
        import torch

        device = _torch_device(torch, device_id)
        if device != "cpu":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True

        logging.getLogger("rf-detr").setLevel(logging.ERROR)
        if variant not in VARIANTS:
            raise ValueError(f"unknown RF-DETR variant {variant!r}: choose one of {', '.join(VARIANTS)}")
        self.model = getattr(rfdetr, VARIANTS[variant])(device=device)
        if hasattr(self.model, "inference"):                # rfdetr >= 1.10
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.model = self.model.inference()
        elif hasattr(self.model, "optimize_for_inference"): # rfdetr < 1.10
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.model.optimize_for_inference()
        self.confidence, self.max_persons = confidence, max_persons
        self._inference_mode = torch.inference_mode
        self.lock = threading.Lock()    # serialises calls when several pipelines share this detector

    def __call__(self, image_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h, w = image_rgb.shape[:2]
        scale_x = scale_y = 1.0
        img_in = image_rgb
        if max(h, w) > 640:
            sc = 640.0 / max(h, w)
            nw, nh = int(round(w * sc)), int(round(h * sc))
            img_in = cv2.resize(image_rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
            scale_x, scale_y = w / nw, h / nh

        with self._inference_mode():
            det = self.model.predict(Image.fromarray(img_in), threshold=self.confidence)
        keep = det.class_id == COCO_PERSON if det.class_id is not None else np.zeros(len(det), bool)
        boxes, scores = det.xyxy[keep].astype(np.float32), det.confidence[keep].astype(np.float32)
        if len(boxes) > 0 and (scale_x != 1.0 or scale_y != 1.0):
            boxes[:, [0, 2]] *= scale_x
            boxes[:, [1, 3]] *= scale_y
        order = np.argsort(-scores)[: self.max_persons]
        return boxes[order], scores[order]


def _child_env() -> dict:
    """The environment for a child Python that imports this package the way the app does."""
    import os
    import sys

    return dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))


def export_onnx(variant: str, in_process: bool = False) -> "Path":
    """RF-DETR exported once to models/rfdetr/rfdetr-<variant>.onnx with torch on the CPU, in a child process so
    torch and its CUDA libraries never load into the app."""
    import os
    import shutil
    import subprocess
    import sys

    from .models import MODELS_DIR

    if variant not in VARIANTS:
        raise ValueError(f"unknown RF-DETR variant {variant!r}: choose one of {', '.join(VARIANTS)}")
    rf_dir = MODELS_DIR / "rfdetr"
    target = rf_dir / f"rfdetr-{variant}.onnx"
    if target.exists():
        return target
    if not in_process:
        print(f"Exporting the RF-DETR {variant} detector to ONNX (one time)...", flush=True)
        flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform.startswith("win") else {}
        run = subprocess.run([sys.executable, "-c", f"from instanthmr.detector import export_onnx; export_onnx({variant!r}, True)"],
                             env=_child_env(), capture_output=True, text=True, timeout=900, **flags)
        if run.returncode != 0 or not target.exists():
            raise RuntimeError(f"exporting the {variant} detector failed: {(run.stderr or run.stdout).strip()[-500:]}")
        return target
    rf_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("RF_HOME", str(rf_dir))
    import rfdetr

    logging.getLogger("rf-detr").setLevel(logging.ERROR)
    tmp = rf_dir / f"export-{variant}"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        getattr(rfdetr, VARIANTS[variant])(device="cpu").export(output_dir=str(tmp), verbose=False)
    os.replace(next(tmp.glob("*.onnx")), target)
    shutil.rmtree(tmp, ignore_errors=True)
    return target


_PROBE = """
import sys, numpy as np, onnxruntime as ort
from instanthmr.inference import providers_for
o = ort.SessionOptions(); o.enable_mem_pattern = False; o.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
s = ort.InferenceSession(sys.argv[1], o, providers=providers_for(sys.argv[2], device_id=int(sys.argv[3])))
if s.get_providers()[0] == "CPUExecutionProvider":   # ONNX Runtime fell back after a GPU failure
    sys.exit(1)
x, n = s.get_inputs()[0].name, s.get_inputs()[0].shape[2]
for seed in range(3):
    s.run(None, {x: np.random.default_rng(seed).standard_normal((1, 3, n, n), np.float32)})
"""


def gpu_probe_ok(path, device: str, device_id: int) -> bool:
    """Runs the detector once in a child process and caches the verdict: a GPU hang there can't take down the app's device."""
    import json
    import subprocess
    import sys

    cache = path.with_name("gpu_probe.json")
    key = f"{path.stem}:{device}:{device_id}"
    try:
        verdicts = json.loads(cache.read_text())
    except (OSError, ValueError):
        verdicts = {}
    if key not in verdicts:
        env = _child_env()
        flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform.startswith("win") else {}
        try:
            run = subprocess.run([sys.executable, "-c", _PROBE, str(path), device, str(device_id)],
                                 env=env, capture_output=True, timeout=180, **flags)
            verdicts[key] = run.returncode == 0
        except subprocess.TimeoutExpired:
            verdicts[key] = False
        try:
            cache.write_text(json.dumps(verdicts, indent=1))
        except OSError:
            pass
    return verdicts[key]


class OnnxPersonDetector:
    """PersonDetector on ONNX Runtime, for GPUs PyTorch can't drive here (DirectML, MIGraphX) and for the CPU."""

    MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
    STD = np.array([0.229, 0.224, 0.225], np.float32) * 255

    def __init__(self, variant: str = "medium", confidence: float = 0.5, max_persons: int = 4,
                 device: str = "cpu", device_id: int = 0):
        import onnxruntime as ort

        from .inference import providers_for

        path = export_onnx(variant)
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.log_severity_level = 3
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")  # idle threads busy-wait otherwise, starving the other models and the game
        if device == "directml":
            options.enable_mem_pattern = False
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        if device == "tensorrt":                             # the TensorRT engine build is not worth it here
            device = "cuda"
        if device == "directml" and not gpu_probe_ok(path, device, device_id):    # DirectML hangs on some driver and model pairs
            print(f"The {variant} detector does not run correctly on this GPU with DirectML; running it on the CPU.", flush=True)
            device = "cpu"
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=providers_for(device, device_id=device_id))
        self.size = self.session.get_inputs()[0].shape[2]
        self.input_name = self.session.get_inputs()[0].name
        self.confidence, self.max_persons = confidence, max_persons
        self.lock = threading.Lock()
        self.provider = self.session.get_providers()[0]
        self._cpu_session = lambda: ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        self._label = f"{variant} detector on {device}"

    def __call__(self, image_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h, w = image_rgb.shape[:2]
        x = cv2.resize(image_rgb, (self.size, self.size), interpolation=cv2.INTER_LINEAR)   # as RF-DETR: bilinear, no antialias
        x = ((x.astype(np.float32) - self.MEAN) / self.STD).transpose(2, 0, 1)[None]
        feed = {self.input_name: np.ascontiguousarray(x)}
        try:
            dets, logits = self.session.run(["dets", "labels"], feed)
        except Exception as e:
            if self.provider == "CPUExecutionProvider":
                raise
            # a GPU that failed on a real frame anyway
            print(f"The {self._label} failed ({str(e).splitlines()[0][:100]}); switching it to the CPU.", flush=True)
            self.session, self.provider = self._cpu_session(), "CPUExecutionProvider"
            dets, logits = self.session.run(["dets", "labels"], feed)
        scores = 1.0 / (1.0 + np.exp(-np.clip(logits[0, :, COCO_PERSON], -88, 88)))
        keep = np.flatnonzero(scores > self.confidence)
        keep = keep[np.argsort(-scores[keep])][: self.max_persons]
        cx, cy, bw, bh = (dets[0, keep] * np.array([w, h, w, h], np.float32)).T
        boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1).astype(np.float32)
        np.clip(boxes, 0, [w, h, w, h], out=boxes)
        return boxes.reshape(-1, 4), scores[keep].astype(np.float32)


def make_detector(variant: str = "medium", confidence: float = 0.5, max_persons: int = 4,
                  device: str = "cuda", device_id: int = 0):
    """PyTorch on an NVIDIA GPU it has kernels for, ONNX Runtime on the selected device otherwise."""
    import importlib.util

    from .inference import pre_turing_nvidia
    from .models import MODELS_DIR

    if device in ("cuda", "tensorrt") and not pre_turing_nvidia():   # torch's cu128 build can't drive older GPUs, and importing it would clash with the CUDA libraries onnxruntime loaded for them
        import torch

        if _torch_device(torch, device_id) != "cpu" and not torch.version.hip:
            return PersonDetector(variant, confidence, max_persons, device_id)
    if not (MODELS_DIR / "rfdetr" / f"rfdetr-{variant}.onnx").exists() and importlib.util.find_spec("onnx") is None:
        print("The onnx package is missing (pip install onnx), so the detector runs in PyTorch.", flush=True)
        return PersonDetector(variant, confidence, max_persons, device_id)
    return OnnxPersonDetector(variant, confidence, max_persons, device=device, device_id=device_id)
