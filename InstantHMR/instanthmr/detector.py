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
