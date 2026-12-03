"""The released InstantHMR models and their download from the Hugging Face Hub."""
from __future__ import annotations

from pathlib import Path

REPO_ID = "momolesang/InstantHMR"

MODELS = {
    "nano": "instanthmr-nano.onnx",
    "tiny": "instanthmr-tiny.onnx",
    "small": "instanthmr-small.onnx",
    "medium": "instanthmr-medium.onnx",
    "medium-commercial": "instanthmr-medium-commercial.onnx",
}
DEFAULT_MODEL = "medium"
DEFAULT_FIT = 2
BODY = "mhr-body.onnx"


MODELS_DIR = Path(__file__).resolve().parents[2] / "models"


def _progress_bar(progress):
    """A tqdm class that also hands (bytes done, bytes total) to `progress`."""
    from tqdm.auto import tqdm

    seen = {"done": 0, "total": 0}    # newer hubs count bytes on a bar without a total, next to the file's bar

    class _Reporting(tqdm):
        def update(self, n=1):
            shown = super().update(n)
            seen["total"] = max(seen["total"], self.total or 0)
            seen["done"] = max(seen["done"], self.n)
            if seen["total"]:
                progress(min(seen["done"], seen["total"]), seen["total"])
            return shown

    return _Reporting


def _download(filename: str, progress=None) -> Path:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    target = MODELS_DIR / filename
    if target.exists():
        return target
    from huggingface_hub import hf_hub_download

    extra = {"tqdm_class": _progress_bar(progress)} if progress is not None else {}
    return Path(hf_hub_download(REPO_ID, filename, local_dir=str(MODELS_DIR), **extra))


def resolve_model(model: str | Path, fit: int = 0, progress=None) -> Path:
    """A local `.onnx` path, or a model name downloaded once into the Hugging Face cache. `fit` (1 or 2) picks
    that model's graph with the kinematic fit on 1 or 2 crops per person; 0 the network alone. `progress`, if
    given, is called with (bytes done, bytes total) while a download runs."""
    path = Path(model)
    if path.suffix == ".onnx":
        if not path.exists():
            raise FileNotFoundError(f"model not found: {path}")
        return path
    if str(model) not in MODELS:
        raise ValueError(f"unknown model {model!r}: choose one of {', '.join(MODELS)} or pass an .onnx path")
    if fit not in (0, 1, 2):
        raise ValueError(f"fit must be 0, 1 or 2, got {fit}")
    name = MODELS[str(model)]
    return _download(name.replace(".onnx", f"-fit{fit}.onnx") if fit else name, progress)


def resolve_body(model_path: Path) -> Path:
    """The MHR body graph: next to a local model if there is one, else in `models/`."""
    local = Path(model_path).with_name(BODY)
    if local.exists():
        return local
    models_body = MODELS_DIR / BODY
    return models_body if models_body.exists() else _download(BODY)
