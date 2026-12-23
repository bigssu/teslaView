"""Is everything installed? The runner asks before the first stage."""

import diffusers  # noqa: F401
import gpu
import torch
import transformers  # noqa: F401


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch finds no NVIDIA graphics card; update its driver")
    for name in gpu.WEIGHTS:
        gpu.folder(name)
    for name in ("Depth-Anything-3", "Difix3D"):
        if not (gpu.THIRD_PARTY / name / ".commit").exists():
            raise RuntimeError(f"third_party/{name} is missing: run ai/setup.ps1")
    return None, []
