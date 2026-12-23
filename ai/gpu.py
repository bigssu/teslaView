"""What the ops share: pinned weights, image normalisation and batches that fit the video memory.

`python gpu.py` downloads all weights into the Hugging Face cache (setup.ps1 runs it).
"""

import json
import sys
from pathlib import Path

import torch
from huggingface_hub import HfApi, constants, snapshot_download
from huggingface_hub.file_download import are_symlinks_supported, repo_folder_name

THIRD_PARTY = Path(__file__).resolve().parents[1] / "third_party"
WEIGHTS = {
    "segment": ("facebook/mask2former-swin-large-cityscapes-panoptic", "544d76fe93971ee046dacae19b6d4f6ecb5d9088"),
    "da3-large-1.1": ("depth-anything/DA3-LARGE-1.1", "0e109ae307c5982f319a67cf6f9f99ccdc0ec97c"),
    "da3metric-large": ("depth-anything/DA3METRIC-LARGE", "4010e39f3634a45bc60553321fb49fb760bd594e"),
    "classify": ("google/siglip2-base-patch16-224", "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"),
    "difix": ("nvidia/difix_ref", "d4830559772a5795c9d136302c5b197d6418d3fb"),
}
# Written when all weights are there: a folder of the cache exists from its first file on.
COMPLETE = THIRD_PARTY / "weights.json"


def folder(name):
    """Local copy of the weights; no network access."""
    repo, revision = WEIGHTS[name]
    try:
        return Path(snapshot_download(repo, revision=revision, local_files_only=True))
    except FileNotFoundError as e:
        raise RuntimeError(f"the weights of {repo} are missing: run ai/setup.ps1") from e


def cap_memory():
    """Windows lets CUDA spill into system memory, many times slower, instead of failing.
    Allow only what is free now, so that too large a batch fails and is halved."""
    free, total = torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(min(1.0, (free + torch.cuda.memory_reserved()) / total * 0.95))


def normalised(images, mean, std, dtype=torch.float32):
    """uint8 [..., h, w, 3] to the network's [..., 3, h, w] on the GPU."""
    x = torch.from_numpy(images).cuda().to(dtype) / 255.0
    x = (x - torch.tensor(mean, device="cuda", dtype=dtype)) / torch.tensor(std, device="cuda", dtype=dtype)
    return x.movedim(-1, -3)


def image_statistics(weights):
    c = json.loads((weights / "preprocessor_config.json").read_text(encoding="utf-8"))
    return c["image_mean"], c["image_std"]


pieces = {}


def in_pieces(run, n, key):
    """[run(slice) ...] over n items. Running out of memory halves the slices, from then on."""
    out, at = [], 0
    while at < n:
        size = min(pieces.get(key, n), n - at)
        try:
            out.append(run(slice(at, at + size)))
            at += size
            continue
        except torch.OutOfMemoryError:
            if size == 1:
                raise
        # Outside the handler: the exception kept the failed batch alive.
        torch.cuda.empty_cache()
        pieces[key] = size // 2
        print(f"{key}: out of video memory, now {size // 2} at a time", file=sys.stderr)
    return out


if __name__ == "__main__":
    for repo, revision in WEIGHTS.values():
        print(repo, flush=True)
        files = HfApi().list_repo_files(repo, revision=revision)
        skip = ["*.h5", "*.msgpack", "*.onnx", "onnx/*", "*.ot"]
        if any(f.endswith(".safetensors") for f in files):
            skip.append("*.bin")
        # The hub notes "supported" before it has tried, so without the right to make links a second download thread
        # fails. Settle the answer for this folder before the threads start.
        are_symlinks_supported(Path(constants.HF_HUB_CACHE) / repo_folder_name(repo_id=repo, repo_type="model"))
        snapshot_download(repo, revision=revision, ignore_patterns=skip)
    COMPLETE.write_text(json.dumps(WEIGHTS), encoding="utf-8")
