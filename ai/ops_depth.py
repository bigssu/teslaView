"""Depth networks (pipeline/depth/models.py). Scale, resampling and filtering are the caller's.

args: model, keep (the images of each sequence whose depth is wanted).
arrays: RGB uint8 [n, images, h, w, 3], h and w multiples of 14; then, for posed sequences, world-to-camera
float32 [n, images, 4, 4] and K float32 [n, images, 3, 3] (pixel centres at .5).
Returns depth float32 [n, len(keep), h, w] and, from a posed da3-large-1.1, its own world-to-camera poses
float32 [n, images, 3 or 4, 4], whose scale is also that of the depth. da3metric-large (one image per sequence)
returns depth for a focal length of 300 pixels.
"""

import functools
import sys

import gpu
import torch

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CONFIG = {"da3-large-1.1": "da3-large", "da3metric-large": "da3metric-large"}
gpu.cap_memory()


@functools.lru_cache
def load(model):
    # The package's API module pulls in viewers and exporters; its network alone needs none of them.
    sys.path.insert(0, str(gpu.THIRD_PARTY / "Depth-Anything-3/src"))
    from depth_anything_3.cfg import create_object, load_config
    from depth_anything_3.registry import MODEL_REGISTRY
    from safetensors.torch import load_model

    net = create_object(load_config(MODEL_REGISTRY[CONFIG[model]]))
    missing, _ = load_model(torch.nn.ModuleDict({"model": net}), gpu.folder(model) / "model.safetensors", strict=False)
    if missing:
        print(f"{model}: no weights for {sorted(missing)}", file=sys.stderr)
    return net.cuda().eval()


def relative(w2c):
    """Poses relative to each sequence's first camera, in units of the median camera distance."""
    from depth_anything_3.utils.geometry import affine_inverse

    w2c = w2c @ affine_inverse(w2c[:, :1])
    distance = affine_inverse(w2c)[..., :3, 3].norm(dim=-1).median(dim=-1).values.clamp(min=0.1)
    w2c[..., :3, 3] /= distance[:, None, None]
    return w2c


def depth_anything(net, images, keep, w2c=None, k=None):
    n, count, h, w = images.shape[:4]
    x = gpu.normalised(images, MEAN, STD)
    if w2c is not None:
        w2c, k = relative(torch.from_numpy(w2c).cuda()), torch.from_numpy(k).cuda()
    with torch.autocast("cuda", torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16):
        out = net(x, w2c, k, [], False, False, "first")
    depth = out["depth"].reshape(n, count, h, w)[:, keep].float().cpu()
    return [depth] if w2c is None else [depth, out["extrinsics"].float().cpu()]


def run(args, images, *cameras):
    model = args["model"]
    net = load(model)

    @torch.inference_mode()
    def piece(s):
        return depth_anything(net, images[s], args["keep"], *(c[s] for c in cameras))

    if model == "da3metric-large":
        # One by one: the network replaces the sky's depth by a statistic of its whole batch.
        parts = [piece(slice(i, i + 1)) for i in range(len(images))]
    else:
        parts = gpu.in_pieces(piece, len(images), model)
    return None, [torch.cat(p).numpy() for p in zip(*parts)]
