"""Single-step diffusion repair of a rendered image: Difix with a reference photo (pipeline/genfill/difix.py).

args: prompt, timestep, seed, has_ref. arrays: RGB uint8 render [H, W, 3], sides multiples of 64, and the
reference photo of the same size. Returns RGB uint8 [H, W, 3].

Neither VAE slicing nor tiling may be switched on: the decoder reads the encoder's activations of the whole
image, and both would hand it those of a part. Decoding the render alone is what saves memory here.
"""

import functools
import sys

import gpu
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(gpu.THIRD_PARTY / "Difix3D/src"))
from pipeline_difix import DifixPipeline  # noqa: E402

gpu.cap_memory()
pipe = DifixPipeline.from_pretrained(str(gpu.folder("difix")), torch_dtype=torch.float16)
pipe.set_progress_bar_config(disable=True)
pipe.to("cuda")
decode, decoder = pipe.vae.decode, pipe.vae.decoder


def decode_render(z, *args, **kw):
    """The network sees render and reference as a pair; only the render's half is decoded."""
    skip = decoder.incoming_skip_acts
    if z.shape[0] != 1:
        raise ValueError("expected one render")
    decoder.incoming_skip_acts = [x[:1] for x in skip]
    try:
        return decode(z, *args, **kw)
    finally:
        decoder.incoming_skip_acts = skip


pipe.vae.decode = decode_render


@functools.lru_cache
@torch.no_grad()
def embedding(prompt):
    return pipe.encode_prompt([prompt], "cuda", 1, False)[0]


@torch.no_grad()
def run(args, render, ref=None):
    h, w = render.shape[:2]
    if h % 64 or w % 64 or (ref is not None and ref.shape != render.shape):
        raise ValueError(f"image sides must be multiples of 64 and equal: {render.shape}, {None if ref is None else ref.shape}")
    out = pipe(
        prompt_embeds=embedding(args["prompt"]),
        image=Image.fromarray(render),
        ref_image=Image.fromarray(ref) if args["has_ref"] else None,
        height=h,
        width=w,
        num_inference_steps=1,
        timesteps=[int(args["timestep"])],
        guidance_scale=0.0,
        generator=torch.Generator("cpu").manual_seed(args["seed"]),
        output_type="np",
    ).images[0]
    return None, [np.clip(out * 255 + 0.5, 0, 255).astype(np.uint8)]
