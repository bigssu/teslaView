"""Runs every network once on noise, at the sizes the pipeline uses; reports seconds and peak video memory."""

import gc
import importlib
import sys
import time

import numpy as np
import torch

noise = lambda *shape: np.random.default_rng(0).integers(0, 256, shape, np.uint8)
poses = np.tile(np.eye(4, dtype=np.float32), (4, 5, 1, 1))
poses[:, :, 2, 3] = np.arange(5)  # one metre apart
k = np.tile(np.array([[300, 0, 259], [0, 300, 168], [0, 0, 1]], np.float32), (4, 5, 1, 1))
CASES = [
    ("segment", {"min_score": 0.5}, [noise(4, 469, 724, 3)]),
    ("depth", {"model": "da3-large-1.1", "keep": [0]}, [noise(4, 5, 336, 518, 3), poses, k]),
    ("depth", {"model": "da3metric-large", "keep": [0]}, [noise(2, 1, 336, 518, 3)]),
    ("classify", {"labels": ["This is a photo of a car.", "This is a photo of a van."], "size": 224}, [noise(8, 224, 224, 3)]),
    ("difix", {"prompt": "remove degradation", "timestep": 199, "seed": 0, "has_ref": True}, [noise(576, 1024, 3)] * 2),
]

print(torch.cuda.get_device_name(), torch.__version__)
for op, args, arrays in CASES:
    run = importlib.import_module("ops_" + op).run
    run(args, *arrays)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    out = run(args, *arrays)[1]
    seconds, peak = time.perf_counter() - start, torch.cuda.max_memory_reserved() / 2**30
    if not all(np.isfinite(a).all() for a in out):
        raise SystemExit(f"{op}: the network returned invalid numbers")
    print(f"{op:9} {str(arrays[0].shape):22} {seconds:6.2f} s {peak:5.1f} GB", flush=True)
    del run
    sys.modules.pop("ops_" + op)
    gc.collect()
    torch.cuda.empty_cache()
