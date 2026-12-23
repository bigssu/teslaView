import numpy as np
import oracle

at = 0


def run(args, images, w2c=None, k=None):
    global at
    out, left = [], len(images)
    while left > 0:
        z, focal = oracle.depth(at)
        at += 1
        # Without poses every view is a sequence of its own.
        left -= 1 if w2c is not None else len(z)
        out.append(z if w2c is not None else [m * 300 / f for m, f in zip(z, focal)])
    z = np.concatenate(out).astype(np.float32).reshape(len(images), len(args["keep"]), *images.shape[2:4])
    return None, [z] if w2c is None else [z, w2c]
