import numpy as np


def run(args, crops):
    scores = np.full((len(crops), len(args["labels"])), 0.01, np.float32)
    scores[:, next(i for i, s in enumerate(args["labels"]) if " car" in s)] = 0.9
    return None, [scores]
