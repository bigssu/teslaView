"""Panoptic segmentation: Mask2Former Swin-L, Cityscapes classes (network part of pipeline/masks/seg.py).

args: min_score. arrays: RGB uint8 [n, h, w, 3].
Returns the queries whose best class scores above min_score: image index and class (int64 [k]), score
(float32 [k]) and mask logits (float16 [k, h/4, w/4]).
"""

import gpu
import torch
from transformers import Mask2FormerForUniversalSegmentation

weights = gpu.folder("segment")
gpu.cap_memory()
statistics = gpu.image_statistics(weights)
net = Mask2FormerForUniversalSegmentation.from_pretrained(weights, torch_dtype=torch.float16).cuda().eval()


@torch.inference_mode()
def forward(images, min_score):
    out = net(pixel_values=gpu.normalised(images, *statistics, torch.float16))
    # The last class is "nothing".
    score, label = out.class_queries_logits.float().softmax(-1)[..., :-1].max(-1)
    image, query = torch.nonzero(~(score <= min_score), as_tuple=True)  # keeps NaN, which the caller rejects
    masks = out.masks_queries_logits[image, query]
    return [a.cpu() for a in (image, label[image, query], score[image, query], masks)]


def run(args, images):
    def piece(s):
        image, *rest = forward(images[s], args["min_score"])
        return [image + s.start, *rest]

    return None, [torch.cat(p).numpy() for p in zip(*gpu.in_pieces(piece, len(images), "segment"))]
