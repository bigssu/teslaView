"""Crop classification: SigLIP 2 (pipeline/movers/classifier.py).

args: labels (whole sentences), size. arrays: RGB uint8 [n, size, size, 3].
Returns float32 [n, len(labels)]: how well each label fits, softmax over the labels.
"""

import functools

import gpu
import torch
from torch.nn.functional import normalize
from transformers import AutoModel, AutoTokenizer

weights = gpu.folder("classify")
gpu.cap_memory()
statistics = gpu.image_statistics(weights)
net = AutoModel.from_pretrained(weights).cuda().eval()
tokenizer = AutoTokenizer.from_pretrained(weights)


@functools.lru_cache
@torch.inference_mode()
def text_features(labels):
    text = tokenizer(list(labels), padding="max_length", max_length=64, truncation=True, return_tensors="pt").to("cuda")
    return normalize(net.text_model(**text).pooler_output, dim=-1)


@torch.inference_mode()
def run(args, crops):
    text = text_features(tuple(args["labels"]))

    def scores(s):
        features = net.vision_model(pixel_values=gpu.normalised(crops[s], *statistics)).pooler_output
        return ((normalize(features, dim=-1) @ text.T) * net.logit_scale.exp()).softmax(-1).cpu()

    return None, [torch.cat(gpu.in_pieces(scores, len(crops), "classify")).numpy()]
