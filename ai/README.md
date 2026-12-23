# Networks

`worker.py` runs the networks for the Rust stages, one `ops_<name>.py` per request type, one network in video
memory at a time. `setup.ps1` installs everything into `.venv`, `third_party` and the Hugging Face cache
(`%USERPROFILE%\.cache\huggingface`, or `HF_HOME`), then `check.py` runs each network once and prints its time and memory.

    powershell -ExecutionPolicy Bypass -File ai\setup.ps1

| Op | Weights | Licence |
|---|---|---|
| segment | Mask2Former Swin-L, Cityscapes panoptic | code MIT; trained on Cityscapes, **non-commercial** |
| depth | Depth Anything 3 Large 1.1 | code Apache-2.0; card says Apache-2.0, the authors' README CC BY-NC 4.0: treat as **non-commercial** |
| depth (before the car first moves) | Depth Anything 3 Metric Large | Apache-2.0 |
| classify | SigLIP 2 Base | Apache-2.0 |
| difix | Difix, reference-guided, built on SD-Turbo | NVIDIA License, **non-commercial**; Stability AI Community License |

Not needed on Windows: xformers, triton, flash-attn, pycolmap. PyTorch's own attention is used, and Depth Anything 3
is loaded without its API module, the only part that imports viewers and pycolmap.
