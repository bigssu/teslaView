"""Stand-in networks for a run of the whole program on a synthetic drive without a GPU.

Copy these files over `ai/ops_*.py` in a test installation and set
  ORACLE_CLIPS   the folder made by `ds-synth clips`
  ORACLE_SYNTH   the ds-synth program
  ORACLE_REF     pipeline/depth of the original dashsplat (its virtual views)
The answers come from the drive's truth. A request does not say which picture it is about, but the
stages ask in the order of the keyframes: use them only for uninterrupted stages.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

CAMS = ["front", "back", "left_pillar", "right_pillar", "left_repeater", "right_repeater"]
HOME = Path(__file__).resolve().parents[1]
keyframes = max(HOME.glob("drives/*/*/depth/keyframes.json"), key=lambda p: p.stat().st_mtime)
WS = keyframes.parents[1]
DRIVE = WS.parent / "drive"
TRUTH = HOME / "oracle" / WS.name
ORDER = [(c, e["n"]) for c in CAMS for e in json.loads(keyframes.read_text())["frames"][c]]

if not (TRUTH / "done").exists() or (TRUTH / "depth/keyframes.json").read_text() != keyframes.read_text():
    (TRUTH / "depth").mkdir(parents=True, exist_ok=True)
    (TRUTH / "depth/keyframes.json").write_text(keyframes.read_text())
    subprocess.run([os.environ["ORACLE_SYNTH"], "ai", TRUTH, os.environ["ORACLE_CLIPS"]], check=True, stdout=sys.stderr)
    (TRUTH / "done").touch()


def mask(kind, k):
    cam, n = ORDER[k]
    return cv2.imread(str(TRUTH / f"masks/{kind}/{cam}/{n:06d}.png"), cv2.IMREAD_UNCHANGED)


_views = {}


def views(cam):
    """The virtual views of a camera: grid pixel, factor from grid depth to view depth, focal length."""
    if cam not in _views:
        os.environ["RS"] = str(DRIVE)
        sys.path.insert(0, os.environ["ORACLE_REF"])
        import rscommon as rs

        c = rs.load_rig()[cam]
        w, h = 724, 469
        x, y = np.meshgrid((np.arange(w) + 0.5) * c.width / w, (np.arange(h) + 0.5) * c.height / h)
        ray = np.nan_to_num(c.unproject(np.stack([x, y], -1)))[..., 2]
        out = []
        for v in rs.default_views(c, 518):
            mx, my, _ = rs.crig.undistort_maps(c, v.K, v.size, v.R)
            gx = np.clip(((mx + 0.5) * w / c.width).astype(int), 0, w - 1)
            gy = np.clip(((my + 0.5) * h / c.height).astype(int), 0, h - 1)
            out.append((gy, gx, 1 / np.maximum(ray[gy, gx], 0.02) / v.ray_norm, (v.K[0, 0] + v.K[1, 1]) / 2))
        _views[cam] = out
    return _views[cam]


def depth(k):
    """Depth of all views of keyframe k, metres; the sky is far away."""
    cam, n = ORDER[k]
    z = np.load(TRUTH / f"depth/{cam}/{n:06d}.npy").astype(np.float32)
    z[z <= 0] = 400
    return np.stack([(z[gy, gx] * f).astype(np.float32) for gy, gx, f, _ in views(cam)]), [v[3] for v in views(cam)]
