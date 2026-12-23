"""Compare a calibrated rig.json with the true one of a synthetic drive.
usage: compare_calibration.py <truth rig.json> <rig.json>"""
import json, sys
import numpy as np

true, got = (json.load(open(p))["cameras"] for p in sys.argv[1:3])


def rays(c):
    """Ego directions of a grid of pixels within the well observed part of the picture."""
    fx, fy, cx, cy, *k = c["params"]
    w, h = c["width"], c["height"]
    u, v = np.meshgrid(np.linspace(0.05, 0.95, 19) * w, np.linspace(0.1, 0.9, 13) * h)
    x, y = (u.ravel() - cx) / fx, (v.ravel() - cy) / fy
    r = np.hypot(x, y)
    t = r.copy()
    for _ in range(50):
        t2 = t * t
        f = t * (1 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3])))) - r
        d = 1 + t2 * (3 * k[0] + t2 * (5 * k[1] + t2 * (7 * k[2] + t2 * 9 * k[3])))
        t = t - f / d
    s = np.where(r > 1e-9, np.sin(t) / np.maximum(r, 1e-9), 1)
    d = np.stack([x * s, y * s, np.cos(t)], 1)
    return d, np.array(c["T_ego_cam"])[:3]


for n, c in true.items():
    (a, pa), (b, pb) = rays(c), rays(got[n])
    # as pixels of the true camera at its centre
    ang = np.linalg.norm(a @ pa[:, :3].T - b @ pb[:, :3].T, axis=1) * c["params"][0]
    dp = (pb[:, 3] - pa[:, 3]) * 100
    dt = (got[n]["time_offset_s"] - c["time_offset_s"]) * 1e3
    ro = ((got[n].get("rs_readout_s") or 0) - (c.get("rs_readout_s") or 0)) * 1e3
    print(f"{n:15s} rays px p50 {np.median(ang):.2f} max {ang.max():.2f}  position cm {np.round(dp, 1)}  clock {dt:+.2f} ms  readout {ro:+.2f} ms")
