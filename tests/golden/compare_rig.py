"""Rig solver against the original's Ceres program on a made-up drive.

python compare_rig.py <original rig_ba> <examples/rig>"""

import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

rng = np.random.default_rng(3)
B0 = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0.0]])
YAW, PITCH = [0, 180, 64, -64, 148, -148], [-3, -32, -5, -5, -5, -5]
POS = np.array([[1.96, 0, 1.44], [-0.9, 0, 0.95], [1.12, 0.87, 1.27], [1.12, -0.87, 1.27], [2.5, 0.9, 0.9], [2.5, -0.9, 0.9]])
B = Rot.from_euler("ZY", np.c_[YAW, -np.array(PITCH)], degrees=True).as_matrix() @ B0
F = np.array([3639, 460, 810, 810, 820, 820.0])
SIZE = np.array([[2896, 1876]] + [[1448, 938]] * 5, float)
mean = np.c_[F, F, SIZE / 2, np.zeros((6, 7)), POS, np.zeros((6, 2))]
sigma = np.tile([0, 0, 35, 35, 0.25, 0.08, 0.01, 0.01, 0.25, 0.25, 0.35, 0.25, 0.12, 0.15, 0.01, 0.008], (6, 1))
sigma[:, :2] = F[:, None] * 0.35
true = mean + sigma * rng.normal(0, 0.08, mean.shape)
true[:, 1] = true[:, 0] * 1.001
true[:, 6:8] = 0
true[0, [5, 14]] = 0
true[:, 15] = 0.014
n = 40
yaw = 0.3 * np.sin(np.arange(n) / 9)
xy = np.cumsum(np.c_[np.cos(yaw), np.sin(yaw)], 0) * 0.9
base = np.c_[xy, yaw, 8 * np.cos(yaw), 8 * np.sin(yaw), np.gradient(yaw) * 8.9]
off = np.c_[rng.normal(0, 0.004, (n, 2)), rng.normal(0, 0.004, n), rng.normal(0, 0.03, (n, 3))]
P = np.c_[rng.uniform(-15, 55, 4000), rng.uniform(-25, 25, 4000), rng.uniform(-1, 9, 4000)]
dt = rng.uniform(-0.01, 0.01, (n, 6))


def project(k, c, X, v):
    p = true[c]
    tau = dt[k, c] + p[14] + p[15] * (v / SIZE[c, 1] - 0.5)
    R = Rot.from_euler("z", (base[k, 2] + tau * base[k, 5])[:, None]) * Rot.from_rotvec(off[k, :3])
    t = np.r_[base[k, :2], 0] + off[k, 3:] + np.c_[tau * base[k, 3], tau * base[k, 4], 0 * tau]
    d = R.inv().apply(X - t) - p[11:14]
    d = d @ B[c] @ Rot.from_rotvec(p[8:11]).as_matrix()
    rho = np.hypot(d[:, 0], d[:, 1])
    th = np.arctan2(rho, d[:, 2])
    s = th * (1 + th**2 * (p[4] + th**2 * p[5])) / rho
    return p[:2] * d[:, :2] * s[:, None] + p[2:4], d[:, 2]


rows = []
for k in range(n):
    for c in range(6):
        uv, z = project(k, c, P, np.full(len(P), SIZE[c, 1] / 2))
        for _ in range(4):
            uv, z = project(k, c, P, uv[:, 1])
        ok = (z > 0.5) & np.all((uv > 5) & (uv < SIZE[c] - 5), 1) & (np.linalg.norm(P[:, :2] - base[k, :2], axis=1) < 25)
        i = np.flatnonzero(ok)
        i = rng.choice(i, min(len(i), 110), replace=False)
        noise = rng.normal(0, 0.4, (len(i), 2)) + (rng.random((len(i), 1)) < 0.03) * rng.normal(0, 30, (len(i), 2))
        rows.append(np.c_[np.full(len(i), k), np.full(len(i), c), i, np.full(len(i), dt[k, c]), uv[i] + noise])
obs = np.concatenate(rows)
use, count = np.unique(obs[:, 2], return_counts=True)
obs = obs[np.isin(obs[:, 2], use[count >= 3])]
use, obs[:, 2] = np.unique(obs[:, 2], return_inverse=True)
pts = P[use.astype(int)] + rng.normal(0, 0.3, (len(use), 3))
obs = obs[np.lexsort((obs[:, 0], obs[:, 2]))]

with tempfile.TemporaryDirectory() as td:
    for mode in (0, 1, 2):
        sig = np.tile([0.035, 0.035, 0.013, 0.28, 0.28, 0.45], (n, 1))
        cam = mean
        if mode == 2:
            sig[:] = 1e6
            sig[0] = 1e-8
            cam = true
        edges = []
        for a in range(n - 1 if mode == 1 else 0):
            d = xy[a + 1] - xy[a]
            s = np.hypot(*d)
            edges.append([a, a + 1, *d, (yaw[a] + yaw[a + 1]) / 2, s, 0.018 + 0.016 * s, 0.018 + 0.008 * s])
        f = Path(td) / "ba.txt"
        with open(f, "w") as o:
            print(6, n, len(pts), len(obs), 40, 1.6, mode, 4, len(edges), file=o)
            np.savetxt(o, np.c_[cam, B.reshape(6, 9), mean, sigma, SIZE[:, 1]], fmt="%.12g")
            np.savetxt(o, np.c_[base, np.zeros((n, 6)), sig], fmt="%.12g")
            np.savetxt(o, np.array(edges).reshape(-1, 8), fmt=["%d", "%d"] + ["%.12g"] * 6)
            np.savetxt(o, pts, fmt="%.12g")
            np.savetxt(o, obs, fmt=["%d", "%d", "%d", "%.10g", "%.8f", "%.8f"])
        out = []
        for i, exe in enumerate(sys.argv[1:3]):
            r = subprocess.run([exe, f, f"{td}/{i}.bin"], check=True, capture_output=True, text=True)
            print(["ceres", "rust "][i], r.stdout.strip())
            out.append(np.fromfile(f"{td}/{i}.bin"))
        a, b = [(x[:96].reshape(6, 16), x[96 : 96 + 6 * n].reshape(n, 6)) for x in out]
        d = abs(a[0] - b[0])
        print(f"mode {mode}, {len(pts)} points, {len(obs)} observations. Largest difference: focal {d[:, :2].max():.4f} px, centre {d[:, 2:4].max():.4f} px,"
              f" k {d[:, 4:8].max():.1e}, rotation {np.rad2deg(d[:, 8:11].max()):.5f} deg, position {d[:, 11:14].max() * 1000:.3f} mm,"
              f" clock {d[:, 14:].max() * 1e6:.2f} us, frames {abs(a[1] - b[1]).max():.1e}")
