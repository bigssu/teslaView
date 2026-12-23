"""Trajectories against the synthetic truth: python compare_poses.py <truth/ego.npz> <poses/x.npz>..."""

import sys
import numpy as np

g = np.load(sys.argv[1])
P, tp = g["T_world_ego"], g["t"]
for f in sys.argv[2:]:
    z = np.load(f)
    t, T = z["t"], z["T_world_ego"]
    ok = (t >= tp[0]) & (t <= tp[-1])
    t, T = t[ok], T[ok]
    j = np.clip(np.searchsorted(tp, t), 1, len(tp) - 1)
    a = ((t - tp[j - 1]) / (tp[j] - tp[j - 1]))[:, None]
    p = P[j - 1, :3, 3] * (1 - a) + P[j, :3, 3] * a
    R = P[np.where(a[:, 0] > 0.5, j, j - 1), :3, :3]
    # Relative motion over about 10 m does not depend on the choice of the world frame.
    k = np.minimum(np.searchsorted(t, t + 1.0), len(t) - 1)
    ok = k > np.arange(len(t))
    i, k = np.arange(len(t))[ok], k[ok]
    rel = lambda R, p: (np.einsum("nji,nj->ni", R[i], p[k] - p[i]), np.einsum("nji,njk->nik", R[i], R[k]))
    (d0, r0), (d1, r1) = rel(R, p), rel(T[:, :3, :3], T[:, :3, 3])
    e = np.linalg.norm(d0 - d1, axis=1)
    c = (np.trace(np.einsum("nji,njk->nik", r0, r1), axis1=1, axis2=2) - 1) / 2
    r = np.rad2deg(np.arccos(np.clip(c, -1, 1)))
    print(f"{f}: 1 s motion error cm p50/p95 {np.percentile(e*100,[50,95]).round(2)}, deg {np.percentile(r,[50,95]).round(3)}, tracks p50 {np.median(z['n_tracks']):.0f}")
