"""Compare two workspaces after ingest: python compare_ingest.py <original> <rust>"""

import json, sys
from pathlib import Path
import cv2, numpy as np

a, b = (Path(p) / "data/drive" for p in sys.argv[1:3])
x, y = np.load(a / "timeline.npz"), np.load(b / "timeline.npz")
print("timeline max difference", {k: float(np.abs(x[k] - y[k]).max()) for k in x.files})
assert set(x.files) == set(y.files)
for c in json.load(open(a / "meta.json"))["cams"]:
    p, q = (json.load(open(d / f"cams/{c}.json")) for d in (a, b))
    assert [r["n"] for r in p] == [r["n"] for r in q], c
    keys = set(p[0]) - {"clip", "ver"}
    worst = max(abs(r.get(k, 0) - s.get(k, 0)) for r, s in zip(p, q) for k in keys)
    assert all(r["clip"] == s["clip"] for r, s in zip(p, q))
    e = []
    for r in p[:: max(1, len(p) // 8)]:
        i, j = (cv2.imread(str(d / f"frames/{c}/{r['n']:06d}.jpg")).astype(int) for d in (a, b))
        e.append([np.abs(i - j).mean(), np.abs(i.mean((0, 1)) - j.mean((0, 1))).max()])
    print(f"{c}: {len(p)} rows, table difference {worst:.2e}, pixels mean {np.mean(e, 0)[0]:.3f}, colour bias {np.max(e, 0)[1]:.3f} levels")
