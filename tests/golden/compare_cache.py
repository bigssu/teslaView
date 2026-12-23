"""Compare rsb/ folders written by the original viewer/tools/build-tile-cache.ts and by examples/cache.
usage: compare_cache.py <original scene> <scene>"""
import json, struct, sys
from pathlib import Path
import numpy as np

a, b = (Path(p) / "rsb" for p in sys.argv[1:3])


def tile(p):
    d = p.read_bytes()
    assert d[:4] == b"RSB1"
    n = struct.unpack("<I", d[4:8])[0]
    h = json.loads(d[8 : 8 + n])
    c, o, out = h["count"], 8 + n, {}
    for name, t, k in [("pos", "<u2", 3), ("scale", "u1", 3), ("rot", "<u4", 1), ("rgba", "u1", 4), ("times", "<u2", 8)]:
        o = (o + 3) // 4 * 4
        out[name] = np.frombuffer(d, t, c * k, o).reshape(c, k).astype(np.int64)
        o += c * k * np.dtype(t).itemsize
    assert o == len(d), (p, o, len(d))
    return h, out


ia, ib = (json.loads((p / "index.json").read_text()) for p in (a, b))
assert ia["tiles"].keys() == ib["tiles"].keys()
ok = True
worst = {}
for k in ia["tiles"]:
    (ha, da), (hb, db) = tile(a / f"{k}.rsb"), tile(b / f"{k}.rsb")
    for f in ha:
        ok &= bool(np.allclose(ha[f], hb[f], rtol=0, atol=1e-9))
    for f in da:
        if f == "rot":  # the packed fields: angle, two axis coordinates
            pa, pb = (np.stack([v[:, 0] >> 20, v[:, 0] >> 10 & 1023, v[:, 0] & 1023], 1) for v in (da[f], db[f]))
        else:
            pa, pb = da[f], db[f]
        d = np.abs(pa - pb)
        worst[f] = max(worst.get(f, 0), int(d.max(initial=0)))
        ok &= worst[f] <= 1
print("largest difference in steps:", worst)
for k in ("objects", "generated", "photo", "ground"):
    ok &= bool(ia.get(k)) == bool(ib.get(k))
print("road grade:", ia.get("grade"), ib.get("grade"))
if ia.get("grade"):
    ok &= bool(np.allclose(ia["grade"]["gains"], ib["grade"]["gains"], atol=1e-3))
print("PASS" if ok else "FAIL")
sys.exit(not ok)
