"""Reference values for crates/core/tests/golden.rs, from the original rig.py, OpenCV and SciPy.

usage: python tests/golden/core.py <dashsplat checkout> <output directory>
"""

import json, sys
from pathlib import Path

src, out = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(src / "pipeline/common"))
import cv2, numpy as np
from scipy.ndimage import distance_transform_edt
import rig

out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(4)
w, h = 320, 240

# Smooth random texture: enough structure for features and flow.
g = sum(cv2.resize(rng.random((h // s, w // s)).astype("f4"), (w, h), interpolation=cv2.INTER_CUBIC) for s in (3, 7, 19))
g = np.clip((g - g.min()) / np.ptp(g) * 255, 0, 255).astype("u1")
rgb = np.stack([g, np.roll(g, 5, 1), np.roll(g, 9, 0)], -1)
cv2.imwrite(str(out / "rgb.png"), rgb[:, :, ::-1])
cv2.imwrite(str(out / "rgb.jpg"), rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
M = np.float32([[1.002, 0.004, 1.7], [-0.004, 1.001, -2.3]])
g2 = cv2.warpAffine(g, M, (w, h), borderMode=cv2.BORDER_REFLECT)
blob = ((g > 150) * 255).astype("u1")
mx = (np.arange(w)[None] * 0.9 + np.arange(h)[:, None] * 0.1 - 3.3).repeat(1, 0).astype("f4")
my = (np.arange(h)[:, None] * 0.95 + np.arange(w)[None] * 0.05 - 2.2).astype("f4")
el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 5))
n, lab, st, cen = cv2.connectedComponentsWithStats(blob, connectivity=8)
p = cv2.goodFeaturesToTrack(g, 120, 0.012, 8, blockSize=5)
q, ok, _ = cv2.calcOpticalFlowPyrLK(g, g2, p, None, winSize=(19, 19), maxLevel=2, criteria=(3, 18, 0.03))
f = g.astype("f4")
np.savez(
    out / "cv.npz",
    gray=cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), g2=g2, blob=blob, mx=mx, my=my,
    jpg_rgb=cv2.imread(str(out / "rgb.jpg"))[:, :, ::-1], jpg_gray=cv2.imread(str(out / "rgb.jpg"), 0),
    area=cv2.resize(rgb, (117, 83), interpolation=cv2.INTER_AREA),
    half=cv2.resize(rgb, (w // 2, h // 2), interpolation=cv2.INTER_AREA),
    linear=cv2.resize(rgb, (417, 283), interpolation=cv2.INTER_LINEAR),
    near=cv2.resize(rgb, (117, 283), interpolation=cv2.INTER_NEAREST),
    gauss=cv2.GaussianBlur(f, (0, 0), 2.3), box=cv2.blur(f, (7, 7)),
    sobel=cv2.Sobel(f, cv2.CV_32F, 1, 0), pyr=cv2.pyrDown(g),
    dilate=cv2.dilate(g, el), erode=cv2.erode(g, el), opened=cv2.morphologyEx(blob, cv2.MORPH_OPEN, np.ones((5, 5), "u1")),
    remap=cv2.remap(rgb, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(9, 9, 9)),
    dist=distance_transform_edt(blob), areas=np.sort(st[1:, 4]),
    corners=p[:, 0], flow=q[:, 0], flow_ok=ok[:, 0],
)

# Camera and trajectory.
cv2.imwrite(str(out / "mask.png"), np.uint8(np.hypot(np.arange(1448)[None] - 700, np.arange(938)[:, None] - 460) < 700) * 255)
cv2.imwrite(str(out / "front.png"), np.full((1876, 2896), 255, "u1"))
T = np.eye(4); T[:3, :3] = rig._exp(np.array([0.3, -1.1, 0.7])); T[:3, 3] = 1.2, -0.8, 1.3
cams = dict(
    front=dict(model="OPENCV_FISHEYE", width=2896, height=1876, params=[1827.0, 1829, 1440, 930, -0.03, 0.01, -0.002, 0.0003], mask="front.png"),
    left_pillar=dict(model="OPENCV_FISHEYE", width=1448, height=938, params=[810.0, 812, 722, 466, -0.02, -0.004, 0, 0], mask="mask.png"),
    back=dict(model="OPENCV_FISHEYE", width=1448, height=938, params=[460.0, 461, 725, 470, 0.05, -0.02, 0.001, 0], mask="mask.png"),
)
for c in cams.values():
    c.update(T_ego_cam=T.tolist(), time_offset_s=0.0013, rs_readout_s=0.021)
json.dump(dict(cameras=cams), open(out / "rig.json", "w"))
R = rig.load_rig(out / "rig.json")
X = rng.normal(size=(4000, 3)) * [4, 4, 6]
res = dict(X=X)
for n, c in R.items():
    uv, valid = c.project(X)
    res[n + "_uv"], res[n + "_ok"] = uv, valid
    pix = rng.random((2000, 2)) * [c.width, c.height]
    res[n + "_pix"], res[n + "_ray"] = pix, c.unproject(pix)
t = np.arange(12) * 0.1
P = np.stack([np.eye(4)] * 12)
for i in range(12):
    P[i, :3, :3] = rig._exp(np.array([0.01 * i, -0.02 * np.sin(i), 0.15 * i])); P[i, :3, 3] = i * 1.3, 0.1 * i * i, 0.02 * i
(out / "poses").mkdir(exist_ok=True)
road = dict(road_pitch=0.02 * np.sin(t), road_roll=0.01 * np.cos(t), susp_heave=0.3 + 0.01 * t)
np.savez(out / "poses/test.npz", t=t, T_world_ego=P, **road)
tr = rig.Trajectory(out / "poses/test.npz")
ts = rng.random(200) * 1.3 - 0.1
res["ts"], res["pose"] = ts, np.stack([tr.T_world_ego(x) for x in ts])
gp = [tr.ground_plane(x) for x in ts]
res["plane"] = np.array([[*n, h] for n, h in gp])
np.savez(out / "rig.npz", **res)
