//! Metric camera geometry (port of pipeline/common/rig.py).
//!
//! All UVs are COLMAP pixel centres: the top-left pixel centre is (0.5, 0.5).
//! Only `undistort_maps` returns zero-centred array coordinates.
use crate::{img, npz::Npz, util::read_json};
use anyhow::{bail, ensure, Context, Result};
use nalgebra::{Matrix3, SymmetricEigen, Vector2, Vector3};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, f64::consts::PI, path::Path};

pub type V2 = Vector2<f64>;
pub type V3 = Vector3<f64>;
pub type M3 = Matrix3<f64>;

/// Rigid transform x -> r x + p.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose {
    pub r: M3,
    pub p: V3,
}

impl Pose {
    pub const IDENTITY: Pose = Pose { r: M3::new(1., 0., 0., 0., 1., 0., 0., 0., 1.), p: V3::new(0., 0., 0.) };
    pub fn new(r: M3, p: V3) -> Self {
        Self { r, p }
    }
    pub fn apply(&self, x: V3) -> V3 {
        self.r * x + self.p
    }
    /// R^T (x - p)
    pub fn apply_inv(&self, x: V3) -> V3 {
        self.r.tr_mul(&(x - self.p))
    }
    pub fn inv(&self) -> Self {
        let r = self.r.transpose();
        Self { r, p: -(r * self.p) }
    }
    pub fn from_rows(m: &[[f64; 4]]) -> Self {
        Self {
            r: M3::from_fn(|i, j| m[i][j]),
            p: V3::new(m[0][3], m[1][3], m[2][3]),
        }
    }
    /// Row-major 4x4.
    pub fn rows(&self) -> [[f64; 4]; 4] {
        let mut m = [[0., 0., 0., 0.], [0.; 4], [0.; 4], [0., 0., 0., 1.]];
        for i in 0..3 {
            for j in 0..3 {
                m[i][j] = self.r[(i, j)];
            }
            m[i][3] = self.p[i];
        }
        m
    }
    pub fn from_flat(m: &[f64]) -> Self {
        Self {
            r: M3::from_fn(|i, j| m[4 * i + j]),
            p: V3::new(m[3], m[7], m[11]),
        }
    }
}

impl std::ops::Mul for Pose {
    type Output = Pose;
    fn mul(self, b: Pose) -> Pose {
        Pose { r: self.r * b.r, p: self.r * b.p + self.p }
    }
}

pub fn skew(w: V3) -> M3 {
    M3::new(0., -w.z, w.y, w.z, 0., -w.x, -w.y, w.x, 0.)
}

/// sin(a)/a
fn sinc(a: f64) -> f64 {
    if a == 0. {
        1.
    } else {
        a.sin() / a
    }
}

pub fn exp(w: V3) -> M3 {
    let a = w.norm();
    let k = skew(w);
    M3::identity() + sinc(a) * k + 0.5 * sinc(a / 2.).powi(2) * (k * k)
}

pub fn log(r: &M3) -> V3 {
    let v = V3::new(r[(2, 1)] - r[(1, 2)], r[(0, 2)] - r[(2, 0)], r[(1, 0)] - r[(0, 1)]) * 0.5;
    let sn = v.norm();
    let cs = (r.trace() - 1.) / 2.;
    let theta = sn.atan2(cs);
    if cs < 0. && sn < 1e-7 {
        let e = SymmetricEigen::new((r + r.transpose()) / 2.);
        let axis: V3 = e.eigenvectors.column(e.eigenvalues.imax()).into();
        return axis * if axis.dot(&v) < 0. { -theta } else { theta };
    }
    if sn > 1e-10 {
        v * (theta / sn)
    } else {
        v
    }
}

/// Left Jacobian of SO(3).
pub fn jac(w: V3) -> M3 {
    let a = w.norm();
    let k = skew(w);
    let b = if a < 1e-3 { 1. / 6. - a * a / 120. } else { (1. - sinc(a)) / (a * a) };
    M3::identity() + 0.5 * sinc(a / 2.).powi(2) * k + b * (k * k)
}

/// Point nearest to rays given as (origin, unit direction), and the sum of the projectors
/// perpendicular to them. Its smallest eigenvalue tells how well the depth is determined.
pub fn triangulate(rays: impl IntoIterator<Item = (V3, V3)>) -> Option<(V3, M3)> {
    let (mut h, mut b) = (M3::zeros(), V3::zeros());
    for (o, u) in rays {
        let a = M3::identity() - u * u.transpose();
        h += a;
        b += a * o;
    }
    Some(((h + M3::identity() * 1e-9).try_inverse()? * b, h))
}

pub fn rot_z(a: f64) -> M3 {
    let (s, c) = a.sin_cos();
    M3::new(c, -s, 0., s, c, 0., 0., 0., 1.)
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Model {
    #[serde(rename = "OPENCV_FISHEYE")]
    Fisheye,
}

/// One camera of `calib/rig.json`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CameraSpec {
    pub model: Model,
    pub width: usize,
    pub height: usize,
    pub params: [f64; 8],
    #[serde(rename = "T_ego_cam")]
    pub ego_cam: [[f64; 4]; 4],
    pub time_offset_s: f64,
    pub rs_readout_s: Option<f64>,
    pub mask: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RigSpec {
    pub cameras: BTreeMap<String, CameraSpec>,
}

#[derive(Clone, Debug)]
pub struct Camera {
    pub name: String,
    pub width: usize,
    pub height: usize,
    /// fx, fy, cx, cy, then the fisheye's k1..k4.
    pub params: [f64; 8],
    pub ego_cam: Pose,
    pub time_offset_s: f64,
    pub rs_readout_s: f64,
    /// true where the pixel sees the world.
    pub mask: Vec<bool>,
    /// Largest angle from the optical axis at which the lens model holds.
    pub limit: f64,
    rmax: f64,
}

impl Camera {
    pub fn new(name: &str, s: &CameraSpec, mask: Vec<bool>) -> Result<Self> {
        ensure!(mask.len() == s.width * s.height, "{name}: mask dimensions do not match camera");
        let mut c = Camera {
            name: name.into(),
            width: s.width,
            height: s.height,
            params: s.params,
            ego_cam: Pose::from_rows(&s.ego_cam),
            time_offset_s: s.time_offset_s,
            rs_readout_s: s.rs_readout_s.unwrap_or(0.),
            mask,
            limit: PI,
            rmax: 0.,
        };
        // Smallest positive angle at which the radial polynomial stops increasing.
        let n = 4096;
        for i in 0..n {
            let (mut a, mut b) = (PI * i as f64 / n as f64, PI * (i + 1) as f64 / n as f64);
            if c.radial_der(b) <= 0. {
                for _ in 0..60 {
                    let m = (a + b) / 2.;
                    if c.radial_der(m) > 0. {
                        a = m
                    } else {
                        b = m
                    }
                }
                c.limit = b;
                break;
            }
        }
        c.rmax = c.radial(c.limit);
        Ok(c)
    }

    /// Radius over focal length of the fisheye polynomial at angle `t`.
    #[inline]
    pub fn radial(&self, t: f64) -> f64 {
        let [_, _, _, _, a, b, c, d] = self.params;
        let u = t * t;
        t * (1. + u * (a + u * (b + u * (c + u * d))))
    }

    #[inline]
    fn radial_der(&self, t: f64) -> f64 {
        let [_, _, _, _, a, b, c, d] = self.params;
        let u = t * t;
        1. + u * (3. * a + u * (5. * b + u * (7. * c + 9. * d * u)))
    }

    #[inline]
    pub fn mask_at(&self, uv: V2) -> bool {
        uv.x >= 0.
            && uv.y >= 0.
            && uv.x < self.width as f64
            && uv.y < self.height as f64
            && self.mask[uv.y as usize * self.width + uv.x as usize]
    }

    /// Projection without the validity test on the body mask. None outside the lens model.
    #[inline]
    pub fn project_raw(&self, x: V3) -> Option<V2> {
        let [fx, fy, cx, cy, ..] = self.params;
        let rho = x.x.hypot(x.y);
        let t = rho.atan2(x.z);
        if !(t < self.limit && (rho > 0. || x.z > 0.)) {
            return None;
        }
        let q = self.radial(t) / rho.max(1e-300);
        let uv = V2::new(x.x * q * fx + cx, x.y * q * fy + cy);
        uv.x.is_finite().then_some(uv).filter(|u| u.y.is_finite())
    }

    /// Camera point to pixel; None if outside the lens, the image or the body mask.
    #[inline]
    pub fn project(&self, x: V3) -> Option<V2> {
        self.project_raw(x).filter(|&uv| self.mask_at(uv))
    }

    /// Unit ray of a pixel; None outside the fisheye image circle.
    pub fn unproject(&self, uv: V2) -> Option<V3> {
        let [fx, fy, cx, cy, ..] = self.params;
        let xy = V2::new((uv.x - cx) / fx, (uv.y - cy) / fy);
        let r = xy.norm();
        if !(r <= self.rmax) {
            return None;
        }
        let mut t = r.min(self.limit * 0.99);
        let (mut lo, mut hi) = (0., self.limit);
        for _ in 0..15 {
            let e = self.radial(t) - r;
            if e < 0. {
                lo = t
            }
            if e > 0. {
                hi = t
            }
            let new = t - e / self.radial_der(t).max(1e-14);
            t = if new < lo || new > hi { (lo + hi) / 2. } else { new };
        }
        let s = t.sin() / r.max(1e-300);
        Some(V3::new(xy.x * s, xy.y * s, t.cos()))
    }

    /// Exposure time of image row v for a frame stamped t.
    #[inline]
    pub fn row_time(&self, t_frame: f64, v: f64) -> f64 {
        t_frame + self.time_offset_s + (v / self.height as f64 - 0.5) * self.rs_readout_s
    }

    /// Pinhole K=(fx,fy,cx,cy) (COLMAP centres) of `size` to zero-centred remap maps.
    /// `r` maps virtual to physical camera vectors. Invalid samples are -1, source_row NaN.
    pub fn undistort_maps(&self, k: [f64; 4], size: (usize, usize), r: Option<M3>) -> Maps {
        use rayon::prelude::*;
        let (w, h) = size;
        let r = r.unwrap_or_else(M3::identity);
        let mut m = Maps { w, h, x: vec![-1.; w * h], y: vec![-1.; w * h], row: vec![f32::NAN; w * h] };
        (m.x.par_chunks_mut(w), m.y.par_chunks_mut(w), m.row.par_chunks_mut(w))
            .into_par_iter()
            .enumerate()
            .for_each(|(y, (mx, my, mr))| {
                for x in 0..w {
                    let ray = r * V3::new((x as f64 + 0.5 - k[2]) / k[0], (y as f64 + 0.5 - k[3]) / k[1], 1.);
                    if let Some(uv) = self.project(ray) {
                        mx[x] = (uv.x - 0.5) as f32;
                        my[x] = (uv.y - 0.5) as f32;
                        mr[x] = uv.y as f32;
                    }
                }
            });
        m
    }
}

pub struct Maps {
    pub w: usize,
    pub h: usize,
    pub x: Vec<f32>,
    pub y: Vec<f32>,
    pub row: Vec<f32>,
}

pub struct Rig(BTreeMap<String, Camera>);

impl Rig {
    /// Load `calib/rig.json` and the masks beside it.
    pub fn load(path: &Path) -> Result<Self> {
        let spec: RigSpec = read_json(path)?;
        let dir = path.parent().context("rig path has no parent")?;
        let mut out = BTreeMap::new();
        for (n, s) in &spec.cameras {
            let m = img::read_gray(&dir.join(&s.mask))?;
            ensure!((m.w, m.h) == (s.width, s.height), "{n}: mask dimensions do not match camera");
            out.insert(n.clone(), Camera::new(n, s, m.data.iter().map(|&v| v != 0).collect())?);
        }
        Ok(Rig(out))
    }
    pub fn cams(&self) -> impl Iterator<Item = &Camera> {
        self.0.values()
    }
    pub fn get(&self, n: &str) -> Option<&Camera> {
        self.0.get(n)
    }
}

impl std::ops::Index<&str> for Rig {
    type Output = Camera;
    fn index(&self, n: &str) -> &Camera {
        &self.0[n]
    }
}

/// Road-relative attitude stored by the road stage.
#[derive(Clone, Debug)]
struct Road {
    pitch: Vec<f64>,
    roll: Vec<f64>,
    heave: Vec<f64>,
}

/// Piecewise constant body twist: T0 exp(alpha log(T0^-1 T1)). Clamps outside the samples.
#[derive(Clone, Debug)]
pub struct Trajectory {
    pub t: Vec<f64>,
    pub poses: Vec<Pose>,
    w: Vec<V3>,
    u: Vec<V3>,
    road: Option<Road>,
}

impl Trajectory {
    /// `poses/ego.npz` (whole-drive fit) or `poses/ego_causal.npz` (past frames only).
    pub fn load(path: &Path) -> Result<Self> {
        let d = Npz::open(path)?;
        let m = d.f64("T_world_ego")?;
        let mut tr = Self::new(d.f64("t")?, m.chunks_exact(16).map(Pose::from_flat).collect())?;
        if d.has("road_pitch") {
            tr.road = Some(Road { pitch: d.f64("road_pitch")?, roll: d.f64("road_roll")?, heave: d.f64("susp_heave")? });
        }
        Ok(tr)
    }

    pub fn new(t: Vec<f64>, poses: Vec<Pose>) -> Result<Self> {
        ensure!(t.len() == poses.len(), "trajectory times and poses differ in length");
        if t.len() < 2 || t.windows(2).any(|w| !(w[1] > w[0])) {
            bail!("trajectory requires strictly increasing times");
        }
        let (mut w, mut u) = (vec![], vec![]);
        for q in poses.windows(2) {
            let rt = q[0].r.transpose();
            let a = log(&(rt * q[1].r));
            u.push(jac(a).lu().solve(&(rt * (q[1].p - q[0].p))).context("singular SO(3) Jacobian")?);
            w.push(a);
        }
        Ok(Self { t, poses, w, u, road: None })
    }

    fn at(&self, t: f64) -> (usize, f64) {
        let i = self.t.partition_point(|&v| v <= t).saturating_sub(1).min(self.w.len() - 1);
        (i, ((t - self.t[i]) / (self.t[i + 1] - self.t[i])).clamp(0., 1.))
    }

    pub fn world_ego(&self, t: f64) -> Pose {
        let (i, a) = self.at(t);
        let w = self.w[i] * a;
        let q = &self.poses[i];
        Pose::new(q.r * exp(w), q.p + q.r * (jac(w) * (self.u[i] * a)))
    }

    /// Camera pose for image row `v` (the middle row when None) of a frame stamped `t`.
    pub fn world_cam(&self, cam: &Camera, t: f64, v: Option<f64>) -> Pose {
        self.world_ego(cam.row_time(t, v.unwrap_or(cam.height as f64 / 2.))) * cam.ego_cam
    }

    /// (unit upward road normal in ego, signed height of the ego origin):
    /// road points satisfy normal . X_ego + height = 0.
    pub fn ground_plane(&self, t: f64) -> (V3, f64) {
        let q = self.world_ego(t);
        let Some(road) = &self.road else {
            return (q.r.row(2).transpose(), q.p.z);
        };
        let [p, r, h] = [&road.pitch, &road.roll, &road.heave].map(|v| crate::util::interp(t, &self.t, v));
        let yaw = q.r[(1, 0)].atan2(q.r[(0, 0)]);
        let (nx, ny) = (-p.sin() * r.cos(), -r.sin());
        let n = V3::new(yaw.cos() * nx - yaw.sin() * ny, yaw.sin() * nx + yaw.cos() * ny, p.cos() * r.cos());
        (q.r.tr_mul(&n), h)
    }

    /// (linear, angular) velocity in the world frame; zero outside the samples.
    pub fn velocity(&self, t: f64) -> (V3, V3) {
        if !(t >= self.t[0] && t <= self.t[self.t.len() - 1]) {
            return (V3::zeros(), V3::zeros());
        }
        let (i, a) = self.at(t);
        let r = self.poses[i].r * exp(self.w[i] * a);
        let dt = self.t[i + 1] - self.t[i];
        (r * self.u[i] / dt, r * self.w[i] / dt)
    }
}
