//! Joint adjustment of cameras, car trajectory and landmarks (port of pipeline/calib/ba.cpp).
use crate::{
    dual::{rotate, Real},
    trajectory::fisheye,
    Factor, Loss, Problem, Summary,
};
use anyhow::Result;

/// Which camera parameters move.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Free {
    /// Everything but clock and readout.
    Geometry,
    /// Clock and readout too. The front camera defines the clock.
    Timing,
    /// Trajectory and landmarks only.
    Nothing,
}

/// Parameters: fx fy cx cy k1..k4, rotation correction, position, clock offset, readout.
#[derive(Clone, Debug)]
pub struct Camera {
    pub p: [f64; 16],
    /// Nominal R_ego_cam by rows.
    pub mount: [f64; 9],
    pub mean: [f64; 16],
    pub sigma: [f64; 16],
    pub height: f64,
}

#[derive(Clone, Debug)]
pub struct Frame {
    /// Telemetry pose and its rate: x y yaw, vx vy yaw rate.
    pub base: [f64; 6],
    /// Correction: rotation, then position.
    pub p: [f64; 6],
    pub sigma: [f64; 6],
}

#[derive(Clone, Copy, Debug)]
pub struct Motion {
    pub a: u32,
    pub b: u32,
    pub dx: f64,
    pub dy: f64,
    pub yaw: f64,
    pub dist: f64,
    pub sigma: [f64; 2],
}

#[derive(Clone, Copy, Debug)]
pub struct Obs {
    pub frame: u32,
    pub cam: u32,
    pub point: u32,
    /// Exposure of the picture relative to the frame's telemetry sample.
    pub dt: f64,
    pub uv: [f64; 2],
}

#[derive(Clone, Debug, Default)]
pub struct Bundle {
    pub cameras: Vec<Camera>,
    pub frames: Vec<Frame>,
    pub motion: Vec<Motion>,
    pub points: Vec<[f64; 3]>,
    pub obs: Vec<Obs>,
}

enum Term<'a> {
    Camera { id: [u32; 1], c: &'a Camera },
    Frame { id: [u32; 1], f: &'a Frame },
    Motion { ids: [u32; 2], m: &'a Motion },
    Obs { ids: [u32; 2], o: &'a Obs, c: &'a Camera, f: &'a Frame, loss: f64 },
    /// Equal focal lengths.
    Ratio { id: [u32; 1], sigma: f64 },
}

impl Factor for Term<'_> {
    fn blocks(&self) -> &[u32] {
        match self {
            Term::Camera { id, .. } | Term::Frame { id, .. } | Term::Ratio { id, .. } => id,
            Term::Motion { ids, .. } | Term::Obs { ids, .. } => ids,
        }
    }
    fn point(&self) -> Option<u32> {
        if let Term::Obs { o, .. } = self {
            Some(o.point)
        } else {
            None
        }
    }
    fn residuals(&self) -> usize {
        match self {
            Term::Camera { .. } => 16,
            Term::Frame { .. } => 6,
            Term::Ratio { .. } => 1,
            _ => 2,
        }
    }
    fn loss(&self) -> Loss {
        match self {
            Term::Obs { loss, .. } => Loss::Cauchy(*loss),
            Term::Motion { .. } => Loss::Huber(2.),
            _ => Loss::None,
        }
    }
    fn eval<T: Real>(&self, p: &[T], r: &mut [T]) {
        match self {
            Term::Camera { c, .. } => (0..16).for_each(|j| r[j] = (p[j] - c.mean[j]) / c.sigma[j]),
            Term::Frame { f, .. } => (0..6).for_each(|j| r[j] = p[j] / f.sigma[j]),
            Term::Ratio { sigma, .. } => r[0] = (p[0] - p[1]) / *sigma,
            Term::Motion { m, .. } => {
                let (a, b) = p.split_at(6);
                let (s, c) = ((a[2] + b[2]) * 0.5 + m.yaw).sin_cos();
                let (x, y) = (b[3] - a[3] + m.dx, b[4] - a[4] + m.dy);
                r[0] = (c * x + s * y - m.dist) / m.sigma[0];
                r[1] = (c * y - s * x) / m.sigma[1];
            }
            Term::Obs { o, c, f, .. } => {
                let (q, cam, x) = (&p[..6], &p[6..22], &p[22..]);
                let tau = cam[14] + cam[15] * (o.uv[1] / c.height - 0.5) + o.dt;
                let (s, k) = (tau * f.base[5] + f.base[2]).sin_cos();
                let dx = x[0] - f.base[0] - q[3] - tau * f.base[3];
                let dy = x[1] - f.base[1] - q[4] - tau * f.base[4];
                let e = rotate([-q[0], -q[1], -q[2]], [k * dx + s * dy, k * dy - s * dx, x[2] - q[5]]);
                let e: [T; 3] = std::array::from_fn(|i| e[i] - cam[11 + i]);
                let z = std::array::from_fn(|i| e[0] * c.mount[i] + e[1] * c.mount[3 + i] + e[2] * c.mount[6 + i]);
                let z = rotate([-cam[8], -cam[9], -cam[10]], z);
                let (u, v) = fisheye(z, std::array::from_fn(|i| cam[i]));
                r[0] = u - o.uv[0];
                r[1] = v - o.uv[1];
            }
        }
    }
}

impl Bundle {
    pub fn solve(&mut self, iterations: usize, loss: f64, free: Free) -> Result<Summary> {
        let (nf, nc) = (self.frames.len(), self.cameras.len());
        let cam = |c: usize| (nf + c) as u32;
        let mut t = vec![];
        let mut fixed = vec![false; 6 * nf + 16 * nc];
        let mut bounds = vec![];
        for (i, c) in self.cameras.iter().enumerate() {
            t.push(Term::Camera { id: [cam(i)], c });
            t.push(Term::Ratio { id: [cam(i)], sigma: c.mean[0] * 0.014 });
            let o = 6 * nf + 16 * i;
            for j in 0..16 {
                fixed[o + j] = match j {
                    6 | 7 => true,
                    14 => free != Free::Timing || i == 0,
                    15 => free != Free::Timing,
                    5 => i == 0,
                    _ => false,
                } || free == Free::Nothing;
            }
            if free != Free::Nothing {
                bounds.extend([(o + 14, -0.035, 0.035), (o + 15, -0.028, 0.028)]);
                bounds.extend((0..2).map(|k| (o + k, c.mean[k] * 0.48, c.mean[k] * 1.75)));
            }
        }
        t.extend(self.frames.iter().enumerate().map(|(i, f)| Term::Frame { id: [i as u32], f }));
        t.extend(self.motion.iter().map(|m| Term::Motion { ids: [m.a, m.b], m }));
        t.extend(self.obs.iter().map(|o| Term::Obs {
            ids: [o.frame, cam(o.cam as usize)],
            o,
            c: &self.cameras[o.cam as usize],
            f: &self.frames[o.frame as usize],
            loss,
        }));
        let mut p = Problem {
            sizes: [vec![6; nf], vec![16; nc]].concat(),
            x: self.frames.iter().flat_map(|f| f.p).chain(self.cameras.iter().flat_map(|c| c.p)).collect(),
            fixed,
            bounds,
            points: std::mem::take(&mut self.points),
            factors: t,
        };
        let s = p.solve(iterations, 1e-6);
        let (x, points) = (p.x, p.points);
        self.points = points;
        for (f, v) in self.frames.iter_mut().zip(x.chunks_exact(6)) {
            f.p.copy_from_slice(v);
        }
        for (c, v) in self.cameras.iter_mut().zip(x[6 * nf..].chunks_exact(16)) {
            c.p.copy_from_slice(v);
        }
        s
    }
}
