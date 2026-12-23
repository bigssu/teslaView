//! Trajectory of the car with a frozen rig (port of pipeline/poses/bundle.cpp).
use crate::{
    dual::{rotate, Real},
    Factor, Loss, Problem, Summary,
};
use anyhow::{ensure, Result};

/// Observation of a landmark. The exposure lies between knots `a` and `b`, `alpha` of the way.
#[derive(Clone, Copy, Debug)]
pub struct Obs {
    pub a: u32,
    pub b: u32,
    pub point: u32,
    pub cam: u32,
    pub alpha: f64,
    /// Telemetry pose at the exposure: x, y, yaw.
    pub base: [f64; 3],
    pub uv: [f64; 2],
}

/// Telemetry motion between two knots.
#[derive(Clone, Copy, Debug)]
pub struct Edge {
    pub a: u32,
    pub b: u32,
    pub dx: f64,
    pub dy: f64,
    pub yaw: f64,
    /// Along the heading: negative in reverse.
    pub dist: f64,
}

/// Three consecutive knots and the two time steps between them.
#[derive(Clone, Copy, Debug)]
pub struct Smooth {
    pub knots: [u32; 3],
    pub dt: [f64; 2],
}

/// The same patch of road seen in two exposures. Side: alpha, base x, base y, cos yaw, sin yaw,
/// (unused), ray, lever arm, plane.
#[derive(Clone, Debug)]
pub struct Patch {
    /// Bracketing knots of the first, then of the second exposure.
    pub knots: [u32; 4],
    pub sides: [[f64; 16]; 2],
    pub inv_noise: f64,
}

/// Knot states are roll, pitch, yaw corrections and x, y, z offsets relative to telemetry.
#[derive(Clone, Debug, Default)]
pub struct Bundle {
    /// fx fy cx cy k1..k4, R_ego_cam by rows, lever arm.
    pub cams: Vec<[f64; 20]>,
    pub knots: Vec<[f64; 6]>,
    /// x, y, yaw sigma, xy sigma, z sigma.
    pub prior: Vec<[f64; 5]>,
    pub points: Vec<[f64; 3]>,
    pub edges: Vec<Edge>,
    pub smooth: Vec<Smooth>,
    pub obs: Vec<Obs>,
    /// Scale of the Cauchy loss in pixels.
    pub loss: f64,
    /// Optional direct road posterior: mean and sigma of every knot.
    pub road: Vec<[f64; 12]>,
    pub patches: Vec<Patch>,
}

enum Term<'a> {
    Obs { o: &'a Obs, c: &'a [f64; 20], loss: f64, ids: [u32; 2], n: usize },
    Prior { id: [u32; 1], p: &'a [f64; 5] },
    Edge { ids: [u32; 2], e: &'a Edge },
    Smooth(&'a Smooth),
    Road { id: [u32; 1], p: &'a [f64; 12] },
    /// Distinct knots, and the position of each bracketing knot among them.
    Patch { p: &'a Patch, ids: Vec<u32>, at: [usize; 4] },
}

impl Factor for Term<'_> {
    fn blocks(&self) -> &[u32] {
        match self {
            Term::Obs { ids, n, .. } => &ids[..*n],
            Term::Prior { id, .. } | Term::Road { id, .. } => id,
            Term::Edge { ids, .. } => ids,
            Term::Smooth(s) => &s.knots,
            Term::Patch { ids, .. } => ids,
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
            Term::Obs { .. } | Term::Patch { .. } => 2,
            Term::Edge { .. } => 4,
            _ => 6,
        }
    }
    fn loss(&self) -> Loss {
        match self {
            Term::Obs { loss, .. } => Loss::Cauchy(*loss),
            Term::Road { .. } => Loss::None,
            Term::Patch { .. } => Loss::Cauchy(2.2),
            _ => Loss::Huber(2.),
        }
    }
    fn eval<T: Real>(&self, p: &[T], r: &mut [T]) {
        match self {
            Term::Obs { o, c, n, .. } => {
                let q: [T; 6] = std::array::from_fn(|j| if *n == 1 { p[j] } else { p[j] * (1. - o.alpha) + p[6 + j] * o.alpha });
                let x = &p[6 * n..];
                let (sy, cy) = o.base[2].sin_cos();
                let (dx, dy) = (x[0] - o.base[0] - q[3], x[1] - o.base[1] - q[4]);
                let e = rotate([-q[0], -q[1], -q[2]], [dx * cy + dy * sy, dy * cy - dx * sy, x[2] - q[5]]);
                let e: [T; 3] = std::array::from_fn(|j| e[j] - c[17 + j]);
                let z: [T; 3] = std::array::from_fn(|j| e[0] * c[8 + j] + e[1] * c[11 + j] + e[2] * c[14 + j]);
                let (u, v) = fisheye(z, std::array::from_fn(|i| T::c(c[i])));
                r[0] = u - o.uv[0];
                r[1] = v - o.uv[1];
            }
            Term::Prior { p: m, .. } => {
                r[0] = p[0] / 0.055;
                r[1] = p[1] / 0.055;
                r[2] = p[2] / m[2];
                r[3] = (p[3] - m[0]) / m[3];
                r[4] = (p[4] - m[1]) / m[3];
                r[5] = p[5] / m[4];
            }
            Term::Edge { e, .. } => {
                let (a, b) = p.split_at(6);
                let (s, c) = ((a[2] + b[2]) * 0.5 + e.yaw).sin_cos();
                let (x, y, d) = (b[3] - a[3] + e.dx, b[4] - a[4] + e.dy, e.dist.abs());
                r[0] = (c * x + s * y - e.dist) / (0.025 + 0.022 * d);
                r[1] = (c * y - s * x) / (0.018 + 0.012 * d);
                r[2] = (b[2] - a[2]) / (0.0016 + 0.0007 * d);
                r[3] = (b[5] - a[5] + (a[1] + b[1]) * 0.5 * e.dist) / (0.023 + 0.025 * d);
            }
            Term::Smooth(s) => {
                let sum = s.dt[0] + s.dt[1];
                let (w, d) = (s.dt[0] / sum, sum.clamp(0.04, 0.28));
                for j in 0..6 {
                    let sigma = match j {
                        0 | 1 => 0.0013 + 0.0018 * d,
                        2 => 0.0014,
                        _ => 0.010 + 0.055 * d,
                    };
                    r[j] = (p[6 + j] - p[j] * (1. - w) - p[12 + j] * w) / sigma;
                }
            }
            Term::Road { p: m, .. } => (0..6).for_each(|j| r[j] = (p[j] - m[j]) / m[6 + j]),
            Term::Patch { p: patch, at, .. } => {
                (r[0], r[1]) = (T::c(0.), T::c(0.));
                for (end, d) in patch.sides.iter().enumerate() {
                    let (a, b) = (6 * at[2 * end], 6 * at[2 * end + 1]);
                    let f: [T; 6] = std::array::from_fn(|j| p[a + j] * (1. - d[0]) + p[b + j] * d[0]);
                    let w = [f[0], f[1], f[2]];
                    let u = rotate(w, [T::c(d[6]), T::c(d[7]), T::c(d[8])]);
                    let o = rotate(w, [T::c(d[9]), T::c(d[10]), T::c(d[11])]);
                    let (ux, uy) = (u[0] * d[3] - u[1] * d[4], u[0] * d[4] + u[1] * d[3]);
                    let ox = f[3] + d[1] + o[0] * d[3] - o[1] * d[4];
                    let oy = f[4] + d[2] + o[0] * d[4] + o[1] * d[3];
                    let oz = f[5] + o[2];
                    let depth = -(ox * d[12] + oy * d[13] + oz * d[14] + d[15]) / (ux * d[12] + uy * d[13] + u[2] * d[14]);
                    let sign = if end == 0 { patch.inv_noise } else { -patch.inv_noise };
                    r[0] = r[0] + (ox + depth * ux) * sign;
                    r[1] = r[1] + (oy + depth * uy) * sign;
                }
            }
        }
    }
}

/// Fisheye projection of a camera-frame point with fx fy cx cy k1..k4.
pub fn fisheye<T: Real>(z: [T; 3], c: [T; 8]) -> (T, T) {
    let rho = (z[0] * z[0] + z[1] * z[1] + 1e-16).sqrt();
    let th = rho.atan2(z[2]);
    let h = th * th;
    let s = th * (h * (c[4] + h * (c[5] + h * (c[6] + h * c[7]))) + 1.) / rho;
    (c[0] * z[0] * s + c[2], c[1] * z[1] * s + c[3])
}

impl Bundle {
    /// Refine `knots` and `points` in place.
    pub fn solve(&mut self, iterations: usize) -> Result<Summary> {
        let n = self.knots.len();
        ensure!(self.prior.len() == n && (self.road.is_empty() || self.road.len() == n), "one prior per knot expected");
        let mut t: Vec<Term> = Vec::with_capacity(self.obs.len() + self.patches.len() + 4 * n);
        t.extend(self.prior.iter().enumerate().map(|(i, p)| Term::Prior { id: [i as u32], p }));
        t.extend(self.edges.iter().map(|e| Term::Edge { ids: [e.a, e.b], e }));
        t.extend(self.smooth.iter().map(Term::Smooth));
        t.extend(self.road.iter().enumerate().map(|(i, p)| Term::Road { id: [i as u32], p }));
        t.extend(self.patches.iter().map(|p| {
            let mut ids = p.knots.to_vec();
            ids.sort_unstable();
            ids.dedup();
            Term::Patch { p, at: p.knots.map(|k| ids.binary_search(&k).unwrap()), ids }
        }));
        t.extend(self.obs.iter().map(|o| Term::Obs {
            o,
            c: &self.cams[o.cam as usize],
            loss: self.loss,
            ids: [o.a, o.b],
            n: if o.a == o.b { 1 } else { 2 },
        }));
        let mut p = Problem {
            sizes: vec![6; n],
            x: self.knots.concat(),
            fixed: vec![false; 6 * n],
            bounds: vec![],
            points: std::mem::take(&mut self.points),
            factors: t,
        };
        let s = p.solve(iterations, 2e-5);
        let (x, points) = (p.x, p.points);
        self.knots = x.chunks_exact(6).map(|v| v.try_into().unwrap()).collect();
        self.points = points;
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reversing_agrees_with_telemetry() {
        let yaw = 0.3_f64;
        let edge = Edge { a: 0, b: 1, dx: -yaw.cos(), dy: -yaw.sin(), yaw, dist: -1. };
        let mut b = Bundle { knots: vec![[0.; 6]; 2], prior: vec![[0., 0., 0.03, 1., 1.]; 2], edges: vec![edge], loss: 1., ..Default::default() };
        assert!(b.solve(5).unwrap().initial_cost < 1e-12);
    }
}
