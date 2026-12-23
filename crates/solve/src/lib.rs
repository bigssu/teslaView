//! Robust sparse least squares: Levenberg-Marquardt with landmark elimination, following Ceres'
//! trust-region rules so that the ported solves behave like the original ones.
pub mod dual;
pub mod rig;
pub mod skyline;
pub mod trajectory;

use anyhow::{ensure, Result};
use dual::{Dual, Real};
use rayon::prelude::*;
use skyline::Skyline;

#[derive(Clone, Copy, Debug)]
pub enum Loss {
    None,
    Huber(f64),
    Cauchy(f64),
}

impl Loss {
    /// rho and rho' at the squared norm.
    fn eval(self, s: f64) -> (f64, f64) {
        match self {
            Loss::Huber(a) if s > a * a => (2. * a * s.sqrt() - a * a, a / s.sqrt()),
            Loss::Cauchy(a) => {
                let sum = 1. + s / (a * a);
                (a * a * sum.ln(), 1. / sum)
            }
            _ => (s, 1.),
        }
    }
}

const MAX_RES: usize = 16;

/// One residual block. `blocks` are distinct parameter blocks; `point` a landmark to eliminate.
pub trait Factor: Sync {
    fn blocks(&self) -> &[u32];
    fn point(&self) -> Option<u32>;
    fn residuals(&self) -> usize;
    fn loss(&self) -> Loss;
    /// `p` holds the parameters of `blocks` one after the other, then the landmark.
    fn eval<T: Real>(&self, p: &[T], r: &mut [T]);
}

pub struct Problem<F> {
    /// Sizes of the parameter blocks. Keep connected blocks close; dense ones last.
    pub sizes: Vec<usize>,
    pub x: Vec<f64>,
    pub fixed: Vec<bool>,
    /// (parameter, low, high)
    pub bounds: Vec<(usize, f64, f64)>,
    pub points: Vec<[f64; 3]>,
    pub factors: Vec<F>,
}

#[derive(Clone, Copy, Debug)]
pub struct Summary {
    pub initial_cost: f64,
    pub final_cost: f64,
    pub iterations: usize,
}

/// Factors with the same landmark, or a run of factors without one.
struct Group {
    point: Option<usize>,
    factors: Vec<u32>,
    blocks: Vec<u32>,
}

/// Normal equations of one landmark.
struct Elim {
    h: [[f64; 3]; 3],
    g: [f64; 3],
    /// Coupling to the parameter blocks of the group, one row per scalar parameter.
    e: Vec<[f64; 3]>,
}

/// Partial sum over a fixed set of groups. Rows are allocated when touched.
struct Partial {
    rows: Vec<Vec<f64>>,
    g: Vec<f64>,
}

struct Shape {
    offset: Vec<usize>,
    start: Vec<usize>,
    groups: Vec<Group>,
    /// Fixed split of the groups, so that sums do not depend on the number of threads.
    chunks: Vec<std::ops::Range<usize>>,
}

impl Shape {
    fn new<F: Factor>(p: &Problem<F>) -> Self {
        let mut offset = vec![0];
        for s in &p.sizes {
            offset.push(offset.last().unwrap() + s);
        }
        let mut by_point = vec![vec![]; p.points.len()];
        let mut groups = vec![];
        for (i, f) in p.factors.iter().enumerate() {
            match f.point() {
                Some(k) => by_point[k as usize].push(i as u32),
                None => groups.push(Group { point: None, factors: vec![i as u32], blocks: vec![] }),
            }
        }
        for (k, factors) in by_point.into_iter().enumerate() {
            if !factors.is_empty() {
                groups.push(Group { point: Some(k), factors, blocks: vec![] });
            }
        }
        let mut first: Vec<usize> = (0..p.sizes.len()).collect();
        for g in &mut groups {
            g.blocks = g.factors.iter().flat_map(|&i| p.factors[i as usize].blocks().iter().copied()).collect();
            g.blocks.sort_unstable();
            g.blocks.dedup();
            for &b in &g.blocks {
                first[b as usize] = first[b as usize].min(g.blocks[0] as usize);
            }
        }
        // Neighbouring groups touch neighbouring rows, which keeps the partial sums small.
        groups.sort_by_key(|g| g.blocks[0]);
        let start = (0..p.sizes.len()).flat_map(|b| vec![offset[first[b]]; p.sizes[b]]).collect();
        let total: usize = groups.iter().map(|g| g.factors.len()).sum();
        let (mut chunks, mut begin, mut n) = (vec![], 0, 0);
        for (i, g) in groups.iter().enumerate() {
            n += g.factors.len();
            if n * 24 >= total || i + 1 == groups.len() {
                chunks.push(begin..i + 1);
                (begin, n) = (i + 1, 0);
            }
        }
        Self { offset, start, groups, chunks }
    }

    fn partial(&self) -> Partial {
        Partial { rows: vec![vec![]; self.start.len()], g: vec![0.; self.start.len()] }
    }

    /// Row i of a partial sum.
    fn row<'a>(&self, p: &'a mut Partial, i: usize) -> &'a mut [f64] {
        if p.rows[i].is_empty() {
            p.rows[i] = vec![0.; i + 1 - self.start[i]];
        }
        &mut p.rows[i]
    }

    fn sum(&self, parts: Vec<Partial>) -> (Skyline, Vec<f64>) {
        let mut a = Skyline::zeros(self.start.clone());
        a.rows.par_iter_mut().enumerate().for_each(|(i, row)| {
            for p in &parts {
                for (x, y) in row.iter_mut().zip(&p.rows[i]) {
                    *x += y;
                }
            }
        });
        let g = (0..self.start.len()).map(|i| parts.iter().map(|p| p.g[i]).sum()).collect();
        (a, g)
    }
}

impl<F: Factor> Problem<F> {
    fn gather(&self, off: &[usize], f: &F, x: &[f64], pts: &[[f64; 3]], out: &mut Vec<f64>) {
        out.clear();
        for &b in f.blocks() {
            out.extend(&x[off[b as usize]..off[b as usize + 1]]);
        }
        if let Some(k) = f.point() {
            out.extend(pts[k as usize]);
        }
    }

    fn cost(&self, s: &Shape, x: &[f64], pts: &[[f64; 3]]) -> f64 {
        let part = |c: &std::ops::Range<usize>| {
            let mut p = vec![];
            let mut sum = 0.;
            for g in &s.groups[c.clone()] {
                for &i in &g.factors {
                    let f = &self.factors[i as usize];
                    self.gather(&s.offset, f, x, pts, &mut p);
                    let mut r = [0.; MAX_RES];
                    f.eval(&p, &mut r[..f.residuals()]);
                    sum += 0.5 * f.loss().eval(r.iter().map(|v| v * v).sum()).0;
                }
            }
            sum
        };
        s.chunks.par_iter().map(part).collect::<Vec<_>>().iter().sum()
    }

    /// Weighted residuals and Jacobian (row major, `p.len()` columns).
    fn linear<const N: usize>(f: &F, p: &[f64], r: &mut [f64], j: &mut Vec<f64>) {
        let vars: [Dual<N>; N] = std::array::from_fn(|i| if i < p.len() { Dual::var(p[i], i) } else { Dual::c(0.) });
        let mut out = [Dual::<N>::c(0.); MAX_RES];
        f.eval(&vars[..p.len()], &mut out[..r.len()]);
        let w = f.loss().eval(out.iter().map(|v| v.v * v.v).sum()).1.sqrt();
        j.clear();
        for (r, o) in r.iter_mut().zip(&out) {
            *r = o.v * w;
            j.extend(o.d[..p.len()].iter().map(|d| d * w));
        }
    }

    fn linearize(&self, s: &Shape) -> (Skyline, Vec<f64>, Vec<Vec<Elim>>) {
        let work = |c: &std::ops::Range<usize>| {
            let mut part = s.partial();
            let mut elims = vec![];
            let (mut p, mut j, mut r) = (vec![], vec![], [0.; MAX_RES]);
            // Position of each scalar parameter of a factor: in the system, and in its group.
            let (mut at, mut slot) = (vec![], vec![]);
            for g in &s.groups[c.clone()] {
                let mut base = vec![0];
                for &b in &g.blocks {
                    base.push(base.last().unwrap() + self.sizes[b as usize]);
                }
                let mut el = Elim { h: [[0.; 3]; 3], g: [0.; 3], e: vec![[0.; 3]; if g.point.is_some() { *base.last().unwrap() } else { 0 }] };
                for &i in &g.factors {
                    let f = &self.factors[i as usize];
                    self.gather(&s.offset, f, &self.x, &self.points, &mut p);
                    let (n, m) = (p.len(), f.residuals());
                    match n {
                        0..=9 => Self::linear::<9>(f, &p, &mut r[..m], &mut j),
                        10..=15 => Self::linear::<15>(f, &p, &mut r[..m], &mut j),
                        _ => Self::linear::<25>(f, &p, &mut r[..m], &mut j),
                    }
                    at.clear();
                    slot.clear();
                    for &b in f.blocks() {
                        let (o, k) = (s.offset[b as usize], g.blocks.binary_search(&b).unwrap());
                        at.extend(o..s.offset[b as usize + 1]);
                        slot.extend(base[k]..base[k + 1]);
                    }
                    for (a, &i) in at.iter().enumerate() {
                        if self.fixed[i] {
                            (0..m).for_each(|k| j[k * n + a] = 0.);
                        }
                    }
                    for (a, &ia) in at.iter().enumerate() {
                        part.g[ia] += (0..m).map(|k| j[k * n + a] * r[k]).sum::<f64>();
                        let row = s.row(&mut part, ia);
                        for (b, &ib) in at.iter().enumerate() {
                            if ib <= ia {
                                row[ib - s.start[ia]] += (0..m).map(|k| j[k * n + a] * j[k * n + b]).sum::<f64>();
                            }
                        }
                    }
                    if g.point.is_some() {
                        let q = n - 3;
                        for k in 0..m {
                            let (jp, res) = (&j[k * n + q..(k + 1) * n], r[k]);
                            for a in 0..3 {
                                el.g[a] += jp[a] * res;
                                for b in 0..3 {
                                    el.h[a][b] += jp[a] * jp[b];
                                }
                            }
                            for (a, &sa) in slot.iter().enumerate() {
                                for b in 0..3 {
                                    el.e[sa][b] += j[k * n + a] * jp[b];
                                }
                            }
                        }
                    }
                }
                elims.push(el);
            }
            (part, elims)
        };
        let (parts, elims): (Vec<_>, Vec<_>) = s.chunks.par_iter().map(work).collect::<Vec<_>>().into_iter().unzip();
        let (h, g) = s.sum(parts);
        (h, g, elims)
    }

    pub fn solve(&mut self, iterations: usize, tolerance: f64) -> Result<Summary> {
        ensure!(self.factors.iter().all(|f| f.residuals() <= MAX_RES), "residual block too large");
        let s = Shape::new(self);
        let n = self.x.len();
        ensure!(n == *s.offset.last().unwrap() && n == self.fixed.len(), "parameter sizes disagree");
        let mut cost = self.cost(&s, &self.x, &self.points);
        ensure!(cost.is_finite(), "starting point has no finite cost");
        let mut sum = Summary { initial_cost: cost, final_cost: cost, iterations: 0 };
        let (mut h, mut g, mut elims) = self.linearize(&s);
        // Damping in Ceres acts on columns scaled by 1 / (1 + |column|) at the start.
        let unscale = |h: f64| (1. + h.sqrt()).powi(2);
        let sx: Vec<f64> = (0..n).map(|i| unscale(*h.rows[i].last().unwrap())).collect();
        let sp: Vec<Vec<[f64; 3]>> =
            elims.iter().map(|c| c.iter().map(|e| std::array::from_fn(|a| unscale(e.h[a][a]))).collect()).collect();
        let damp = |h: f64, s: f64, radius: f64| (h / s).clamp(1e-6, 1e32) * s / radius;
        let (mut radius, mut shrink, mut invalid) = (1e4, 2., 0);
        for _ in 0..iterations {
            // Ceres' gradient tolerance: a start at the solution has no step that improves it.
            if g.iter().chain(elims.iter().flatten().flat_map(|e| &e.g)).all(|v| v.abs() <= 1e-10) {
                break;
            }
            sum.iterations += 1;
            // Reduced system: subtract each landmark's contribution.
            let work = |(c, range): (usize, &std::ops::Range<usize>)| {
                let mut part = s.partial();
                let mut inv = vec![];
                let (mut at, mut y): (Vec<usize>, Vec<[f64; 3]>) = (vec![], vec![]);
                for (k, g) in s.groups[range.clone()].iter().enumerate() {
                    let el = &elims[c][k];
                    if g.point.is_none() {
                        inv.push([[0.; 3]; 3]);
                        continue;
                    }
                    let mut m = el.h;
                    (0..3).for_each(|a| m[a][a] += damp(el.h[a][a], sp[c][k][a], radius));
                    let mi = inverse(&m);
                    at.clear();
                    g.blocks.iter().for_each(|&b| at.extend(s.offset[b as usize]..s.offset[b as usize + 1]));
                    y.clear();
                    y.extend(el.e.iter().map(|e| mul(&mi, e)));
                    for (a, &ia) in at.iter().enumerate() {
                        let ya = y[a];
                        part.g[ia] -= dot3(&ya, &el.g);
                        let row = s.row(&mut part, ia);
                        for (e, &ib) in el.e[..=a].iter().zip(&at) {
                            row[ib - s.start[ia]] -= dot3(&ya, e);
                        }
                    }
                    inv.push(mi);
                }
                (part, inv)
            };
            let (parts, inverses): (Vec<_>, Vec<_>) = s.chunks.par_iter().enumerate().map(work).collect::<Vec<_>>().into_iter().unzip();
            let (mut a, mut dx) = s.sum(parts);
            let mut lift = vec![0.; n];
            for i in 0..n {
                a.rows[i].iter_mut().zip(&h.rows[i]).for_each(|(x, y)| *x += y);
                dx[i] = -(dx[i] + g[i]);
                lift[i] = if self.fixed[i] { 1. } else { damp(*h.rows[i].last().unwrap(), sx[i], radius) };
                *a.rows[i].last_mut().unwrap() += lift[i];
            }
            let ok = a.factor().is_ok();
            let mut dp = vec![[0.; 3]; self.points.len()];
            let mut model = 0.;
            if ok {
                a.solve(&mut dx);
                model += (0..n).map(|i| 0.5 * dx[i] * (lift[i] * dx[i] - g[i])).sum::<f64>();
                for (c, range) in s.chunks.iter().enumerate() {
                    for (k, gr) in s.groups[range.clone()].iter().enumerate() {
                        let Some(p) = gr.point else { continue };
                        let el = &elims[c][k];
                        let mut b = el.g.map(|v| -v);
                        let at = gr.blocks.iter().flat_map(|&b| s.offset[b as usize]..s.offset[b as usize + 1]);
                        for (e, i) in el.e.iter().zip(at) {
                            (0..3).for_each(|a| b[a] -= e[a] * dx[i]);
                        }
                        dp[p] = mul(&inverses[c][k], &b);
                        for a in 0..3 {
                            model += 0.5 * dp[p][a] * (damp(el.h[a][a], sp[c][k][a], radius) * dp[p][a] - el.g[a]);
                        }
                    }
                }
            }
            if !ok || model.is_nan() || model <= 0. {
                invalid += 1;
                ensure!(invalid < 5, "no valid step after {invalid} attempts");
                radius /= shrink;
                shrink *= 2.;
                continue;
            }
            invalid = 0;
            let mut x: Vec<f64> = self.x.iter().zip(&dx).map(|(a, b)| a + b).collect();
            for &(i, lo, hi) in &self.bounds {
                x[i] = x[i].clamp(lo, hi);
            }
            let pts: Vec<[f64; 3]> = self.points.iter().zip(&dp).map(|(a, b)| std::array::from_fn(|i| a[i] + b[i])).collect();
            let next = self.cost(&s, &x, &pts);
            let (gain, done) = ((cost - next) / model, (cost - next).abs() <= tolerance * cost);
            if gain > 1e-3 {
                (self.x, self.points, cost) = (x, pts, next);
                radius = (radius / (1. - (2. * gain - 1.).powi(3)).max(1. / 3.)).min(1e16);
                shrink = 2.;
                if !done {
                    (h, g, elims) = self.linearize(&s);
                }
            } else {
                radius /= shrink;
                shrink *= 2.;
            }
            if done || radius < 1e-32 {
                break;
            }
        }
        sum.final_cost = cost;
        Ok(sum)
    }
}

fn dot3(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn mul(m: &[[f64; 3]; 3], v: &[f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| dot3(&m[i], v))
}

/// Inverse of a symmetric 3x3 matrix.
fn inverse(m: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let c = |i: usize, j: usize| {
        let (a, b, p, q) = ((i + 1) % 3, (i + 2) % 3, (j + 1) % 3, (j + 2) % 3);
        m[a][p] * m[b][q] - m[a][q] * m[b][p]
    };
    let det = m[0][0] * c(0, 0) + m[0][1] * c(0, 1) + m[0][2] * c(0, 2);
    std::array::from_fn(|i| std::array::from_fn(|j| c(j, i) / det))
}
