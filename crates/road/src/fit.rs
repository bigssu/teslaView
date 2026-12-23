//! Suspension attitude and planar corrections of the poses from matched road patches.
use crate::pairs::{Pair, Sight};
use anyhow::{Context as _, Result};
use ds_core::{
    drive::Space,
    geom::{Camera, Trajectory, V3},
    npz::Npz,
};
use ds_poses::motion::{bracket, corr_at, knots, Corr, Inputs, Knots, Schedule};
use ds_solve::skyline::Skyline;
use nalgebra::{Matrix2, Matrix2x6, Matrix6, Vector2, Vector6};
use rayon::prelude::*;

/// What every step of the road fit reads.
pub struct Context<'a> {
    pub ws: &'a Space,
    pub cams: Vec<&'a Camera>,
    pub inp: Inputs,
    pub s: Schedule,
    pub k: Knots,
    /// Times of the knots.
    pub tk: Vec<f64>,
}

impl<'a> Context<'a> {
    pub fn new(ws: &'a Space, cams: Vec<&'a Camera>, inp: Inputs, s: Schedule) -> Self {
        let k = knots(&s, &inp.tl.t, &inp.stop);
        let tk = k.sk.iter().map(|&i| s.t[i]).collect();
        Self { ws, cams, inp, s, k, tk }
    }

    /// Timeline index at the first knot of every parameter block.
    pub fn blocks(&self) -> Vec<usize> {
        self.k.sk.iter().zip(&self.k.first).filter(|(_, f)| **f).map(|(&k, _)| self.s.ix[k]).collect()
    }

    /// Pairs for the whole-drive fits: all that are not held out, up to 140 000.
    pub fn sample<'p>(&self, pairs: &'p [Pair]) -> Vec<&'p Pair> {
        let all: Vec<&Pair> = pairs.iter().filter(|p| !p.hold).collect();
        crate::pick(all.len(), 140_000).into_iter().map(|i| all[i]).collect()
    }
}

/// A sighting as a ray of the car at its exposure.
#[derive(Clone, Copy)]
pub struct Ray {
    pub t: f64,
    pub yaw: f64,
    pub xy: [f64; 2],
    /// Direction and origin (camera mount) in the car frame.
    pub ray: V3,
    pub o: V3,
}

impl Ray {
    pub fn new(x: &Context, s: &Sight, tr: &Trajectory) -> Result<Self> {
        let cam = x.cams[s.c];
        let uv = s.uv.map(|v| v as f64);
        let t = cam.row_time(x.s.tc[s.k][s.c], uv[1]);
        let ray = cam.ego_cam.r * cam.unproject(uv.into()).with_context(|| format!("{}: match outside the lens", cam.name))?;
        let e = tr.world_ego(t);
        Ok(Self { t, yaw: e.r[(1, 0)].atan2(e.r[(0, 0)]), xy: [e.p.x, e.p.y], ray, o: cam.ego_cam.p })
    }

    /// Road position seen by the ray and its derivative, for a car with pitch, roll and height
    /// `v[..3]` over the road and corrections x, y, yaw `v[3..]` of its planar pose.
    fn ground(&self, v: &Corr) -> (Vector2<f64>, Matrix2x6<f64>) {
        let [p, r, h, x, y, w] = *v;
        let ((sp, cp), (sr, cr), (si, co)) = (p.sin_cos(), r.sin_cos(), (w + self.yaw).sin_cos());
        let turn = |a: &V3| {
            let z = sr * a.y + cr * a.z;
            V3::new(cp * a.x - sp * z, cr * a.y - sr * a.z, sp * a.x + cp * z)
        };
        let (u, o) = (turn(&self.ray), turn(&self.o));
        let g = o - u * ((o.z + h) / u.z.min(-1e-7));
        let mut j = Matrix2x6::zeros();
        for (k, q) in [V3::new(-g.z, 0., g.x), V3::new(cp, 0., sp).cross(&g), V3::zeros()].into_iter().enumerate() {
            let s = (q.z + (k == 2) as u8 as f64) / u.z;
            let (a, b) = (q.x - u.x * s, q.y - u.y * s);
            j[(0, k)] = co * a - si * b;
            j[(1, k)] = si * a + co * b;
        }
        let d = Vector2::new(co * g.x - si * g.y, si * g.x + co * g.y);
        (j[(0, 3)], j[(1, 4)], j[(0, 5)], j[(1, 5)]) = (1., 1., -d.y, d.x);
        (Vector2::new(d.x + x + self.xy[0], d.y + y + self.xy[1]), j)
    }
}

/// Pitch and roll of the body expected from acceleration: low-passed -ay, -ax (not yet scaled).
fn accel(x: &Context) -> Result<Vec<[f64; 2]>> {
    let z = Npz::open(&x.ws.at("data/drive/timeline.npz"))?;
    let (ax, ay, t) = (z.f64("ax")?, z.f64("ay")?, &x.inp.tl.t);
    let mut f: Vec<[f64; 2]> = ax.iter().zip(&ay).map(|(x, y)| [-y, -x]).collect();
    for i in 1..f.len() {
        let w = if x.inp.stop[i] { 0. } else { 1. - (-(t[i] - t[i - 1]) / 0.20).exp() };
        f[i] = std::array::from_fn(|k| f[i - 1][k] + (f[i][k] - f[i - 1][k]) * w);
    }
    Ok(f)
}

/// Corrections of `ego_v1` at every timeline sample, from all pairs at once.
pub fn batch(x: &Context, pairs: &[&Pair]) -> Result<Vec<Corr>> {
    let tr = Trajectory::load(&x.ws.at("poses/ego_v1.npz"))?;
    let (ids, tk) = (&x.k.ids, &x.tk);
    let nk = ids[ids.len() - 1] + 1;
    // The last four unknowns are the attitude at rest and per m/s2, for pitch and roll.
    let nt = 6 * nk + 4;
    struct Obs {
        rays: [Ray; 2],
        /// First parameter of the knots around each ray, and the position between them.
        at: [(usize, usize, f64); 2],
        w: f64,
    }
    let obs = pairs
        .par_iter()
        .map(|p| {
            let rays = [Ray::new(x, &p.a, &tr)?, Ray::new(x, &p.b, &tr)?];
            let at = rays.map(|r| {
                let (j, u) = bracket(tk, r.t);
                (6 * ids[j], 6 * ids[j + 1], u)
            });
            let same = if p.a.k == p.b.k { 0.65 } else { 1. };
            Ok(Obs { rays, at, w: ((p.score as f64 - 0.65) / 0.30).clamp(0.25, 1.) * same })
        })
        .collect::<Result<Vec<_>>>()?;

    // Penalties: weighted sums of parameters that should be zero.
    let mut prior: Vec<Vec<(usize, f64)>> = vec![];
    let ac = accel(x)?;
    for (k, i) in x.blocks().into_iter().enumerate() {
        for (q, s) in [0.006, 0.007, 0.035, 0.16, 0.16, 0.006].into_iter().enumerate() {
            let mut row = vec![(6 * k + q, 1. / s)];
            if q < 2 {
                row.extend([(6 * nk + q, -1. / s), (6 * nk + 2 + q, -ac[i][q] / s)]);
            }
            prior.push(row);
        }
    }
    prior.extend([0.012, 0.012, 0.008, 0.008].iter().enumerate().map(|(q, s)| vec![(6 * nk + q, 1. / s)]));
    for j in (0..tk.len() - 1).filter(|&j| ids[j] != ids[j + 1]) {
        let dt = (tk[j + 1] - tk[j]).min(0.3);
        let dd = x.s.distance[x.k.sk[j + 1]] - x.s.distance[x.k.sk[j]];
        let sigma = [0.0017 + 0.003 * dt, 0.002 + 0.004 * dt, 0.008 + 0.018 * dt, 0.009 + 0.009 * dd, 0.009 + 0.009 * dd, 0.0009 + 0.0004 * dd];
        prior.extend(sigma.iter().enumerate().map(|(q, s)| vec![(6 * ids[j] + q, -1. / s), (6 * ids[j + 1] + q, 1. / s)]));
    }

    let mut start: Vec<usize> = (0..nt).collect();
    let mut link = |a: usize, b: usize| start[a.max(b)] = start[a.max(b)].min(a.min(b));
    for r in &prior {
        r.iter().for_each(|a| link(a.0, r[0].0));
    }
    for o in &obs {
        let lo = o.at.iter().map(|a| a.0.min(a.1)).min().unwrap();
        o.at.iter().flat_map(|a| [a.0, a.1]).for_each(|b| (b..b + 6).for_each(|i| link(i, lo)));
    }
    let mut v = vec![0.; nt];
    for scale in [0.15, 0.085, 0.055, 0.04, 0.035, 0.035] {
        let at = |a: &(usize, usize, f64)| -> Corr { std::array::from_fn(|q| v[a.0 + q] * (1. - a.2) + v[a.1 + q] * a.2) };
        let terms: Vec<_> = obs
            .par_iter()
            .map(|o| {
                let ((ga, ja), (gb, jb)) = (o.rays[0].ground(&at(&o.at[0])), o.rays[1].ground(&at(&o.at[1])));
                let e = ga - gb;
                let w = o.w / (1. + (e.norm() / scale).powi(2)).sqrt() / 0.023;
                let [(a, b, u), (c, d, s)] = o.at;
                let jac = [(a, ja * ((1. - u) * w)), (b, ja * (u * w)), (c, jb * (-(1. - s) * w)), (d, jb * (-s * w))];
                (e * w, jac)
            })
            .collect();
        let mut h = Skyline::zeros(start.clone());
        let mut g = vec![0.; nt];
        for r in &prior {
            let e: f64 = r.iter().map(|(i, c)| c * v[*i]).sum();
            for &(i, a) in r {
                g[i] -= a * e;
                r.iter().filter(|(j, _)| *j <= i).for_each(|&(j, b)| *h.at(i, j) += a * b);
            }
        }
        for (e, jac) in &terms {
            for (i, a) in jac {
                let d = a.tr_mul(e);
                (0..6).for_each(|q| g[i + q] -= d[q]);
                for (j, b) in jac.iter().filter(|(j, _)| j <= i) {
                    let m = a.tr_mul(b);
                    for p in 0..6 {
                        for q in (0..6).filter(|q| j + q <= i + p) {
                            *h.at(i + p, j + q) += m[(p, q)];
                        }
                    }
                }
            }
        }
        h.factor().context("road fit")?;
        h.solve(&mut g);
        v.iter_mut().zip(&g).for_each(|(v, d)| *v += d);
    }
    let knots: Vec<Corr> = ids.iter().map(|i| std::array::from_fn(|q| v[6 * i + q])).collect();
    Ok(x.inp.tl.t.iter().map(|&t| corr_at(tk, &knots, t)).collect())
}

/// Corrections of `ego_causal_v1` at every timeline sample using past pairs only, and how long
/// after each sample they were known.
pub fn causal(x: &Context, pairs: &[&Pair]) -> Result<(Vec<Corr>, Vec<f64>)> {
    let tr = Trajectory::load(&x.ws.at("poses/ego_causal_v1.npz"))?;
    let (s, t, stop) = (&x.s, &x.inp.tl.t, &x.inp.stop);
    let acc = accel(x)?;
    let mut keys: Vec<usize> = x.k.sk.iter().copied().chain(pairs.iter().flat_map(|p| [p.a.k, p.b.k])).collect();
    keys.sort_unstable();
    keys.dedup();
    let rays: Vec<[Ray; 2]> = pairs.par_iter().map(|p| Ok([Ray::new(x, &p.a, &tr)?, Ray::new(x, &p.b, &tr)?])).collect::<Result<_>>()?;
    let mut by_key = vec![vec![]; s.t.len()];
    pairs.iter().enumerate().for_each(|(i, p)| by_key[p.a.k].push(i));

    let mut fits: Vec<Corr> = vec![[0.; 6]];
    let mut slot = vec![0; s.t.len()];
    slot[keys[0]] = 0;
    // Regression of pitch and of roll on [1, acceleration], refined along the way.
    let mut coeff = [Vector2::zeros(); 2];
    let mut info = [Matrix2::new(8., 0., 0., 20.); 2];
    let mut rhs = [Vector2::zeros(); 2];
    for q in 1..keys.len() {
        let (k, last) = (keys[q], keys[q - 1]);
        slot[k] = q;
        let (dt, dist) = (s.t[k] - s.t[last], s.distance[k] - s.distance[last]);
        let mut pred = fits[q - 1];
        if stop[s.ix[k]] && stop[s.ix[last]] {
            fits.push(pred);
            continue;
        }
        let feature = acc[s.ix[k]].map(|a| Vector2::new(1., a));
        for i in 0..2 {
            pred[i] += (feature[i].dot(&coeff[i]) - pred[i]) * (1. - (-dt / 0.32).exp());
        }
        pred[2] *= (-dt / 0.48).exp();
        (3..6).for_each(|i| pred[i] *= (-dt / 2.).exp());
        let idx = &by_key[k];
        if !idx.is_empty() {
            let prior = Vector6::from(pred);
            let mut v = prior;
            let sigma = [0.003, 0.0035, 0.016, 0.012 + 0.013 * dist, 0.012 + 0.013 * dist, 0.0013 + 0.0006 * dist];
            let reg = Matrix6::from_diagonal(&Vector6::from(sigma.map(|s: f64| s.powi(-2))));
            for _ in 0..4 {
                let cur: Corr = v.into();
                let (mut h, mut g) = (reg, reg * (v - prior));
                for &i in idx {
                    let past = pairs[i].b.k != k;
                    let (ga, mut j) = rays[i][0].ground(&cur);
                    let (gb, jb) = rays[i][1].ground(if past { &fits[slot[pairs[i].b.k]] } else { &cur });
                    if !past {
                        j -= jb;
                    }
                    let e = ga - gb;
                    let w = 1. / (1. + (e.norm() / 0.045).powi(2)) / (0.03 * 0.03);
                    h += j.tr_mul(&j) * w;
                    g += j.tr_mul(&e) * w;
                }
                v -= h.cholesky().context("causal road fit")?.solve(&g);
            }
            pred = v.into();
            if idx.len() >= 8 {
                let w = (idx.len() as f64 / 35.).min(1.);
                for i in 0..2 {
                    info[i] += feature[i] * feature[i].transpose() * w;
                    rhs[i] += feature[i] * (w * pred[i]);
                    coeff[i] = info[i].cholesky().context("suspension gains")?.solve(&rhs[i]);
                }
            }
        }
        fits.push(pred);
    }

    // End of the latest exposure at every scheduled instant.
    let exposure: Vec<f64> = s.tc.iter().map(|tc| (0..6).map(|i| tc[i] + x.cams[i].time_offset_s + 0.5 * x.cams[i].rs_readout_s.abs()).fold(f64::MIN, f64::max)).collect();
    // When the first causal trajectory was known at a time: the next sample, the next instant it
    // was fitted at, and the pictures of that instant.
    let mut begin: Vec<usize> = (0..t.len()).collect();
    (1..t.len()).filter(|&i| stop[i] && stop[i - 1]).for_each(|i| begin[i] = begin[i - 1]);
    let available = |time: f64| {
        let m = t.partition_point(|v| *v < time).min(t.len() - 1);
        let q = s.t.partition_point(|v| *v < t[begin[m]]).min(s.t.len() - 1);
        t[m].max(s.t[q]).max(exposure[q])
    };
    let mut known: Vec<f64> = keys.iter().map(|&k| exposure[k].max(available(exposure[k]))).collect();
    (1..known.len()).for_each(|i| known[i] = known[i].max(known[i - 1]));
    let tk: Vec<f64> = keys.iter().map(|&k| s.t[k]).collect();
    let (mut out, mut lag) = (vec![], vec![]);
    for &t in t {
        let (j, u) = bracket(&tk, t);
        let j = j + (u > 0.) as usize;
        // Rather than wait half a second for the next instant, keep the last one.
        let late = known[j] > t + 0.49;
        let j = if late { known.partition_point(|v| *v <= t + 0.49).saturating_sub(1) } else { j };
        out.push(if late { fits[j] } else { corr_at(&tk, &fits, t) });
        lag.push((available(t).max(known[j]) - t).max(0.));
    }
    Ok((out, lag))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derivatives_of_the_road_position() {
        let r = Ray { t: 0., yaw: 0.7, xy: [3., -2.], ray: V3::new(0.8, 0.2, -0.3).normalize(), o: V3::new(1.9, 0.1, 1.4) };
        let v = [0.01, -0.02, 0.03, 0.1, 0.2, -0.05];
        let (_, j) = r.ground(&v);
        for k in 0..6 {
            let mut d = [v; 2];
            (d[0][k], d[1][k]) = (v[k] - 1e-6, v[k] + 1e-6);
            let n = (r.ground(&d[1]).0 - r.ground(&d[0]).0) / 2e-6;
            assert!((n - j.column(k)).norm() < 1e-6, "{k}: {n} {}", j.column(k));
        }
        // Level car without corrections: plain intersection with the ground.
        let g = r.ground(&[0.; 6]).0;
        let e = r.o + r.ray * (r.o.z / -r.ray.z);
        assert!((g - Vector2::new(3. + 0.7f64.cos() * e.x - 0.7f64.sin() * e.y, -2. + 0.7f64.sin() * e.x + 0.7f64.cos() * e.y)).norm() < 1e-12);
    }
}
