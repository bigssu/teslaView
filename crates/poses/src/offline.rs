//! Whole-drive bundle adjustment of the trajectory with a fixed rig.
use crate::{
    causal::held_out,
    motion::{assemble, bracket, corr_at, export, knots, Base, Corr, Inputs, Knots, Quality, Schedule},
    tracks::Tracks,
    wide::Sight,
};
use anyhow::{ensure, Result};
use ds_core::{
    drive::Space,
    geom::{triangulate, Camera, Pose, V3},
    npz::Npz,
    util::{interp, median, noise, thin},
};
use ds_solve::trajectory::{self, Bundle};
use nalgebra::SymmetricEigen;
use rayon::prelude::*;
use std::collections::{BTreeMap, HashSet};

/// A sighting with everything that does not change during the fit.
#[derive(Clone)]
struct Obs {
    k: u32,
    cam: u8,
    uv: [f32; 2],
    /// Parameter blocks around the exposure and the position between them.
    a: usize,
    b: usize,
    alpha: f64,
    base: Base,
    /// Ray in the car frame.
    ray: V3,
}

#[derive(Clone)]
struct Track {
    obs: Vec<Obs>,
    x: V3,
}

struct Fit<'a> {
    cams: &'a [&'a Camera],
    inp: &'a Inputs,
    s: &'a Schedule,
    k: Knots,
    /// Knot times, and the knot at or after each scheduled instant.
    tk: Vec<f64>,
    knot: Vec<usize>,
    corr: Vec<Corr>,
    tracks: Vec<Track>,
}

impl Fit<'_> {
    /// Tracks for the fit, spread over knots, cameras and a 4 x 3 grid, and the held-out ones.
    fn pools(&self, groups: Vec<Vec<Vec<Sight>>>) -> (Vec<Vec<Sight>>, Vec<Vec<Sight>>) {
        let (mut train, mut hold) = (vec![], vec![]);
        for (g, tracks) in groups.into_iter().enumerate() {
            let cross = g == 6;
            let length = |t: &[Sight]| self.s.distance[t[t.len() - 1].0 as usize] - self.s.distance[t[0].0 as usize];
            let mut cells: BTreeMap<usize, Vec<(f64, usize)>> = BTreeMap::new();
            for (i, t) in tracks.iter().enumerate() {
                if t.len() < 4 || length(t) <= 1. {
                    continue;
                }
                if held_out(i, g) {
                    if length(t) > 12. || cross {
                        hold.push(thin(t, 60));
                    }
                    continue;
                }
                let (k, c, uv) = t[0];
                let cam = self.cams[c as usize];
                let x = ((uv[0] / cam.width as f32 * 4.) as usize).min(3);
                let y = ((uv[1] / cam.height as f32 * 3.) as usize).min(2);
                let cell = ((self.knot[k as usize] * 6 + c as usize) * 4 + x) * 3 + y;
                cells.entry(cell).or_default().push(((t.len().min(50) as f64).ln_1p() + 0.9 * noise(i + g * 1_000_003), i));
            }
            let mut keep: Vec<usize> = cells
                .into_values()
                .flat_map(|mut v| {
                    v.sort_by(|a, b| b.0.total_cmp(&a.0));
                    // Each landmark across cameras ties their baselines together: keep two.
                    v.into_iter().take(1 + cross as usize).map(|v| v.1)
                })
                .collect();
            keep.sort_unstable();
            train.extend(keep.into_iter().map(|i| thin(&tracks[i], 16)));
        }
        (train, hold)
    }

    fn observe(&self, &(k, cam, uv): &Sight) -> Option<Obs> {
        let c = self.cams[cam as usize];
        let p = uv.map(|v| v as f64);
        let t = c.row_time(self.s.tc[k as usize][cam as usize], p[1]);
        let (j, alpha) = bracket(&self.tk, t);
        let ray = c.ego_cam.r * c.unproject(p.into())?;
        Some(Obs { k, cam, uv, a: self.k.ids[j], b: self.k.ids[j + 1], alpha, base: self.inp.sample(t), ray })
    }

    /// Pose of the car at the exposure.
    fn pose(&self, o: &Obs) -> Pose {
        assemble(o.base, std::array::from_fn(|i| self.corr[o.a][i] * (1. - o.alpha) + self.corr[o.b][i] * o.alpha))
    }

    /// Reprojection error in native pixels and depth of a landmark. Far off if it does not project.
    fn error(&self, o: &Obs, x: V3) -> (f64, V3) {
        let c = self.cams[o.cam as usize];
        let l = c.ego_cam.apply_inv(self.pose(o).apply_inv(x));
        let e = c.project_raw(l).map_or(1e3, |p| (p.x - o.uv[0] as f64).hypot(p.y - o.uv[1] as f64));
        (e, l)
    }

    /// Triangulate from the starting trajectory; keep landmarks that are plausible and well seen.
    fn triangulate(&self, sights: &[Vec<Sight>]) -> Vec<Track> {
        let one = |t: &Vec<Sight>| {
            let obs = t.iter().map(|s| self.observe(s)).collect::<Option<Vec<_>>>()?;
            let (x, h) = triangulate(obs.iter().map(|o| {
                let p = self.pose(o);
                (p.apply(self.cams[o.cam as usize].ego_cam.p), p.r * o.ray)
            }))?;
            let n = obs.len() as f64;
            let e: Vec<_> = obs.iter().map(|o| self.error(o, x)).collect();
            let good = e.iter().map(|v| v.0.min(48.)).sum::<f64>() / n < 11.
                && e.iter().all(|v| v.1.z > 0.15 && v.1.norm() < 320.)
                && SymmetricEigen::new(h).eigenvalues.min() / n > 1.4e-5;
            good.then_some(Track { obs, x })
        };
        sights.par_iter().filter_map(one).collect()
    }

    fn errors(&self, t: &Track) -> Vec<f64> {
        t.obs
            .iter()
            .map(|o| {
                let (e, l) = self.error(o, t.x);
                if l.z > 0.05 { e } else { 1e3 }
            })
            .collect()
    }

    /// Drop sightings with a large error, and landmarks that lose too many of them.
    fn prune(&mut self, limit: f64) {
        let keep = |t: &Track| {
            let e = self.errors(t);
            let n = t.obs.len() as f64;
            let obs: Vec<Obs> = t.obs.iter().zip(&e).filter(|(_, e)| **e < limit).map(|(o, _)| o.clone()).collect();
            let good = obs.len() >= 4 && obs.len() as f64 / n > 0.75 && e.iter().map(|v| v.min(20.)).sum::<f64>() / n < 4.;
            good.then_some(Track { obs, x: t.x })
        };
        self.tracks = self.tracks.par_iter().filter_map(keep).collect();
    }

    fn solve(&mut self, iterations: usize, loss: f64, gps: &[[f64; 2]]) -> Result<()> {
        let mut b = Bundle {
            cams: self
                .cams
                .iter()
                .map(|c| {
                    let (r, p) = (c.ego_cam.r, c.ego_cam.p);
                    let mut v = [0.; 20];
                    v[..8].copy_from_slice(&c.params);
                    (0..9).for_each(|i| v[8 + i] = r[(i / 3, i % 3)]);
                    (0..3).for_each(|i| v[17 + i] = p[i]);
                    v
                })
                .collect(),
            knots: self.corr.clone(),
            prior: gps.iter().map(|g| [g[0], g[1], 0.034, 2.2, 0.7]).collect(),
            loss,
            ..Default::default()
        };
        b.prior[0] = [0., 0., 0.034, 0.01, 0.01];
        let base: Vec<Base> = self.k.sk.iter().map(|&k| self.inp.base[self.s.ix[k]]).collect();
        let (ids, tk) = (&self.k.ids, &self.tk);
        for j in 0..tk.len() - 1 {
            let (a, c, dt) = (ids[j], ids[j + 1], tk[j + 1] - tk[j]);
            if a == c {
                continue;
            }
            let (dx, dy) = (base[j + 1][0] - base[j][0], base[j + 1][1] - base[j][1]);
            let yaw = (base[j][2] + base[j + 1][2]) / 2.;
            b.edges.push(trajectory::Edge { a: a as u32, b: c as u32, dx, dy, yaw, dist: dx.hypot(dy) });
            if j > 0 && ids[j - 1] != a && dt.max(tk[j] - tk[j - 1]) < 0.55 {
                b.smooth.push(trajectory::Smooth { knots: [ids[j - 1] as u32, a as u32, c as u32], dt: [tk[j] - tk[j - 1], dt] });
            }
        }
        for (i, t) in self.tracks.iter().enumerate() {
            b.points.push(t.x.into());
            b.obs.extend(t.obs.iter().map(|o| trajectory::Obs {
                a: o.a as u32,
                b: o.b as u32,
                point: i as u32,
                cam: o.cam as u32,
                alpha: o.alpha,
                base: o.base,
                uv: o.uv.map(|v| v as f64),
            }));
        }
        let s = b.solve(iterations)?;
        self.corr = b.knots;
        self.tracks.iter_mut().zip(b.points).for_each(|(t, x)| t.x = x.into());
        let mut sum = [[0.; 2]; 6];
        for t in &self.tracks {
            for (o, e) in t.obs.iter().zip(self.errors(t)) {
                sum[o.cam as usize][0] += e * e;
                sum[o.cam as usize][1] += 1.;
            }
        }
        println!(
            "bundle: {} landmarks, {} iterations, cost {:.0} -> {:.0}, RMS px {:.2?}",
            self.tracks.len(),
            s.iterations,
            s.initial_cost,
            s.final_cost,
            sum.map(|v| (v[0] / v[1]).sqrt())
        );
        Ok(())
    }

    fn save(&self, ws: &Space) -> Result<()> {
        let obs: Vec<&Obs> = self.tracks.iter().flat_map(|t| &t.obs).collect();
        let error: Vec<f64> = self.tracks.iter().flat_map(|t| self.errors(t)).collect();
        let (n, m) = (self.tracks.len(), obs.len());
        Npz::default()
            .with("corr", &[self.corr.len(), 6], self.corr.as_flattened())
            .with("pts", &[n, 3], &self.tracks.iter().flat_map(|t| [t.x.x, t.x.y, t.x.z]).collect::<Vec<f64>>())
            .with("n", &[n], &self.tracks.iter().map(|t| t.obs.len() as i64).collect::<Vec<_>>())
            .with("k", &[m], &obs.iter().map(|o| o.k as i32).collect::<Vec<_>>())
            .with("cam", &[m], &obs.iter().map(|o| o.cam).collect::<Vec<_>>())
            .with("uv", &[m, 2], &obs.iter().flat_map(|o| o.uv).collect::<Vec<f32>>())
            .with("error", &[m], &error)
            .save(&ws.at("work/poses/offline-fit.npz"))?;
        // Accuracy of each knot from the landmarks seen around it.
        let mut seen: Vec<(HashSet<usize>, Vec<f64>)> = vec![Default::default(); self.tk.len()];
        let mut e = error.iter();
        for (i, t) in self.tracks.iter().enumerate() {
            for (o, e) in t.obs.iter().zip(e.by_ref()) {
                let k = self.knot[o.k as usize];
                for s in &mut seen[k.saturating_sub(1)..(k + 2).min(self.tk.len())] {
                    s.0.insert(i);
                    s.1.push(*e);
                }
            }
        }
        let count: Vec<f64> = seen.iter().map(|s| s.0.len() as f64).collect();
        let resid: Vec<f64> = seen.iter().map(|s| if s.1.is_empty() { 7. } else { median(&s.1) }).collect();
        let knots: Vec<Corr> = self.k.ids.iter().map(|&i| self.corr[i]).collect();
        let (mut poses, mut q) = (vec![], Quality { sigma_pos: vec![], sigma_rot: vec![], tracks: vec![] });
        for (i, &t) in self.inp.tl.t.iter().enumerate() {
            poses.push(assemble(self.inp.base[i], corr_at(&self.tk, &knots, t)));
            let good = if self.inp.stop[i] { 0. } else { interp(t, &self.tk, &count) };
            let f = (1. + interp(t, &self.tk, &resid)) / good.max(1.).sqrt();
            q.sigma_pos.push(0.035 + f);
            q.sigma_rot.push((0.045 + 1.3 * f).to_radians());
            q.tracks.push(good as i32);
        }
        export(ws, "ego", &self.inp.tl.t, poses, &q, &self.inp.stop)?;
        Ok(())
    }
}

/// scipy.ndimage.gaussian_filter1d
fn smooth(v: &[f64], sigma: f64) -> Vec<f64> {
    let r = (4. * sigma + 0.5) as isize;
    let k: Vec<f64> = (-r..=r).map(|i| (-0.5 * (i as f64 / sigma).powi(2)).exp()).collect();
    let (sum, n) = (k.iter().sum::<f64>(), v.len() as isize);
    let at = |i: isize| {
        let i = i.rem_euclid(2 * n);
        v[if i < n { i } else { 2 * n - 1 - i } as usize]
    };
    (0..n).map(|i| k.iter().zip(-r..).map(|(w, d)| w * at(i + d)).sum::<f64>() / sum).collect()
}

pub fn run(ws: &Space, cams: &[&Camera], inp: &Inputs, s: &Schedule, lk: &[Tracks], cross: Vec<Vec<Sight>>, causal: Vec<Corr>) -> Result<()> {
    let k = knots(s, &inp.tl.t, &inp.stop);
    let tk: Vec<f64> = k.sk.iter().map(|&i| s.t[i]).collect();
    ensure!(tk.len() > 2, "the drive is too short for a trajectory fit");
    let firsts: Vec<usize> = k.sk.iter().zip(&k.first).filter(|(_, f)| **f).map(|(&k, _)| k).collect();
    let z = Npz::open(&ws.at("data/drive/timeline.npz"))?;
    let drift = |g: Vec<f64>, c: usize| smooth(&g.iter().zip(&inp.base).map(|(g, b)| g - b[c]).collect::<Vec<_>>(), 24.);
    let (gx, gy) = (drift(z.f64("gps_x")?, 0), drift(z.f64("gps_y")?, 1));
    let gps: Vec<[f64; 2]> = firsts.iter().map(|&k| [gx[s.ix[k]], gy[s.ix[k]]]).collect();
    let mut groups: Vec<Vec<Vec<Sight>>> = lk
        .iter()
        .enumerate()
        .map(|(c, l)| {
            let mut t = vec![vec![]; l.total];
            for k in 0..s.t.len() {
                for i in l.ptr[k]..l.ptr[k + 1] {
                    t[l.id[i] as usize].push((k as u32, c as u8, l.uv[i]));
                }
            }
            t
        })
        .collect();
    groups.push(cross);
    let knot = s.t.iter().map(|t| tk.partition_point(|v| v < t).min(tk.len() - 1)).collect();
    let mut f = Fit { cams, inp, s, k, tk, knot, corr: firsts.iter().map(|&k| causal[k]).collect(), tracks: vec![] };
    let (train, hold) = f.pools(groups);
    let flat: Vec<&Sight> = hold.iter().flatten().collect();
    Npz::default()
        .with("num", &[hold.len()], &hold.iter().map(|t| t.len() as i64).collect::<Vec<_>>())
        .with("k", &[flat.len()], &flat.iter().map(|o| o.0 as i32).collect::<Vec<_>>())
        .with("c", &[flat.len()], &flat.iter().map(|o| o.1).collect::<Vec<_>>())
        .with("uv", &[flat.len(), 2], &flat.iter().flat_map(|o| o.2).collect::<Vec<f32>>())
        .save(&ws.at("work/poses/hold.npz"))?;
    f.tracks = f.triangulate(&train);
    println!("{} candidate landmarks, {} usable, {} held out", train.len(), f.tracks.len(), hold.len());
    f.solve(32, 3.2, &gps)?;
    f.prune(5.);
    f.solve(24, 2., &gps)?;
    f.save(ws)
}
