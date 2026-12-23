//! Landmarks, camera parameters and car motion over a set of instants, and their joint fit.
use crate::samples::Shot;
use anyhow::{ensure, Result};
use ds_core::{
    car,
    drive::{frame_path, Meta, Space},
    geom::{exp, rot_z, triangulate, Pose, RigSpec, V3},
    img::read_gray,
    util::{noise, thin},
    CAMS,
};
use ds_features::{extract, join, verified, Features};
use ds_solve::{
    rig::{Bundle, Camera, Frame, Free, Motion, Obs},
    trajectory::fisheye,
};
use nalgebra::Rotation3;
use rayon::prelude::*;
use std::{
    collections::{BTreeSet, HashMap},
    path::Path,
};

/// Features per picture. A landmark's sighting is the number picture * MAX + feature.
pub const MAX: usize = 3100;

/// Pairs of cameras with a common view.
const ADJACENT: [(usize, usize); 10] = [(0, 2), (0, 3), (2, 4), (3, 5), (1, 4), (1, 5), (1, 2), (1, 3), (2, 3), (4, 5)];

pub struct Scene {
    pub shots: Vec<Shot>,
    /// Correction of the telemetry pose: rotation, then position.
    pub corr: Vec<[f64; 6]>,
    pub cam: Vec<Camera>,
    pub size: [[f64; 2]; 6],
    pub features: Vec<Features>,
    links: Vec<(usize, usize, Vec<[u32; 2]>)>,
    pub points: Vec<(V3, Vec<usize>)>,
}

/// Expected cameras of the car, with their uncertainty.
pub fn nominal(meta: &Meta) -> Vec<Camera> {
    (0..6)
        .map(|i| {
            let [w, h] = meta.sizes[CAMS[i]].map(|v| v as f64);
            let (f, p) = (car::FOCAL[i] * w, car::MOUNTS[i].1);
            let mean = [f, f, w / 2., h / 2., 0., 0., 0., 0., 0., 0., 0., p[0], p[1], p[2], 0., 0.];
            let mut sigma = [0., 0., 35., 35., 0.25, 0.08, 0.01, 0.01, 0.25, 0.25, 0.35, 0.25, 0.12, 0.15, 0.01, 0.008];
            sigma[..2].fill(f * 0.35);
            camera(mean, sigma, i, h)
        })
        .collect()
}

/// Cameras of a known rig.
pub fn stored(rig: &RigSpec) -> Vec<Camera> {
    let one = |i: usize| {
        let c = &rig.cameras[CAMS[i]];
        let pose = Pose::from_rows(&c.ego_cam);
        let w = ds_core::geom::log(&(car::mount(i).transpose() * pose.r));
        let mut p = [0.; 16];
        p[..8].copy_from_slice(&c.params);
        p[8..11].copy_from_slice(w.as_slice());
        p[11..14].copy_from_slice(pose.p.as_slice());
        (p[14], p[15]) = (c.time_offset_s, c.rs_readout_s.unwrap_or(0.));
        camera(p, [1.; 16], i, c.height as f64)
    };
    (0..6).map(one).collect()
}

fn camera(p: [f64; 16], sigma: [f64; 16], i: usize, height: f64) -> Camera {
    let m = car::mount(i);
    Camera { p, mount: std::array::from_fn(|k| m[(k / 3, k % 3)]), mean: p, sigma, height }
}

/// How the car's motion enters the fit.
#[derive(Clone, Copy, PartialEq)]
pub enum Mode {
    /// Telemetry holds the scale; clocks stay.
    Geometry,
    /// Clocks and readout too, with the car moving along its heading.
    Timing,
    /// Fixed cameras and no telemetry.
    Blind,
}

impl Scene {
    pub fn new(ws: &Space, store: &Path, shots: Vec<Shot>, cam: Vec<Camera>) -> Result<Self> {
        let masks = CAMS.iter().map(|c| read_gray(&store.join(format!("masks/{c}.png")))).collect::<Result<Vec<_>>>()?;
        let features = (0..shots.len() * 6)
            .into_par_iter()
            .map(|i| {
                let c = i % 6;
                let mut m = read_gray(&frame_path(ws, CAMS[c], shots[i / 6].ns[c]))?;
                let mut mask = masks[c].clone();
                ensure!((m.w, m.h) == (mask.w, mask.h), "the body mask of {} has another size", CAMS[c]);
                let (w, h) = (m.w, m.h);
                if c == 0 {
                    // The long front lens resolves more than the others can match.
                    let small = |v: usize| (v as f64 * 0.72).round_ties_even() as usize;
                    m = ds_core::cv::resize_area(&m, small(w), small(h));
                    mask = ds_core::cv::resize_nearest(&mask, m.w, m.h);
                }
                Ok(extract(&m, &mask, 3000, [w as f64 / m.w as f64, h as f64 / m.h as f64]))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut pairs = BTreeSet::new();
        let mut add = |k: usize, a: usize, j: isize, b: usize| {
            if (0..shots.len() as isize).contains(&j) && shots[j as usize].seg == shots[k].seg {
                let (u, v) = (6 * k + a, 6 * j as usize + b);
                pairs.insert((u.min(v), u.max(v)));
            }
        };
        for k in 0..shots.len() {
            for step in [1, 2, 3, 5, 8] {
                (0..6).for_each(|c| add(k, c, k as isize + step, c));
            }
            for (a, b) in ADJACENT {
                [-10, -5, -2, 0, 2, 5, 10].iter().for_each(|step| add(k, a, k as isize + step, b));
            }
        }
        let mut links: Vec<_> = pairs
            .into_par_iter()
            .map(|(i, j)| (i, j, verified(&features[i], &features[j], if i % 6 == j % 6 { 0.75 } else { 0.77 }, 3.5, 600)))
            .filter(|l| !l.2.is_empty())
            .collect();
        links.sort_by_key(|(i, j, m)| (i % 6 != j % 6, (j / 6).abs_diff(i / 6), usize::MAX - m.len(), *i));
        let size = std::array::from_fn(|c| [masks[c].w as f64, masks[c].h as f64]);
        Ok(Scene { corr: vec![[0.; 6]; shots.len()], shots, cam, size, features, links, points: vec![] })
    }

    /// Pose of a camera in the car.
    pub fn mount(&self, c: usize) -> Pose {
        let p = &self.cam[c].p;
        Pose::new(car::mount(c) * exp(V3::new(p[8], p[9], p[10])), V3::new(p[11], p[12], p[13]))
    }

    /// Pose of the car `tau` after an instant.
    pub fn car(&self, k: usize, tau: f64) -> Pose {
        let (b, q) = (&self.shots[k].base, &self.corr[k]);
        let r = rot_z(b[2] + tau * b[5]) * exp(V3::new(q[0], q[1], q[2]));
        Pose::new(r, V3::new(b[0] + tau * b[3] + q[3], b[1] + tau * b[4] + q[4], q[5]))
    }

    /// Pose of a camera while it exposes row `v`.
    pub fn view(&self, k: usize, c: usize, v: f64) -> Pose {
        let p = &self.cam[c].p;
        self.car(k, self.shots[k].dt[c] + p[14] + p[15] * (v / self.size[c][1] - 0.5)) * self.mount(c)
    }

    pub fn pixel(&self, node: usize) -> [f64; 2] {
        self.features[node / MAX].p[node % MAX].map(|v| v as f64)
    }

    /// Origin and direction of a sighting in the world.
    pub fn ray(&self, node: usize) -> (V3, V3) {
        let (k, c, uv) = (node / MAX / 6, node / MAX % 6, self.pixel(node));
        let p = &self.cam[c].p;
        let (x, y) = ((uv[0] - p[2]) / p[0], (uv[1] - p[3]) / p[1]);
        let r = x.hypot(y);
        let mut th = r;
        for _ in 0..7 {
            let t = th * th;
            let d = (th * (1. + t * (p[4] + t * p[5])) - r) / (1. + t * (3. * p[4] + 5. * t * p[5])).max(0.2);
            th -= d.clamp(-0.15, 0.15);
        }
        let s = th.sin() / r.max(1e-10);
        let pose = self.view(k, c, uv[1]);
        (pose.p, pose.r * V3::new(x * s, y * s, th.cos()))
    }

    /// Where the camera of a sighting sees `x`: distance from the sighting in pixels, and depth.
    pub fn error(&self, node: usize, x: V3) -> (f64, f64) {
        let uv = self.pixel(node);
        let d = self.view(node / MAX / 6, node / MAX % 6, uv[1]).apply_inv(x);
        let p = &self.cam[node / MAX % 6].p;
        let (u, v) = fisheye([d.x, d.y, d.z], p[..8].try_into().unwrap());
        ((u - uv[0]).hypot(v - uv[1]), d.z)
    }

    /// Tracks of at least three sightings. Links between cameras must agree with the present
    /// cameras.
    fn tracks(&self, cross: bool) -> Vec<Vec<usize>> {
        let pairs: Vec<Vec<(usize, usize)>> = self
            .links
            .par_iter()
            .filter(|(i, j, _)| cross || i % 6 == j % 6)
            .map(|(i, j, m)| {
                let agree = |&(u, v): &(usize, usize)| {
                    let ((c, s), (d, t)) = (self.ray(u), self.ray(v));
                    let error = (d - c).dot(&s.cross(&t)).abs() / (d - c).cross(&s).norm().max(1e-9);
                    i % 6 == j % 6 || error * self.cam[i % 6].p[0].min(self.cam[j % 6].p[0]) < 10.
                };
                m.iter().map(|[a, b]| (i * MAX + *a as usize, j * MAX + *b as usize)).filter(agree).collect()
            })
            .collect();
        let mut t = join(self.features.len(), MAX, pairs.into_iter().flatten());
        t.retain(|t| t.len() >= 3);
        t.iter_mut().for_each(|t| t.sort_unstable());
        t
    }

    /// Choose tracks with a small error, at most `limit` that start in the same part of a picture.
    pub fn start(&mut self, cross: bool, limit: usize, cut: f64) -> Result<()> {
        let tracks = self.tracks(cross);
        let candidate = |(i, t): (usize, &Vec<usize>)| {
            let t = thin(t, 18);
            let (x, _) = triangulate(t.iter().map(|&n| self.ray(n)))?;
            let e: Vec<_> = t.iter().map(|&n| self.error(n, x)).collect();
            let mean = e.iter().map(|e| e.0.min(100.)).sum::<f64>() / t.len() as f64;
            let far = (x - self.ray(t[0]).0).norm();
            if !(mean < cut && far > 0.6 && far < 330. && e.iter().all(|e| e.1 > 0.02)) {
                return None;
            }
            let several = t.iter().any(|n| n / MAX % 6 != t[0] / MAX % 6);
            let score = (t.len() as f64).ln() * 2. + 2. * several as u8 as f64 - (mean / cut).ln_1p() + 2. * noise(i);
            Some((score, x, t))
        };
        let mut found: Vec<_> = tracks.par_iter().enumerate().filter_map(candidate).collect();
        found.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut count: HashMap<(usize, usize, usize), usize> = HashMap::new();
        self.points = found
            .into_iter()
            .filter(|(_, _, t)| {
                let (uv, s) = (self.pixel(t[0]), self.size[t[0] / MAX % 6]);
                let n = count.entry((t[0] / MAX, (uv[0] / s[0] * 4.) as usize, (uv[1] / s[1] * 3.) as usize)).or_default();
                *n += 1;
                *n <= limit
            })
            .map(|(_, x, t)| (x, t))
            .collect();
        ensure!(self.points.len() >= 50, "only {} landmarks found", self.points.len());
        Ok(())
    }

    /// Drop sightings with a large error, and landmarks with fewer than three left.
    pub fn prune(&mut self, cut: f64) {
        let mut points = std::mem::take(&mut self.points);
        points.par_iter_mut().for_each(|(x, t)| {
            t.retain(|&n| {
                let e = self.error(n, *x);
                e.0 < cut && e.1 > 0.
            })
        });
        points.retain(|p| p.1.len() >= 3);
        self.points = points;
    }

    pub fn fit(&mut self, iterations: usize, loss: f64, mode: Mode) -> Result<()> {
        let sigma = if mode == Mode::Blind { [1e6; 6] } else { [0.035, 0.035, 0.013, 0.28, 0.28, 0.45] };
        let mut b = Bundle { cameras: self.cam.clone(), ..Default::default() };
        b.frames = self.shots.iter().zip(&self.corr).map(|(s, c)| Frame { base: s.base, p: *c, sigma }).collect();
        if mode == Mode::Blind {
            // One pose is held to fix the frame of reference.
            b.frames[0].sigma = [1e-8; 6];
        }
        for (k, w) in self.shots.windows(2).enumerate() {
            if mode == Mode::Timing && w[0].seg == w[1].seg {
                let (p, q) = (&w[0].base, &w[1].base);
                let (dx, dy) = (q[0] - p[0], q[1] - p[1]);
                let dist = dx.hypot(dy);
                let sigma = [0.018 + 0.016 * dist, 0.018 + 0.008 * dist];
                b.motion.push(Motion { a: k as u32, b: k as u32 + 1, dx, dy, yaw: (p[2] + q[2]) / 2., dist, sigma });
            }
        }
        for (i, (x, t)) in self.points.iter().enumerate() {
            b.points.push((*x).into());
            b.obs.extend(t.iter().map(|&n| {
                let (frame, cam) = (n / MAX / 6, n / MAX % 6);
                Obs { frame: frame as u32, cam: cam as u32, point: i as u32, dt: self.shots[frame].dt[cam], uv: self.pixel(n) }
            }));
        }
        let free = match mode {
            Mode::Geometry => Free::Geometry,
            Mode::Timing => Free::Timing,
            Mode::Blind => Free::Nothing,
        };
        let s = b.solve(iterations, loss, free)?;
        self.cam = b.cameras;
        self.corr = b.frames.iter().map(|f| f.p).collect();
        self.points.iter_mut().zip(b.points).for_each(|(p, x)| p.0 = x.into());
        let mut sum = [[0.; 2]; 6];
        for (x, t) in &self.points {
            for &n in t {
                let v = &mut sum[n / MAX % 6];
                *v = [v[0] + self.error(n, *x).0.powi(2), v[1] + 1.];
            }
        }
        println!(
            "rig fit: {} landmarks, {} iterations, cost {:.0} -> {:.0}, RMS px {:.2?}",
            self.points.len(),
            s.iterations,
            s.initial_cost,
            s.final_cost,
            sum.map(|v| (v[0] / v[1]).sqrt())
        );
        Ok(())
    }

    /// Fit everything from the expected cameras.
    pub fn run(&mut self) -> Result<()> {
        self.start(false, 2, 30.)?;
        self.fit(35, 5., Mode::Geometry)?;
        self.prune(9.);
        self.fit(25, 2., Mode::Geometry)?;
        // Better cameras let more matches through.
        self.start(true, 5, 9.)?;
        self.fit(30, 2., Mode::Geometry)?;
        self.prune(4.);
        self.fit(22, 1.6, Mode::Geometry)?;
        self.prune(3.);
        self.fit(18, 1.6, Mode::Geometry)?;
        self.fit(35, 1.6, Mode::Timing)
    }

    pub fn yaw(&self, k: usize) -> f64 {
        Rotation3::from_matrix_unchecked(self.car(k, 0.).r).euler_angles().2
    }
}
