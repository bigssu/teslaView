//! Checks a rig on stretches of road that no fit has seen, without telemetry.
use crate::{
    samples::Samples,
    scene::{stored, Mode, Scene, MAX},
};
use anyhow::Result;
use ds_core::{
    drive::Space,
    geom::{triangulate, RigSpec, V3},
    util::median,
    CAMS,
};
use nalgebra::SymmetricEigen;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, HashMap},
    path::Path,
};

#[derive(Debug, Default, Serialize, Deserialize)]
pub struct Check {
    /// Median distance, in pixels of a 1448 pixel wide picture, between a camera's features and
    /// the landmarks measured by the other cameras alone. Only cameras with enough of them.
    pub lens_px: BTreeMap<String, f64>,
    pub pooled_px: Option<f64>,
    /// Distance driven as seen by the cameras over that of telemetry, per stretch and start.
    pub scale: Vec<f64>,
    pub warnings: Vec<String>,
}

impl Check {
    /// Cameras clearly worse than at calibration.
    pub fn worse_than(&self, old: &Check) -> Vec<String> {
        self.lens_px
            .iter()
            .filter(|(c, v)| **v > (3. * old.lens_px.get(*c).copied().unwrap_or(1.8)).max(3.))
            .map(|(c, v)| format!("{c} off by {v:.1} px"))
            .collect()
    }
}

/// numpy.gradient over uneven steps.
fn gradient(y: &[f64], t: &[f64]) -> Vec<f64> {
    let n = y.len();
    let slope = |a: usize, b: usize| (y[b] - y[a]) / (t[b] - t[a]);
    (0..n)
        .map(|i| match i {
            0 => slope(0, 1),
            i if i == n - 1 => slope(n - 2, n - 1),
            i => {
                let (a, b) = (t[i] - t[i - 1], t[i + 1] - t[i]);
                (slope(i - 1, i) * b + slope(i, i + 1) * a) / (a + b)
            }
        })
        .collect()
}

/// Motion of the car during exposures, from the present poses.
fn velocities(s: &mut Scene) {
    let t: Vec<f64> = s.shots.iter().map(|s| s.t).collect();
    for (from, corr, to) in [(0, 3, 3), (1, 4, 4), (2, 2, 5)] {
        let v: Vec<f64> = s.shots.iter().zip(&s.corr).map(|(s, c)| s.base[from] + c[corr]).collect();
        gradient(&v, &t).into_iter().zip(&mut s.shots).for_each(|(v, s)| s.base[to] = v);
    }
}

/// Error of every feature of a camera against landmarks triangulated from one other camera, using
/// only pictures before or only pictures after it.
fn transfers(s: &Scene) -> [HashMap<usize, Vec<f64>>; 6] {
    let mut out: [HashMap<usize, Vec<f64>>; 6] = Default::default();
    for (_, t) in &s.points {
        for &target in t {
            let (k, c) = (target / MAX / 6, target / MAX % 6);
            for other in (0..6).filter(|o| *o != c) {
                let side = |after: bool| -> Vec<usize> {
                    let ok = |n: &&usize| **n / MAX % 6 == other && if after { **n / MAX / 6 > k } else { **n / MAX / 6 < k };
                    t.iter().filter(ok).copied().collect()
                };
                let mut from = side(false);
                if from.len() < 2 {
                    from = side(true);
                }
                if from.len() < 2 {
                    continue;
                }
                let rays: Vec<_> = from.iter().map(|&n| s.ray(n)).collect();
                let Some((x, h)) = triangulate(rays.iter().copied()) else { continue };
                let depth: Vec<f64> = rays.iter().map(|(o, u)| (x - o).dot(u)).collect();
                let miss = |((o, u), d): (&(V3, V3), &f64)| {
                    let v: V3 = x - o;
                    (v.cross(u).norm() / d.max(0.01) * s.cam[other].p[0]).powi(2)
                };
                let n = from.len() as f64;
                let rms = (rays.iter().zip(&depth).map(miss).sum::<f64>() / n).sqrt();
                let sharp = SymmetricEigen::new(h).eigenvalues.min() / n >= 0.00013;
                if sharp && depth.iter().all(|d| (0.3..=175.).contains(d)) && rms <= 2.5 {
                    let e = s.error(target, x);
                    if e.1 > 0.03 {
                        out[c].entry(target).or_default().push(e.0);
                    }
                }
            }
        }
    }
    out
}

/// Drive a stretch again with the cameras fixed, starting from a made-up spacing of the instants.
fn blind(s: &mut Scene, step: f64) -> Result<f64> {
    s.corr.fill([0.; 6]);
    s.shots.iter_mut().enumerate().for_each(|(i, s)| s.base = [step * i as f64, 0., 0., 0., 0., 0.]);
    velocities(s);
    s.start(true, 7, 24.)?;
    s.fit(55, 3., Mode::Blind)?;
    velocities(s);
    s.start(true, 12, 12.)?;
    s.fit(45, 2.5, Mode::Blind)?;
    s.prune(4.);
    velocities(s);
    s.fit(35, 1.7, Mode::Blind)?;
    Ok((1..s.shots.len()).map(|k| (s.car(k, 0.).p - s.car(k - 1, 0.).p).norm()).sum())
}

pub fn check(ws: &Space, store: &Path, rig: &RigSpec, s: &Samples) -> Result<Check> {
    let mut out = Check::default();
    // Per camera: errors of all targets, and the stretches with at least five of them.
    let mut found: [(Vec<f64>, usize); 6] = Default::default();
    for shots in &s.hold {
        let (first, last) = (shots[0].t, shots[shots.len() - 1].t);
        let telemetry = s.tl.odo_at(last) - s.tl.odo_at(first);
        let mut scene = Scene::new(ws, store, shots.clone(), stored(rig))?;
        // Two starts: where the cameras do not determine the scale, they end up apart.
        for step in [0.6, 1.3] {
            match blind(&mut scene, step) {
                Ok(d) => {
                    let scale = d / telemetry;
                    if (scale - 1.).abs() > 0.05 {
                        out.warnings.push(format!("{first:.1} s: the cameras see {scale:.3} of the distance driven"));
                    }
                    out.scale.push(scale);
                    for (f, t) in found.iter_mut().zip(transfers(&scene)) {
                        f.1 += (t.len() >= 5) as usize;
                        f.0.extend(t.values().map(|v| median(v)));
                    }
                }
                Err(e) => out.warnings.push(format!("{first:.1} s: not enough to see for a check ({e})")),
            }
        }
    }
    for (c, (errors, stretches)) in CAMS.iter().zip(found) {
        if errors.len() >= 20 && stretches >= 3 {
            out.lens_px.insert(c.to_string(), median(&errors) * 1448. / rig.cameras[*c].width as f64);
        } else {
            out.warnings.push(format!("{c}: only {} independent landmarks, not checked", errors.len()));
        }
    }
    if out.lens_px.len() >= 4 {
        out.pooled_px = Some(median(&out.lens_px.values().copied().collect::<Vec<_>>()));
    }
    println!("rig check: error px {:.2?}, distance {:.3?} of telemetry", out.lens_px, out.scale);
    Ok(out)
}

#[cfg(test)]
mod tests {
    #[test]
    fn gradient_of_a_parabola() {
        let t = [0., 1., 3., 4.];
        let g = super::gradient(&t.map(|t| t * t), &t);
        assert_eq!(g, [1., 2., 6., 7.]);
    }
}
