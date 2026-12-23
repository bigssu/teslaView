//! Exposures of a time span, and their calibrated ranges on the 724x469 depth lattice
//! (the shared part of pipeline/stitch/v2data.py).
use crate::{
    drive::{Keyframe, Keyframes, Space},
    geom::{Camera, V2},
    util::read_json,
    CAMS,
};
use anyhow::{ensure, Context, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};

/// Grid of the depth maps and masks.
pub const LW: usize = 724;
pub const LH: usize = 469;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Exposure {
    #[serde(flatten)]
    pub key: Keyframe,
    /// Kept out of every fit, with all depth predicted from a window that contains it.
    pub hold: bool,
    /// `depth/<cam>/<n>.npy` exists, is pose-conditioned and saw no held exposure.
    pub depth: bool,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct DepthRecord {
    posed: bool,
    window: Vec<usize>,
}

/// Keyframes with `a <= t_key <= b` by camera (`CAMS` order); every eighth one is held.
pub fn schedule(ws: &Space, [a, b]: [f64; 2]) -> Result<[Vec<Exposure>; 6]> {
    let mut keys = Keyframes::load(ws)?;
    let mut out: [Vec<Exposure>; 6] = Default::default();
    for (c, out) in CAMS.iter().zip(&mut out) {
        let mut ee = keys.frames.remove(*c).with_context(|| format!("depth/keyframes.json has no camera {c}"))?;
        ee.retain(|e| a <= e.t_key && e.t_key <= b);
        let held: HashSet<usize> = ee.iter().skip(7).step_by(8).map(|e| e.n).collect();
        let p = ws.at(format!("depth/{c}/index.json"));
        let index: BTreeMap<String, DepthRecord> = if p.is_file() { read_json(&p)? } else { Default::default() };
        out.extend(ee.into_iter().map(|key| {
            let hold = held.contains(&key.n);
            let good = |r: &DepthRecord| r.posed && !r.window.is_empty() && !r.window.iter().any(|n| held.contains(n));
            let depth = !hold && index.get(&key.n.to_string()).is_some_and(good) && ws.at(format!("depth/{c}/{:06}.npy", key.n)).is_file();
            Exposure { key, hold, depth }
        }));
    }
    Ok(out)
}

/// Rays of the lattice pixels in the camera frame; zero outside the lens. `seen`: not hidden by the body mask.
pub struct Lattice {
    pub ray: Vec<[f32; 3]>,
    pub seen: Vec<bool>,
}

impl Lattice {
    pub fn new(cam: &Camera) -> Self {
        let (ray, seen) = (0..LW * LH)
            .into_par_iter()
            .map(|i| {
                let uv = V2::new(((i % LW) as f64 + 0.5) * cam.width as f64 / LW as f64, ((i / LW) as f64 + 0.5) * cam.height as f64 / LH as f64);
                (cam.unproject(uv).map_or([0.; 3], |r| [r.x as f32, r.y as f32, r.z as f32]), cam.mask_at(uv))
            })
            .unzip();
        Self { ray, seen }
    }
}

/// Drive-local correction of the depth network, per camera, from `maps/object-v3/stitched/audit.json`.
#[derive(Clone, Copy, Debug)]
pub struct RangeModel {
    a: f32,
    b: f32,
    /// Median relative range error at the rim of the lens (0 when unmeasured) and where it starts, degrees.
    rim: f32,
    rim_start: f32,
}

#[derive(Deserialize)]
struct Audit {
    a: f64,
    b: f64,
    rim: Rim,
    rim_start: f64,
}
#[derive(Deserialize)]
struct Rim {
    median: Option<f64>,
}

impl RangeModel {
    pub fn load(ws: &Space) -> Result<[Self; 6]> {
        let p = ws.at("maps/object-v3/stitched/audit.json");
        let mut doc: BTreeMap<String, serde_json::Value> = read_json(&p)?;
        let mut out = [Self { a: 1., b: 0., rim: 0., rim_start: 0. }; 6];
        for (c, m) in CAMS.iter().zip(&mut out) {
            let v = doc.remove(*c).with_context(|| format!("{}: no camera {c}", p.display()))?;
            let v: Audit = serde_json::from_value(v).with_context(|| format!("{}: {c}", p.display()))?;
            *m = Self { a: v.a as f32, b: v.b as f32, rim: v.rim.median.unwrap_or(0.) as f32, rim_start: v.rim_start as f32 };
        }
        Ok(out)
    }

    /// Range along the ray and its confidence (both 0 where unusable) from network depth along the axis.
    pub fn range(&self, cam: usize, lattice: &Lattice, z: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
        ensure!(z.len() == LW * LH, "{}: depth map is not {LW}x{LH}", CAMS[cam]);
        Ok(z.iter()
            .enumerate()
            .map(|(i, &z)| {
                let rz = lattice.ray[i][2];
                let r = z / rz.max(0.04);
                let r = r / (self.a + self.b * r.min(40.)).clamp(0.55, 1.55);
                // The network reads short at the rim of the lens, by an uncertain amount: correct it and trust it less.
                let edge = ((rz.clamp(-1., 1.).acos().to_degrees() - self.rim_start + 4.) / 12.).clamp(0., 1.);
                let r = r / (1. + self.rim.min(0.) * edge).clamp(0.53, 1.);
                if !(z > 0. && lattice.seen[i] && rz > 0.036 && (1. ..=210.).contains(&r)) {
                    return (0., 0.);
                }
                let mut w = (1. / (1. + (r / 40.).powf(1.3))).clamp(0.09, 1.);
                match CAMS[cam] {
                    "back" => w *= 1. - 0.65 * edge,
                    "right_repeater" => w *= if r > 10. { 0.23 } else { 0.55 },
                    _ => {}
                }
                (r, w)
            })
            .unzip())
    }
}
