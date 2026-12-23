//! Splats of the standing scene from measured ranges, and their colour and opacity from what the photographs show
//! at their place (port of stitch/v5world.py and v5sample.cpp). The road never enters.
use crate::scene::*;
use anyhow::{ensure, Result};
use ds_core::{exposure::*, geom::*, img::*, ply::*, CAMS};
use rayon::prelude::*;
use serde_json::json;
use std::collections::{hash_map::Entry, BTreeMap, HashMap};

pub fn sigmoid(x: f32) -> f64 {
    1. / (1. + (-x as f64).exp())
}

fn voxel(p: [f64; 3], pitch: f64, level: usize) -> u64 {
    p.iter().fold(level as u64, |k, v| (k << 17) + ((v / pitch).floor() as i64 + 65536) as u64)
}

/// One splat per voxel, from the closest view of it. Voxels grow with the distance from the route.
pub fn seed(w: &Window) -> Result<Objects> {
    let mut best: HashMap<u64, (f64, Splat)> = HashMap::new();
    for c in 0..6 {
        let load = |e: &Exposure| -> Result<Vec<(u64, f64, Splat)>> {
            let n = e.key.n;
            let (labels, ranges, rgb, shutter) = (w.labels(c, n)?, w.ranges(c, e)?, w.small(c, n)?, w.shutter(c, e));
            let mut out = vec![];
            for y in (2 + n % 4..466).step_by(4) {
                for x in (2 + n / 4 % 4..720).step_by(4) {
                    let d = ranges[y * LW + x] as f64;
                    if matches!(labels.at(x, y), ROAD | SIDEWALK | TERRAIN | SKY | HIDDEN) || !(d > 1. && d < 155.) {
                        continue;
                    }
                    let (o, u) = w.ray(c, &shutter, x, y);
                    let p = o + u * d;
                    let f = w.space.at(p.x, p.y);
                    let (g, h) = (f.ground as f64, f.hull as f64);
                    if !(p.z > (g + 0.12).max(h + 0.07) && p.z < g + 38.) {
                        continue;
                    }
                    let pitch = (0.085 + 0.006 * w.aside(p.x, p.y)).min(0.57);
                    let level = [0.13, 0.21, 0.35, 0.48].iter().filter(|&&l| pitch >= l).count();
                    let pitch = [0.105, 0.17, 0.28, 0.4, 0.56][level];
                    let m = rgb.px(x, y);
                    let mut a = surfel(p, [0, 1, 2].map(|k| m[k] as f64), [pitch * 0.83, pitch * 0.83, pitch * 0.3], 0.67, e.key.t);
                    let normal = -u;
                    a[3..6].copy_from_slice(&[normal.x, normal.y, normal.z].map(|v| v as f32));
                    let up = if normal.z.abs() > 0.88 { V3::y() } else { V3::z() };
                    let tangent = unit(up.cross(&normal));
                    orient(&mut a, &M3::from_columns(&[tangent, normal.cross(&tangent), normal]));
                    out.push((voxel([p.x, p.y, p.z], pitch, level), 1. / (1. + d * 0.03), a));
                }
            }
            Ok(out)
        };
        in_order(w.frames(c, 2.2), load, |_, found| {
            for (key, score, a) in found {
                match best.entry(key) {
                    Entry::Vacant(v) => drop(v.insert((score, a))),
                    Entry::Occupied(mut o) if score > o.get().0 => drop(o.insert((score, a))),
                    _ => (),
                }
            }
        })?;
    }
    ensure!(!best.is_empty(), "no measured range supports a standing object");
    let mut all: Vec<_> = best.into_iter().collect();
    all.sort_unstable_by_key(|v| v.0);
    Ok(w.group(all.into_iter().map(|(_, (_, a))| a).collect(), "traffic"))
}

/// Range points of different exposures that meet in a coarse voxel support one surface: keep the one nearest their
/// centre instead of layered noisy sheets. Then cut large splats into four.
fn prepare(w: &Window, a: Vec<Splat>) -> Vec<Splat> {
    let mut groups: BTreeMap<u64, Vec<(V3, f64, Splat)>> = BTreeMap::new();
    for s in a {
        let p = [0, 1, 2].map(|k| s[k] as f64);
        let aside = w.aside(p[0], p[1]);
        let level = [14., 34., 65.].iter().filter(|&&l| aside >= l).count();
        groups.entry(voxel(p, [0.18, 0.29, 0.46, 0.76][level], level)).or_default().push((p.into(), aside, s));
    }
    let (mut whole, mut cut) = (vec![], vec![]);
    for g in groups.into_values() {
        let centre = g.iter().map(|v| v.0).sum::<V3>() / g.len() as f64;
        let (p, aside, mut s) = *g.iter().min_by(|a, b| (a.0 - centre).norm().total_cmp(&(b.0 - centre).norm())).unwrap();
        if g.len() < 2 && aside >= 20. {
            continue;
        }
        let f = w.space.at(p.x, p.y);
        let height = p.z - f.ground as f64;
        if height < 0.10 && f.mapped && s[5].abs() > 0.76 {
            continue;
        }
        let size = [s[10], s[11]].map(|v| (v as f64).exp());
        let standing = height > 0.23 && p.z > f.hull as f64 + 0.05;
        if !(standing && size[0].max(size[1]) > 0.057 + 0.0008 * aside.min(100.) && s[9] > -2.25) {
            whole.push(s);
            continue;
        }
        let q = nalgebra::Quaternion::new(s[13], s[14], s[15], s[16]).cast::<f64>();
        let r = nalgebra::UnitQuaternion::from_quaternion(q).to_rotation_matrix().into_inner();
        s[10] += 0.61f32.ln();
        s[11] += 0.61f32.ln();
        s[12] += 0.66f32.ln();
        for (i, j) in [(-1., -1.), (-1., 1.), (1., -1.), (1., 1.)] {
            let at = p + r.column(0) * (i * 0.67 * size[0]) + r.column(1) * (j * 0.67 * size[1]);
            s[..3].copy_from_slice(&[at.x, at.y, at.z].map(|v| v as f32));
            cut.push(s);
        }
    }
    whole.extend(cut);
    whole
}

/// What the photographs show where a splat is, weighted by how well the measured range agrees.
#[derive(Clone, Copy, Default)]
struct Seen {
    sky: f32,
    road: f32,
    weight: f32,
    square: f32,
    rgb: [f32; 3],
    sharpness: f32,
    sharpest: [f32; 3],
    foliage: f32,
    sign: f32,
    count: u32,
}

struct View<'a> {
    cam: &'a Camera,
    shutter: Shutter,
    image: Rgb,
    labels: Gray,
    ranges: Vec<f32>,
    /// Sharpness of the lens.
    lens: f32,
}

impl View<'_> {
    fn observe(&self, a: &Splat, s: &mut Seen) {
        let p = V3::new(a[0] as f64, a[1] as f64, a[2] as f64);
        let (w, h) = (self.cam.width as f64, self.cam.height as f64);
        let mut row = BANDS / 2;
        let (mut uv, mut distance) = (V2::zeros(), 0.);
        for _ in 0..2 {
            let q = self.shutter[row].apply_inv(p);
            if q.z < 0.6 {
                return;
            }
            let Some(m) = self.cam.project_raw(q) else { return };
            uv = m - V2::repeat(0.5);
            if !(uv.x >= 1. && uv.x < w - 2. && uv.y >= 1. && uv.y < h - 2.) {
                return;
            }
            row = (m.y * BANDS as f64 / h) as usize;
            distance = q.norm() as f32;
        }
        let j = ((uv.y + 0.5) * LH as f64 / h) as usize * LW + ((uv.x + 0.5) * LW as f64 / w) as usize;
        let class = self.labels.data[j];
        let (d, tolerance) = (self.ranges[j], 0.65 + 0.095 * distance);
        if class == HIDDEN || d > 0. && distance > d + 2. * tolerance {
            return;
        }
        match class {
            SKY => return s.sky += 1.,
            ROAD | SIDEWALK | TERRAIN => return s.road += 1.,
            _ => (),
        }
        let off = (d - distance).abs();
        if d <= 0. || off > tolerance * if class == BUILDING { 2.2 } else { 1.65 } {
            return;
        }
        let q = 1. / (1. + off / tolerance);
        let (x, y) = (uv.x as usize, uv.y as usize);
        let (dx, dy) = ((uv.x - x as f64) as f32, (uv.y - y as f64) as f32);
        let px = |x, y| self.image.px(x, y);
        let (a, b, c, d) = (px(x, y), px(x + 1, y), px(x, y + 1), px(x + 1, y + 1));
        let rgb: [f32; 3] = std::array::from_fn(|k| {
            (1. - dy) * ((1. - dx) * a[k] as f32 + dx * b[k] as f32) + dy * ((1. - dx) * c[k] as f32 + dx * d[k] as f32)
        });
        let luminance = rgb.iter().sum::<f32>() / 3.;
        s.weight += q;
        s.square += q * luminance * luminance;
        (0..3).for_each(|k| s.rgb[k] += q * rgb[k]);
        let sharpness = self.lens * q / (0.8 + distance * 0.033);
        if sharpness > s.sharpness {
            (s.sharpness, s.sharpest) = (sharpness, rgb);
        }
        s.foliage += if class == VEGETATION { q } else { 0. };
        s.sign += if (5..=7).contains(&class) { q } else { 0. };
        s.count += 1;
    }
}

/// Bounding sphere of a tile's splats.
pub fn sphere(a: &[Splat]) -> (V3, f64) {
    let at = |s: &Splat| V3::new(s[0] as f64, s[1] as f64, s[2] as f64);
    let centre = a.iter().map(at).sum::<V3>() / a.len().max(1) as f64;
    (centre, a.iter().map(|s| (at(s) - centre).norm()).fold(0., f64::max))
}

/// Is a sphere in front of the camera and within `reach` metres?
pub fn in_reach(pose: &Pose, (centre, radius): (V3, f64), reach: f64) -> bool {
    let d = centre - pose.p;
    d.norm() < reach + radius && d.dot(&pose.r.column(2)) > -radius
}

/// Colour, opacity and size of every seed from the photographs.
pub fn native(w: &Window, seed: Objects) -> Result<(Objects, serde_json::Value)> {
    let mut objects: Objects = seed.into_par_iter().map(|(t, a)| (t, prepare(w, a))).filter(|v| !v.1.is_empty()).collect();
    let mut seen: Vec<Vec<Seen>> = objects.iter().map(|v| vec![Seen::default(); v.1.len()]).collect();
    let spheres: Vec<_> = objects.iter().map(|v| sphere(&v.1)).collect();
    let mut views = serde_json::Map::new();
    for (c, cam) in w.cams.iter().enumerate() {
        let (spacing, reach, lens) = if c == 0 { (1.8, 205., 1.6) } else { (3.6, 100., 1.) };
        let load = |e: &Exposure| {
            let n = e.key.n;
            Ok(View { cam, shutter: w.shutter(c, e), image: w.image(c, n)?, labels: w.labels(c, n)?, ranges: w.ranges(c, e)?, lens })
        };
        let count = in_order(w.frames(c, spacing), load, |_, v| {
            objects.par_iter().zip(&mut seen).zip(&spheres).for_each(|(((_, a), s), &ball)| {
                if in_reach(&v.shutter[BANDS / 2], ball, reach) {
                    a.par_iter().zip(s).with_min_len(4096).for_each(|(a, s)| v.observe(a, s));
                }
            })
        })?;
        views.insert(CAMS[c].into(), count.into());
    }
    let counters = objects
        .par_iter_mut()
        .zip(&seen)
        .map(|((_, a), s)| {
            let total = a.len();
            let mut count = [total, 0, 0, 0, 0, 0];
            let mut s = s.iter();
            a.retain_mut(|a| judge(w, a, s.next().unwrap(), &mut count));
            count[1] = a.len();
            count[3] = total - a.len();
            count
        })
        .reduce(|| [0; 6], |a, b| std::array::from_fn(|k| a[k] + b[k]));
    objects.retain(|v| !v.1.is_empty());
    ensure!(!objects.is_empty(), "the photographs support no standing object");
    Ok((objects, json!({ "views": views, "counters": counters })))
}

fn judge(w: &Window, a: &mut Splat, s: &Seen, count: &mut [usize; 6]) -> bool {
    let f = w.space.at(a[0] as f64, a[1] as f64);
    let (aside, height) = (w.aside(a[0] as f64, a[1] as f64), a[2] as f64 - f.ground as f64);
    let (alpha, weight) = (sigmoid(a[9]), s.weight as f64);
    let mean = s.rgb.map(|v| v as f64 / weight.max(0.01));
    let spread = (s.square as f64 / weight.max(0.01) - (mean.iter().sum::<f64>() / 3.).powi(2)).max(0.).sqrt();
    let room = (9. + 1.8 * spread).min(52.);
    let reliable = s.count >= 2 && weight > 1.25;
    let share = if reliable { 0.84 } else { (weight * 0.13).min(0.22) };
    for k in 0..3 {
        let old = (a[6 + k] as f64 * C0 + 0.5) * 255.;
        let new = (s.sharpest[k] as f64).clamp(mean[k] - room, mean[k] + room);
        a[6 + k] = (((old + share * (new - old)).clamp(0., 255.) / 255. - 0.5) / C0) as f32;
    }
    let high = height > 0.60;
    let sky = s.sky as f64 > (1.3 * weight).max(2.5) && high;
    let road = s.road as f64 > (1.5 * weight).max(4.) && height < 0.38 && f.mapped;
    let sign = s.sign as f64 > 0.30 * weight && reliable;
    // Seen from two places: push towards solid or gone. The sky mask alone never removes a thin shaft.
    let mut logit = a[9] as f64;
    if high && reliable {
        logit += 1.08 * ((alpha - 0.32) * 5.).tanh() + 0.56;
    }
    if high && weight < 0.5 && alpha < 0.33 {
        logit -= 1.25;
    }
    if sky && !sign {
        logit -= 2.5;
    }
    a[9] = logit.clamp(-7., 5.) as f32;
    let alpha = sigmoid(a[9]);
    let keep = !(road || alpha < 0.14 && high && !sign);
    let (floor, cap) = ((0.012 + 0.0007 * aside).min(0.11), (0.105 + 0.007 * aside).min(1.10));
    (10..12).for_each(|k| a[k] = a[k].clamp(floor.ln() as f32, cap.ln() as f32));
    a[12] = a[12].min((cap * 0.45).ln() as f32);
    count[2] += reliable as usize;
    count[4] += (keep && alpha > 0.8) as usize;
    count[5] += (reliable && s.foliage as f64 > 0.35 * weight) as usize;
    keep
}
