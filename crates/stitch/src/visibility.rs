//! Last test of every splat: do independent photographs see a surface there, or do they see through it (port of
//! stitch/v5visibility.{py,cpp} and v5wallguard.py)?
use crate::{scene::*, seed::*};
use anyhow::Result;
use ds_core::{exposure::*, geom::*, img::*, ply::*};
use rayon::prelude::*;
use serde_json::json;

/// Weighted votes about one splat.
#[derive(Clone, Copy)]
struct Votes {
    sky: f32,
    road: f32,
    /// The measured surface lies behind.
    through: f32,
    surface: f32,
    vehicle: f32,
    sign: f32,
    /// Distance travelled between the first and last surface vote.
    first: f64,
    last: f64,
}

const NONE: Votes = Votes { sky: 0., road: 0., through: 0., surface: 0., vehicle: 0., sign: 0., first: f64::INFINITY, last: f64::NEG_INFINITY };

struct View<'a> {
    cam: &'a Camera,
    shutter: Shutter,
    labels: Gray,
    ranges: Vec<f32>,
    odo: f64,
}

impl<'a> View<'a> {
    fn load(w: &'a Window, c: usize, e: &Exposure) -> Result<Self> {
        Ok(Self { cam: &w.cams[c], shutter: w.shutter(c, e), labels: w.labels(c, e.key.n)?, ranges: w.ranges(c, e)?, odo: e.key.odo })
    }

    fn vote(&self, a: &Splat, s: &mut Votes) {
        let p = V3::new(a[0] as f64, a[1] as f64, a[2] as f64);
        let (sx, sy) = (LW as f64 / self.cam.width as f64, LH as f64 / self.cam.height as f64);
        let (mut row, mut at) = (BANDS / 2, V2::zeros());
        for _ in 0..2 {
            let q = self.shutter[row].apply_inv(p);
            let Some(m) = self.cam.project_raw(q).filter(|_| q.z >= 0.2) else { return };
            at = V2::new(m.x * sx, m.y * sy);
            if !(at.x >= 3.5 && at.y >= 3.5 && at.x < 720.5 && at.y < 465.5) {
                return;
            }
            row = (at.y * BANDS as f64 / LH as f64) as usize;
        }
        let j = at.y as usize * LW + at.x as usize;
        let r = (p - self.shutter[band(at.y as usize)].p).norm() as f32;
        let (class, d) = (self.labels.data[j], self.ranges[j]);
        let (tolerance, weight) = (0.22 + 0.044 * r, 1. / (1. + 0.019 * r));
        // Masked movers say nothing; neither does what a nearer surface hides.
        if !(1. ..=145.).contains(&r) || class == HIDDEN || d > 1. && r > d + tolerance * 1.7 {
            return;
        }
        match class {
            SKY => return s.sky += weight,
            ROAD | SIDEWALK | TERRAIN => return s.road += weight,
            _ => (),
        }
        if d < 1. {
            return;
        }
        if d - r > tolerance * 1.5 {
            return s.through += weight;
        }
        if (d - r).abs() > tolerance {
            return;
        }
        s.surface += weight;
        (s.first, s.last) = (s.first.min(self.odo), s.last.max(self.odo));
        s.vehicle += if (13..=18).contains(&class) { weight } else { 0. };
        s.sign += if (5..=7).contains(&class) { weight } else { 0. };
    }
}

/// Which planes do the measured ranges support, without crossing the road?
pub fn guard(w: &Window, walls: &[Vec<Splat>]) -> Result<Vec<bool>> {
    let samples: Vec<Vec<Splat>> = walls.iter().map(|b| b.iter().step_by((b.len() / 700).max(1)).copied().collect()).collect();
    let mut votes: Vec<Vec<Votes>> = samples.iter().map(|s| vec![NONE; s.len()]).collect();
    for c in 0..6 {
        in_order(w.frames(c, 4.5), |e| View::load(w, c, e), |_, v| {
            samples.par_iter().zip(&mut votes).for_each(|(a, s)| a.iter().zip(s).for_each(|(a, s)| v.vote(a, s)))
        })?;
    }
    let judge = |(p, s): (&Vec<Splat>, &Vec<Votes>)| {
        let n = p.len() as f64;
        let on_road = |a: &&Splat| {
            let (x, y) = (a[0] as f64, a[1] as f64);
            let (aside, f) = (w.aside(x, y), w.space.at(x, y));
            (aside < 8.5 || f.mapped && aside < 32.) && a[2] < f.ground + 11.
        };
        let supported = s.iter().filter(|s| s.surface > 1. && s.surface > 1.7 * (s.sky + s.road + s.through) && s.last - s.first > 2.).count();
        p.iter().filter(on_road).count() as f64 <= (n * 0.035).max(2.) && supported as f64 / n >= 0.52
    };
    Ok(samples.par_iter().zip(&votes).map(judge).collect())
}

pub fn clean(w: &Window, objects: &mut Objects) -> Result<serde_json::Value> {
    objects.retain(|v| !v.1.is_empty());
    let spheres: Vec<_> = objects.iter().map(|v| sphere(&v.1)).collect();
    let mut votes: Vec<Vec<Votes>> = objects.iter().map(|v| vec![NONE; v.1.len()]).collect();
    for c in 0..6 {
        in_order(w.frames(c, if c == 0 { 1.65 } else { 2.35 }), |e| View::load(w, c, e), |_, v| {
            objects.par_iter().zip(&mut votes).zip(&spheres).filter(|(_, b)| in_reach(&v.shutter[BANDS / 2], **b, 145.)).for_each(|(((_, a), s), _)| {
                a.par_iter().zip(s).with_min_len(4096).for_each(|(a, s)| v.vote(a, s))
            })
        })?;
    }
    let count = objects.par_iter_mut().zip(&votes).map(|((t, a), votes)| {
        let verified = t.id.starts_with("columns_") || t.id.starts_with("facade_");
        let mut count = [a.len(), 0, 0, 0];
        let mut votes = votes.iter();
        a.retain_mut(|a| {
            let s = votes.next().unwrap();
            let surface = s.surface as f64;
            let against = s.sky as f64 * 2.2 + s.road as f64 * 1.6 + s.through as f64 * 1.35;
            let share = surface / (0.35 + surface + against);
            let span = s.last - s.first;
            let (x, y, z) = (a[0] as f64, a[1] as f64, a[2] as f64);
            let (aside, f) = (w.aside(x, y), w.space.at(x, y));
            let height = z - f.ground as f64;
            let parked = s.vehicle as f64 > 0.35 * surface && surface > 1.4;
            let mut keep = surface > 1.10 && span > 1.45 && share > 0.48 || parked && share > 0.40 && span > 1.2 || verified && against < 2. + 2. * surface;
            keep &= !(s.road as f64 > 1.5 * surface + 1. && f.mapped && height < 4.);
            // Nothing stands where the car drove.
            keep &= !(aside < 5. && height > 0.34 && height < 4.6 && s.road as f64 > 0.4 * surface && !parked);
            keep &= !(s.sky as f64 > surface + 2. && (s.sign as f64) < 0.35 * surface);
            let alpha = (sigmoid(a[9]) * (0.36 + 0.79 * share).clamp(0.42, 1.)).clamp(0.01, 0.98);
            a[9] = (alpha / (1. - alpha)).ln() as f32;
            count[1] += keep as usize;
            count[2] += (keep && parked) as usize;
            count[3] += (keep && verified) as usize;
            keep
        });
        count
    });
    let [input, retained, vehicle, verified] = count.reduce(|| [0; 4], |a, b| std::array::from_fn(|k| a[k] + b[k]));
    Ok(json!({"input": input, "retained": retained, "vehicle_class_supported": vehicle, "verified_structure_survivors": verified}))
}
