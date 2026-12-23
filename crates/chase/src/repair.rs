//! Repair of rendered frames in order (port of `fix` in genfill/clip.py). The network redraws each frame; the
//! previous result, moved along with the scene, keeps the video steady; photographed road is put back.
use crate::{
    lab,
    refs::{cubic, Photo},
    scene::{ray, View, H, W},
};
use anyhow::{ensure, Context, Result};
use ds_core::{chase::Drive, cv, geom::*, img::*, kd::KdTree, npz::Npz};
use rayon::prelude::*;
use std::path::Path;

/// Provenance codes stored below the picture.
pub const OBSERVED: u8 = 255;
pub const REPAIRED: u8 = 170;
/// Made up: nothing was rendered here.
pub const FILLED: u8 = 85;

/// Ground farther than this that nothing covers keeps the haze of the render (metres).
const HAZE: f32 = 40.;
/// Photographed road counts as truth within this distance of the driven path (metres).
const CORRIDOR: f64 = 9.;

/// A finished frame, with the depth that carries it into the next one.
pub struct Frame {
    pub t: f64,
    pub pose: Pose,
    pub rgb: Rgb,
    pub z: ImgF,
    pub codes: Gray,
}

impl Frame {
    pub fn save(&self, p: &Path) -> Result<()> {
        Npz::default()
            .with("t", &[1], &[self.t])
            .with("rgb", &[H, W, 3], &self.rgb.data)
            .with("z", &[H, W], &self.z.data)
            .with("codes", &[H, W], &self.codes.data)
            .save(p)
    }
    pub fn load(p: &Path, pose: Pose) -> Result<Self> {
        let z = Npz::open(p)?;
        let image = |k: &str, c: usize| -> Result<Img<u8>> {
            let a = z.get(k)?;
            ensure!(a.bytes.len() == W * H * c, "{}: {k} has the wrong size", p.display());
            Ok(Img::from_vec(W, H, c, a.bytes.clone()))
        };
        let depth = z.get("z")?.f32()?;
        ensure!(depth.len() == W * H, "{}: z has the wrong size", p.display());
        let t = *z.f64("t")?.first().with_context(|| format!("{}: empty time", p.display()))?;
        Ok(Self { t, pose, rgb: image("rgb", 3)?, z: Img::from_vec(W, H, 1, depth), codes: image("codes", 1)? })
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Surface,
    /// Nothing rendered where the ground must be.
    Hole,
    /// The same, far away.
    Haze,
    Sky,
}

pub struct Repair<'a> {
    drive: &'a Drive,
    f: f64,
    path: KdTree<2>,
}

impl<'a> Repair<'a> {
    pub fn new(drive: &'a Drive, f: f64, [a, b]: [f64; 2]) -> Result<Self> {
        let near: Vec<_> = (0..drive.t.len()).filter(|&i| drive.t[i] > a - 25. && drive.t[i] < b + 25.).step_by(3).map(|i| [drive.x[i], drive.y[i]]).collect();
        ensure!(!near.is_empty(), "drive.json has no samples near {a}..{b} s");
        Ok(Self { drive, f, path: KdTree::new(near) })
    }

    /// `net` maps the frame and the photograph, both of canvas size, to the repaired frame.
    pub fn step(&self, v: &View, photo: Option<&Photo>, prev: Option<&Frame>, net: impl FnOnce(&Rgb, Option<&Rgb>) -> Result<Rgb>) -> Result<Frame> {
        let p = v.pose.p;
        let render = v.rgb.map(|c| c as f32);
        // Holes and haze get the depth of a level road at the car's height.
        let road = self.drive.at(&self.drive.z, v.t) - p.z;
        let (mut z, mut kind) = (v.z.clone(), vec![Kind::Surface; W * H]);
        z.data.par_iter_mut().zip(&mut kind).enumerate().with_min_len(W).filter(|(_, (z, _))| **z <= 0.3).for_each(|(i, (z, k))| {
            let d = ray(&v.pose, self.f, i % W, i / W);
            *k = Kind::Sky;
            if d.z < -0.02 {
                *z = (road / d.z).clamp(0.3, 400.) as f32;
                *k = if *z > HAZE { Kind::Haze } else { Kind::Hole };
            }
        });
        let at = |i: usize, z: f32| p + ray(&v.pose, self.f, i % W, i / W) * z as f64;

        // Off the driven corridor the photographs of the ground are often misplaced against each other.
        const STEP: usize = 4;
        let inside: Vec<bool> = (0..W * H / STEP / STEP)
            .into_par_iter()
            .map(|k| {
                let i = k / (W / STEP) * STEP * W + k % (W / STEP) * STEP;
                let x = at(i, z.data[i]);
                self.path.nearest(&[x.x, x.y]).0 < CORRIDOR
            })
            .collect();
        let truth = |i: usize| v.seen[i] && inside[i / W / STEP * (W / STEP) + i % W / STEP];

        // Start holes from the photograph laid on the ground, else from the colours around them.
        let holes = kind.contains(&Kind::Hole);
        let around = if holes { fill(&render, |i| kind[i] == Kind::Surface) } else { ImgF::new(0, 0, 3) };
        let mut input = render.clone();
        if holes {
            each(&mut input, |i, o| {
                if kind[i] == Kind::Hole {
                    match photo.and_then(|r| laid(r, at(i, z.data[i]))) {
                        Some(c) => o.copy_from_slice(&c.map(|c| c as f32)),
                        None => o.copy_from_slice(around.px(i % W, i / W)),
                    }
                }
            });
        }

        // The previous result moved here, and where it holds: on surfaces only if it agrees with the render.
        let carried = prev.map(|q| {
            let (mut old, mut visible) = (ImgF::new(W, H, 3), vec![false; W * H]);
            old.data.par_chunks_mut(3).zip(&mut visible).enumerate().with_min_len(W).for_each(|(i, (o, seen))| {
                let (c, ok) = moved(q, self.f, at(i, far(z.data[i])));
                o.copy_from_slice(&c.map(|c| c as f32));
                *seen = ok;
            });
            let (a, b) = (cv::gaussian(&old, 2.), cv::gaussian(&render, 2.));
            let agrees = |i: usize| (0..3).map(|c| (a.data[3 * i + c] - b.data[3 * i + c]).abs()).sum::<f32>() < 3. * 18.;
            let on = |k: Kind| soft(|i| visible[i] && kind[i] == k);
            let sky = soft(|i| visible[i] && matches!(kind[i], Kind::Sky | Kind::Haze));
            (old, soft(|i| visible[i] && kind[i] == Kind::Surface && agrees(i)), on(Kind::Hole), sky)
        });
        if let Some((old, same, hole, _)) = &carried {
            // Nothing is carried into the network's sky: it would grow blobs there.
            each(&mut input, |i, o| mix(o, &old.data[3 * i..], 0.5 * same.data[i] + hole.data[i]));
        }

        let input = input.map(|c| (c + 0.5) as u8);
        let out = net(&input, photo.map(|r| &r.rgb))?;
        ensure!((out.w, out.h, out.c) == (W, H, 3), "the repair network returned {}x{}x{}", out.w, out.h, out.c);
        let mut out = out.map(|c| c as f32);
        if let Some((old, same, hole, sky)) = &carried {
            each(&mut out, |i, o| mix(o, &old.data[3 * i..], (0.5 * same.data[i] + 0.8 * hole.data[i] + 0.7 * sky.data[i]).min(1.)));
        }
        if holes {
            // Keep the texture but not the hue: the network likes to paint lawns lime.
            let (a, b) = (cv::gaussian(&around, 12.), cv::gaussian(&out, 12.));
            each(&mut out, |i, o| {
                if kind[i] == Kind::Hole {
                    (0..3).for_each(|c| o[c] += 0.35 * (a.data[3 * i + c] - b.data[3 * i + c]));
                }
            });
        }
        each(&mut out, |i, o| if kind[i] == Kind::Haze { o.copy_from_slice(&render.data[3 * i..3 * i + 3]) });

        // Road paint comes from photographs only: remove thin bright strokes from all other ground.
        erase_strokes(&mut out, |i| {
            let ground = kind[i] == Kind::Surface && v.object.data[i] < 128 && !(truth(i) && v.road.data[i] >= 128);
            ground && ray(&v.pose, self.f, i % W, i / W).z < -0.02
        });
        each(&mut out, |i, o| {
            if truth(i) {
                mix(o, &render.data[3 * i..], ((v.road.data[i] as f32 / 255. - 0.5) / 0.48).clamp(0., 1.));
            }
        });

        let rgb = out.map(|c| (c + 0.5) as u8);
        let units = |m: &Rgb| {
            let mut o = ImgF::new(W, H, 3);
            each(&mut o, |i, o| o.copy_from_slice(&lab::units(lab::pixel(&m.data[3 * i..]))));
            cv::gaussian(&o, 1.5)
        };
        let (a, b) = (units(&v.rgb), units(&rgb));
        let mut codes = Gray::new(W, H, 1);
        codes.data.par_iter_mut().enumerate().with_min_len(W).for_each(|(i, o)| {
            let shift = (0..3).map(|c| (a.data[3 * i + c] - b.data[3 * i + c]).powi(2)).sum::<f32>().sqrt();
            let s = ((shift - 4.) / 16.).clamp(0., 1.);
            *o = match kind[i] {
                Kind::Surface if (v.road.data[i] >= 250 && truth(i)) || s * s * (3. - 2. * s) < 0.25 => OBSERVED,
                Kind::Surface => REPAIRED,
                _ => FILLED,
            };
        });
        Ok(Frame { t: v.t, pose: v.pose, rgb, z, codes })
    }
}

fn each(m: &mut ImgF, f: impl Fn(usize, &mut [f32]) + Sync) {
    m.data.par_chunks_mut(m.c).enumerate().with_min_len(W).for_each(|(i, p)| f(i, p));
}

fn mix(o: &mut [f32], to: &[f32], k: f32) {
    o.iter_mut().zip(to).for_each(|(o, t)| *o += k * (t - *o));
}

/// Sky is far away.
fn far(z: f32) -> f32 {
    if z > 0.3 { z } else { 5000. }
}

/// Colour of the previous frame at a world point, and whether that frame saw the point.
fn moved(q: &Frame, f: f64, x: V3) -> ([u8; 3], bool) {
    let c = q.pose.apply_inv(x);
    let k = f / c.z.max(1e-3);
    let (px, py) = (k * c.x + W as f64 / 2. - 0.5, k * c.y + H as f64 / 2. - 0.5);
    let inside = c.z > 0.3 && px >= 0. && py >= 0. && px <= (W - 1) as f64 && py <= (H - 1) as f64;
    let seen = inside && (far(q.z.at(px.round() as usize, py.round() as usize)) as f64 - c.z).abs() < 0.05 * c.z + 0.15;
    (cubic(&q.rgb, px as f32, py as f32), seen)
}

/// Colour of the photograph at a world point.
fn laid(r: &Photo, x: V3) -> Option<[u8; 3]> {
    let c = r.pose.apply_inv(x);
    let k = r.f / c.z;
    let (px, py) = (k * c.x + W as f64 / 2. - 0.5, k * c.y + H as f64 / 2. - 0.5);
    if !(c.z > 0.5 && px >= 0. && py >= 0. && px <= (W - 1) as f64 && py <= (H - 1) as f64) || !r.valid[py.round() as usize * W + px.round() as usize] {
        return None;
    }
    let mut o = [0f32; 3];
    cv::sample(&r.rgb, px as f32, py as f32, cv::Border::Replicate, &mut o);
    Some(o.map(|v| (v + 0.5) as u8))
}

/// Blend weights of a mask, kept off its edge.
fn soft(on: impl Fn(usize) -> bool + Sync) -> ImgF {
    let m = ImgF::from_vec(W, H, 1, (0..W * H).into_par_iter().with_min_len(W).map(|i| on(i) as u8 as f32).collect());
    cv::gaussian(&cv::erode(&m, &cv::Element::rect(5, 5)), 2.)
}

/// Fill what is not `valid` from its surroundings, coarse to fine.
fn fill(m: &ImgF, valid: impl Fn(usize) -> bool + Sync) -> ImgF {
    // Colour times weight, and the weight.
    let mut top = ImgF::new(W, H, 4);
    each(&mut top, |i, o| {
        if valid(i) {
            o[..3].copy_from_slice(&m.data[3 * i..3 * i + 3]);
            o[3] = 1.;
        }
    });
    let mut levels = vec![top];
    while let Some(l) = levels.last().filter(|l| l.w.min(l.h) > 12) {
        let b = cv::gaussian_n(l, 5, 0.);
        let mut s = ImgF::new(l.w.div_ceil(2), l.h.div_ceil(2), 4);
        (0..s.h).for_each(|y| (0..s.w).for_each(|x| s.px_mut(x, y).copy_from_slice(b.px(2 * x, 2 * y))));
        levels.push(s);
    }
    let mut out = ImgF::new(1, 1, 3);
    for (n, l) in levels.iter().enumerate().rev() {
        let up = cv::resize_linear(&out, l.w, l.h);
        out = ImgF::new(l.w, l.h, 3);
        each(&mut out, |i, o| {
            let p = &l.data[4 * i..4 * i + 4];
            let a = if n + 1 == levels.len() { 1. } else { (3. * p[3]).min(1.) };
            (0..3).for_each(|c| o[c] = a * p[c] / p[3].max(1e-6) + (1. - a) * up.data[3 * i + c]);
        });
    }
    out
}

fn erase_strokes(m: &mut ImgF, ground: impl Fn(usize) -> bool + Sync) {
    let rgb = m.map(|c| c as u8);
    let l = Gray::from_vec(W, H, 1, rgb.data.par_chunks(3).with_min_len(W).map(|p| lab::pixel(p)[0]).collect());
    // A square opening is one along the rows and one along the columns.
    let (row, col) = (cv::Element::rect(15, 1), cv::Element::rect(1, 15));
    let flat = cv::dilate(&cv::dilate(&cv::erode(&cv::erode(&l, &row), &col), &row), &col);
    let stroke: Vec<f32> = (0..W * H).into_par_iter().with_min_len(W).map(|i| (l.data[i] as i32 - flat.data[i] as i32 > 18 && ground(i)) as u8 as f32).collect();
    if !stroke.contains(&1.) {
        return;
    }
    let plain = [0, 1, 2].map(|c| cv::open(&rgb.channel(c), &cv::Element::ellipse(13, 13)));
    let k = cv::gaussian(&cv::dilate(&Img::from_vec(W, H, 1, stroke), &cv::Element::rect(5, 5)), 1.5);
    each(m, |i, o| mix(o, &[0, 1, 2].map(|c| plain[c].data[i] as f32), (1.5 * k.data[i]).min(1.)));
}

#[cfg(test)]
mod tests {
    use super::*;

    const F: f64 = 965.;

    /// A photographed road eight metres wide through grass, with a hole on its right, from 5 m up at x.
    fn view(x: f64) -> View {
        let pose = Pose::new(M3::new(0., 0., 1., -1., 0., 0., 0., -1., 0.), V3::new(x, 0., 5.));
        let mut v = View { t: 1. + x, pose, rgb: Rgb::new(W, H, 3), z: ImgF::new(W, H, 1), road: Gray::new(W, H, 1), object: Gray::new(W, H, 1), seen: vec![false; W * H] };
        for i in 0..W * H {
            let d = ray(&pose, F, i % W, i / W);
            let z = -5. / d.z;
            let at = pose.p + d * z;
            let c = if d.z > -0.05 || hole(at) {
                [150, 180, 220]
            } else {
                v.z.data[i] = z as f32;
                v.seen[i] = at.y.abs() < 4.;
                v.road.data[i] = v.seen[i] as u8 * 255;
                if v.seen[i] { [100; 3] } else { [60, 90, 50] }
            };
            v.rgb.data[3 * i..3 * i + 3].copy_from_slice(&c);
        }
        v
    }
    fn hole(at: V3) -> bool {
        (15. ..20.).contains(&at.x) && (-9. ..-5.).contains(&at.y)
    }
    /// Pixel that shows a point of the ground.
    fn pixel(f: &Frame, x: f64, y: f64) -> ([u8; 3], u8) {
        let c = f.pose.apply_inv(V3::new(x, y, 0.));
        let (u, v) = ((F * c.x / c.z) as isize + W as isize / 2, (F * c.y / c.z) as isize + H as isize / 2);
        (f.rgb.px(u as usize, v as usize).try_into().unwrap(), f.codes.at(u as usize, v as usize))
    }

    #[test]
    fn protects_the_road_and_carries_what_it_made_up() {
        let n = 100;
        let t: Vec<f64> = (0..n).map(|i| i as f64 * 0.1).collect();
        let drive = Drive { x: t.iter().map(|t| 10. * t).collect(), y: vec![0.; n], z: vec![0.; n], yaw: vec![0.; n], speed: vec![10.; n], duration: None, t };
        let r = Repair::new(&drive, F, [1., 2.]).unwrap();
        // This network makes everything brighter.
        let a = r.step(&view(0.), None, None, |m, _| Ok(m.map(|c| c.saturating_add(40)))).unwrap();
        assert_eq!(pixel(&a, 17., 1.), ([100; 3], OBSERVED));
        assert_eq!(pixel(&a, 25., 7.), ([100, 130, 90], REPAIRED));
        assert_eq!(a.codes.at(700, 50), FILLED);
        let (made, code) = pixel(&a, 17., -7.);
        assert!(code == FILLED && made[1] > made[2] + 20, "the hole must take the colour of the grass: {made:?}");

        // One that changes nothing shows what the previous frame hands over.
        let b = r.step(&view(0.4), None, Some(&a), |m, _| Ok(m.clone())).unwrap();
        let (kept, code) = pixel(&b, 17., -7.);
        assert!(code == FILLED && (0..3).all(|c| kept[c].abs_diff(made[c]) < 16), "{made:?} became {kept:?}");
        let fresh = r.step(&view(0.4), None, None, |m, _| Ok(m.clone())).unwrap();
        assert!(kept[1] > pixel(&fresh, 17., -7.).0[1] + 15);
        assert_eq!(pixel(&b, 25., 7.), ([60, 90, 50], OBSERVED)); // 40 levels apart: the render wins

        let dir = std::env::temp_dir().join(format!("ds-chase-{}.npz", std::process::id()));
        b.save(&dir).unwrap();
        let c = Frame::load(&dir, b.pose).unwrap();
        std::fs::remove_file(&dir).unwrap();
        assert!(c.t == b.t && c.rgb == b.rgb && c.z == b.z && c.codes == b.codes);
    }
}
