//! The photograph that guides the repair of each frame (port of `references` in genfill/clip.py and `photo` in
//! genfill/views.py).
use crate::scene::{ray, View, H, W};
use anyhow::Result;
use ds_core::{drive::*, geom::*, img::*, photo::Photometry, CAMS};
use rayon::prelude::*;

/// Photographs from this long before to this long after a frame may guide it.
const BEFORE: f64 = 14.;
const AFTER: f64 = 3.;

struct Shot {
    cam: usize,
    n: usize,
    t: f64,
    pose: Pose,
}

/// A camera's pinhole view at canvas size.
struct Design {
    f: f64,
    maps: Maps,
}

/// A photograph with lens and exposure corrected, black where the lens or the car's body hides the world.
pub struct Photo {
    pub f: f64,
    pub pose: Pose,
    pub rgb: Rgb,
    pub valid: Vec<bool>,
}

pub struct References<'a> {
    ws: &'a Space,
    rig: &'a Rig,
    tone: Photometry,
    designs: Vec<Design>,
    shots: Vec<Shot>,
    /// Photograph in use and since when.
    held: Option<(usize, f64)>,
    photo: Option<(usize, Photo)>,
}

/// The photograph to use at time `now` and since when, from the one held so far and all scores.
fn choose(held: Option<(usize, f64)>, times: &[f64], scores: &[f64], now: f64) -> Option<(usize, f64)> {
    let best = |from: usize, t: f64| (0..scores.len()).filter(|&i| times[i] >= t).fold(from, |b, i| if scores[i] > scores[b] { i } else { b });
    match held {
        Some((cur, since)) if scores[cur] > 0. => {
            let next = best(cur, times[cur]);
            let lost = scores[cur] < 0.12 && scores[next] >= 0.12;
            let better = scores[next] > 1.25 * scores[cur] && now - since >= 2.;
            Some(if lost || better { (next, now) } else { (cur, since) })
        }
        old => Some((best(0, f64::NEG_INFINITY), now)).filter(|b| scores.get(b.0).is_some_and(|s| *s > 0.)).or(old),
    }
}

impl<'a> References<'a> {
    pub fn new(ws: &'a Space, rig: &'a Rig, traj: &Trajectory, [a, b]: [f64; 2]) -> Result<Self> {
        let keys = Keyframes::load(ws)?;
        let mut shots = vec![];
        for (cam, name) in CAMS.iter().enumerate() {
            let near = keys.frames.get(*name).into_iter().flatten().filter(|e| e.t > a - BEFORE && e.t < b + AFTER);
            shots.extend(near.map(|e| Shot { cam, n: e.n, t: e.t, pose: traj.world_cam(&rig[*name], e.t, None) }));
        }
        let design = |name: &&str| {
            let fov: f64 = match *name {
                "front" => 44.,
                "back" => 83.,
                _ => 80.,
            };
            let f = W as f64 / 2. / (fov.to_radians() / 2.).tan();
            Design { f, maps: rig[*name].undistort_maps([f, f, W as f64 / 2., H as f64 / 2.], (W, H), None) }
        };
        let tone = Photometry::load(ws, "stitched-ground-v2")?;
        Ok(Self { ws, rig, tone, designs: CAMS.iter().map(design).collect(), shots, held: None, photo: None })
    }

    /// The photograph for this frame. One is held as long as it serves, because every change shows in the video:
    /// it gives way to a later one that is clearly better, at most every two seconds.
    pub fn pick(&mut self, v: &View, f: f64) -> Result<Option<&Photo>> {
        let times: Vec<f64> = self.shots.iter().map(|s| s.t).collect();
        self.held = choose(self.held, &times, &self.scores(v, f), v.t);
        let Some((i, _)) = self.held else { return Ok(None) };
        if self.photo.as_ref().is_none_or(|p| p.0 != i) {
            self.photo = Some((i, self.load(&self.shots[i])?));
        }
        Ok(self.photo.as_ref().map(|p| &p.1))
    }

    /// How much of the frame's surface each photograph shows, from how similar a direction and distance.
    fn scores(&self, v: &View, f: f64) -> Vec<f64> {
        const N: usize = 1500;
        let surface: Vec<usize> = (0..W * H).filter(|&i| v.z.data[i] > 0.3).collect();
        // Golden-ratio steps spread the sample evenly (the original drew it at random).
        let points: Vec<(V3, f64, V3)> = (0..N.min(surface.len()))
            .map(|k| {
                let i = surface[((k as f64 * 0.618033988749895).fract() * surface.len() as f64) as usize];
                let a = ray(&v.pose, f, i % W, i / W) * v.z.data[i] as f64;
                (v.pose.p + a, a.norm(), a.normalize())
            })
            .collect();
        let score = |s: &Shot| {
            if points.is_empty() || !(s.t > v.t - BEFORE && s.t < v.t + AFTER) {
                return 0.;
            }
            let d = &self.designs[s.cam];
            let seen = |(x, da, a): &(V3, f64, V3)| {
                let c = s.pose.apply_inv(*x);
                let (px, py) = (d.f * c.x / c.z + W as f64 / 2., d.f * c.y / c.z + H as f64 / 2.);
                if !(c.z > 0.5 && px >= 0. && py >= 0. && px < W as f64 && py < H as f64) || d.maps.row[py as usize * W + px as usize].is_nan() {
                    return 0.;
                }
                let b = x - s.pose.p;
                let db = b.norm();
                (a.dot(&b) / db).clamp(0., 1.).powi(4) * da.min(db) / da.max(db)
            };
            points.iter().map(seen).sum::<f64>() / points.len() as f64
        };
        self.shots.par_iter().map(score).collect()
    }

    fn load(&self, s: &Shot) -> Result<Photo> {
        let (lens, d) = (&self.rig[CAMS[s.cam]], &self.designs[s.cam]);
        // The front camera has twice the resolution of the canvas.
        let k = if CAMS[s.cam] == "front" { 2 } else { 1 };
        let m = self.tone.apply(s.cam, s.n, &read_reduced(&frame_path(self.ws, CAMS[s.cam], s.n), k)?);
        let (kx, ky) = (m.w as f32 / lens.width as f32, m.h as f32 / lens.height as f32);
        let valid: Vec<bool> = d.maps.row.iter().map(|r| !r.is_nan()).collect();
        let mut rgb = Rgb::new(W, H, 3);
        rgb.data.par_chunks_mut(3).enumerate().with_min_len(W).filter(|(i, _)| valid[*i]).for_each(|(i, p)| {
            p.copy_from_slice(&cubic(&m, (d.maps.x[i] + 0.5) * kx - 0.5, (d.maps.y[i] + 0.5) * ky - 0.5));
        });
        Ok(Photo { f: d.f, pose: s.pose, rgb, valid })
    }
}

/// cv2.INTER_CUBIC at one place, edge pixels repeated.
pub fn cubic(m: &Rgb, x: f32, y: f32) -> [u8; 3] {
    let (x, y) = (x.clamp(-3., m.w as f32 + 2.), y.clamp(-3., m.h as f32 + 2.));
    let weights = |t: f32| {
        const A: f32 = -0.75;
        let far = |t: f32| ((A * t - 5. * A) * t + 8. * A) * t - 4. * A;
        let near = |t: f32| ((A + 2.) * t - (A + 3.)) * t * t + 1.;
        [far(t + 1.), near(t), near(1. - t), far(2. - t)]
    };
    let (fx, fy) = (x.floor(), y.floor());
    let (wx, wy) = (weights(x - fx), weights(y - fy));
    let clamp = |v: f32, i: usize, n: usize| (v as isize + i as isize - 1).clamp(0, n as isize - 1) as usize;
    let xs = [0, 1, 2, 3].map(|i| clamp(fx, i, m.w));
    let mut o = [0f32; 3];
    for (j, wy) in wy.iter().enumerate() {
        let r = m.row(clamp(fy, j, m.h));
        for (x, wx) in xs.iter().zip(wx) {
            (0..3).for_each(|c| o[c] += wy * wx * r[3 * x + c] as f32);
        }
    }
    o.map(|v| (v + 0.5) as u8)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_photo_gives_way_only_to_a_later_one() {
        let times = [0., 5., 10.];
        assert_eq!(choose(None, &times, &[0.2, 0.5, 0.1], 5.), Some((1, 5.)));
        // Backing up: the oldest photo fits best again, the last one is no better.
        assert_eq!(choose(Some((1, 5.)), &times, &[0.9, 0.3, 0.3], 9.), Some((1, 5.)));
        assert_eq!(choose(Some((1, 5.)), &times, &[0.9, 0.3, 0.5], 9.), Some((2, 9.)));
        assert_eq!(choose(Some((1, 5.)), &times, &[0.9, 0.3, 0.5], 6.), Some((1, 5.)));
        // Of no use any more: start over with whichever fits.
        assert_eq!(choose(Some((1, 5.)), &times, &[0.9, 0., 0.5], 9.), Some((0, 9.)));
        assert_eq!(choose(Some((1, 5.)), &times, &[0., 0., 0.], 9.), Some((1, 5.)));
    }

    #[test]
    fn cubic_keeps_pixels_and_ramps() {
        let m = Rgb::from_vec(20, 9, 3, (0..20 * 9).flat_map(|i| [(i % 20 * 10) as u8, (i / 20 * 20) as u8, 200]).collect());
        assert_eq!(cubic(&m, 7., 3.), [70, 60, 200]);
        assert_eq!(cubic(&m, 7.5, 3.25), [75, 66, 200]); // as cv2
        assert_eq!(cubic(&m, -1e9, 1e9), [0, 160, 200]);
    }
}
