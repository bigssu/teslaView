//! Sky panorama from the pixels labelled sky (port of pipeline/livemap/v4_sky.py).
//! Column u = 0.5 - azimuth / 2 pi, upper edge +z: the viewer's convention.
use anyhow::{ensure, Context, Result};
use ds_core::{
    cv::{erode, resize_area, Element},
    drive::{frame_path, Keyframes, Space},
    exposure::{Lattice, LH, LW},
    geom::*,
    img::{self, Img},
    kd::KdTree,
    photo::Photometry,
    CAMS,
};
use rayon::prelude::*;
use std::f64::consts::{PI, TAU};

const W: usize = 1024;
const H: usize = 512;

/// Write `scene/live-v4/sky.jpg`.
pub fn sky(ws: &Space) -> Result<()> {
    let keys = Keyframes::load(ws)?.frames;
    let rig = Rig::load(&ws.at("calib/rig.json"))?;
    let tr = Trajectory::load(&ws.at("poses/ego_causal.npz"))?;
    let photo = Photometry::load(ws, "live-ground-v2")?;
    let core = Element::rect(9, 9);
    // Red, green, blue and weight sums per direction.
    let mut sum = vec![[0f64; 4]; W * H];
    for (ci, &c) in CAMS.iter().enumerate() {
        let rows = keys.get(c).with_context(|| format!("depth/keyframes.json has no camera {c}"))?;
        let (cam, lat) = (&rig[c], Lattice::new(&rig[c]));
        let edge = 88f64.to_radians().cos() as f32;
        let found = rows
            .par_iter()
            .step_by(2)
            .map(|e| -> Result<Vec<(usize, [f64; 4])>> {
                let p = ws.at(format!("masks/sky/{c}/{:06}.png", e.n));
                let m = img::read_gray(&p)?;
                ensure!((m.w, m.h) == (LW, LH), "{}: not {LW}x{LH}", p.display());
                let m = erode(&m, &core);
                let ids: Vec<usize> = (0..LH).step_by(4).flat_map(|y| (0..LW).step_by(4).map(move |x| y * LW + x)).filter(|&i| m.data[i] > 0 && lat.seen[i] && lat.ray[i][2] > edge).collect();
                if ids.is_empty() {
                    return Ok(vec![]);
                }
                let im = photo.apply(ci, e.n, &resize_area(&img::read_rgb(&frame_path(ws, c, e.n))?, LW, LH));
                let mut pose = (usize::MAX, M3::zeros());
                Ok(ids
                    .into_iter()
                    .map(|i| {
                        let y = i / LW;
                        if pose.0 != y {
                            pose = (y, tr.world_cam(cam, e.t, Some((y as f64 + 0.5) * cam.height as f64 / LH as f64)).r);
                        }
                        let v = pose.1 * V3::from(lat.ray[i].map(|v| v as f64));
                        let u = ((0.5 - v.y.atan2(v.x) / TAU) * W as f64).floor() as i64;
                        let q = ((0.5 - v.z.clamp(-1., 1.).asin() / PI) * H as f64).floor().clamp(0., H as f64 - 1.) as usize;
                        let g = (lat.ray[i][2] as f64).max(0.05).powi(2);
                        let p = im.px(i % LW, y);
                        (q * W + u.rem_euclid(W as i64) as usize, [g * p[0] as f64, g * p[1] as f64, g * p[2] as f64, g])
                    })
                    .collect())
            })
            .collect::<Result<Vec<_>>>()?;
        for (i, v) in found.into_iter().flatten() {
            (0..4).for_each(|k| sum[i][k] += v[k]);
        }
    }
    let pano = fill(&sum).context("no photographic sky observations")?;
    img::write_jpeg(&ws.at("scene/live-v4/sky.jpg"), &pano, 90)
}

/// Measured colour near its samples, a smooth continuation elsewhere.
fn fill(sum: &[[f64; 4]]) -> Option<Img<u8>> {
    let v = blur(sum, 3.);
    let ok = |x: usize, y: usize| v[y * W + x][3] > 0.04;
    // Only rims can be nearest to an unmeasured direction. The panorama wraps around.
    let mut rims = vec![];
    for y in 0..H {
        for x in 0..W {
            let open = !ok((x + 1) % W, y) || !ok((x + W - 1) % W, y) || (y > 0 && !ok(x, y - 1)) || (y + 1 < H && !ok(x, y + 1));
            if ok(x, y) && open {
                rims.extend([0., W as f64, -(W as f64)].map(|d| [x as f64 + d, y as f64]));
            }
        }
    }
    if v.iter().all(|p| p[3] <= 0.04) {
        return None;
    }
    let tree = KdTree::new(rims.clone());
    let near: Vec<[f64; 4]> = (0..W * H)
        .into_par_iter()
        .map(|i| {
            let mut j = i;
            if !ok(i % W, i / W) {
                let p = rims[tree.nearest(&[(i % W) as f64, (i / W) as f64]).1];
                j = p[1] as usize * W + (p[0] as i64).rem_euclid(W as i64) as usize;
            }
            v[j].map(|x| x / v[j][3])
        })
        .collect();
    let soft = blur(&near, 14.);
    let data = (0..W * H)
        .flat_map(|i| {
            let k = (v[i][3] / 2.).clamp(0., 1.);
            let (a, b) = (near[i], soft[i]);
            (0..3).map(move |c| (a[c] * k + b[c] * (1. - k)).clamp(0., 255.) as u8)
        })
        .collect();
    Some(Img::from_vec(W, H, 3, data))
}

/// scipy.ndimage.gaussian_filter: rows clamp at the poles, columns wrap.
fn blur(m: &[[f64; 4]], sigma: f64) -> Vec<[f64; 4]> {
    let r = (4. * sigma + 0.5) as i64;
    let k: Vec<f64> = (-r..=r).map(|i| (-0.5 * (i * i) as f64 / (sigma * sigma)).exp()).collect();
    let total: f64 = k.iter().sum();
    let add = |o: &mut [f64; 4], v: &[f64; 4], w: f64| (0..4).for_each(|c| o[c] += v[c] * w / total);
    let mut a = vec![[0f64; 4]; W * H];
    a.par_chunks_mut(W).enumerate().for_each(|(y, out)| {
        for (w, d) in k.iter().zip(-r..) {
            let s = (y as i64 + d).clamp(0, H as i64 - 1) as usize * W;
            out.iter_mut().zip(&m[s..s + W]).for_each(|(o, v)| add(o, v, *w));
        }
    });
    let mut b = vec![[0f64; 4]; W * H];
    b.par_chunks_mut(W).zip(a.par_chunks(W)).for_each(|(out, row)| {
        for (x, o) in out.iter_mut().enumerate() {
            for (w, d) in k.iter().zip(-r..) {
                add(o, &row[(x as i64 + d).rem_euclid(W as i64) as usize], *w);
            }
        }
    });
    b
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn unmeasured_sky_takes_the_nearest_colour_across_the_seam() {
        assert!(fill(&vec![[0.; 4]; W * H]).is_none());
        let mut s = vec![[0.; 4]; W * H];
        for y in 0..200 {
            for x in 0..60 {
                // Half levels: colours are cut to whole ones, like the original.
                s[y * W + x] = [200.5 * 9., 100.5 * 9., 50.5 * 9., 9.];
                s[y * W + 400 + x] = [10.5 * 9., 20.5 * 9., 30.5 * 9., 9.];
            }
        }
        let m = fill(&s).unwrap();
        assert_eq!(m.px(30, 100), [200, 100, 50]);
        assert_eq!(m.px(430, 100), [10, 20, 30]);
        // Column 1000 lies 24 left of the first patch through the seam.
        assert!(m.px(1000, 100)[0] > 150);
    }
}
