//! Where each camera sees the car itself, or nothing.
use crate::moving;
use anyhow::Result;
use ds_core::{
    cv::{close, components, gaussian, open, resize_area, resize_linear, Element},
    drive::{frame_path, Frames, Meta, Space, Timeline},
    img::{read_gray, write_png, Gray, ImgF},
    CAMS,
};
use rayon::prelude::*;
use std::path::Path;

/// Outlines on a 600 x 389 picture, drawn by the original's author for a HW4 car, in `CAMS`
/// order. The inside is the car, except for the rear camera, where it is the world. They are the
/// starting point: the body of another model hides slightly more or less.
const OUTLINES: [&[[f64; 2]]; 6] = [
    &[[0., 380.], [115., 384.], [260., 387.], [440., 385.], [600., 378.], [600., 389.], [0., 389.]],
    &[
        [4., 177.], [12., 146.], [28., 119.], [50., 91.], [80., 63.], [115., 40.], [154., 21.], [204., 7.], [234., 3.],
        [360., 3.], [400., 10.], [443., 27.], [486., 50.], [524., 78.], [551., 106.], [574., 138.], [590., 177.],
        [595., 208.], [595., 245.], [578., 270.], [546., 288.], [512., 301.], [460., 312.], [404., 322.], [347., 326.],
        [285., 328.], [230., 324.], [175., 316.], [125., 305.], [76., 293.], [43., 281.], [20., 267.], [5., 247.],
    ],
    &[[600., 328.], [595., 351.], [580., 373.], [556., 389.], [600., 389.]],
    &[[0., 325.], [8., 350.], [21., 370.], [44., 389.], [0., 389.]],
    &[
        [0., 0.], [151., 0.], [136., 8.], [46., 7.], [8., 44.], [19., 84.], [37., 150.], [39., 240.], [52., 316.],
        [68., 389.], [0., 389.],
    ],
    &[
        [600., 0.], [447., 0.], [460., 17.], [479., 24.], [545., 14.], [569., 12.], [594., 39.], [594., 70.],
        [569., 148.], [568., 237.], [549., 389.], [600., 389.],
    ],
];

const W: usize = 600;
const H: usize = 389;
/// How far, in pixels of the 600 x 389 picture, the car may differ from the outline.
const BAND: usize = 28;

fn inside(p: &[[f64; 2]], x: f64, y: f64) -> bool {
    let mut odd = false;
    for (i, a) in p.iter().enumerate() {
        let b = p[(i + 1) % p.len()];
        if (a[1] > y) != (b[1] > y) && x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0] {
            odd = !odd;
        }
    }
    odd
}

/// 255 where the original's car would hide the world.
fn outline(c: usize) -> Gray {
    let body = |i: usize| inside(OUTLINES[c], (i % W) as f64 + 0.5, (i / W) as f64 + 0.5) != (c == 1);
    Gray::from_vec(W, H, 1, (0..W * H).map(|i| body(i) as u8 * 255).collect())
}

/// Correct an outline by what changes while driving. `change` is the variation over time of the
/// picture's fine structure: small on the car, whatever its paint reflects.
fn refine(prior: &Gray, change: &ImgF) -> Gray {
    let e = Element::ellipse(2 * BAND + 1, 2 * BAND + 1);
    let (outer, inner) = (ds_core::cv::dilate(prior, &e), ds_core::cv::erode(prior, &e));
    let level = |keep: &dyn Fn(usize) -> bool, q: f64| {
        let v: Vec<f64> = (0..W * H).filter(|&i| keep(i)).map(|i| (change.data[i].max(1e-3) as f64).ln()).collect();
        (v.len() > 200).then(|| ds_core::util::percentile(&v, q))
    };
    // The car next to the picture's border, and the world just outside the band.
    let car = level(&|i| inner.data[i] > 0, 50.).or_else(|| level(&|i| prior.data[i] > 0, 25.));
    let far = ds_core::cv::dilate(&outer, &e);
    let world = level(&|i| outer.data[i] == 0 && far.data[i] > 0, 50.);
    let (Some(car), Some(world)) = (car, world) else { return prior.clone() };
    // Too similar to tell apart, such as on a drive in fog.
    if world - car < 0.7 {
        return prior.clone();
    }
    let limit = ((world + car) / 2.).exp() as f32;
    let mut m = Gray::new(W, H, 1);
    for i in 0..W * H {
        let car = if outer.data[i] == 0 { false } else { inner.data[i] > 0 || change.data[i] < limit };
        m.data[i] = car as u8 * 255;
    }
    let e = Element::ellipse(7, 7);
    m = open(&close(&m, &e), &e);
    // The car reaches into the picture from its border.
    let (ids, blobs) = components(&m);
    let mut keep = vec![false; blobs.len() + 1];
    let edge = (0..W).flat_map(|x| [(x, 0), (x, H - 1)]).chain((0..H).flat_map(|y| [(0, y), (W - 1, y)]));
    edge.for_each(|(x, y)| keep[ids.at(x, y) as usize] = true);
    m.data.iter_mut().zip(&ids.data).for_each(|(m, i)| *m = if keep[*i as usize] { *m } else { 0 });
    m
}

/// Variation of the fine structure over up to 120 pictures taken while driving.
fn change(ws: &Space, cam: &str) -> Result<ImgF> {
    let (tl, frames, moving) = (Timeline::load(ws)?, Frames::load(ws, cam)?, moving(ws)?);
    let mut last = f64::MIN;
    let mut seen: Vec<usize> = vec![];
    for f in &frames.0 {
        let odo = tl.odo_at(f.t);
        if moving.iter().any(|m| m[0] <= f.t && f.t <= m[1]) && odo - last > 3. {
            (last, _) = (odo, seen.push(f.n));
        }
    }
    let zero = || (vec![0f64; W * H], vec![0f64; W * H], 0usize);
    let (sum, square, n) = ds_core::util::thin(&seen, 120)
        .into_par_iter()
        .map(|n| -> Result<_> {
            let m = resize_area(&read_gray(&frame_path(ws, cam, n))?, W, H).map(|v| v as f32);
            let smooth = gaussian(&m, 6.);
            Ok(m.data.iter().zip(&smooth.data).map(|(a, b)| (a - b) as f64).collect::<Vec<_>>())
        })
        .try_fold(zero, |mut a, d| -> Result<_> {
            for (i, v) in d?.into_iter().enumerate() {
                a.0[i] += v;
                a.1[i] += v * v;
            }
            a.2 += 1;
            Ok(a)
        })
        .try_reduce(zero, |mut a, b| {
            a.0.iter_mut().zip(b.0).for_each(|(a, b)| *a += b);
            a.1.iter_mut().zip(b.1).for_each(|(a, b)| *a += b);
            a.2 += b.2;
            Ok(a)
        })?;
    let n = n.max(1) as f64;
    let sd = sum.iter().zip(&square).map(|(s, q)| (q / n - (s / n).powi(2)).max(0.).sqrt() as f32).collect();
    Ok(gaussian(&ImgF::from_vec(W, H, 1, sd), 2.))
}

/// Write the masks (white where the world is visible) that `dir` does not hold yet.
pub fn write(ws: &Space, dir: &Path, meta: &Meta) -> Result<()> {
    for (c, cam) in CAMS.iter().enumerate() {
        let path = dir.join(format!("{cam}.png"));
        if path.exists() {
            continue;
        }
        let body = refine(&outline(c), &change(ws, cam)?);
        let [w, h] = meta.sizes[*cam];
        let mut m = resize_linear(&body, w, h).map(|v| if v < 128 { 255 } else { 0 });
        for y in 0..h {
            for x in 0..w {
                if x < 3 || y < 3 || x + 3 >= w || y + 3 >= h {
                    m.data[y * w + x] = 0;
                }
            }
        }
        write_png(&path, &m)?;
        println!("{cam}: {:.1}% of the picture shows the world", m.data.iter().filter(|v| **v > 0).count() as f64 * 100. / (w * h) as f64);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A car reaching 12 pixels further into the picture than the outline is found.
    #[test]
    fn follows_the_real_body() {
        for c in [1, 2, 4] {
            let prior = outline(c);
            let real = ds_core::cv::dilate(&prior, &Element::ellipse(25, 25));
            let grain = |i: usize| 0.7 + 0.6 * ds_core::util::noise(i) as f32;
            let change = (0..W * H).map(|i| grain(i) * if real.data[i] > 0 { 2. } else { 9. }).collect();
            let got = refine(&prior, &gaussian(&ImgF::from_vec(W, H, 1, change), 2.));
            let differ = |a: &Gray| a.data.iter().zip(&real.data).filter(|(a, b)| a != b).count();
            assert!(differ(&got) * 8 < differ(&prior), "camera {c}: {} of {}", differ(&got), differ(&prior));
        }
    }
}
