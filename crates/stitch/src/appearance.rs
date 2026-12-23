//! Colour and opacity of the standing splats, fitted on the GPU to crops of the photographs and of the elevated
//! teacher views (port of stitch/v5fit.py).
use crate::{raster::*, scene::*};
use anyhow::{ensure, Context, Result};
use ds_core::{cv::*, exposure::*, geom::*, img::*, ply::*, util::*, CAMS};
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::json;
use std::sync::mpsc::sync_channel;

const CROP: (usize, usize) = (288, 112);
/// Updates in a row from one image, each with its own crop.
const PER_IMAGE: usize = 6;

/// Entry of `work/run/teacher/manifest.json`.
#[derive(Deserialize)]
struct Teacher {
    station: usize,
    rgb: String,
    weight: String,
    sky: String,
    depth: String,
    #[serde(rename = "T_world_cam")]
    pose: [[f64; 4]; 4],
    #[serde(rename = "K")]
    k: [f64; 4],
    base_distance_m: f64,
}

/// Classes of standing things a photograph may colour.
fn standing(class: u8) -> bool {
    matches!(class, 2 | 5..=8 | 13..=15 | 17)
}

/// Crops of a photograph as seen by a level pinhole with the lens's own focal length.
fn photographs(w: &Window, c: usize, e: &Exposure, random: &mut Random, mut done: impl FnMut(Crop) -> bool) -> Result<()> {
    let (image, labels, shutter) = (w.image(c, e.key.n)?, w.labels(c, e.key.n)?, w.shutter(c, e));
    let cam = &w.cams[c];
    let (sx, sy) = (cam.width as f64 / LW as f64, cam.height as f64 / LH as f64);
    let spots: Vec<_> = (0..LW * LH).map(|i| (i % LW, i / LW)).filter(|&(x, y)| x % 3 == 0 && y % 3 == 0 && standing(labels.at(x, y))).collect();
    if spots.is_empty() {
        return Ok(());
    }
    for _ in 0..PER_IMAGE {
        let (x, y) = spots[random.below(spots.len())];
        let Some(ray) = cam.unproject(V2::new((x as f64 + 0.5) * sx, (y as f64 + 0.5) * sy)) else { return Ok(()) };
        let right = unit(V3::y().cross(&ray));
        let turn = M3::from_columns(&[right, ray.cross(&right), ray]);
        let (w, h) = CROP;
        let f = cam.params[0];
        let k = [f, f, w as f64 / 2., h as f64 / 2.];
        let m = cam.undistort_maps(k, CROP, Some(turn));
        let rgb = remap_linear(&image, &m.x, &m.y, w, Border::Constant(0));
        let grid = |v: &[f32], s: f64| v.iter().map(|&v| ((v as f64 + 0.5) / s - 0.5) as f32).collect::<Vec<_>>();
        let mut class = remap_nearest(&labels, &grid(&m.x, sx), &grid(&m.y, sy), w, HIDDEN);
        class.data.iter_mut().zip(&m.row).filter(|(_, r)| r.is_nan()).for_each(|(c, _)| *c = HIDDEN);
        let pose = shutter[band(y)];
        let crop = Crop {
            pose: Pose::new(pose.r * turn, pose.p),
            k,
            w,
            h,
            rgb: rgb.data.chunks_exact(3).map(|p| [0, 1, 2].map(|k| p[k] as f32 / 255.)).collect(),
            weight: class.data.iter().map(|&c| standing(c) as u8 as f32).collect(),
            sky: class.data.iter().map(|&c| c == SKY).collect(),
            depth: vec![],
            depth_weight: vec![],
            trust: 1.,
        };
        if !done(crop) {
            break;
        }
    }
    Ok(())
}

/// Crops of a teacher view around what stands above the road.
fn views(w: &Window, e: &Teacher, random: &mut Random, mut done: impl FnMut(Crop) -> bool) -> Result<()> {
    let at = |p: &String| w.ws.at(p);
    let (image, weight, sky, depth) = (read_rgb(&at(&e.rgb))?, read_gray(&at(&e.weight))?, read_gray(&at(&e.sky))?, read_ids(&at(&e.depth))?);
    let (iw, ih) = (image.w, image.h);
    let (cw, ch) = CROP;
    ensure!([(weight.w, weight.h), (sky.w, sky.h), (depth.w, depth.h)] == [(iw, ih); 3] && iw >= cw && ih >= ch, "{}: teacher images differ in size", e.rgb);
    let (pose, [fx, fy, cx, cy]) = (Pose::from_rows(&e.pose), e.k);
    let metres = |x, y| depth.at(x, y) as f64 * 0.01;
    let elevated = |x: usize, y: usize| {
        let z = metres(x, y);
        let p = pose.apply(V3::new((x as f64 + 0.5 - cx) / fx * z, (y as f64 + 0.5 - cy) / fy * z, z));
        z > 0. && p.z > w.space.at(p.x, p.y).ground as f64 + 0.45
    };
    let spots: Vec<_> = (0..ih).step_by(8).flat_map(|y| (0..iw).step_by(8).map(move |x| (x, y))).filter(|&(x, y)| weight.at(x, y) > 120 && elevated(x, y)).collect();
    if spots.is_empty() {
        return Ok(());
    }
    for _ in 0..PER_IMAGE {
        let (x, y) = spots[random.below(spots.len())];
        let (x0, y0) = (x.saturating_sub(cw / 2).min(iw - cw), y.saturating_sub(ch / 2).min(ih - ch));
        let pixels = || (0..cw * ch).map(|i| (x0 + i % cw, y0 + i / cw));
        let weight: Vec<f32> = pixels()
            .map(|(x, y)| {
                let v = weight.at(x, y) as f32 / 255.;
                if v >= 0.45 && elevated(x, y) { v } else { 0. }
            })
            .collect();
        let crop = Crop {
            pose,
            k: [fx, fy, cx - x0 as f64, cy - y0 as f64],
            w: cw,
            h: ch,
            rgb: pixels().map(|(x, y)| [0, 1, 2].map(|k| image.px(x, y)[k] as f32 / 255.)).collect(),
            sky: pixels().map(|(x, y)| sky.at(x, y) > 0).collect(),
            depth: pixels().map(|(x, y)| metres(x, y) as f32).collect(),
            depth_weight: weight.clone(),
            weight,
            // The further from the car's own path, the less a teacher view is worth.
            trust: 1. / (1. + (e.base_distance_m / 7.5).powi(2)),
        };
        if !done(crop) {
            break;
        }
    }
    Ok(())
}

pub fn fit(w: &Window, steps: usize, objects: &mut Objects) -> Result<serde_json::Value> {
    let mut teachers: Vec<Teacher> = read_json(&w.ws.at("work/run/teacher/manifest.json"))?;
    let all = teachers.len();
    // Every tenth station is held out.
    teachers.retain(|e| e.station % 10 != 0);
    let photos: Vec<_> = (0..6).flat_map(|c| w.segmented(c, 0.).map(move |e| (c, e))).collect();
    ensure!(!teachers.is_empty() && !photos.is_empty(), "the fit has {} teacher views and {} segmented photographs", teachers.len(), photos.len());
    let splats: Vec<Splat> = objects.iter().flat_map(|v| &v.1).copied().collect();
    let shapes = Shapes::new(&splats);
    let mut raster = Raster::new(&splats)?.context("the fit needs a graphics card with Vulkan or DirectX 12")?;

    // Updates of one image. Images are independent, so several are prepared side by side while the GPU works.
    let image = |b: usize| -> Result<(bool, Vec<Packet>)> {
        let mut random = Random((503 << 32) + b as u64);
        let photo = random.share() < 0.54;
        let mut packets = vec![];
        let mut plan = |c: Crop, colour_range: f64| shapes.plan(&c, colour_range).map(|p| packets.push(p)).is_some();
        if photo {
            let (c, e) = photos[random.below(photos.len())];
            photographs(w, c, e, &mut random, |c| plan(c, 0.11)).with_context(|| format!("{} frame {}", CAMS[c], e.key.n))?;
        } else {
            let e = &teachers[random.below(teachers.len())];
            views(w, e, &mut random, |c| plan(c, 0.165))?;
        }
        Ok((photo, packets))
    };
    let mut updates = [0; 2];
    std::thread::scope(|s| -> Result<()> {
        let (tx, rx) = sync_channel(2);
        s.spawn(move || {
            for b in (0..steps).step_by(6) {
                let some: Vec<_> = (b..b + 6).into_par_iter().map(&image).collect();
                if tx.send(some).is_err() {
                    return;
                }
            }
        });
        let mut i = 0;
        for some in rx {
            for one in some {
                let (photo, packets) = one?;
                for p in packets.iter().take(steps - i) {
                    raster.update(p, 0.52 + 0.36 * (1. - i as f64 / steps as f64))?;
                    updates[photo as usize] += 1;
                    i += 1;
                }
            }
            if i == steps {
                return Ok(());
            }
        }
        anyhow::bail!("only {i} of {steps} updates found standing splats in view")
    })?;
    let mut fitted = raster.read(splats.len())?.into_iter();
    for (a, p) in objects.iter_mut().flat_map(|v| &mut v.1).zip(&mut fitted) {
        (0..3).for_each(|k| a[6 + k] = ((p[k] as f64 - 0.5) / C0) as f32);
        a[9] = p[3];
    }
    Ok(json!({
        "updates": {"real": updates[1], "teacher": updates[0]}, "native_crops": CROP, "adapter": raster.adapter,
        "held_views": all - teachers.len(),
    }))
}
