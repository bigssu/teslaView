//! Stand-in for real footage: a synthetic drive with exact ground truth.
//!
//!   ds-synth clips <dir> --seconds 20 --scale 0.5   Tesla-style clips + <dir>/truth/{rig.json,ego.npz}
//!   ds-synth ai <workspace> <dir>                   masks and depth for depth/keyframes.json, as the AI workers write them
mod clip;
mod world;

use anyhow::{Context, Result};
use clap::Parser;
use ds_core::{drive::*, geom::*, img, npz::*, util::*, CAMS};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, path::{Path, PathBuf}};
use world::*;

#[derive(Parser)]
enum Cli {
    Clips {
        out: PathBuf,
        #[arg(long, default_value_t = 20.)]
        seconds: f64,
        /// Image size relative to HW4 (2896x1876 front, 1448x938 others).
        #[arg(long, default_value_t = 0.5)]
        scale: f64,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long, default_value_t = 36.)]
        fps: f64,
        #[arg(long, default_value_t = 10.)]
        clip_seconds: f64,
    },
    Ai { workspace: PathBuf, clips: PathBuf },
}

#[derive(Serialize, Deserialize)]
struct Params {
    seconds: f64,
    scale: f64,
    seed: u64,
    fps: f64,
}

/// Plausible Model Y mounts: yaw, pitch (up), roll in degrees; position in metres.
const MOUNT: [([f64; 3], [f64; 3]); 6] = [
    ([0.4, -2.4, 0.3], [1.97, 0.01, 1.43]),
    ([179.2, -30.5, -0.6], [-0.93, 0.01, 0.93]),
    ([62.8, -4.1, 1.1], [1.09, 0.87, 1.27]),
    ([-65.3, -5.6, -0.8], [1.10, -0.86, 1.26]),
    ([149.1, -6.2, 0.7], [2.49, 0.90, 0.90]),
    ([-147.2, -4.4, -1.2], [2.50, -0.89, 0.91]),
];
const FOCAL: [f64; 6] = [3655., 463., 806., 813., 824., 817.];
/// Constant sequence offset of each camera's clips.
const SEQ: [i64; 6] = [0, 2, 1, 1, 3, 3];

fn camera(i: usize, scale: f64) -> CameraSpec {
    let (w, h) = if i == 0 { (2896., 1876.) } else { (1448., 938.) };
    let (w, h) = ((w * scale) as usize / 2 * 2, (h * scale) as usize / 2 * 2);
    let ([yaw, pitch, roll], pos) = MOUNT[i];
    let base = M3::new(0., 0., 1., -1., 0., 0., 0., -1., 0.);
    let r = rot_z(yaw.to_radians()) * exp(V3::y() * -pitch.to_radians()) * exp(V3::x() * roll.to_radians()) * base;
    let f = FOCAL[i] * scale;
    let k = if i == 0 { [0.03, 0., 0., 0.] } else if i == 1 { [0.045, -0.012, 0., 0.] } else { [0.012, -0.006, 0., 0.] };
    CameraSpec {
        model: Model::Fisheye,
        width: w,
        height: h,
        params: [f, f * 1.001, w as f64 / 2. + (3. + i as f64) * scale, h as f64 / 2. - (4. - i as f64) * scale, k[0], k[1], k[2], k[3]],
        ego_cam: Pose::new(r, V3::from(pos)).rows(),
        time_offset_s: if i == 0 { 0. } else { 0.0015 * (i as f64 - 3.) },
        rs_readout_s: Some(if i == 0 { 0.019 } else { 0.014 }),
        mask: format!("masks/{}.png", CAMS[i]),
    }
}

/// White where the lens sees the world: bodywork covers a corner of the side and rear views.
fn body_mask(i: usize, w: usize, h: usize) -> img::Gray {
    let mut m = img::Img::new(w, h, 1);
    for y in 0..h {
        for x in 0..w {
            let (u, v) = ((x as f64 + 0.5) / w as f64, (y as f64 + 0.5) / h as f64);
            let body = match i {
                0 => v > 0.965,
                1 => v > 0.9 - 0.1 * (2. * u - 1.).powi(2) || (2. * u - 1.).hypot((2. * v - 1.) * 0.65) > 1.12,
                2 => v > 1.18 - 0.4 * u,
                3 => v > 0.78 + 0.4 * u,
                4 => u > 0.93 - 0.1 * v,
                _ => u < 0.07 + 0.1 * v,
            };
            m.data[y * w + x] = if body { 0 } else { 255 };
        }
    }
    m
}

fn write_rig(dir: &Path, scale: f64) -> Result<Rig> {
    let mut cameras = BTreeMap::new();
    for (i, c) in CAMS.iter().enumerate() {
        let s = camera(i, scale);
        img::write_png(&dir.join(&s.mask), &body_mask(i, s.width, s.height))?;
        cameras.insert(c.to_string(), s);
    }
    write_json_pretty(&dir.join("rig.json"), &RigSpec { cameras })?;
    Rig::load(&dir.join("rig.json"))
}

fn clips(out: &Path, p: &Params, clip_seconds: f64) -> Result<()> {
    let truth = out.join("truth");
    let rig = write_rig(&truth, p.scale)?;
    write_json_pretty(&truth.join("synth.json"), p)?;
    let world = World::new(p.seconds, p.seed);
    let tr = &world.ego;
    let t: Vec<f64> = (0..(p.seconds * 100.) as usize).map(|i| i as f64 / 100.).collect();
    let m: Vec<f64> = t.iter().flat_map(|&t| tr.world_ego(t).rows().concat()).collect();
    Npz::default().with("t", &[t.len()], &t).with("T_world_ego", &[t.len(), 4, 4], &m).save(&truth.join("ego.npz"))?;

    let cams: Vec<&Camera> = CAMS.iter().map(|c| &rig[c]).collect();
    let rays: Vec<_> = cams.iter().map(|c| grid_rays(c, (c.width, c.height))).collect();
    let total = (p.seconds * p.fps) as i64;
    let per = (clip_seconds * p.fps) as i64;
    let seq0 = 41000;
    for start in (0..total).step_by(per as usize) {
        let s = start as f64 / p.fps;
        let name = format!("2026-01-02_10-{:02}-{:02}", (s / 60.) as u32, (s % 60.) as u32);
        let dir = out.join(&name);
        std::fs::create_dir_all(&dir)?;
        for (i, cam) in cams.iter().enumerate() {
            let mut e = clip::Encoder::new(dir.join(format!("{name}-{}.mp4", CAMS[i])), cam.width, cam.height, p.fps)?;
            for k in start..(start + per).min(total) {
                let t = k as f64 / p.fps;
                let q = tr.world_ego(t);
                let yaw = q.r[(1, 0)].atan2(q.r[(0, 0)]);
                let (v, w) = tr.velocity(t);
                let sei = Sei {
                    seq: seq0 + k + SEQ[i],
                    gear: Some(1.),
                    speed: Some(v.xy().norm()),
                    lat: Some(37.5 + (q.p.y / 6378137.).to_degrees()),
                    lon: Some(127. + (q.p.x / (6378137. * 37.5f64.to_radians().cos())).to_degrees()),
                    heading: Some((90. - yaw.to_degrees()).rem_euclid(360.)),
                    ax: Some(v.norm() * w.z),
                    ..Default::default()
                };
                // Exposure differs between cameras and drifts slowly.
                let gain = [1., 0.93, 1.07, 0.97, 1.04, 0.9][i] * (1. + 0.05 * (t * 0.7 + i as f64).sin());
                e.push(&world.render(cam, &rays[i], (cam.width, cam.height), t, gain).rgb.data, sei)?;
            }
            e.finish()?;
        }
        println!("{name}");
    }
    Ok(())
}

#[derive(Deserialize)]
struct Keyframes {
    frames: BTreeMap<String, Vec<Keyframe>>,
}

/// Masks and depth on the 724x469 grid, in the format of the segmentation and depth stages.
fn ai(root: &Path, clips: &Path) -> Result<()> {
    let p: Params = read_json(&clips.join("truth/synth.json"))?;
    let rig = Rig::load(&clips.join("truth/rig.json"))?;
    let world = World::new(p.seconds, p.seed);
    let kf: Keyframes = read_json(&root.join("depth/keyframes.json")).context("select keyframes first")?;
    let (w, h) = (724, 469);
    for (cam, frames) in &kf.frames {
        let c = &rig[cam];
        let rays = grid_rays(c, (w, h));
        for e in frames {
            let s = world.render(c, &rays, (w, h), e.t, 1.);
            let f = |kind: &str, ext: &str| root.join(format!("{kind}/{cam}/{:06}.{ext}", e.n));
            let is = |k: u8| s.class.map(|v| if v == k { 255u8 } else { 0 });
            img::write_png(&f("masks/sky", "png"), &is(SKY))?;
            img::write_png(&f("masks/road", "png"), &is(ROAD))?;
            img::write_png16(&f("masks/dyn", "png"), &s.id)?;
            let mut boxes: BTreeMap<u16, (usize, [usize; 4])> = BTreeMap::new();
            for (i, &id) in s.id.data.iter().enumerate().filter(|x| *x.1 > 0) {
                let (x, y) = (i % w, i / w);
                let b = boxes.entry(id).or_insert((0, [w, h, 0, 0]));
                b.0 += 1;
                b.1 = [b.1[0].min(x), b.1[1].min(y), b.1[2].max(x + 1), b.1[3].max(y + 1)];
            }
            let info: Vec<Instance> = boxes
                .into_iter()
                .map(|(id, (area, bbox))| Instance { id, label: CAR, class: "car".into(), score: 0.98, area, bbox, moving: None, speed_mps: None, object_id: None })
                .collect();
            write_json(&f("masks/dyn", "json"), &info)?;
            let z: Vec<half::f16> = s.z.iter().map(|&z| half::f16::from_f32(if z > 0. && z < 150. { z } else { 0. })).collect();
            write_npy(&f("depth", "npy"), &Array::new(&[h, w], &z))?;
        }
        println!("{cam}: {} keyframes", frames.len());
    }
    let ids: Vec<u16> = (1..200).filter(|&i| world.moves(i)).collect();
    write_json(&root.join("masks/truth-moving.json"), &ids)
}

fn main() -> Result<()> {
    match Cli::parse() {
        Cli::Clips { out, seconds, scale, seed, fps, clip_seconds } => clips(&out, &Params { seconds, scale, seed, fps }, clip_seconds),
        Cli::Ai { workspace, clips } => ai(&workspace, &clips),
    }
}
