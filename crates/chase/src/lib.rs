//! Video of the finished scene from the viewer's chase camera, repaired by a diffusion network
//! (port of pipeline/run/clips.py and pipeline/genfill). The viewer draws the vehicles over it.
mod atlas;
mod lab;
mod raster;
mod refs;
mod repair;
mod scene;
mod video;

use anyhow::{bail, ensure, Context, Result};
use ds_ai::{Request, Worker};
use ds_core::{chase, cv, drive::Space, geom::*, img::*, npz::Array, util::write_json};
use ds_ingest::Tools;
use refs::References;
use repair::{Frame, Repair};
use scene::{Scene, H, W};
use serde::{Deserialize, Serialize};
use std::{path::Path, sync::mpsc::sync_channel};

/// Picture size of the video. Its file is twice as high: provenance codes lie below the picture.
pub const SIZE: (usize, usize) = (1440, 900);
pub const FPS: f64 = 30.;
/// Longest clip in seconds.
const CLIP: f64 = 4.;
/// Image size inside the network, sides multiples of 64. This one fits 12 GB of video memory. With 16 GB,
/// (1472, 960) works at full resolution, as the original did.
pub const NET: (usize, usize) = (1024, 576);

/// Which part of the drive gets video.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Selection {
    None,
    All,
    /// Drive time in seconds.
    Range(f64, f64),
}

impl Selection {
    /// `none`, `all`, or two times.
    pub fn parse(words: &[impl AsRef<str>]) -> Result<Self> {
        let words: Vec<&str> = words.iter().map(|w| w.as_ref()).collect();
        Ok(match words[..] {
            ["none"] => Self::None,
            ["all"] => Self::All,
            [a, b] => match (a.parse(), b.parse()) {
                (Ok(a), Ok(b)) if 0. <= a && a < b && f64::is_finite(b) => Self::Range(a, b),
                _ => bail!("the clip needs two times in seconds, the first one smaller: {a} {b}"),
            },
            _ => bail!("the clip is all, none, or two times in seconds"),
        })
    }
}

/// One clip to render.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Row {
    pub window: usize,
    pub start: f64,
    pub end: f64,
}

/// Cut the windows into clips. Neighbours share their border frame: `render` carries it over unchanged.
pub fn schedule(windows: &[[f64; 2]], selection: Selection) -> Vec<Row> {
    let mut rows = vec![];
    for (window, &[mut a, mut b]) in windows.iter().enumerate() {
        if window > 0 {
            a = a.max(windows[window - 1][1]);
        }
        match selection {
            Selection::None => continue,
            Selection::All => {}
            Selection::Range(lo, hi) => (a, b) = (a.max(lo), b.min(hi)),
        }
        while b - a > 0.0001 {
            let end = (a + CLIP).min(b);
            rows.push(Row { window, start: a, end });
            a = end;
        }
    }
    rows
}

/// One clip in the viewer's `generated.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Entry {
    pub file: String,
    pub t0: f64,
    pub t1: f64,
    pub fps: f64,
    pub pose: String,
    pub vfov: f64,
    /// "free": the picture has no ego car.
    pub ego: String,
    /// "overlay": it has no other vehicles either.
    pub vehicles: String,
    pub provenance: String,
}

/// Render the drive time a..b of the finished `scene`. `ws` holds the photographs, masks and keyframes of the
/// window; `previous` is the `out` of the clip that ends at a. Writes to `out`:
/// `bundle/generated/<name>.mp4`, `bundle/generated.json`, `last.npz` for the next clip, and at the end `clip.json`.
#[allow(clippy::too_many_arguments)]
pub fn render(ws: &Space, scene: &Path, a: f64, b: f64, previous: Option<&Path>, out: &Path, worker: &mut Worker, tools: &Tools) -> Result<Entry> {
    let mut track = chase::track(scene, a, b, FPS, SIZE.0, SIZE.1)?;
    // The clip ends exactly at b, or the viewer would show a gap before the next one.
    if track.frames.last().is_some_and(|f| (f.t - b).abs() > 6e-5) {
        track.frames.extend(chase::track(scene, b, b, FPS, SIZE.0, SIZE.1)?.frames);
    }
    let shots: Vec<(f64, Pose)> = track.frames.iter().map(|f| (f.t, f.world_cam())).collect();
    let range = [shots[0].0, shots[shots.len() - 1].0];
    ensure!(shots.len() >= 2 && (range[0] - a).abs() <= 1e-4 && (range[1] - b).abs() <= 1e-4, "no chase interval {a}..{b} s");

    let f = SIZE.1 as f64 / 2. / (track.vfov.to_radians() / 2.).tan();
    let rig = Rig::load(&ws.at("calib/rig.json"))?;
    let traj = Trajectory::load(&ws.at("poses/ego.npz"))?;
    let path: Vec<V3> = shots.iter().map(|s| s.1.p).collect();
    let scene = Scene::load(ws, scene, &rig, &traj, range, &path, f)?;
    let mut refs = References::new(ws, &rig, &traj, range)?;
    let repair = Repair::new(&scene.drive, f, range)?;

    let name = format!("chase-{}-{}", (a * 1e4).round(), (b * 1e4).round());
    let bundle = out.join("bundle");
    std::fs::create_dir_all(bundle.join("generated")).with_context(|| format!("create {}", bundle.display()))?;
    let mut video = video::Writer::new(&tools.ffmpeg, &bundle.join(format!("generated/{name}.mp4")))?;
    let mut last: Option<Frame> = None;
    if let Some(p) = previous {
        let p = p.join("last.npz");
        let l = Frame::load(&p, shots[0].1)?;
        ensure!((l.t - range[0]).abs() <= 1e-4, "{} ends at {} s, not at {} s", p.display(), l.t, range[0]);
        video.push(&l.rgb, &l.codes)?;
        last = Some(l);
    }

    // Draw the next frames while the network works on this one.
    let todo = &shots[last.is_some() as usize..];
    std::thread::scope(|s| -> Result<()> {
        let (tx, rx) = sync_channel(1);
        let scene = &scene;
        s.spawn(move || todo.iter().all(|&(t, pose)| tx.send(scene.view(t, pose)).is_ok()));
        for v in rx {
            let photo = refs.pick(&v, f)?;
            let r = repair.step(&v, photo, last.as_ref(), |m, photo| network(worker, m, photo)).with_context(|| format!("chase frame at {:.2} s", v.t))?;
            video.push(&r.rgb, &r.codes)?;
            last = Some(r);
        }
        Ok(())
    })?;
    video.finish()?;
    last.context("empty clip")?.save(&out.join("last.npz"))?;

    let entry = Entry {
        file: format!("generated/{name}.mp4"),
        t0: range[0],
        t1: range[1],
        fps: FPS,
        pose: track.pose,
        vfov: track.vfov,
        ego: "free".into(),
        vehicles: "overlay".into(),
        provenance: "below".into(),
    };
    write_json(&bundle.join("generated.json"), &serde_json::json!({ "clips": [&entry] }))?;
    write_json(&out.join("clip.json"), &serde_json::json!({ "entry": &entry }))?;
    Ok(entry)
}

fn network(worker: &mut Worker, frame: &Rgb, photo: Option<&Rgb>) -> Result<Rgb> {
    let (w, h) = NET;
    let small = cv::resize_area(frame, w, h);
    let mut arrays = vec![Array::new(&[h, w, 3], &small.data)];
    arrays.extend(photo.map(|p| Array::new(&[h, w, 3], &cv::resize_area(p, w, h).data)));
    let args = serde_json::json!({ "timestep": 199, "prompt": "remove degradation", "has_ref": photo.is_some(), "seed": 0 });
    let mut r = worker.call(Request { op: "difix", args, arrays })?;
    ensure!(r.arrays.len() == 1 && r.arrays[0].dtype == "u1" && r.arrays[0].shape == [h, w, 3], "difix returned no image of {w}x{h}");
    let fixed = Rgb::from_vec(w, h, 3, r.arrays.remove(0).bytes);
    if (w, h) == (W, H) {
        return Ok(fixed);
    }
    // Add what the network changed to the full-size frame: the rest keeps its resolution.
    let change = ImgF::from_vec(w, h, 3, fixed.data.iter().zip(&small.data).map(|(a, b)| *a as f32 - *b as f32).collect());
    let change = cv::resize_linear(&change, W, H);
    Ok(Rgb::from_vec(W, H, 3, frame.data.iter().zip(&change.data).map(|(a, d)| (*a as f32 + d + 0.5) as u8).collect()))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn clips_cover_each_moment_once() {
        let windows = [[0., 9.], [5., 14.5], [14.5, 14.50005]];
        let row = |window, start, end| Row { window, start, end };
        assert_eq!(schedule(&windows, Selection::All), [row(0, 0., 4.), row(0, 4., 8.), row(0, 8., 9.), row(1, 9., 13.), row(1, 13., 14.5)]);
        assert_eq!(schedule(&windows, Selection::parse(&["7.5", "10"]).unwrap()), [row(0, 7.5, 9.), row(1, 9., 10.)]);
        assert!(schedule(&windows, Selection::parse(&["none"]).unwrap()).is_empty());
        assert_eq!(Selection::parse(&["all"]).unwrap(), Selection::All);
        for bad in [&["3", "3"][..], &["-1", "2"], &["1", "inf"], &["1", "x"], &["some"], &[]] {
            assert!(Selection::parse(bad).is_err(), "{bad:?}");
        }
    }
}
