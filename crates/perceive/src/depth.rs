//! Metric depth of every keyframe (port of pipeline/depth/run_depth.py and the scale rule of models.py).
use crate::{remove_stale, round, views::Views, GRID};
use anyhow::{ensure, Context, Result};
use ds_ai::{Request, Response, Worker};
use ds_core::{drive::*, geom::*, img::*, npz::*, util::*, CAMS};
use half::f16;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
};

/// Width of the network's input.
const WIDTH: usize = 518;
/// Frames per depth map for a lens with one view, and with several.
const WINDOW: usize = 5;
const WINDOW_MULTIVIEW: usize = 3;
/// Travel between the frames of a window, metres.
const SPACING: f64 = 1.;
const MAX_DEPTH: f32 = 150.;
/// Images per request: 4 windows of 5 frames, 2 of the rear lens's 3 views x 3 frames.
const BATCH: usize = 20;

/// Entry of `depth/<cam>/index.json`, by frame number.
#[derive(Clone, Serialize, Deserialize)]
struct Entry {
    t: f64,
    /// This frame, then the earlier ones its depth was triangulated with.
    window: Vec<usize>,
    window_span_m: f64,
    /// false where the car had not moved yet and a single image had to do.
    posed: bool,
    scale_applied: f64,
}

struct Lens<'a> {
    cam: &'a Camera,
    views: Views,
    frames: Frames,
}

/// One network call: keyframes of one lens with equal window length.
struct Batch {
    lens: usize,
    entries: Vec<(usize, Entry)>,
}

/// Frame `at` and up to `size - 1` earlier frames, each at least SPACING behind the last. Only the past:
/// the depth of a frame must not depend on what comes after it. Also returns the travel covered.
fn window(odo: &[f64], at: usize, size: usize) -> (Vec<usize>, f64) {
    let mut out = vec![at];
    let mut last = odo[at];
    for i in (0..at).rev() {
        if out.len() == size {
            break;
        }
        if last - odo[i] >= SPACING {
            out.push(i);
            last = odo[i];
        }
    }
    (out, odo[at] - last)
}

/// Median ratio of predicted to true distances between the camera centres. Pairs (nearly) at one place,
/// such as the views of one photo, say nothing.
fn scale(truth: &[V3], predicted: &[V3]) -> f64 {
    let pairs: Vec<(f64, f64)> = (0..truth.len()).flat_map(|i| (i + 1..truth.len()).map(move |j| (i, j))).map(|(i, j)| ((truth[i] - truth[j]).norm(), (predicted[i] - predicted[j]).norm())).collect();
    let far = pairs.iter().map(|p| p.0).fold(1e-9, f64::max);
    let ratios: Vec<f64> = pairs.iter().filter(|p| p.0 > 0.05 * far).map(|p| p.1 / p.0).collect();
    if ratios.is_empty() { 1. } else { median(&ratios) }
}

fn index_path(ws: &Space, cam: &str) -> PathBuf {
    ws.at(format!("depth/{cam}/index.json"))
}

fn depth_path(ws: &Space, cam: &str, n: usize) -> PathBuf {
    ws.at(format!("depth/{cam}/{n:06}.npy"))
}

impl Lens<'_> {
    /// Camera-to-world pose of every image of an entry: view by view, each over the window.
    fn poses(&self, trajectory: &Trajectory, e: &Entry) -> Result<Vec<Pose>> {
        let at = e.window.iter().map(|&n| Ok(trajectory.world_cam(self.cam, self.frames.by_n(n)?.t, None))).collect::<Result<Vec<_>>>()?;
        Ok(self.views.views.iter().flat_map(|v| at.iter().map(|p| Pose::new(p.r * v.r, p.p))).collect())
    }

    /// `seen` keeps the rectified photos the next windows need again.
    fn request(&self, ws: &Space, entries: &[(usize, Entry)], trajectory: &Trajectory, seen: &mut BTreeMap<usize, Vec<Rgb>>) -> Result<Request> {
        let need: BTreeSet<usize> = entries.iter().flat_map(|e| e.1.window.iter().copied()).collect();
        // Windows only move forward.
        *seen = seen.split_off(need.first().unwrap());
        let new: Vec<usize> = need.into_iter().filter(|n| !seen.contains_key(n)).collect();
        let photos = new.par_iter().map(|&n| Ok((n, self.views.rectify(&read_rgb(&frame_path(ws, &self.cam.name, n))?))));
        seen.extend(photos.collect::<Result<Vec<_>>>()?);

        let views = &self.views.views;
        let (window, posed) = (entries[0].1.window.len(), entries[0].1.posed);
        let (w, h) = views[0].size;
        let mut pixels = Vec::with_capacity(entries.len() * views.len() * window * w * h * 3);
        for (_, e) in entries {
            for v in 0..views.len() {
                e.window.iter().for_each(|n| pixels.extend_from_slice(&seen[n][v].data));
            }
        }
        // The views of the rear lens share one call so that they agree; without poses every image is on its own.
        let (sequences, images) = if posed { (entries.len(), views.len() * window) } else { (entries.len() * views.len(), 1) };
        let mut arrays = vec![Array::new(&[sequences, images, h, w, 3], &pixels)];
        if posed {
            let (mut extrinsics, mut intrinsics) = (vec![], vec![]);
            for (_, e) in entries {
                extrinsics.extend(self.poses(trajectory, e)?.iter().flat_map(|p| p.inv().rows()).flatten().map(|v| v as f32));
                for v in views {
                    let [fx, fy, cx, cy] = v.k.map(|v| v as f32);
                    (0..window).for_each(|_| intrinsics.extend([fx, 0., cx, 0., fy, cy, 0., 0., 1.]));
                }
            }
            arrays.push(Array::new(&[sequences, images, 4, 4], &extrinsics));
            arrays.push(Array::new(&[sequences, images, 3, 3], &intrinsics));
        }
        // Only the first image of each view's window is wanted.
        let keep: Vec<usize> = (0..images).step_by(window).collect();
        Ok(Request { op: "depth", args: json!({ "model": if posed { "da3-large-1.1" } else { "da3metric-large" }, "keep": keep }), arrays })
    }

    /// Depth on the grid, metres, for each entry.
    fn depths(&self, entries: &[(usize, Entry)], trajectory: &Trajectory, r: &Response) -> Result<Vec<Vec<f32>>> {
        let views = &self.views.views;
        let ((w, h), posed) = (views[0].size, entries[0].1.posed);
        let mut net = r.arrays.first().context("the depth network returned nothing")?.f32()?;
        ensure!(net.len() == entries.len() * views.len() * w * h, "the depth network returned the wrong size");
        if posed {
            let predicted = r.arrays.get(1).context("the depth network returned no poses")?;
            let (all, size) = (predicted.f64()?, predicted.shape.iter().rev().take(2).product());
            let images = views.len() * entries[0].1.window.len();
            ensure!(all.len() == entries.len() * images * size, "the depth network returned the wrong number of poses");
            for (i, (_, e)) in entries.iter().enumerate() {
                let truth: Vec<V3> = self.poses(trajectory, e)?.iter().map(|p| p.p).collect();
                let predicted: Vec<V3> = all[i * images * size..].chunks_exact(size).take(images).map(|m| Pose::from_flat(m).inv().p).collect();
                let s = scale(&truth, &predicted) as f32;
                net[i * views.len() * w * h..][..views.len() * w * h].iter_mut().for_each(|d| *d /= s);
            }
        } else {
            // The metric network predicts depth for a focal length of 300 pixels.
            net.chunks_exact_mut(w * h).zip(views.iter().cycle()).for_each(|(m, v)| {
                let f = (0.5 * (v.k[0] + v.k[1])) as f32;
                m.iter_mut().for_each(|d| *d = *d * f / 300.);
            });
        }
        let maps: Vec<&[f32]> = net.chunks_exact(w * h).collect();
        Ok(maps.par_chunks(views.len()).map(|m| self.views.merge(m)).collect())
    }
}

/// Depth along the camera's axis for every keyframe: `depth/<cam>/<n>.npy`, float16 metres on the mask grid, 0 where
/// unknown (sky, car body, occlusion edges, too far), and `depth/<cam>/index.json`. Entries that exist are kept.
pub fn depth(ws: &Space, worker: &mut Worker) -> Result<()> {
    let keys = Keyframes::load(ws)?.frames;
    let rig = Rig::load(&ws.at("calib/rig.json"))?;
    remove_stale(ws, &rig, "depth", &CAMS, &["poses/ego.npz", "data/drive/timeline.npz", "masks/inputs"])?;
    let (trajectory, tl) = (Trajectory::load(&ws.at("poses/ego.npz"))?, Timeline::load(ws)?);
    let (mut lenses, mut index, mut batches) = (vec![], vec![], vec![]);
    for (lens, cam) in CAMS.into_iter().enumerate() {
        let frames = Frames::load(ws, cam)?;
        let views = Views::new(&rig[cam], WIDTH).with_context(|| format!("{cam}: the calibration mask is empty on the centre row"))?;
        let known: BTreeMap<usize, Entry> = if index_path(ws, cam).exists() { read_json(&index_path(ws, cam))? } else { Default::default() };
        let odo: Vec<f64> = frames.0.iter().map(|f| tl.odo_at(f.t)).collect();
        let size = if views.views.len() > 1 { WINDOW_MULTIVIEW } else { WINDOW };
        let mut todo = vec![];
        for k in keys.get(cam).with_context(|| format!("depth/keyframes.json lacks {cam}"))? {
            if known.contains_key(&k.n) && depth_path(ws, cam, k.n).exists() {
                continue;
            }
            let at = frames.0.binary_search_by_key(&k.n, |f| f.n).ok().with_context(|| format!("{cam} has no frame {}", k.n))?;
            let (w, span) = window(&odo, at, size);
            let window = w.iter().map(|&i| frames.0[i].n).collect();
            todo.push((k.n, Entry { t: k.t, window, window_span_m: round(span, 3), posed: w.len() > 1, scale_applied: 1. }));
        }
        for group in todo.chunk_by(|a, b| a.1.window.len() == b.1.window.len()) {
            let size = (BATCH / (views.views.len() * group[0].1.window.len())).max(1);
            batches.extend(group.chunks(size).map(|c| Batch { lens, entries: c.to_vec() }));
        }
        lenses.push(Lens { cam: &rig[cam], views, frames });
        index.push(known);
    }
    let mut seen = (0, BTreeMap::new());
    let requests = batches.iter().map(|b| {
        if seen.0 != b.lens {
            seen = (b.lens, BTreeMap::new());
        }
        lenses[b.lens].request(ws, &b.entries, &trajectory, &mut seen.1)
    });
    worker.stream(requests, |i, response| {
        let Batch { lens, entries } = &batches[i];
        let cam = CAMS[*lens];
        let maps = lenses[*lens].depths(entries, &trajectory, &response).with_context(|| format!("{cam} frame {}", entries[0].0))?;
        entries.par_iter().zip(maps).try_for_each(|((n, _), z)| -> Result<()> {
            let sky = read_gray(&ws.at(format!("masks/sky/{cam}/{n:06}.png")))?;
            ensure!(sky.data.len() == z.len(), "{cam} frame {n}: the sky mask has the wrong size");
            let z: Vec<f16> = z.iter().zip(&sky.data).map(|(&z, &sky)| f16::from_f32(if sky == 0 && z <= MAX_DEPTH { z } else { 0. })).collect();
            write_npy(&depth_path(ws, cam, *n), &Array::new(&[GRID.1, GRID.0], &z))
        })?;
        index[*lens].extend(entries.iter().cloned());
        write_json(&index_path(ws, cam), &index[*lens])
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_reach_back_a_metre_at_a_time() {
        let odo: Vec<f64> = (0..20).map(|i| i as f64 * 0.4).collect();
        assert_eq!(window(&odo, 19, 5).0, [19, 16, 13, 10, 7]);
        assert_eq!(window(&odo, 4, 5).0, [4, 1]);
        assert_eq!(window(&odo, 2, 5), (vec![2], 0.));
    }

    #[test]
    fn scale_ignores_views_of_one_photo() {
        let truth: Vec<V3> = [0., 0., 1., 2.].map(|x| V3::new(x, 0., 0.)).into();
        // The two views at the start should coincide; their predicted distance is noise.
        let predicted: Vec<V3> = [0., 0.2, 3., 6.].map(|x| V3::new(0., x, 0.)).into();
        assert!((scale(&truth, &predicted) - 3.).abs() < 0.11);
        assert_eq!(scale(&truth[..1], &predicted[..1]), 1.);
    }
}
