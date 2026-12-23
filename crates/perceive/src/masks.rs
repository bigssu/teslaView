//! Sky, road and movable-object masks with track ids (port of pipeline/masks/{run_masks,seg}.py).
use crate::{remove_stale, round, GRID};
use anyhow::{ensure, Context, Result};
use ds_ai::{Request, Response, Worker};
use ds_core::{cv::*, drive::*, geom::Rig, img::*, npz::Array, util::*, CAMS};
use rayon::prelude::*;
use serde_json::json;
use std::path::PathBuf;

const BATCH: usize = 4;
/// Cityscapes classes.
const ROAD: u8 = 0;
const SKY: u8 = 10;
/// Queries the network is less sure of are ignored.
const MIN_SCORE: f32 = 0.5;
/// A segment that keeps less than this share of its own mask is dropped.
const MIN_VISIBLE: f64 = 0.8;
const MIN_AREA: usize = 20;
const MIN_IOU: f64 = 0.15;

/// Name and tracking group of the classes that can move. "train" (16) is left out: roads have none, and the
/// network takes walls for them.
fn movable(label: u8) -> Option<(&'static str, u8)> {
    Some(match label {
        11 => ("person", 0),
        12 => ("rider", 0),
        13 => ("car", 1),
        14 => ("truck", 1),
        15 => ("bus", 1),
        17 => ("motorcycle", 2),
        18 => ("bicycle", 2),
        _ => return None,
    })
}

/// One network query above MIN_SCORE. The mask holds logits.
struct Query {
    label: u8,
    score: f32,
    mask: ImgF,
}

/// Panoptic merge: each pixel goes to the query with the largest score times mask probability.
/// Returns 1 + the query per pixel, 0 where the winner's own mask excludes it or the query was dropped.
fn merge(queries: &[Query], (w, h): (usize, usize)) -> Vec<u8> {
    let masks: Vec<ImgF> = queries.iter().map(|q| resize_linear(&q.mask, w, h)).collect();
    let mut out = vec![0u8; w * h];
    let mut best = vec![0f32; w * h];
    let mut own = vec![0usize; queries.len()];
    for (k, (q, m)) in queries.iter().zip(&masks).enumerate() {
        for ((o, b), &v) in out.iter_mut().zip(&mut best).zip(&m.data) {
            own[k] += (v > 0.) as usize;
            // Half the score bounds what a negative logit can reach.
            if v <= 0. && 0.5 * q.score <= *b {
                continue;
            }
            let p = q.score / (1. + (-v).exp());
            if p > *b {
                (*b, *o) = (p, if v > 0. { k as u8 + 1 } else { 0 });
            }
        }
    }
    let mut kept = vec![0usize; queries.len() + 1];
    out.iter().for_each(|&o| kept[o as usize] += 1);
    let keep: Vec<bool> = (0..queries.len()).map(|k| kept[k + 1] > 0 && kept[k + 1] as f64 / own[k] as f64 >= MIN_VISIBLE).collect();
    out.iter_mut().filter(|o| **o > 0 && !keep[**o as usize - 1]).for_each(|o| *o = 0);
    out
}

struct Frame {
    ids: Img<u16>,
    objects: Vec<Instance>,
}

/// Objects of a merged frame, numbered by the previous keyframe's objects they overlap most (greedy, within
/// a class group), the rest from `next`.
fn track(queries: &[Query], owner: &[u8], prev: Option<&Frame>, next: &mut u16) -> Result<Frame> {
    let (w, h) = GRID;
    let none = vec![];
    let old = prev.map_or(&none, |p| &p.objects);
    let mut boxes = vec![[w, h, 0, 0]; queries.len()];
    let mut overlap = vec![vec![0usize; old.len()]; queries.len()];
    let mut area = vec![0usize; queries.len()];
    for (i, &o) in owner.iter().enumerate().filter(|(_, &o)| o > 0) {
        let (k, x, y) = (o as usize - 1, i % w, i / w);
        area[k] += 1;
        let b = &mut boxes[k];
        *b = [b[0].min(x), b[1].min(y), b[2].max(x + 1), b[3].max(y + 1)];
        if let Some(j) = prev.filter(|p| p.ids.data[i] > 0).and_then(|p| old.iter().position(|d| d.id == p.ids.data[i])) {
            overlap[k][j] += 1;
        }
    }
    let mut order: Vec<usize> = (0..queries.len()).filter(|&k| movable(queries[k].label).is_some() && area[k] >= MIN_AREA).collect();
    order.sort_by(|&a, &b| queries[b].score.total_cmp(&queries[a].score));
    let mut pairs = vec![];
    for (i, &k) in order.iter().enumerate() {
        for (j, d) in old.iter().enumerate() {
            let iou = overlap[k][j] as f64 / (area[k] + d.area - overlap[k][j]) as f64;
            if iou > MIN_IOU && movable(d.label).map(|m| m.1) == movable(queries[k].label).map(|m| m.1) {
                pairs.push((iou, i, j));
            }
        }
    }
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then((b.1, b.2).cmp(&(a.1, a.2))));
    let mut id = vec![0u16; order.len()];
    let mut used = vec![false; old.len()];
    for (_, i, j) in pairs {
        if id[i] == 0 && !used[j] {
            (id[i], used[j]) = (old[j].id, true);
        }
    }
    let mut ids = vec![0u16; queries.len() + 1];
    let mut objects = vec![];
    for (&k, mut id) in order.iter().zip(id) {
        if id == 0 {
            id = *next;
            *next = next.checked_add(1).context("more than 65534 tracks")?;
        }
        ids[k + 1] = id;
        objects.push(Instance {
            id,
            label: queries[k].label,
            class: movable(queries[k].label).unwrap().0.into(),
            score: round(queries[k].score as f64, 3),
            area: area[k],
            bbox: boxes[k],
            moving: None,
            speed_mps: None,
            object_id: None,
        });
    }
    Ok(Frame { ids: Img::from_vec(w, h, 1, owner.iter().map(|&o| ids[o as usize]).collect()), objects })
}

/// Network output of a batch, by image.
fn queries(r: &Response, images: usize) -> Result<Vec<Vec<Query>>> {
    let [image, label, score, mask] = &r.arrays[..] else { anyhow::bail!("segmentation returned {} arrays", r.arrays.len()) };
    let (image, label, score, mask, shape) = (image.i64()?, label.i64()?, score.f32()?, mask.f32()?, &mask.shape);
    ensure!(shape.len() == 3 && shape[0] == image.len() && score.iter().chain(&mask).all(|v| v.is_finite()), "the segmentation network returned invalid numbers");
    let mut out: Vec<Vec<Query>> = (0..images).map(|_| vec![]).collect();
    for (k, m) in mask.chunks_exact(shape[1] * shape[2]).enumerate() {
        let q = Query { label: label[k] as u8, score: score[k], mask: Img::from_vec(shape[2], shape[1], 1, m.to_vec()) };
        out[image[k] as usize].push(q);
    }
    Ok(out)
}

fn path(ws: &Space, kind: &str, cam: &str, n: usize) -> PathBuf {
    ws.at(format!("masks/{kind}/{cam}/{n:06}.png"))
}

fn record_path(ws: &Space, cam: &str, n: usize) -> PathBuf {
    path(ws, "dyn", cam, n).with_extension("json")
}

struct Job {
    /// Index in CAMS.
    cam: usize,
    n: usize,
    previous: Option<usize>,
}

/// Segment every keyframe: `masks/{sky,road}/<cam>/<n>.png` (255 = yes), `masks/sem` (class, 255 = unknown), `masks/dyn/<cam>/<n>.png` (track ids) and
/// `.json` (its objects). Frames that have their .json are done and are skipped.
pub fn masks(ws: &Space, worker: &mut Worker) -> Result<()> {
    let keys = Keyframes::load(ws)?.frames;
    let rig = Rig::load(&ws.at("calib/rig.json"))?;
    remove_stale(ws, &rig, "masks", &["sky", "road", "sem", "dyn"], &[])?;
    let (w, h) = GRID;
    let mut jobs = vec![];
    let mut next = [1u16; CAMS.len()];
    let mut world = vec![];
    for (c, cam) in CAMS.into_iter().enumerate() {
        let rows = keys.get(cam).with_context(|| format!("depth/keyframes.json lacks {cam}"))?;
        for (i, k) in rows.iter().enumerate() {
            let done = record_path(ws, cam, k.n);
            if done.exists() {
                let last = read_json::<Vec<Instance>>(&done)?.iter().map(|d| d.id).max().unwrap_or(0);
                next[c] = next[c].max(last + 1);
            } else {
                jobs.push(Job { cam: c, n: k.n, previous: i.checked_sub(1).map(|i| rows[i].n) });
            }
        }
        let m = &rig[cam];
        let mask = ImgF::from_vec(m.width, m.height, 1, m.mask.iter().map(|&v| v as u8 as f32).collect());
        world.push(resize_area(&mask, w, h).data.iter().map(|&v| v >= 0.5).collect::<Vec<_>>());
    }
    let batches: Vec<_> = jobs.chunks(BATCH).collect();
    let requests = batches.iter().map(|batch| {
        let images: Vec<Rgb> = batch.par_iter().map(|j| Ok(resize_area(&read_rgb(&frame_path(ws, CAMS[j.cam], j.n))?, w, h))).collect::<Result<_>>()?;
        let pixels: Vec<u8> = images.into_iter().flat_map(|m| m.data).collect();
        Ok(Request { op: "segment", args: json!({ "min_score": MIN_SCORE }), arrays: vec![Array::new(&[batch.len(), h, w, 3], &pixels)] })
    });
    let mut last: Option<(usize, usize, Frame)> = None;
    worker.stream(requests, |b, response| {
        let batch = batches[b];
        let found = queries(&response, batch.len())?;
        let owners: Vec<Vec<u8>> = found
            .par_iter()
            .zip(batch)
            .map(|(q, j)| {
                let mut o = merge(q, GRID);
                o.iter_mut().zip(&world[j.cam]).filter(|(_, &seen)| !seen).for_each(|(o, _)| *o = 0);
                o
            })
            .collect();
        let mut records = vec![];
        for ((j, q), owner) in batch.iter().zip(&found).zip(&owners) {
            let cam = CAMS[j.cam];
            let previous = match (last.take(), j.previous) {
                (Some((c, n, f)), Some(p)) if (c, n) == (j.cam, p) => Some(f),
                (_, Some(p)) if record_path(ws, cam, p).exists() => Some(Frame { ids: read_ids(&path(ws, "dyn", cam, p))?, objects: read_json(&record_path(ws, cam, p))? }),
                _ => None,
            };
            let frame = track(q, owner, previous.as_ref(), &mut next[j.cam])?;
            records.push((frame.ids.clone(), serde_json::to_vec(&frame.objects)?));
            last = Some((j.cam, j.n, frame));
        }
        batch.par_iter().zip(&found).zip(&owners).zip(&records).try_for_each(|(((j, q), owner), (ids, _))| {
            for (kind, label) in [("sky", SKY), ("road", ROAD)] {
                let m = owner.iter().map(|&o| if o > 0 && q[o as usize - 1].label == label { 255 } else { 0 }).collect();
                write_png(&path(ws, kind, CAMS[j.cam], j.n), &Img::from_vec(w, h, 1, m))?;
            }
            let class = owner.iter().map(|&o| if o > 0 { q[o as usize - 1].label } else { 255 }).collect();
            write_png(&path(ws, "sem", CAMS[j.cam], j.n), &Img::from_vec(w, h, 1, class))?;
            write_png16(&path(ws, "dyn", CAMS[j.cam], j.n), ids)
        })?;
        // The record marks a frame as done; in order, so a restart finds the previous keyframe's tracks.
        batch.iter().zip(&records).try_for_each(|(j, (_, record))| write_atomic(&record_path(ws, CAMS[j.cam], j.n), record))
    })?;
    for (cam, k) in CAMS.iter().flat_map(|cam| keys[*cam].iter().map(move |k| (cam, k))) {
        for p in ["sky", "road", "sem", "dyn"].map(|kind| path(ws, kind, cam, k.n)).into_iter().chain([record_path(ws, cam, k.n)]) {
            ensure!(p.metadata().is_ok_and(|m| m.len() > 0), "{} is missing or empty", p.display());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A query whose mask is the rectangle x0..x1, y0..y1 of the grid.
    fn query(label: u8, score: f32, [x0, x1, y0, y1]: [usize; 4]) -> Query {
        let (w, h) = GRID;
        let inside = |i: usize| (x0..x1).contains(&(i % w)) && (y0..y1).contains(&(i / w));
        Query { label, score, mask: Img::from_vec(w, h, 1, (0..w * h).map(|i| if inside(i) { 8. } else { -8. }).collect()) }
    }

    #[test]
    fn hidden_segments_are_dropped() {
        let q = [query(SKY, 0.9, [0, 700, 0, 100]), query(13, 0.99, [100, 200, 50, 150]), query(14, 0.6, [110, 210, 50, 150])];
        let o = merge(&q, GRID);
        let at = |x: usize, y: usize| o[y * GRID.0 + x];
        // The truck keeps a tenth of its mask; its pixels stay without an owner.
        assert_eq!([at(5, 5), at(150, 80), at(150, 120), at(205, 120), at(5, 300)], [1, 2, 2, 0, 0]);
    }

    #[test]
    fn ids_follow_the_overlap_within_a_group() {
        let mut next = 1;
        let mut step = |q: &[Query], prev: Option<&Frame>| track(q, &merge(q, GRID), prev, &mut next).unwrap();
        let ids = |f: &Frame| f.objects.iter().map(|o| (o.id, o.label)).collect::<Vec<_>>();
        let a = step(&[query(13, 0.8, [0, 50, 0, 50]), query(13, 0.9, [100, 150, 0, 50])], None);
        assert_eq!(ids(&a), [(1, 13), (2, 13)]);
        assert_eq!((a.objects[0].bbox, a.objects[0].area), ([100, 0, 150, 50], 2500));
        // Both cars move on, the first now taken for a truck; a person appears where a car was.
        let b = step(&[query(14, 0.9, [10, 60, 0, 50]), query(13, 0.8, [120, 170, 0, 50]), query(11, 0.7, [100, 118, 0, 50])], Some(&a));
        assert_eq!(ids(&b), [(2, 14), (1, 13), (3, 11)]);
        assert_eq!(b.ids.at(30, 10), 2);
    }
}
