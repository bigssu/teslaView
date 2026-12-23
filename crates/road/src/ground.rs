//! Road layers of the scene: 50 m tiles of splats, once from past pictures only and once from the
//! whole drive (port of pipeline/road/scene.py, version 2).
use crate::{
    field,
    photo::{mask_path, read_masks, Packets},
    tile::{Exposure, Shot, Tile, M, SIDE},
};
use anyhow::{ensure, Result};
use ds_core::{
    cv::{erode, resize_nearest, Element},
    drive::{frame_path, Frames, Meta, Space},
    geom::{Camera, Rig, Trajectory, V2, V3},
    img::{read_reduced, read_rgb, Gray},
    npz::Npz,
    photo::{grid, Photometry},
    ply,
    util::{interp, median, unwrap, write_atomic, write_json},
    CAMS,
};
use ds_poses::cameras;
use rayon::prelude::*;
use serde_json::json;

/// Reach of the side cameras, and of the front camera ahead of and beside the car, in metres.
const REACH: f64 = 30.1;
const AHEAD: f64 = 82.5;
const BESIDE: f64 = 20.5;
/// Moments whose pictures are in memory together, and tiles under construction (about 100 MB each).
const BATCH: usize = 8;
const OPEN: usize = 32;

/// One of the two layers.
struct Layer {
    name: &'static str,
    live: bool,
    /// Car position at every moment.
    path: Vec<V2>,
    exposures: Vec<[Exposure; 6]>,
    shade: Photometry,
    raised: Vec<field::Raised>,
}

/// A tile and the moments that see it.
struct Job {
    layer: usize,
    ix: i32,
    iy: i32,
    keys: Vec<usize>,
}

/// Distance of a point to a tile.
fn gap(p: V2, ix: i32, iy: i32) -> f64 {
    let d = |v: f64, i: i32| (i as f64 * SIDE - v).max(0.).max(v - (i + 1) as f64 * SIDE);
    d(p.x, ix).hypot(d(p.y, iy))
}

/// Largest angle from the optical axis at which the lens model holds.
fn lens_limit(cam: &Camera) -> f64 {
    let (mut lo, mut hi) = (0., std::f64::consts::PI);
    for _ in 0..60 {
        let m: f64 = (lo + hi) / 2.;
        if cam.project_raw(V3::new(m.sin(), 0., m.cos())).is_some() { lo = m } else { hi = m }
    }
    hi
}

impl Layer {
    fn new(ws: &Space, cams: &[&Camera], s: &Packets, live: bool) -> Result<(Self, Vec<(V2, V2)>)> {
        let (name, pose, photo) = if live { ("live", "ego_causal", "live-v2") } else { ("stitched", "ego", "stitched") };
        let file = ws.at(format!("poses/{pose}.npz"));
        let (tr, z) = (Trajectory::load(&file)?, Npz::open(&file)?);
        let n = s.t.len();
        let at = |k: &str| -> Result<Vec<f64>> {
            let v = z.f64(k)?;
            Ok(s.t.iter().map(|t| interp(*t, &tr.t, &v)).collect())
        };
        let (rot, sp) = (at("sigma_rot")?, at("susp_pitch")?);
        let mid: Vec<_> = s.t.iter().map(|t| tr.world_ego(*t)).collect();
        let yaw = unwrap(&mid.iter().map(|p| p.r[(1, 0)].atan2(p.r[(0, 0)])).collect::<Vec<_>>());
        let step: Vec<f64> = (0..n).map(|j| (sp[j] - sp[j.saturating_sub(1)]).abs()).collect();
        let limits: Vec<f64> = cams.iter().map(|c| lens_limit(c)).collect();
        let exposures = (0..n)
            .map(|k| {
                // Near the car the pitch of the body matters: take its recent changes.
                let near = (0.00017 + 0.5 * median(&step[k.saturating_sub(7)..=k])).clamp(0.00017, 0.00085);
                let back = s.ds.partition_point(|v| *v < (s.ds[k] - 6.).max(0.));
                let curvature = (yaw[k] - yaw[back]).abs() / (s.ds[k] - s.ds[back]).max(1.);
                std::array::from_fn(|c| {
                    let cam = cams[c];
                    let rows = std::array::from_fn(|i| {
                        let t = cam.row_time(s.tc[k][c], cam.height as f64 * i as f64 / 16.);
                        let e = tr.world_ego(t);
                        let (n, h) = tr.ground_plane(t);
                        let (w, n) = (e * cam.ego_cam, e.r * n);
                        let (r, p, d) = (&w.r, &w.p, h - n.dot(&e.p));
                        [
                            r[(0, 0)], r[(1, 0)], r[(2, 0)], r[(0, 1)], r[(1, 1)], r[(2, 1)], r[(0, 2)], r[(1, 2)], r[(2, 2)],
                            p.x, p.y, p.z, n.x, n.y, n.z, d,
                        ]
                    });
                    let e = tr.world_ego(cam.row_time(s.tc[k][c], cam.height as f64 / 2.));
                    let (sn, cs) = e.r[(1, 0)].atan2(e.r[(0, 0)]).sin_cos();
                    let mut lens = [0.; 9];
                    lens[..8].copy_from_slice(&cam.params);
                    lens[8] = limits[c];
                    Exposure {
                        cam: c,
                        packet: k,
                        t: s.tc[k][c] + cam.time_offset_s,
                        ego: [e.p.x, e.p.y, cs, sn],
                        rows,
                        lens,
                        size: [cam.width as f32, cam.height as f32],
                        readout: cam.rs_readout_s as f32,
                        still: k > 0 && s.still[k] && s.still[k - 1],
                        sigma: [near, rot[k].clamp(0.0006, 0.004)],
                        curvature,
                    }
                })
            })
            .collect();
        // Colours: the exposure model with the common tone of both layers.
        let mut shade = Photometry::load(ws, photo)?;
        ensure!(shade.gain.len() == n, "photo/{photo}.npz does not match work/photo/schedule.npz");
        let tone = Npz::open(&ws.at("photo/ground-v2-tone.npz"))?.f64(name)?;
        ensure!(tone.len() == 18 * n, "photo/ground-v2-tone.npz does not match work/photo/schedule.npz");
        shade.gain = tone.chunks_exact(18).map(|r| std::array::from_fn(|c| std::array::from_fn(|q| r[3 * c + q]))).collect();
        shade.ns = s.ns.clone();
        shade.save(ws, &format!("{name}-ground-v2"))?;
        let ways = mid.iter().map(|p| (p.p.xy(), p.r.column(0).xy().normalize())).collect();
        Ok((Self { name, live, path: mid.iter().map(|p| p.p.xy()).collect(), exposures, shade, raised: field::load(ws, name)? }, ways))
    }
}

/// Tiles within reach of any moment, ordered by the first of them.
fn plan(layer: usize, ways: &[(V2, V2)]) -> Vec<Job> {
    let mut jobs: Vec<Job> = vec![];
    for (k, (p, head)) in ways.iter().enumerate() {
        let left = V2::new(-head.y, head.x);
        let mut hull = vec![*p - V2::repeat(REACH), *p + V2::repeat(REACH)];
        hull.extend([(-2., -BESIDE), (-2., BESIDE), (AHEAD, -BESIDE), (AHEAD, BESIDE)].map(|(l, v)| p + head * l + left * v));
        let lo = hull.iter().copied().reduce(|a, b| a.inf(&b)).unwrap().map(|v| (v / SIDE).floor() as i32);
        let hi = hull.iter().copied().reduce(|a, b| a.sup(&b)).unwrap().map(|v| (v / SIDE).floor() as i32);
        let half = SIDE / 2. * (head.x.abs() + head.y.abs());
        for ix in lo.x..=hi.x {
            for iy in lo.y..=hi.y {
                let d = V2::new((ix as f64 + 0.5) * SIDE, (iy as f64 + 0.5) * SIDE) - p;
                let (l, v) = (d.dot(head), d.dot(&left).abs());
                if gap(*p, ix, iy) < REACH || (l + half >= -2. && l - half <= AHEAD && v - half < BESIDE) {
                    match jobs.iter_mut().find(|j| (j.ix, j.iy) == (ix, iy)) {
                        Some(j) => j.keys.push(k),
                        None => jobs.push(Job { layer, ix, iy, keys: vec![k] }),
                    }
                }
            }
        }
    }
    jobs
}

/// Raised ground of one tile as it becomes known.
struct Terrain {
    /// Time, position in tile cells, height.
    changes: std::vec::IntoIter<(f64, [f64; 2], f64)>,
    height: Option<Vec<f32>>,
}

impl Terrain {
    fn new(raised: &[field::Raised], ix: i32, iy: i32) -> Self {
        let mut known = std::collections::HashMap::new();
        let mut changes = vec![];
        for r in raised {
            let at = [(r.cell[0], ix), (r.cell[1], iy)].map(|(c, i)| (c as f64 + 0.5) * field::CELL - i as f64 * SIDE);
            let before = known.entry(r.cell).or_insert(0.);
            if at.iter().all(|v| (v - SIDE / 2.).abs() < 26.9) && (r.height - *before).abs() >= 0.028 {
                *before = r.height;
                changes.push((r.t, at.map(|v| v * M as f64 / SIDE), r.height));
            }
        }
        Self { changes: changes.into_iter(), height: None }
    }

    /// Apply what is known at `t`.
    fn advance(&mut self, t: f64) {
        while self.changes.as_slice().first().is_some_and(|c| c.0 <= t) {
            let (_, [fx, fy], z) = self.changes.next().unwrap();
            let h = self.height.get_or_insert_with(|| vec![0.; M * M]);
            let range = |f: f64| (f as i64 - 7).max(0) as usize..(f as i64 + 9).clamp(0, M as i64) as usize;
            for y in range(fy) {
                for x in range(fx) {
                    let r = (fx - x as f64).hypot(fy - y as f64) * SIDE / M as f64;
                    let v = z * ((1.6 - r) / 0.85).clamp(0., 1.);
                    h[y * M + x] = (h[y * M + x] as f64).max(v) as f32;
                }
            }
        }
    }
}

struct Open<'a> {
    job: &'a Job,
    order: usize,
    tile: Tile,
    terrain: Terrain,
    next: usize,
}

/// Use pictures with masks where one was taken at most 55 ms before the chosen one.
fn prefer_masked(ws: &Space, cams: &[&Camera], s: &mut Packets) -> Result<()> {
    for (c, cam) in cams.iter().enumerate() {
        let masked: Vec<(usize, f64)> = Frames::load(ws, &cam.name)?
            .0
            .iter()
            .filter(|f| ["dyn", "sky", "road"].iter().all(|k| mask_path(ws, k, &cam.name, f.n).is_file()))
            .map(|f| (f.n, f.t))
            .collect();
        for (n, t) in s.ns.iter_mut().zip(&mut s.tc) {
            if let Some(&(m, tm)) = masked[..masked.partition_point(|v| v.1 <= t[c])].last().filter(|v| t[c] - v.1 <= 0.055) {
                (n[c], t[c]) = (m, tm);
            }
        }
    }
    Ok(())
}

/// Build `scene/road-live-v2` and `scene/road-stitched-v2`, and the exposure models that match
/// their colours, `photo/live-ground-v2.npz` and `photo/stitched-ground-v2.npz`.
pub fn ground(ws: &Space) -> Result<()> {
    let rig = Rig::load(&ws.at("calib/rig.json"))?;
    let cams = cameras(&rig)?;
    let mut s = Packets::load(ws)?;
    let original: Vec<i64> = s.ns.iter().flatten().map(|v| *v as i64).collect();
    prefer_masked(ws, &cams, &mut s)?;
    let n = s.t.len();
    s.npz().with("original_ns", &[n, 6], &original).save(&ws.at("maps/ground-v2/schedule.npz"))?;
    let (layers, ways): (Vec<_>, Vec<_>) = [true, false].iter().map(|l| Layer::new(ws, &cams, &s, *l)).collect::<Result<Vec<_>>>()?.into_iter().unzip();
    let jobs: Vec<Job> = ways.iter().enumerate().flat_map(|(i, w)| plan(i, w)).collect();
    for l in &layers {
        std::fs::create_dir_all(ws.at(format!("scene/road-{}-v2/tiles", l.name)))?;
    }
    // Where each camera sees past the car, at the size its pictures are used.
    let clear: Vec<Gray> = cams
        .iter()
        .enumerate()
        .map(|(c, cam)| {
            let k = if c == 0 { 1 } else { 2 };
            let m = Gray::from_vec(cam.width, cam.height, 1, cam.mask.iter().map(|v| *v as u8).collect());
            erode(&resize_nearest(&m, cam.width.div_ceil(k), cam.height.div_ceil(k)), &Element::rect(3, 3))
        })
        .collect();
    let shot = |c: usize, k: usize| -> Result<Shot> {
        let p = frame_path(ws, CAMS[c], s.ns[k][c]);
        let im = if c == 0 { read_rgb(&p)? } else { read_reduced(&p, 2)? };
        let mut mask = clear[c].data.clone();
        ensure!(mask.len() == im.w * im.h, "{}: size differs from the calibration", p.display());
        let (bad, road) = read_masks(ws, CAMS[c], s.ns[k][c], im.w, im.h)?;
        if let Some(b) = bad {
            mask.iter_mut().zip(&b.data).for_each(|(m, b)| *m &= 1 - b);
        }
        if let Some(r) = road {
            mask.iter_mut().zip(&r.data).for_each(|(m, r)| *m |= r * 2 | 4);
        }
        Ok(Shot { im, mask })
    };

    // Walk through the drive, all tiles in reach at once, so every picture is read once. A tile that
    // comes into reach while too many are open waits for another walk.
    let end = s.t[n - 1];
    let mut todo: Vec<(usize, &Job)> = jobs.iter().enumerate().collect();
    todo.sort_by_key(|(_, j)| j.keys[0]);
    let mut done: Vec<(usize, serde_json::Value)> = vec![];
    while !todo.is_empty() {
        let mut open: Vec<Open> = vec![];
        for from in (0..n).step_by(BATCH) {
            let to = (from + BATCH).min(n);
            todo.retain(|&(order, job)| {
                let take = open.len() < OPEN && (from..to).contains(&job.keys[0]);
                if take {
                    let l = &layers[job.layer];
                    let mut terrain = Terrain::new(&l.raised, job.ix, job.iy);
                    if !l.live {
                        terrain.advance(f64::INFINITY);
                    }
                    open.push(Open { job, order, tile: Tile::new(job.ix, job.iy, l.live), terrain, next: 0 });
                }
                !take
            });
            // The side cameras only reach tiles near the car.
            let near = |j: &Job, k: usize| gap(layers[j.layer].path[k], j.ix, j.iy) <= REACH;
            let mut need = vec![[false; 2]; to - from];
            for o in &open {
                for &k in o.job.keys[o.next..].iter().take_while(|k| **k < to) {
                    need[k - from][0] = true;
                    need[k - from][1] |= near(o.job, k);
                }
            }
            let shots = (0..6 * (to - from))
                .into_par_iter()
                .map(|i| if need[i / 6][(i % 6 > 0) as usize] { shot(i % 6, from + i / 6).map(Some) } else { Ok(None) })
                .collect::<Result<Vec<_>>>()?;
            let shades: Vec<Vec<f32>> = (0..layers.len() * 6 * (to - from))
                .into_par_iter()
                .map(|i| {
                    let (l, k, c) = (&layers[i / 6 / (to - from)].shade, from + i / 6 % (to - from), i % 6);
                    grid(l.gain[k][c], &l.shade[l.epoch[k]][c]).data
                })
                .collect();
            open.par_iter_mut().for_each(|o| {
                let l = &layers[o.job.layer];
                while let Some(&k) = o.job.keys.get(o.next).filter(|k| **k < to) {
                    if l.live {
                        o.terrain.advance(s.t[k]);
                    }
                    for c in 0..if near(o.job, k) { 6 } else { 1 } {
                        let i = 6 * (k - from) + c;
                        if let Some(shot) = &shots[i] {
                            o.tile.see(&l.exposures[k][c], shot, &shades[o.job.layer * 6 * (to - from) + i], o.terrain.height.as_deref());
                        }
                    }
                    let birth = if l.live { s.ready[k] } else { s.t[k] };
                    o.tile.packet((birth <= end).then_some(birth));
                    o.next += 1;
                }
            });
            let mut ready = vec![];
            for o in std::mem::take(&mut open) {
                if o.next == o.job.keys.len() { ready.push(o) } else { open.push(o) }
            }
            let write = |o: Open| -> Result<Option<(usize, serde_json::Value)>> {
                let v = o.tile.finish();
                if v.is_empty() {
                    return Ok(None);
                }
                let id = format!("{}_{}", o.job.ix, o.job.iy);
                ply::write(&ws.at(format!("scene/road-{}-v2/tiles/{id}.ply", layers[o.job.layer].name)), &v)?;
                let low = |i: usize| v.iter().map(|s| s[i]).fold(f32::MAX, f32::min);
                let high = |i: usize| v.iter().map(|s| s[i]).fold(f32::MIN, f32::max);
                let bbox = [low(0), low(1), low(2), high(0), high(1), high(2)].map(|v| v as f64);
                let info = json!({
                    "id": id, "kind": "static", "layer": "ground", "file": format!("tiles/{id}.ply"), "count": v.len(),
                    "bbox": bbox, "t_min": low(17) as f64, "t_max": end,
                });
                Ok(Some((o.order, info)))
            };
            // Few at a time: a finished tile can hold a hundred megabytes of splats.
            while !ready.is_empty() {
                let part: Vec<Open> = ready.drain(..ready.len().min(4)).collect();
                done.extend(part.into_par_iter().map(write).collect::<Result<Vec<_>>>()?.into_iter().flatten());
            }
        }
    }
    done.sort_by_key(|d| d.0);
    for (i, l) in layers.iter().enumerate() {
        let scene = format!("scene/road-{}-v2", l.name);
        let tiles: Vec<&serde_json::Value> = done.iter().filter(|d| jobs[d.0].layer == i).map(|d| &d.1).collect();
        println!("ground {}: {} splats in {} tiles", l.name, tiles.iter().filter_map(|t| t["count"].as_u64()).sum::<u64>(), tiles.len());
        write_json(&ws.at(format!("{scene}/map.json")), &json!({ "t_end": end, "tiles": tiles, "sky": null }))?;
        for f in std::fs::read_dir(ws.at(format!("{scene}/tiles")))? {
            let f = f?.path();
            let used = tiles.iter().any(|t| f.file_stem().is_some_and(|s| t["id"] == *s.to_string_lossy()));
            if !used && f.extension().is_some_and(|e| e == "ply") {
                std::fs::remove_file(f)?;
            }
        }
        // As a new file: published scenes hard-link the old one.
        write_atomic(&ws.at(format!("{scene}/rig.json")), &std::fs::read(ws.at("calib/rig.json"))?)?;
        drive_json(ws, &scene, if l.live { "poses/ego_causal.npz" } else { "poses/ego.npz" })?;
    }
    Ok(())
}

/// Write `<scene>/drive.json`: telemetry and the poses of a trajectory file for the viewer.
pub fn drive_json(ws: &Space, scene: &str, poses: &str) -> Result<()> {
    let z = Npz::open(&ws.at("data/drive/timeline.npz"))?;
    let meta: Meta = ds_core::util::read_json(&ws.at("data/drive/meta.json"))?;
    let tr = Trajectory::load(&ws.at(poses))?;
    let t = z.f64("t")?;
    // Shortest text of the value rounded to d digits.
    let round = |v: Vec<f64>, d: usize| -> Vec<f64> { v.iter().map(|v| format!("{v:.d$}").parse().unwrap()).collect() };
    let at = |f: &dyn Fn(usize) -> f64| -> Vec<f64> {
        let v: Vec<f64> = (0..tr.t.len()).map(f).collect();
        t.iter().map(|t| interp(*t, &tr.t, &v)).collect()
    };
    let yaw = unwrap(&tr.poses.iter().map(|p| p.r[(1, 0)].atan2(p.r[(0, 0)])).collect::<Vec<_>>());
    let p = |i: usize| tr.poses[i].p;
    let r = |i: usize| V3::from(tr.poses[i].r.row(2).transpose());
    let col = |k: &str, d: usize| -> Result<Vec<f64>> { Ok(round(z.f64(k)?, d)) };
    let int = |k: &str| -> Result<Vec<i64>> { Ok(z.f64(k)?.iter().map(|v| *v as i64).collect()) };
    let doc = json!({
        "fps": meta.fps, "duration": t[t.len() - 1], "origin": { "lat": meta.origin_lat, "lon": meta.origin_lon },
        "x": round(at(&|i| p(i).x), 3), "y": round(at(&|i| p(i).y), 3), "z": round(at(&|i| p(i).z), 3),
        "yaw": round(at(&|i| yaw[i]), 5),
        "pitch": round(at(&|i| -r(i).x.clamp(-1., 1.).asin()), 5), "roll": round(at(&|i| r(i).y.atan2(r(i).z)), 5),
        "speed": col("speed", 3)?, "steer": col("steer", 1)?, "ap": int("ap")?, "brake": int("brake")?,
        "blink_l": int("blink_l")?, "blink_r": int("blink_r")?, "gear": int("gear")?,
        "lat": col("lat", 7)?, "lon": col("lon", 7)?, "t": round(t.clone(), 4),
    });
    write_json(&ws.at(format!("{scene}/drive.json")), &doc)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiles_ahead_are_planned_and_raised_ground_appears_in_time() {
        let jobs = plan(0, &[(V2::new(25., 25.), V2::new(1., 0.)), (V2::new(45., 25.), V2::new(1., 0.))]);
        let keys = |ix, iy| jobs.iter().find(|j| (j.ix, j.iy) == (ix, iy)).map(|j| j.keys.clone());
        assert_eq!(keys(0, 0), Some(vec![0, 1]));
        // 82.5 m ahead reaches the third tile only from the second place; behind counts 30 m.
        assert_eq!((keys(2, 0), keys(-1, 0)), (Some(vec![0, 1]), Some(vec![0])));
        assert_eq!((keys(3, 0), keys(-2, 0)), (None, None));
        let mut t = Terrain::new(&[field::Raised { cell: [10, 10], t: 2., height: 0.1 }], 0, 0);
        t.advance(1.);
        assert!(t.height.is_none());
        t.advance(2.);
        let h = t.height.unwrap();
        // The middle of cell 10 lies at 15.75 m.
        let at = |x: f64, y: f64| h[(y * M as f64 / SIDE) as usize * M + (x * M as f64 / SIDE) as usize];
        assert!((at(15.8, 15.8) - 0.1).abs() < 1e-6 && at(18., 15.8) == 0.);
    }
}
