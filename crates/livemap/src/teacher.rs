//! Pseudo-views along the chase camera's path, warped from the front camera only: they supervise the window's
//! reconstruction where no real camera looks (port of `teacher` in pipeline/run/full.py and pipeline/ibr/teacher.py).
use crate::render::*;
use anyhow::{bail, ensure, Context, Result};
use ds_core::{
    chase::{track, Drive, Frame},
    cv::{dilate, erode, resize_area, resize_linear, Element},
    drive::{frame_path, Frames, Space, Windows},
    exposure::{schedule, Exposure, Lattice, RangeModel, LH, LW},
    geom::*,
    img::{self, ImgF},
    npz::read_npy,
    photo::Photometry,
    util::*,
};
use nalgebra::{Rotation3, UnitQuaternion};
use rayon::prelude::*;
use serde::Serialize;
use std::fs;

/// Offsets rendered at every fifth station.
const KINDS: [&str; 7] = ["chase", "left2", "right2", "up1.5", "down1.5", "yawLeft8", "yawRight8"];
/// Offset views with less confident area teach nothing.
const MIN_OFFSET: f64 = 0.025;

/// Entry of `work/run/teacher/manifest.json`. Image paths are relative to the workspace.
#[derive(Serialize)]
struct Entry {
    id: String,
    /// Metres along the route; the fit holds out every tenth.
    station: usize,
    kind: &'static str,
    t: f64,
    #[serde(rename = "K")]
    k: [f64; 4],
    #[serde(rename = "T_world_cam")]
    world_cam: [[f64; 4]; 4],
    width: usize,
    height: usize,
    base_frame: usize,
    neighbor_frame: usize,
    base_distance_m: f64,
    confident_fraction: f64,
    weighted_fraction: f64,
    sky_fraction: f64,
    depth_unit_m: f64,
    rgb: String,
    weight: String,
    sky: String,
    depth: String,
}

struct Station {
    t: f64,
    /// Place along the route of the photograph that fits this camera best.
    source: f64,
    pose: Pose,
}

/// The front camera around one window.
struct Front<'a> {
    ws: &'a Space,
    cam: &'a Camera,
    tr: &'a Trajectory,
    photo: Photometry,
    lattice: Lattice,
    model: RangeModel,
    /// Rays of the small grid.
    rays: Vec<V3>,
    /// Time, frame number, pose of the middle row and distance travelled of every photograph.
    shots: Vec<(f64, usize, Pose, f64)>,
    /// Photographs that may be shown: not held, with a removal mask.
    usable: Vec<usize>,
    keys: Vec<Exposure>,
}

pub fn teacher(ws: &Space) -> Result<()> {
    let win = Windows::load(ws)?;
    let [a, b] = *win.windows.first().context("inventory.json lists no window")?;
    let tr = Trajectory::load(&ws.at("poses/ego.npz"))?;
    ground(ws, &tr, a, b)?;

    let [front, ..] = schedule(ws, [a, b])?;
    let held: Vec<usize> = front.iter().filter(|e| e.hold).map(|e| e.key.n).collect();
    let mut keys: Vec<Exposure> = front.into_iter().filter(|e| e.depth).collect();
    keys.sort_by(|a, b| a.key.t.total_cmp(&b.key.t));
    ensure!(keys.len() >= 2, "window {a}-{b} s: fewer than two independent front depth exposures");
    let (begin, end) = interval(&win.moving, [a, b], &keys)?;

    let scene = ws.at("scene/road-stitched-v2");
    let drive = Drive::load(&scene)?;
    let mut odo = vec![0.];
    for i in 1..drive.t.len() {
        odo.push(odo[i - 1] + (drive.x[i] - drive.x[i - 1]).hypot(drive.y[i] - drive.y[i - 1]));
    }
    let rig = Rig::load(&ws.at("calib/rig.json"))?;
    let cam = &rig["front"];
    ensure!(cam.model == Model::Fisheye, "calib/rig.json: the front camera must use the fisheye model");
    let shots: Vec<_> = Frames::load(ws, "front")?
        .0
        .iter()
        .filter(|f| f.t >= (a - 16.).max(0.) && f.t <= b + 1.)
        .map(|f| (f.t, f.n, tr.world_cam(cam, f.t, None), interp(f.t, &drive.t, &odo)))
        .collect();
    let usable: Vec<usize> = (0..shots.len())
        .filter(|&i| shots[i].0 >= keys[0].key.t && !held.contains(&shots[i].1) && ws.at(removal(shots[i].1)).is_file())
        .collect();
    let grid = |i: usize| V2::new(((i % SW) as f64 + 0.5) * cam.width as f64 / SW as f64, ((i / SW) as f64 + 0.5) * cam.height as f64 / SH as f64);
    let front = Front {
        ws,
        cam,
        tr: &tr,
        photo: Photometry::load(ws, "stitched-ground-v2")?,
        lattice: Lattice::new(cam),
        model: RangeModel::load(ws)?[0],
        // Outside the lens: a ray without length keeps its cell out of every triangle.
        rays: (0..SW * SH).map(|i| cam.unproject(grid(i)).unwrap_or(V3::zeros())).collect(),
        shots,
        usable,
        keys,
    };

    let chase = track(&scene, begin, end, 30., OW, OH)?;
    ensure!((chase.vfov - 50.).abs() < 1e-9, "the chase camera's field of view does not match the teacher's");
    let stations = front.stations(&chase.frames, &drive.t, &odo, begin, end)?;
    for d in ["rgb", "weight", "sky", "depth"] {
        fs::create_dir_all(ws.at(format!("work/run/teacher/{d}")))?;
    }
    // Two decoded photographs per station: bound how many are in memory.
    let mut rows = vec![];
    for (i, group) in stations.chunks(2 * rayon::current_num_threads()).enumerate() {
        let first = i * 2 * rayon::current_num_threads();
        let done = group.par_iter().enumerate().map(|(j, s)| front.station(first + j, s)).collect::<Result<Vec<_>>>()?;
        rows.extend(done.into_iter().flatten());
    }
    eprintln!("teacher: {} views at {} stations, {begin}-{end} s", rows.len(), stations.len());
    ensure!(rows.iter().any(|e| e.station % 10 != 0 && e.weighted_fraction > 0.), "window {a}-{b} s: no usable training teacher observations");
    write_json(&ws.at("work/run/teacher/manifest.json"), &rows)
}

fn removal(n: usize) -> String {
    format!("maps/movers-v1/remove/front/{n:06}.png")
}

/// Ground tiles within 85 m of the window's route: `work/run/ground-selection.json`.
fn ground(ws: &Space, tr: &Trajectory, a: f64, b: f64) -> Result<()> {
    let p = ws.at("scene/road-stitched-v2/map.json");
    let map: serde_json::Value = read_json(&p)?;
    let n = (((b - a) * 4.).ceil() as usize).max(2);
    let route: Vec<V3> = (0..n).map(|i| tr.world_ego(a + (b - a) * i as f64 / (n - 1) as f64).p).collect();
    let mut tiles = vec![];
    for tile in map["tiles"].as_array().with_context(|| format!("{}: no tiles", p.display()))? {
        let bb: [f64; 6] = serde_json::from_value(tile["bbox"].clone()).with_context(|| format!("{}: bbox", p.display()))?;
        let gap = |v: f64, k: usize| (bb[k] - v).max(v - bb[k + 3]).max(0.);
        if route.iter().any(|r| gap(r.x, 0).hypot(gap(r.y, 1)) < 85.) {
            tiles.push(tile);
        }
    }
    write_json(&ws.at("work/run/ground-selection.json"), &serde_json::json!({ "tiles": tiles }))
}

/// Whole seconds of the longest moving stretch of the window with depth behind it.
fn interval(moving: &[[f64; 2]], [a, b]: [f64; 2], keys: &[Exposure]) -> Result<(f64, f64)> {
    let mut best = [0., 0.];
    for &[x, y] in moving.iter().filter(|m| m[0] < b && m[1] > a) {
        if y.min(b) - x.max(a) > best[1] - best[0] {
            best = [x.max(a), y.min(b)];
        }
    }
    let first = keys.iter().filter(|e| best[0] <= e.key.t_key && e.key.t_key <= best[1]).map(|e| e.key.t).fold(f64::INFINITY, f64::min);
    let (begin, end) = (best[0].max(first + 0.65).ceil(), best[1].floor());
    ensure!(end > begin, "window {a}-{b} s: too short for the chase camera");
    Ok((begin, end))
}

impl Front<'_> {
    /// One camera per metre of travel.
    fn stations(&self, frames: &[Frame], t: &[f64], odo: &[f64], begin: f64, end: f64) -> Result<Vec<Station>> {
        let source = self.sources(frames, t, odo)?;
        let clock: Vec<f64> = frames.iter().map(|f| f.t).collect();
        let poses: Vec<Pose> = frames.iter().map(|f| f.world_cam()).collect();
        let (s0, s1) = (interp(begin, t, odo), interp(end, t, odo));
        let n = (s1 - s0).ceil().max(0.) as usize;
        Ok((0..=n)
            .map(|i| {
                let t = if i == 0 { begin } else if i == n { end } else { interp(s0 + i as f64, odo, t) };
                let k = clock.partition_point(|v| *v <= t).clamp(1, clock.len() - 1) - 1;
                let f = ((t - clock[k]) / (clock[k + 1] - clock[k])).clamp(0., 1.);
                let (p, q) = (&poses[k], &poses[k + 1]);
                let pose = Pose::new(p.r * exp(log(&(p.r.transpose() * q.r)) * f), p.p + (q.p - p.p) * f);
                Station { t, source: interp(t, &clock, &source), pose }
            })
            .collect())
    }

    /// Route position of the photographs taken closest to the chase camera's own position, never going backwards.
    fn sources(&self, frames: &[Frame], t: &[f64], odo: &[f64]) -> Result<Vec<f64>> {
        let raw = frames
            .iter()
            .map(|f| {
                let here = interp(f.t, t, odo);
                let mut best = (f64::INFINITY, 0.);
                for w in self.shots.windows(2) {
                    let ((t0, _, p, s0), (_, _, q, s1)) = (&w[0], &w[1]);
                    if *s0 < here - 52. || *s0 > here + 1. || *t0 > f.t {
                        continue;
                    }
                    let (d, v) = ((q.p - p.p).xy(), V2::new(f.pos[0], f.pos[1]) - p.p.xy());
                    let k = (v.dot(&d) / d.norm_squared().max(1e-8)).clamp(0., 1.);
                    let cost = (d * k - v).norm() + 0.04 * (s0 - here + 16.).abs() + 0.001 * (t0 - f.t).abs();
                    if cost < best.0 {
                        best = (cost, s0 * (1. - k) + s1 * k);
                    }
                }
                ensure!(best.0.is_finite(), "no front photograph before {} s", f.t);
                Ok(best.1)
            })
            .collect::<Result<Vec<f64>>>()?;
        // Gaussian of two frames, clamped ends.
        let kernel: Vec<f64> = (-8..=8).map(|i| (-(i * i) as f64 / 8.).exp()).collect();
        let total: f64 = kernel.iter().sum();
        let mut last = f64::NEG_INFINITY;
        Ok((0..raw.len() as i64)
            .map(|i| {
                let v = kernel.iter().zip(-8..).map(|(w, d)| w * raw[(i + d).clamp(0, raw.len() as i64 - 1) as usize]).sum::<f64>() / total;
                last = v.max(last);
                last
            })
            .collect())
    }

    /// Photographs for a station, best first, the share of the second, and the keyframe after the first.
    fn select(&self, s: &Station) -> Result<(usize, usize, f64, usize)> {
        let ids: Vec<usize> = self.usable.iter().copied().filter(|&i| (s.t - 16. ..=s.t).contains(&self.shots[i].0)).collect();
        if ids.len() < 2 {
            bail!("no front photographs with a removal mask in the 16 s before {:.2} s", s.t);
        }
        let arc = |k: usize| self.shots[ids[k]].3;
        let at = s.source.clamp(arc(0), arc(ids.len() - 1));
        let k = ids.partition_point(|&i| self.shots[i].3 <= at).clamp(1, ids.len() - 1);
        let mix = ((at - arc(k - 1)) / (arc(k) - arc(k - 1)).max(1e-7)).clamp(0., 1.);
        let (base, other, mix) = if mix <= 0.5 { (ids[k - 1], ids[k], mix) } else { (ids[k], ids[k - 1], 1. - mix) };
        let u = self.keys.partition_point(|e| e.key.t < self.shots[base].0).clamp(1, self.keys.len() - 1);
        Ok((base, other, mix, u))
    }

    fn photo(&self, i: usize) -> Result<Photo> {
        let (t, n, pose, _) = self.shots[i];
        let p = frame_path(self.ws, "front", n);
        let im = img::read_rgb(&p)?;
        ensure!((im.w, im.h) == (self.cam.width, self.cam.height), "{}: size differs from the calibration", p.display());
        let movers = img::read_gray(&self.ws.at(removal(n)))?.map(|v| (v > 0) as u8 as f32);
        Ok(Photo { im: self.photo.apply(0, n, &im), movers: dilate(&resize_area(&movers, SW, SH), &Element::rect(3, 3)), rows: Rows::new(self.cam, self.tr, t), pose })
    }

    fn key(&self, e: &Exposure) -> Result<Key> {
        let n = e.key.n;
        let p = self.ws.at(format!("depth/front/{n:06}.npy"));
        let (range, weight) = self.model.range(0, &self.lattice, &read_npy(&p)?.f32()?)?;
        let small = |v: Vec<f32>| resize_linear(&ImgF::from_vec(LW, LH, 1, v), SW, SH).data;
        let (range, weight) = (small(range), small(weight));
        let label = |p: String| -> Result<Vec<f32>> {
            let p = self.ws.at(p);
            let m = img::read_ids(&p)?;
            ensure!((m.w, m.h) == (LW, LH), "{}: not {LW}x{LH}", p.display());
            Ok(small(m.data.iter().map(|v| (*v > 0) as u8 as f32).collect()))
        };
        let sky = label(format!("masks/sky/front/{n:06}.png"))?;
        let moving = label(format!("work/run/static-masks/dyn/front/{n:06}.png"))?;
        let road = label(format!("masks/road/front/{n:06}.png"))?;
        let near = ImgF::from_vec(SW, SH, 1, range.iter().map(|r| 1. / r.max(1.)).collect());
        let three = Element::rect(3, 3);
        let (hi, lo) = (dilate(&near, &three), erode(&near, &three));
        let rows = Rows::new(self.cam, self.tr, e.key.t);
        let centre = rows.0[SH / 2].p;
        let ok = |i: usize| weight[i] > 0.05 && sky[i] < 0.25 && moving[i] < 0.04 && range[i] > 2. && range[i] < 205. && hi.data[i] - lo.data[i] < 0.018;
        let point = |i: usize| {
            let q = &rows.0[i / SW];
            let v = q.p - centre + q.r * self.rays[i] * range[i] as f64;
            [v.x as f32, v.y as f32, v.z as f32]
        };
        Ok(Key {
            points: (0..SW * SH).map(point).collect(),
            valid: (0..SW * SH).map(ok).collect(),
            labels: ImgF::from_vec(SW, SH, 4, (0..SW * SH).flat_map(|i| [sky[i], moving[i], road[i], weight[i]]).collect()),
            rows,
        })
    }

    fn station(&self, j: usize, s: &Station) -> Result<Vec<Entry>> {
        let (base, other, blend, u) = self.select(s)?;
        let photos = [self.photo(base)?, self.photo(other)?];
        let keys = [self.key(&self.keys[u - 1])?, self.key(&self.keys[u])?];
        let [t0, t1] = [u - 1, u].map(|k| self.keys[k].key.t);
        let shot = Shot {
            cam: self.cam,
            base: &photos[0],
            other: &photos[1],
            blend: blend as f32,
            keys: [&keys[0], &keys[1]],
            between: ((self.shots[base].0 - t0) / (t1 - t0).max(1e-6)).clamp(0., 1.) as f32,
        };
        let mut out = vec![];
        for kind in &KINDS[..if j.is_multiple_of(5) { KINDS.len() } else { 1 }] {
            let mut pose = s.pose;
            let right = V3::new(pose.r[(0, 0)], pose.r[(1, 0)], 0.).normalize();
            let turn = |deg: f64| Rotation3::from(UnitQuaternion::from_axis_angle(&V3::z_axis(), deg.to_radians())).into_inner();
            match *kind {
                "left2" => pose.p -= right * 2.,
                "right2" => pose.p += right * 2.,
                "up1.5" => pose.p.z += 1.5,
                "down1.5" => pose.p.z -= 1.5,
                "yawLeft8" => pose.r = turn(8.) * pose.r,
                "yawRight8" => pose.r = turn(-8.) * pose.r,
                _ => {}
            }
            let v = View::new(pose, self.tr, s.t).render(&shot);
            let share = |n: usize| n as f64 / (OW * OH) as f64;
            let confident = share(v.weight.data.iter().filter(|w| **w >= 128).count());
            let weighted = share(v.weight.data.iter().filter(|w| **w > 0).count());
            if weighted == 0. || (*kind != "chase" && confident < MIN_OFFSET) {
                continue;
            }
            let id = format!("{j:04}-{kind}");
            let path = |d: &str| format!("work/run/teacher/{d}/{id}.png");
            // The manifest, written last, says which files are complete.
            let save = |d: &str, data: Vec<u8>| fs::write(self.ws.at(path(d)), data).with_context(|| path(d));
            save("rgb", img::encode_png(&v.rgb)?)?;
            save("weight", img::encode_png(&v.weight)?)?;
            save("sky", img::encode_png(&v.sky)?)?;
            img::write_png16(&self.ws.at(path("depth")), &v.depth)?;
            out.push(Entry {
                station: j,
                kind,
                t: s.t,
                k: [focal(), focal(), (OW / 2) as f64, (OH / 2) as f64],
                world_cam: pose.rows(),
                width: OW,
                height: OH,
                base_frame: self.shots[base].1,
                neighbor_frame: self.shots[other].1,
                base_distance_m: (pose.p - photos[0].pose.p).norm(),
                confident_fraction: confident,
                weighted_fraction: weighted,
                sky_fraction: share(v.sky.data.iter().filter(|w| **w > 0).count()),
                depth_unit_m: 0.01,
                rgb: path("rgb"),
                weight: path("weight"),
                sky: path("sky"),
                depth: path("depth"),
                id,
            });
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ds_core::drive::Keyframe;

    #[test]
    fn chase_interval_is_the_longest_moving_stretch_with_depth() {
        let key = |t: f64| Exposure { key: Keyframe { n: 0, t, t_key: t, odo: 0., speed: 9., kind: "distance".into() }, hold: false, depth: true };
        let keys = [key(3.), key(10.4), key(11.)];
        assert_eq!(interval(&[[0., 4.], [10., 30.]], [2., 24.5], &keys).unwrap(), (12., 24.));
        assert!(interval(&[[0., 4.]], [2., 24.], &keys[1..]).is_err());
        assert!(interval(&[], [2., 24.], &keys).is_err());
    }
}
