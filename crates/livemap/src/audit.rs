//! Drive-local check of the depth network against triangulated static landmarks and the road surface
//! (port of pipeline/livemap/audit.py and `prepare_audit` in pipeline/run/full.py).
use anyhow::{bail, ensure, Context, Result};
use ds_core::{
    cv::{dilate, erode, resize_area, Element},
    drive::{Keyframe, Keyframes, Space, Windows},
    exposure::{Lattice, LH, LW},
    geom::*,
    img::{self, Gray, Img, ImgF},
    npz::{read_npy, Npz},
    util::*,
    CAMS,
};
use nalgebra::{Matrix2, SymmetricEigen, Vector2};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, HashSet},
    fs,
};

/// Range bands judged separately, metres. The last one is granted to the front camera only.
const BANDS: [[f64; 2]; 5] = [[2., 8.], [8., 15.], [15., 25.], [25., 40.], [40., 70.]];

/// One observation of a triangulated landmark.
struct Seen {
    cam: usize,
    t: f64,
    id: usize,
    xyz: V3,
    weight: f64,
    /// Track kept out of the pose fit.
    test: bool,
}

/// A landmark compared with the depth map of a keyframe.
struct Point {
    t: f64,
    z: f64,
    range: f64,
    angle: f64,
    weight: f64,
    test: bool,
    id: usize,
}

/// A road pixel: range from depth and from the road plane, height error, slope of the ray.
struct Road {
    t: f64,
    z: f64,
    range: f64,
    height: f64,
    slope: f64,
}

/// Relative error statistics; the values are absent without samples.
#[derive(Serialize)]
struct Stats {
    n: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    median: Option<f64>,
    #[serde(skip)]
    scatter: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    p90abs: Option<f64>,
}

impl Stats {
    fn new(v: Vec<f64>) -> Self {
        let some = |x: f64| (!v.is_empty()).then_some(x);
        let m = median(&v);
        Self { n: v.len(), median: some(m), scatter: 1.4826 * median_abs(&v, m), p90abs: some(percentile(&v.iter().map(|x| x.abs()).collect::<Vec<_>>(), 90.)) }
    }
    /// At least `n` samples, 90 % of them within `p90` and centred within `med`.
    fn within(&self, n: usize, p90: f64, med: f64) -> bool {
        self.n >= n && self.p90abs.is_some_and(|v| v <= p90) && self.median.is_some_and(|v| v.abs() < med)
    }
}

fn median_abs(v: &[f64], centre: f64) -> f64 {
    median(&v.iter().map(|x| (x - centre).abs()).collect::<Vec<_>>())
}

/// Entry of `maps/object-v3/stitched/audit.json`: true range = r / (a + b r) for r = depth / cos(angle).
#[derive(Serialize)]
struct Lens {
    a: f64,
    b: f64,
    bands_admitted: Vec<[f64; 2]>,
    /// Degrees off axis up to which depth is trusted.
    max_angle: f64,
    rim_start: f64,
    rim: Stats,
}

impl Lens {
    fn correct(&self, z: f64) -> f64 {
        z / (self.a + self.b * z)
    }
}

#[derive(Deserialize)]
struct DepthRecord {
    window: Vec<usize>,
}

/// Judge every camera's depth, write the correction and `work/run/static-masks/dyn`: pixels that must not seed
/// static geometry (moving, or depth outside the audited ranges and angles).
pub fn audit(ws: &Space) -> Result<()> {
    let keys = Keyframes::load(ws)?.frames;
    let rig = Rig::load(&ws.at("calib/rig.json"))?;
    let tr = Trajectory::load(&ws.at("poses/ego.npz"))?;
    let seen = landmarks(ws, &rig, &tr, Windows::load(ws)?.window)?;
    let mut doc = BTreeMap::new();
    let mut rejected = vec![];
    for (ci, &c) in CAMS.iter().enumerate() {
        let rows = keys.get(c).with_context(|| format!("depth/keyframes.json has no camera {c}"))?;
        let lat = Lattice::new(&rig[c]);
        let index: BTreeMap<String, DepthRecord> = read_json(&ws.at(format!("depth/{c}/index.json")))?;
        let held: HashSet<usize> = rows.iter().skip(7).step_by(8).map(|e| e.n).collect();
        let train = |e: &&Keyframe| !held.contains(&e.n) && index.get(&e.n.to_string()).is_some_and(|r| !r.window.iter().any(|n| held.contains(n)));
        let train: Vec<&Keyframe> = rows.iter().filter(train).collect();
        let mine: Vec<&Seen> = seen.iter().filter(|s| s.cam == ci).collect();
        let found = train.par_iter().map(|e| collect(ws, &rig[c], &tr, &lat, e, &mine)).collect::<Result<Vec<_>>>()?;
        let (mut points, mut road) = (vec![], vec![]);
        for (p, r) in found {
            points.extend(p);
            road.extend(r);
        }
        let lens = judge(c, &lat, &points, &road);
        eprintln!("audit {c}: {} landmarks, {} road samples, a {:.4} b {:.5}, bands {:?}, up to {:.1} deg", points.len(), road.len(), lens.a, lens.b, lens.bands_admitted, lens.max_angle);
        if lens.bands_admitted.is_empty() {
            rejected.push(c);
        }
        fs::create_dir_all(ws.at(format!("work/run/static-masks/dyn/{c}")))?;
        let outer: Vec<bool> = lat.ray.iter().map(|r| r[2].clamp(-1., 1.).acos().to_degrees() as f64 > lens.max_angle).collect();
        rows.par_iter().try_for_each(|e| static_mask(ws, c, &lat, &lens, &outer, &packet_bands(&lens, e.t, &points, &road), e.n))?;
        doc.insert(c, lens);
    }
    write_json_pretty(&ws.at("maps/object-v3/stitched/audit.json"), &doc)?;
    // A lens without admitted range only adds colour, never standing geometry.
    if rejected.contains(&"front") || rejected.len() > 2 {
        bail!("the depth of {} disagrees with this drive's landmarks and road, or has too little evidence", rejected.join(", "));
    }
    Ok(())
}

/// Landmarks of the pose solve in the final road-aligned frame, and tracks the solve never saw, triangulated here.
fn landmarks(ws: &Space, rig: &Rig, tr: &Trajectory, [lo, hi]: [f64; 2]) -> Result<Vec<Seen>> {
    let clock: Vec<[f64; 6]> = Npz::open(&ws.at("work/poses/schedule.npz"))?.f64("tc")?.as_chunks().0.to_vec();
    let before = Trajectory::load(&ws.at("poses/ego_v1.npz"))?;
    let mut out = vec![];
    let mut first_id = 0;
    for (test, file, [num, cam]) in [(false, "offline-fit", ["n", "cam"]), (true, "hold", ["num", "c"])] {
        let z = Npz::open(&ws.at(format!("work/poses/{file}.npz")))?;
        let (num, k, cam) = (z.i64(num)?, z.i64("k")?, z.i64(cam)?);
        let uv = z.f64("uv")?;
        let pts = if test { vec![] } else { z.f64("pts")? };
        let mut start = 0;
        let spans: Vec<(usize, usize)> = num.iter().map(|&n| (start, { start += n as usize; start })).collect();
        ensure!(start == k.len() && start == cam.len() && 2 * start == uv.len() && k.iter().all(|&k| (k as usize) < clock.len()), "work/poses/{file}.npz: inconsistent arrays");
        let time = |i: usize| clock[k[i] as usize][cam[i] as usize];
        out.par_extend(spans.par_iter().enumerate().flat_map_iter(|(id, &(a, b))| {
            let near = (a..b).any(|i| time(i) > lo - 7.5 && time(i) < hi + 8.5);
            let rays: Vec<(V3, V3, V3)> = if near { a..b } else { a..a }
                .map(|i| {
                    let c = &rig[CAMS[cam[i] as usize]];
                    let px = V2::new(uv[2 * i], uv[2 * i + 1]);
                    let q = tr.world_cam(c, time(i), Some(px.y));
                    // The solve ran before the road stage moved the poses: carry its point over through the camera.
                    let p = if test { V3::zeros() } else { q.apply(before.world_cam(c, time(i), Some(px.y)).apply_inv(V3::from_column_slice(&pts[3 * id..3 * id + 3]))) };
                    (q.p, q.r * c.unproject(px).unwrap_or(V3::repeat(f64::NAN)), p)
                })
                .collect();
            let (mut m, mut rhs) = (M3::zeros(), V3::zeros());
            for (o, d, _) in &rays {
                let u = M3::identity() - d * d.transpose();
                m += u;
                rhs += u * o;
            }
            let own = (m + M3::identity() * 1e-8).lu().solve(&rhs).unwrap_or(V3::repeat(f64::NAN));
            // NaN rays (outside the lens) poison the whole track, which then fails the tests below.
            let spread = if m.iter().all(|v| v.is_finite()) { (SymmetricEigen::new(m).eigenvalues.min() / rays.len() as f64).max(0.).sqrt() } else { 0. };
            rays.into_iter()
                .enumerate()
                .filter_map(|(j, (o, d, p))| {
                    let i = a + j;
                    let t = time(i);
                    let xyz = if test { own } else { p };
                    let v = xyz - o;
                    let dist = v.norm();
                    let err = v.cross(&d).norm() / dist.max(0.1);
                    let ok = err < 0.0025 && spread > 0.016 && dist > 1.5 && dist < 80. && v.dot(&d) > 0. && t > lo && t < hi;
                    ok.then(|| Seen { cam: cam[i] as usize, t, id: id + first_id, xyz, weight: (spread * 70. / (dist / 12.).max(0.5)).min(4.), test })
                })
                .collect::<Vec<_>>()
        }));
        first_id += num.len();
    }
    Ok(out)
}

fn read_mask(ws: &Space, kind: &str, c: &str, n: usize) -> Result<Img<u16>> {
    let p = ws.at(format!("masks/{kind}/{c}/{n:06}.png"));
    let m = img::read_ids(&p)?;
    ensure!((m.w, m.h) == (LW, LH), "{}: not {LW}x{LH}", p.display());
    Ok(m)
}

fn read_depth(ws: &Space, c: &str, n: usize) -> Result<Vec<f32>> {
    let p = ws.at(format!("depth/{c}/{n:06}.npy"));
    let z = read_npy(&p)?.f32()?;
    ensure!(z.len() == LW * LH, "{}: not {LW}x{LH}", p.display());
    Ok(z)
}

fn collect(ws: &Space, cam: &Camera, tr: &Trajectory, lat: &Lattice, e: &Keyframe, seen: &[&Seen]) -> Result<(Vec<Point>, Vec<Road>)> {
    let c = cam.name.as_str();
    let [sky, dynamic, road] = ["sky", "dyn", "road"].map(|k| read_mask(ws, k, c, e.n));
    let (sky, dynamic, road) = (sky?, dynamic?, road?);
    let z = read_depth(ws, c, e.n)?;
    let edge = 88f64.to_radians().cos() as f32;

    // Depth is sampled away from sky, instances and range steps.
    let dist = ImgF::from_vec(LW, LH, 1, z.iter().zip(&lat.ray).map(|(z, r)| z / r[2].max(0.01)).collect());
    let grow = Element::rect(5, 5);
    let bad = dilate(&Gray::from_vec(LW, LH, 1, sky.data.iter().zip(&dynamic.data).map(|(a, b)| (*a != 0 || *b != 0) as u8).collect()), &grow);
    let three = Element::rect(3, 3);
    let (lo, hi) = (erode(&dist, &three), dilate(&dist, &three));
    let step = (0..LW * LH).map(|i| (hi.data[i] - lo.data[i] > 0.04 * dist.data[i].max(0.1)) as u8).collect();
    let step = dilate(&Gray::from_vec(LW, LH, 1, step), &grow);
    let safe = |i: usize| lat.seen[i] && lat.ray[i][2] > edge && z[i] > 0. && bad.data[i] == 0 && step.data[i] == 0;

    // Every row is exposed at its own time.
    let rows: Vec<(Pose, V3, f64)> = (0..LH)
        .map(|y| {
            let t = cam.row_time(e.t, (y as f64 + 0.5) * cam.height as f64 / LH as f64);
            let (n, h) = tr.ground_plane(t);
            (tr.world_ego(t) * cam.ego_cam, cam.ego_cam.r.tr_mul(&n), h + n.dot(&cam.ego_cam.p))
        })
        .collect();

    let mut ground = vec![];
    for y in (5..LH).step_by(16) {
        let (_, n, h) = &rows[y];
        for i in (7..LW).step_by(16).map(|x| y * LW + x).filter(|&i| road.data[i] != 0 && safe(i)) {
            let slope = n.dot(&V3::from(lat.ray[i].map(|v| v as f64)));
            let (range, z) = (-h / slope.min(-1e-4), dist.data[i] as f64);
            if slope < -0.012 && range > 2. && range < 70. {
                ground.push(Road { t: e.t, z, range, height: z * slope + h, slope });
            }
        }
    }
    let every = (ground.len() / 320).max(1);
    let ground = ground.into_iter().step_by(every).collect();

    let mut near = BTreeMap::new();
    for s in seen.iter().filter(|s| (s.t - e.t).abs() < 0.18) {
        near.entry(s.id).or_insert(*s);
    }
    let points = near
        .into_values()
        .filter_map(|s| {
            // The row that sees the point decides the pose that projects it.
            let (mut j, mut hit) = (LH / 2, None);
            for _ in 0..3 {
                let v = rows[j].0.apply_inv(s.xyz);
                let uv = cam.project_raw(v)?;
                hit = Some((v, uv));
                j = (uv.y * LH as f64 / cam.height as f64).clamp(0., LH as f64 - 1.) as usize;
            }
            let (v, uv) = hit?;
            let x = (uv.x * LW as f64 / cam.width as f64).clamp(0., LW as f64 - 1.) as usize;
            let (i, range) = (j * LW + x, v.norm());
            let ok = cam.mask_at(uv) && v.z > 0. && safe(i) && (2. ..70.).contains(&range);
            ok.then(|| Point { t: e.t, z: dist.data[i] as f64, range, angle: (v.z / range).clamp(-1., 1.).acos().to_degrees(), weight: s.weight, test: s.test, id: s.id })
        })
        .collect();
    Ok((points, ground))
}

/// Robust fit of depth / range = a + b depth on landmarks and close road, held near (1, 0).
fn fit(points: &[Point], road: &[Road]) -> [f64; 2] {
    let mut data: Vec<[f64; 3]> = points.iter().filter(|p| !p.test && p.id % 5 != 0 && p.range < 40.).map(|p| [p.z, p.z / p.range, p.weight]).collect();
    for frame in road.chunk_by(|a, b| a.t == b.t) {
        for [lo, hi] in [[3., 5.], [5., 7.], [7., 10.]] {
            let u: Vec<&Road> = frame.iter().filter(|r| r.z < 10. && r.range >= lo && r.range < hi).collect();
            if u.len() > 3 {
                let med = |f: fn(&Road) -> f64| median(&u.iter().map(|r| f(r)).collect::<Vec<_>>());
                data.push([med(|r| r.z), med(|r| r.z / r.range), 3.]);
            }
        }
    }
    let mut q = Vector2::new(1., 0.);
    for _ in 0..8 {
        let (mut m, mut v, mut sum) = (Matrix2::zeros(), Vector2::zeros(), 0.);
        for [x, y, w] in &data {
            let row = Vector2::new(1., *x);
            let w = w / ((row.dot(&q) - y).abs() / 0.06).max(1.);
            m += row * row.transpose() * w;
            v += row * (w * y);
            sum += w;
        }
        m[(0, 0)] += 20.;
        m[(1, 1)] += (sum * 12.).max(5000.);
        v[0] += 20.;
        q = m.lu().solve(&v).unwrap_or(q);
        q = Vector2::new(q.x.clamp(0.83, 1.2), q.y.clamp(-0.003, 0.003));
    }
    q.into()
}

fn judge(c: &str, lat: &Lattice, points: &[Point], road: &[Road]) -> Lens {
    let mut lens = Lens { a: 1., b: 0., bands_admitted: vec![], max_angle: 0., rim_start: 0., rim: Stats::new(vec![]) };
    let angles: Vec<f64> = (0..LW * LH)
        .filter(|&i| lat.seen[i] && lat.ray[i][2] > 88f64.to_radians().cos() as f32)
        .map(|i| lat.ray[i][2].clamp(-1., 1.).acos().to_degrees() as f64)
        .collect();
    lens.rim_start = if c == "back" { 65. } else { percentile(&angles, 85.) };
    let widest = angles.iter().fold(0f64, |a, b| a.max(*b)) + 0.01;
    lens.max_angle = if c == "back" { widest.min(78.) } else { widest };
    // The original stops the pipeline on such a lens; here it counts as one whose depth was refused.
    if points.len() <= 10 || road.len() <= 10 {
        return lens;
    }

    // Use the correction only if it helps on landmarks the fit did not see.
    let [a, b] = fit(points, road);
    let check: Vec<&Point> = points.iter().filter(|p| !p.test && p.id % 5 == 0).collect();
    let miss = |a: f64, b: f64| median(&check.iter().filter(|p| p.range < 40.).map(|p| (p.z / (a + b * p.z) / p.range - 1.).abs()).collect::<Vec<_>>());
    if check.iter().filter(|p| p.range < 40.).count() >= 25 && miss(a, b) < 0.985 * miss(1., 0.) {
        (lens.a, lens.b) = (a, b);
    }

    let test: Vec<&Point> = points.iter().filter(|p| p.test && p.id % 3 != 0).collect();
    let frac = |v: &[&Point], [lo, hi]: [f64; 2]| Stats::new(v.iter().filter(|p| p.range >= lo && p.range < hi).map(|p| lens.correct(p.z) / p.range - 1.).collect());
    let mut bands = vec![];
    for band in &BANDS[..4] {
        let own = frac(&test, *band);
        let z = if own.n >= 15 { own } else { frac(&check, *band) };
        let g = Stats::new(road.iter().filter(|r| r.range >= band[0] && r.range < band[1]).map(|r| r.height + (lens.correct(r.z) - r.z) * r.slope).collect());
        // Without landmarks the road alone can admit the closest bands.
        let level = z.n < 12 && band[1] <= 15. && g.n >= 25 && g.median.is_some_and(|m| m.abs() < 0.22) && g.scatter < 0.24;
        if z.within(12, 0.32, 0.12) || level {
            bands.push(*band);
        }
    }
    if c == "front" {
        let (own, fit) = (frac(&test, BANDS[4]), frac(&check, BANDS[4]));
        if own.within(30, 0.32, 0.12) && fit.n >= 15 && fit.p90abs.is_some_and(|v| v < 0.32) {
            bands.push(BANDS[4]);
        }
    }

    let rim: Vec<&Point> = test.into_iter().filter(|p| p.angle >= lens.rim_start).collect();
    let err = |p: &&Point| lens.correct(p.z) / p.range - 1.;
    let admitted = |p: &&&Point| bands.iter().any(|b| (b[0]..b[1]).contains(&lens.correct(p.z)));
    let trusted = Stats::new(rim.iter().filter(admitted).map(err).collect()).within(15, 0.32, 0.13);
    let stats = Stats::new(rim.iter().map(err).collect());
    if !trusted {
        lens.max_angle = lens.max_angle.min(lens.rim_start);
    }
    (lens.rim, lens.bands_admitted) = (stats, bands);
    lens
}

/// Bands usable at one keyframe: a lens-wide fit cannot repair a single inconsistent depth window.
fn packet_bands(lens: &Lens, t: f64, points: &[Point], road: &[Road]) -> Vec<[f64; 2]> {
    let near: Vec<&Point> = points.iter().filter(|p| !p.test && (p.t - t).abs() < 0.68).collect();
    let floor: Vec<&Road> = road.iter().filter(|r| (r.t - t).abs() < 1.2).collect();
    let share = |v: &[f64], f: fn(f64) -> bool| v.iter().filter(|x| f(**x)).count() as f64 >= 0.66 * v.len() as f64;
    let good = |&[lo, hi]: &[f64; 2]| {
        // The closest sighting of every track.
        let mut own = BTreeMap::new();
        for p in near.iter().filter(|p| (lo * 0.82..hi * 1.25).contains(&lens.correct(p.z))) {
            let e = own.entry(p.id).or_insert(*p);
            if (p.t - t).abs() < (e.t - t).abs() {
                *e = p;
            }
        }
        let err = |p: &&Point| lens.correct(p.z) / p.range - 1.;
        let all: Vec<f64> = own.values().map(err).collect();
        let now: Vec<f64> = own.values().filter(|p| (p.t - t).abs() < 0.5).map(err).collect();
        let biased = all.len() >= 4 && (median(&all).abs() > 0.17 || median_abs(&all, 0.) > 0.24);
        let gross = now.len() >= 2 && (share(&now, |v| v > 0.33) || share(&now, |v| v < -0.30));
        let tilted = hi <= 15. && floor.len() > 10 && {
            let v: Vec<f64> = floor.iter().filter(|r| r.range >= lo && r.range < hi).map(|r| (lens.correct(r.z) / r.range - 1.).abs()).collect();
            v.len() >= 12 && median(&v) > 0.22
        };
        !(biased || gross || tilted)
    };
    lens.bands_admitted.iter().copied().filter(good).collect()
}

/// `outer`: pixels beyond the audited angles.
fn static_mask(ws: &Space, c: &str, lat: &Lattice, lens: &Lens, outer: &[bool], bands: &[[f64; 2]], n: usize) -> Result<()> {
    let moving = read_mask(ws, "dyn", c, n)?;
    let (road, sky) = (read_mask(ws, "road", c, n)?, read_mask(ws, "sky", c, n)?);
    let remove = resize_area(&img::read_gray(&ws.at(format!("maps/movers-v1/remove/{c}/{n:06}.png")))?, LW, LH);
    let z = read_depth(ws, c, n)?;
    let refused = lens.bands_admitted.is_empty();
    let out = (0..LW * LH)
        .map(|i| {
            let known = || {
                let r = z[i] as f64 / lat.ray[i][2].max(0.04) as f64;
                let r = r / (lens.a + lens.b * r).max(0.55);
                !outer[i] && bands.iter().any(|b| r >= b[0] && r < b[1])
            };
            // Sky and road keep their labels: they support the teacher without depth.
            (refused || moving.data[i] > 0 || remove.data[i] > 0 || (road.data[i] == 0 && sky.data[i] == 0 && !known())) as u8
        })
        .collect();
    // Thousands of small files: complete once the stage has ended, so no forced write per file.
    let p = ws.at(format!("work/run/static-masks/dyn/{c}/{n:06}.png"));
    fs::write(&p, img::encode_png(&Gray::from_vec(LW, LH, 1, out))?).with_context(|| format!("write {}", p.display()))
}
