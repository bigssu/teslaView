//! Colour the class bodies from the photographs, in the object's own frame.
//!
//! Each cell keeps its best photograph and a record of when it was seen. A dense skin of native pixels
//! lies on top. Parts never seen go to a second, predicted model.
use crate::{merge::{name, Object, Objects}, shape::{samples, Material, Samples}, *};
use anyhow::Context as _;
use ds_core::{cv::Element, img::{Gray, ImgF}, kd::KdTree, photo::{factor, Photometry}, ply::{self, Splat, C0}};
use std::{collections::HashMap, fs};

/// End of a record that has not ended.
const OPEN: f64 = 1e9;
const TICK: f64 = 1. / 36.;

/// Write `work/run/objects.json` and the models in `work/run/objects`.
pub fn bake(ws: &Space) -> Result<()> {
    let rig = Rig::load(&ws.at("calib/rig.json"))?;
    let cams = CAMS.map(|c| &rig[c]);
    let tracks: Tracks = read_json(&ws.at(STATE))?;
    let ph = Photometry::load(ws, "live-ground-v2")?;
    let dir = ws.at("work/run/objects");
    if dir.exists() {
        fs::remove_dir_all(&dir).with_context(|| format!("clear {}", dir.display()))?;
    }
    fs::create_dir_all(&dir)?;
    let found: Vec<Option<(Object, &Actor)>> = tracks.actors.par_iter().map(|a| Ok(object(ws, a, &cams, &ph)?.map(|o| (o, a)))).collect::<Result<_>>()?;
    let mut found: Vec<(Object, &Actor)> = found.into_iter().flatten().collect();
    retire(&mut found, &cams);
    let objects: Vec<Object> = found.into_iter().map(|f| f.0).collect();
    println!("movers: {} objects", objects.len());
    write_json(&ws.at("work/run/objects.json"), &Objects { objects })
}

/// Colour one track. None if it was never verified, or has no usable photograph before it ends.
fn object(ws: &Space, a: &Actor, cams: &[&Camera; 6], ph: &Photometry) -> Result<Option<Object>> {
    let Some(path) = &a.path else { return Ok(None) };
    let cls = path.epochs[path.epochs.len() - 1].1;
    let (first, end) = (path.track.t[0], path.track.t[path.track.t.len() - 1]);
    let Some(verified) = motion::category(&a.scores, cls) else { return Ok(None) };
    let Some(moved) = [a.flow_release, path.geometry_release].into_iter().flatten().min_by(f64::total_cmp).filter(|t| *t < end) else { return Ok(None) };
    // One surface per class; a class that changed before the first pose never showed.
    let e = &path.epochs;
    let whole = e.len() == 1 || path.scan.first().is_none_or(|s| e[e.len() - 1].0 <= s.t);
    let mut surfaces: Vec<Surface> = if whole {
        vec![Surface::new(cls, f64::NEG_INFINITY, OPEN)]
    } else {
        (0..e.len()).map(|k| Surface::new(e[k].1, e[k].0, e.get(k + 1).map_or(OPEN, |n| n.0))).filter(|s| path.scan.iter().any(|p| s.covers(p.t))).collect()
    };
    let mut skin = Skin::new(end - first);
    for r in &a.rows {
        let wanted: Vec<_> = surfaces.iter_mut().filter_map(|s| s.pose(r, &path.scan).map(|p| (s, p))).collect();
        let over = skin.pose(r, &path.scan, end);
        if wanted.is_empty() && over.is_none() {
            continue;
        }
        let pic = Picture::load(ws, r, ph)?;
        let cam = cams[r.cam];
        wanted.into_iter().for_each(|(s, p)| s.add(r, p, cam, &pic));
        if let Some(p) = over {
            skin.add(r, p, path, cam, &pic);
        }
    }
    let Some(shown) = surfaces.iter().filter_map(|s| s.first).next() else { return Ok(None) };
    let start = first.max(shown).max(moved).max(verified);
    if end <= start {
        return Ok(None);
    }
    let file = |suffix: &str| format!("objects/{}{suffix}.ply", a.id);
    let model = |predicted: bool| surfaces.iter().flat_map(|s| s.splats(predicted)).collect::<Vec<_>>();
    let mut seen = model(false);
    seen.extend(skin.patches.iter().flatten());
    ply::write(&ws.at("work/run").join(file("")), &seen)?;
    ply::write(&ws.at("work/run").join(file(".pred")), &model(true))?;
    let mut track = path.track.clone();
    for v in [&mut track.t, &mut track.x, &mut track.y, &mut track.z, &mut track.yaw] {
        v.iter_mut().for_each(|v| *v = (*v * 1e6).round_ties_even() / 1e6);
    }
    Ok(Some(Object {
        id: a.id.to_string(),
        name: name(cls, &seen),
        class: cls,
        size: cls.size(),
        t_first: start,
        t_last: end,
        file: file(""),
        predicted_file: Some(file(".pred")),
        track,
    }))
}

/// Native photograph and mask of one observation.
struct Picture<'a> {
    rgb: Rgb,
    mask: Gray,
    /// Exposure correction by position (fraction of the image), if one was known in time.
    gain: Vec<([f64; 3], &'a ds_core::photo::Shade, f64)>,
}

impl<'a> Picture<'a> {
    fn load(ws: &Space, r: &Obs, ph: &'a Photometry) -> Result<Self> {
        let mask = ids(ws, r.cam, r.n)?.map(|v| (v == r.id) as u8);
        // Knots in order; the last one that is ready applies.
        let gain = (0..ph.ns.len()).take_while(|k| ph.ns[*k][r.cam] <= r.n).map(|k| (ph.gain[k][r.cam], &ph.shade[ph.epoch[k]][r.cam], ph.ready[k])).collect();
        Ok(Self { rgb: photo(ws, r.cam, r.n)?, mask, gain })
    }

    /// Bilinear colours at grid positions in the exposure of the background, 0..255.
    fn colours(&self, xy: &[V2], t: f64) -> Vec<[f64; 3]> {
        let g = self.gain.iter().rev().find(|g| g.2 <= t);
        let (w, h) = (self.rgb.w, self.rgb.h);
        xy.iter()
            .map(|p| {
                let u = [p.x / GRID.0 as f64, p.y / GRID.1 as f64];
                let (x, y) = ((u[0] * w as f64 - 0.5).clamp(0., w as f64 - 1.001), (u[1] * h as f64 - 0.5).clamp(0., h as f64 - 1.001));
                let (i, j) = (x as usize, y as usize);
                let (fx, fy) = (x - i as f64, y - j as f64);
                let (a, b, c, d) = (self.rgb.px(i, j), self.rgb.px(i + 1, j), self.rgb.px(i, j + 1), self.rgb.px(i + 1, j + 1));
                let f = g.map_or([1.; 3], |g| factor(g.0, g.1, u));
                std::array::from_fn(|k| {
                    let v = (1. - fy) * ((1. - fx) * a[k] as f64 + fx * b[k] as f64) + fy * ((1. - fx) * c[k] as f64 + fx * d[k] as f64);
                    (v * f[k]).clamp(0., 255.)
                })
            })
            .collect()
    }
}

/// Body samples in one exposure: grid position, in view, cosine of incidence, depth.
struct View {
    uv: Vec<V2>,
    ok: Vec<bool>,
    face: Vec<f64>,
    z: Vec<f64>,
}

/// First released pose at or after an observation, at most `wait` seconds later.
fn displayed(scan: &[Scan], t: f64, wait: f64) -> Option<Scan> {
    scan.get(scan.partition_point(|s| s.t < t)).filter(|s| s.t - t <= wait).copied()
}

/// Object pose at time `t` for a target moving with constant velocity.
fn placed(s: &Scan, t: f64, back: f64) -> V3 {
    let dt = (t - s.t).clamp(-back, 0.);
    V3::new(s.p.x + s.v.x * dt, s.p.y + s.v.y * dt, s.p.z)
}

/// Project body samples through the rolling shutter; the pose is known `back` seconds into the past.
fn view(cam: &Camera, r: &Obs, s: &Scan, back: f64, b: &Samples) -> View {
    let t = cam.row_time(r.t, cam.height as f64 / 2.);
    let rot = rot_z(heading(s.v));
    let at = placed(s, t, back);
    let rel = (at - placed(s, t - 0.04, back)) / 0.04 - r.vel;
    let mut v = View { uv: vec![], ok: vec![], face: vec![], z: vec![] };
    for (p, n) in b.p.iter().zip(&b.n) {
        let d = rot * p + at - r.o;
        let row = project(cam, r.r.tr_mul(&d)).0.y * native(cam).y;
        let l = r.r.tr_mul(&(d + (rel - r.omega.cross(&d)) * (cam.row_time(r.t, row) - t)));
        let (uv, ok) = project(cam, l);
        v.uv.push(uv);
        v.ok.push(ok);
        v.face.push(-(rot * n).dot(&d) / d.norm().max(1e-6));
        v.z.push(l.z);
    }
    v
}

fn pixel(p: V2, scale: f64, w: usize, h: usize) -> (usize, usize) {
    (((p.x * scale) as usize).min(w - 1), ((p.y * scale) as usize).min(h - 1))
}

/// Nearest depth in each 3x3 neighbourhood of a point raster.
fn depth_buffer(w: usize, h: usize, pts: impl Iterator<Item = ((usize, usize), f64)>) -> ImgF {
    let mut z = ImgF::from_vec(w, h, 1, vec![1e5; w * h]);
    for ((x, y), d) in pts {
        let v = &mut z.px_mut(x, y)[0];
        *v = v.min(d as f32);
    }
    cv::erode(&z, &Element::rect(3, 3))
}

/// One splat to be: cell, colour and its times (birth, death, then the ends and starts of its sightings).
struct Record {
    cell: u32,
    rgb: [f32; 3],
    t: [f64; 7],
}

const NONE: u32 = u32::MAX;

/// Coarse and fine cells of one class body and what the photographs said about them.
struct Surface {
    cls: Class,
    /// Poses are used within [start, end).
    start: f64,
    end: f64,
    pitch: f64,
    /// Coarse cells first, then fine ones.
    cells: Samples,
    coarse: usize,
    /// Coarse cell of each fine cell, and the coarse cell on the other side.
    parent: Vec<usize>,
    mirror: Vec<usize>,
    glass: Vec<bool>,
    measured: Vec<Record>,
    predicted: Vec<Record>,
    /// Newest record of each cell, measured and (coarse only) predicted.
    latest: Vec<u32>,
    soft: Vec<u32>,
    best: Vec<f64>,
    sym: Vec<f64>,
    prior: Vec<[f64; 3]>,
    previous: Vec<([f64; 3], f64)>,
    last: [f64; 6],
    /// First photograph used.
    first: Option<f64>,
}

impl Surface {
    fn new(cls: Class, start: f64, end: f64) -> Self {
        let pitch = 0.76 * 0.86 * match cls {
            Class::Bus | Class::Truck => 0.092,
            Class::Person | Class::Rider => 0.032,
            _ => 0.053,
        };
        let mut cells = samples(cls, pitch * 2.4);
        let coarse = cells.p.len();
        let fine = samples(cls, pitch);
        let parent = fine
            .p
            .iter()
            .zip(&fine.patch)
            .map(|(p, k)| {
                let (a, b) = (cells.patch.partition_point(|v| v < k), cells.patch.partition_point(|v| v <= k));
                (a..b).min_by(|i, j| (cells.p[*i] - p).norm_squared().total_cmp(&(cells.p[*j] - p).norm_squared())).unwrap()
            })
            .collect();
        let tree = KdTree::<3>::new(cells.p.iter().map(|p| (*p).into()).collect());
        let mirror = cells.p.iter().map(|p| tree.nearest(&[p.x, -p.y, p.z]).1).collect();
        cells.p.extend(fine.p);
        cells.n.extend(fine.n);
        cells.s.extend(fine.s);
        cells.q.extend(fine.q);
        cells.mat.extend(fine.mat);
        let n = cells.p.len();
        let glass = (0..n).map(|i| glass(cls, cells.p[i], cells.n[i], cells.mat[i])).collect();
        Self {
            cls, start, end, pitch, cells, coarse, parent, mirror, glass, measured: vec![], predicted: vec![], latest: vec![NONE; n], soft: vec![],
            best: vec![0.; n], sym: vec![0.; coarse], prior: vec![], previous: vec![([-1.; 3], -1e5); n], last: [-1000.; 6], first: None,
        }
    }

    fn covers(&self, t: f64) -> bool {
        t >= self.start && t < self.end
    }

    /// Pose for a row this surface can use.
    fn pose(&mut self, r: &Obs, scan: &[Scan]) -> Option<Scan> {
        if !(self.start - 0.5..self.end).contains(&r.release) || r.t - self.last[r.cam] < 0.095 {
            return None;
        }
        // Only poses while the class was valid count.
        let a = scan.partition_point(|s| s.t < self.start);
        let b = scan.partition_point(|s| s.t < self.end);
        let s = displayed(&scan[a..b.max(a)], r.release, 0.5)?;
        self.last[r.cam] = r.t;
        Some(s)
    }

    fn add(&mut self, r: &Obs, s: Scan, cam: &Camera, pic: &Picture) {
        let (n, nc, t) = (self.cells.p.len(), self.coarse, s.t);
        let v = view(cam, r, &s, 0.9, &self.cells);
        let mask = cv::erode(&pic.mask, &Element::rect(3, 3));
        let (e, b) = (clip_box(bounds(v.uv.iter().copied())), r.bb);
        // Align the photographed trim and wheels with the body, but never stretch a mask that a
        // pole or the image border cut to the whole vehicle.
        let mut fit = [(0., 1f64, 0.); 2];
        for k in 0..2 {
            let (wh, bw) = (e[k + 2] - e[k], (b[k + 2] - b[k]).max(1.));
            let (ce, cb) = ((e[k] + e[k + 2]) * 0.5, (b[k] + b[k + 2]) * 0.5);
            if wh < 5. || (cb - ce).abs() > (wh * 0.46).max(12.) {
                return;
            }
            let k2 = bw / wh;
            let tight = k2 > 0.79 && k2 < 1.25 && b[k] > 2. && b[k + 2] < [721., 466.][k];
            fit[k] = if tight { (ce, k2, cb) } else { (ce, 1., ce) };
        }
        let mut xy: Vec<V2> = v.uv.iter().map(|p| V2::from_fn(|k, _| (p[k] - fit[k].0) * fit[k].1 + fit[k].2)).collect();
        register(&mut xy, |i| v.ok[i] && v.face[i] > 0.14, &mask);
        let at: Vec<_> = xy.iter().map(|p| pixel(*p, 1., GRID.0, GRID.1)).collect();
        let valid: Vec<bool> = (0..n).map(|i| v.ok[i] && v.face[i] > 0.15).collect();
        let near = depth_buffer(GRID.0, GRID.1, (0..n).filter(|i| valid[*i]).map(|i| (at[i], v.z[i])));
        let visible: Vec<bool> = (0..n).map(|i| valid[i] && mask.at(at[i].0, at[i].1) > 0 && v.z[i] < near.at(at[i].0, at[i].1) as f64 + (v.z[i] * 0.011).max(0.13)).collect();
        if !visible.contains(&true) {
            return;
        }
        let mut col = pic.colours(&xy, t);
        // Best photograph of a cell: native pixel density, frontal incidence, locally sharp.
        let sharp = sharpness(&pic.rgb);
        let quality: Vec<f64> = (0..n)
            .map(|i| v.face[i].max(0.015).powf(1.15) * cam.params[0] / v.z[i].max(2.) * (0.68f64 + sharp.at(at[i].0, at[i].1) as f64 / 32.).clamp(0.72, 1.23))
            .collect();
        if self.first.is_none() {
            self.first = Some(t);
            self.inpaint(&col, &visible, t);
        }
        let mut used = visible.clone();
        for i in 0..n {
            if self.glass[i] && visible[i] {
                // What is seen through glass changes with the view: it is paint only if two exposures agree.
                let (c, at) = self.previous[i];
                let same = (0..3).map(|k| (col[i][k] - c[k]).abs()).fold(0., f64::max) < 28.;
                used[i] = t - at > 0.06 && t - at < 0.85 && same && v.face[i] > 0.30;
                if used[i] {
                    let k = 0.62 + 0.38 * (col[i].iter().copied().fold(0., f64::max) / 255.).powi(2);
                    col[i] = col[i].map(|c| c * k);
                }
            }
            if visible[i] {
                self.previous[i] = (col[i], t);
            }
            used[i] &= i < nc || quality[i] * self.pitch > 1.05;
        }
        for i in (0..n).filter(|i| used[*i]) {
            let old = self.latest[i];
            if old == NONE || quality[i] > self.best[i] * 1.005 {
                end_soon(&mut self.measured, old, t);
                self.latest[i] = self.measured.len() as u32;
                self.measured.push(Record { cell: i as u32, rgb: col[i].map(|c| c as f32), t: [t, OPEN, t + TICK, OPEN, OPEN, OPEN, OPEN] });
                self.best[i] = quality[i];
            } else if !sighted(&mut self.measured[old as usize].t, t) {
                // A fourth separate sighting starts a new record.
                let old = &mut self.measured[old as usize];
                old.t[1] = t;
                let next = Record { t: [t, OPEN, t + TICK, OPEN, OPEN, OPEN, OPEN], ..*old };
                self.latest[i] = self.measured.len() as u32;
                self.measured.push(next);
            }
        }
        // A coarse cell ends once fine ones cover it.
        let (mut all, mut seen) = (vec![0; nc], vec![0; nc]);
        for (p, l) in self.parent.iter().zip(&self.latest[nc..]) {
            all[*p] += 1;
            seen[*p] += (*l != NONE) as usize;
        }
        for i in 0..nc {
            let covered = all[i] > 0 && seen[i] as f64 >= all[i] as f64 * 0.88;
            if covered {
                end_soon(&mut self.measured, self.latest[i], t);
            }
            if covered || self.latest[i] != NONE {
                end_soon(&mut self.predicted, self.soft[i], t);
                continue;
            }
            // Never seen: borrow the colour of the other side.
            let m = self.mirror[i];
            if used[m] && quality[m] > 1.55 * self.sym[i] && self.cells.p[i].y.abs() > self.cls.size()[1] * 0.26 {
                end_soon(&mut self.predicted, self.soft[i], t);
                self.soft[i] = self.predicted.len() as u32;
                let rgb = std::array::from_fn(|k| (0.95 * col[m][k] + 0.05 * self.prior[i][k]) as f32);
                self.predicted.push(Record { cell: i as u32, rgb, t: [t, OPEN, t, OPEN, OPEN, OPEN, OPEN] });
                self.sym[i] = quality[m];
            }
        }
    }

    /// Colours of everything not seen yet, from the paint in the first photograph.
    fn inpaint(&mut self, col: &[[f64; 3]], visible: &[bool], t: f64) {
        let c = &self.cells;
        let mid = |f: &dyn Fn(usize) -> bool| {
            let v: Vec<_> = (0..col.len()).filter(|i| visible[*i] && f(*i)).map(|i| col[i]).collect();
            (!v.is_empty()).then(|| median_of(v.into_iter()))
        };
        let body = |i: usize| c.mat[i] == Material::Body;
        let paint = mid(&body).or_else(|| mid(&|_| true)).unwrap();
        let top = 0.77 * self.cls.size()[2];
        let roof = mid(&|i| body(i) && c.p[i].z > top).unwrap_or(paint);
        self.prior = (0..self.coarse).map(|i| material(self.cls, c.p[i], c.n[i], c.mat[i], self.glass[i], paint, roof)).collect();
        self.soft = (0..self.coarse as u32).collect();
        self.predicted = self.prior.iter().enumerate().map(|(i, c)| Record { cell: i as u32, rgb: c.map(|v| v as f32), t: [t, OPEN, t, OPEN, OPEN, OPEN, OPEN] }).collect();
    }

    fn splats(&self, predicted: bool) -> impl Iterator<Item = Splat> + '_ {
        let (v, opacity) = if predicted { (&self.predicted, 1.8) } else { (&self.measured, 2.9) };
        v.iter().filter_map(move |r| {
            let (i, mut t) = (r.cell as usize, r.t);
            t[1] = t[1].min(self.end);
            (t[1] > t[0]).then(|| splat(self.cells.p[i], self.cells.n[i], r.rgb.map(f64::from), opacity, self.cells.s[i], self.cells.q[i], t))
        })
    }
}

fn splat(p: V3, n: V3, rgb: [f64; 3], opacity: f64, s: [f64; 3], q: [f64; 4], t: [f64; 7]) -> Splat {
    let c = rgb.map(|v| (v / 255. - 0.5) / C0);
    let s = s.map(f64::ln);
    let v = [p.as_slice(), n.as_slice(), &c, &[opacity], &s, &q, &t].concat();
    std::array::from_fn(|i| v[i] as f32)
}

/// Fade out record `i`.
fn end_soon(v: &mut [Record], i: u32, t: f64) {
    if let Some(r) = v.get_mut(i as usize) {
        r.t[1] = r.t[1].min(t + 0.25);
    }
}

/// Note a sighting at `t` in (birth, death, end 0, start 1, end 1, start 2, end 2). False if there is no room.
fn sighted(r: &mut [f64; 7], t: f64) -> bool {
    if t >= r[1] {
        return true;
    }
    for (start, end) in [(5, 6), (3, 4), (0, 2)] {
        if r[start] < OPEN && t - r[end] < 1e-8 {
            r[end] = r[end].max(t + TICK);
            return true;
        }
    }
    let Some(k) = [3, 5].into_iter().find(|k| r[*k] >= OPEN) else { return false };
    (r[k], r[k + 1]) = (t, t + TICK);
    true
}

/// Mean absolute Laplacian around each grid pixel.
fn sharpness(m: &Rgb) -> ImgF {
    let g = cv::resize_area(&cv::to_gray(m), GRID.0, GRID.1);
    let mut l = ImgF::new(g.w, g.h, 1);
    let (w, h) = (g.w as isize, g.h as isize);
    for y in 0..h {
        for x in 0..w {
            let at = |x: isize, y: isize| g.at(cv::reflect(x, g.w), cv::reflect(y, g.h)) as f32;
            l.px_mut(x as usize, y as usize)[0] = (at(x - 1, y) + at(x + 1, y) + at(x, y - 1) + at(x, y + 1) - 4. * at(x, y)).abs();
        }
    }
    cv::box_blur(&l, 9)
}

/// Shift the body vertically, column by column, to the upper and lower contour of the mask.
/// Columns split by poles are ignored; no horizontal stretching across an occlusion.
fn register(xy: &mut [V2], visible: impl Fn(usize) -> bool, mask: &Gray) {
    let (w, h) = GRID;
    let col = |p: &V2| (p.x as usize).min(w - 1);
    let (mut lo, mut hi) = (vec![999.; w], vec![-999.; w]);
    for (i, p) in xy.iter().enumerate() {
        if visible(i) && p.y >= 0. && p.y < h as f64 {
            let x = col(p);
            (lo[x], hi[x]) = (p.y.min(lo[x]), p.y.max(hi[x]));
        }
    }
    // Correction at the top and the bottom of each usable column.
    let off: Vec<Option<[f64; 2]>> = (0..w)
        .map(|x| {
            let top = (0..h).find(|y| mask.at(x, *y) > 0)? as f64;
            let bottom = (0..h).rfind(|y| mask.at(x, *y) > 0)? as f64;
            let (mh, ph) = (bottom - top, hi[x] - lo[x]);
            let near = (ph * 0.13).max(2.);
            (ph > 8. && mh > ph * 0.82 && mh < ph * 1.19 && (top - lo[x]).abs() < near && (bottom - hi[x]).abs() < near).then_some([top - lo[x], bottom - hi[x]])
        })
        .collect();
    if off.iter().flatten().count() < 5 {
        return;
    }
    let smooth: Vec<([f64; 2], f64)> = (0..w)
        .map(|x| {
            let v: Vec<_> = off[x.saturating_sub(3)..(x + 4).min(w)].iter().flatten().collect();
            ([0, 1].map(|k| v.iter().map(|o| o[k]).sum::<f64>() / v.len().max(1) as f64), v.len() as f64)
        })
        .collect();
    for p in xy {
        let x = col(p);
        let ([a, b], n) = smooth[x];
        let f = ((p.y - lo[x]) / (hi[x] - lo[x]).max(1.)).clamp(0., 1.);
        p.y += (a * (1. - f) + b * f) * (n / 4.).min(1.);
    }
}

fn wheel(m: Material) -> bool {
    matches!(m, Material::Tyre | Material::Rim | Material::Hub)
}

fn glass(cls: Class, p: V3, n: V3, m: Material) -> bool {
    let s = cls.size();
    let (x, y, z) = (p.x / s[0], (p.y / s[1]).abs(), p.z / s[2]);
    match cls {
        Class::Car => m == Material::Window && x > -0.36 && x < 0.22 && z > 0.57 || n.x.abs() > 0.24 && z > 0.68 && x.abs() < 0.42 && !wheel(m),
        Class::Bus | Class::Truck => y > 0.32 && !wheel(m) && z > 0.57 && z < 0.86 && ((x + 0.49) * 10.).rem_euclid(1.) > 0.06 || x > 0.473 && z > 0.53 && z < 0.83,
        _ => false,
    }
}

/// Likely colour of a part.
fn material(cls: Class, p: V3, n: V3, m: Material, glass: bool, paint: [f64; 3], roof: [f64; 3]) -> [f64; 3] {
    let s = cls.size();
    let (x, y, z) = (p.x / s[0], p.y / s[1], p.z / s[2]);
    let vehicle = cls.group() == 0;
    let c = match m {
        Material::Tyre => [28., 30., 31.],
        Material::Hub => [73., 77., 82.],
        Material::Rim => {
            let a = ((z - 0.205) * s[2]).atan2((x - if x < 0. { -0.315 } else { 0.31 }) * s[0]);
            if (a * 7.).cos() > 0.2 { [160., 166., 168.] } else { [75., 80., 82.] }
        }
        Material::Head if !vehicle => [114., 92., 79.],
        _ if vehicle && x > 0.495 && y.abs() < 0.25 && z > 0.22 && z < 0.34 => [41., 44., 45.],
        _ if vehicle && x.abs() > 0.46 && y.abs() > 0.26 && z > 0.31 && z < 0.405 => {
            if x > 0. { [204., 211., 205.] } else { [135., 28., 32.] }
        }
        _ if glass => {
            let tone = ((z - 0.57) * 1.6).clamp(0., 1.);
            let shine = 8. * (0.5 + 0.5 * (x * 9. + y * 4.).cos());
            [22. + 26. * tone + shine, 33. + 30. * tone + shine, 40. + 33. * tone + shine]
        }
        _ if vehicle && n.z > 0.74 && z > 0.81 => std::array::from_fn(|k| (0.65 * roof[k] + 0.35 * paint[k]).clamp(0., 255.) * (1. + 0.035 * (y * 11.).cos())),
        _ => paint,
    };
    c.map(|v| v.clamp(0., 255.))
}

/// Dense native pixels lifted onto the visible surface: never a billboard, always registered to the body.
struct Skin {
    // shortcut: all patches of an object stay in memory (up to 0.7 MB per photograph); write them out one
    // by one if 500 photographs per camera are too few for a car followed for minutes.
    patches: Vec<Vec<Splat>>,
    /// Seconds between two photographs of one camera.
    spacing: f64,
    /// Newest patch by camera, direction and class.
    active: HashMap<(usize, usize, Class), usize>,
    last: [f64; 6],
    bodies: HashMap<Class, Samples>,
}

impl Skin {
    /// For an object followed for so many seconds.
    fn new(seconds: f64) -> Self {
        Self { patches: vec![], spacing: (seconds / 500.).max(0.12), active: HashMap::new(), last: [-1e3; 6], bodies: HashMap::new() }
    }

    fn pose(&self, r: &Obs, scan: &[Scan], end: f64) -> Option<Scan> {
        let small = (r.bb[2] - r.bb[0]).min(r.bb[3] - r.bb[1]) < 9.;
        if small || r.release > end || r.release - self.last[r.cam] < self.spacing { None } else { displayed(scan, r.release, 0.35) }
    }

    fn add(&mut self, r: &Obs, s: Scan, path: &Path, cam: &Camera, pic: &Picture) {
        let t = s.t;
        let cls = path.class_at(t).unwrap_or(path.epochs[path.epochs.len() - 1].1);
        let b = self.bodies.entry(cls).or_insert_with(|| samples(cls, if cls == Class::Bus { 0.065 } else { 0.041 }));
        let v = view(cam, r, &s, 0.6, b);
        let mut ii: Vec<usize> = (0..b.p.len()).filter(|i| v.ok[*i] && v.face[*i] > 0.18 && v.z[*i] > 1.).collect();
        if ii.len() < 40 {
            return;
        }
        let (e, bb) = (bounds(ii.iter().map(|i| v.uv[*i])), r.bb);
        let mut ratio = V2::zeros();
        let mut least = f64::INFINITY;
        for k in 0..2 {
            let wh = e[k + 2] - e[k];
            ratio[k] = (bb[k + 2] - bb[k]) / wh.max(1.);
            least = least.min(wh);
            if ratio[k] < 0.66 || ratio[k] > 1.5 || ((e[k] + e[k + 2] - bb[k] - bb[k + 2]) * 0.5).abs() > (0.47 * wh).max(8.) {
                return;
            }
        }
        let (e0, b0) = (V2::new(e[0], e[1]), V2::new(bb[0], bb[1]));
        // Order by depth before interpolating, so that far wheels stay out of the near flank.
        let place = |i: usize| (v.uv[i] - e0).component_mul(&ratio) + b0;
        let at = |i: usize| pixel(place(i).map(|c| (c * 1.5).round_ties_even()), 1., 1086, 704);
        let near = depth_buffer(1086, 704, ii.iter().map(|i| (at(*i), v.z[*i])));
        ii.retain(|i| { let (x, y) = at(*i); v.z[*i] < near.at(x, y) as f64 + 0.18 });
        if ii.len() < 30 {
            return;
        }
        let lim = [723, 468, 724, 469];
        let [l, top, right, bottom]: [usize; 4] = std::array::from_fn(|k| {
            let c = (bb[k].round_ties_even().max(0.) as usize).min(lim[k]);
            if k < 2 { c.saturating_sub(2) } else { (c + 2).min(lim[k]) }
        });
        if right <= l || bottom <= top {
            return;
        }
        // Native pixels inside the mask, thinned to about 7300.
        let k = (cam.width / GRID.0).max(1);
        let m = pic.mask.crop(l, top, right - l, bottom - top);
        let m = cv::erode(&cv::resize_linear(&m, m.w * k, m.h * k), &Element::rect(3, 3));
        let area = m.data.iter().filter(|v| **v > 0).count();
        let step = ((area as f64 / 7300.).sqrt().ceil() as usize).max(1);
        let grid = |v: usize| (v as f64 + 0.5) / k as f64;
        let src: Vec<V2> = (0..m.h).step_by(step).flat_map(|y| (0..m.w).step_by(step).map(move |x| (x, y))).filter(|(x, y)| m.at(*x, *y) > 0).map(|(x, y)| V2::new(l as f64 + grid(x), top as f64 + grid(y))).collect();
        if src.len() < 48 {
            return;
        }
        let tree = KdTree::<2>::new(ii.iter().map(|i| place(*i).into()).collect());
        let reach = (0.035 * least).max(1.9);
        let hits: Vec<(V2, Vec<(f64, usize)>)> = src.into_iter().map(|p| (p, tree.knn(&p.into(), 4, f64::INFINITY))).filter(|(_, n)| n[0].0 < reach).collect();
        if hits.len() < 48 {
            return;
        }
        let rgb = pic.colours(&hits.iter().map(|h| h.0).collect::<Vec<_>>(), t);
        // Camera in the frame of the object.
        let rot = rot_z(heading(s.v));
        let pose = placed(&s, cam.row_time(r.t, cam.height as f64 * 0.5), 0.6);
        let eye = rot.tr_mul(&(r.o - pose));
        let until = path.epochs.iter().map(|e| e.0).find(|e| *e > t).unwrap_or(OPEN);
        let mut normals = vec![];
        let patch: Vec<Splat> = hits
            .iter()
            .zip(rgb)
            .map(|((p, near), rgb)| {
                // Interpolate only across the same visible face.
                let i0 = ii[near[0].1];
                let (mut x, mut n, mut sum) = (V3::zeros(), V3::zeros(), 0.);
                for (d, j) in near {
                    let j = ii[*j];
                    if b.n[j].dot(&b.n[i0]) > 0.45 && (v.z[j] - v.z[i0]).abs() < 0.26 {
                        let w = 1. / d.max(0.08).powi(2);
                        x += b.p[j] * w;
                        n += b.n[j] * w;
                        sum += w;
                    }
                }
                x /= sum;
                n /= n.norm().max(1e-6);
                // Meet the pixel's ray with the tangent plane; interpolated centres alone collapse into stripes.
                let q = ((p - b0).component_div(&ratio) + e0).component_mul(&native(cam));
                if let Some(d) = cam.unproject(q).map(|d| rot.tr_mul(&(r.r * d))) {
                    let den = d.dot(&n);
                    let hit = eye + d * ((x - eye).dot(&n) / if den.abs() > 0.12 { den } else { -0.12 });
                    if (hit - x).norm() < 0.14 {
                        x = hit;
                    }
                }
                x += n * 0.038;
                normals.push([n.x, n.y]);
                let px = (v.z[i0] / cam.params[0] * step as f64).clamp(0.009, 0.14);
                splat(x, n, rgb, 4.15, [px * 0.88 / v.face[i0].max(0.42), px * 0.86, px * 0.25], b.q[i0], [t, until, t + TICK, OPEN, OPEN, OPEN, OPEN])
            })
            .collect();
        let [nx, ny] = median_of(normals.into_iter());
        let sector = ((ny.atan2(nx) + std::f64::consts::PI) * 4. / std::f64::consts::PI) as usize % 8;
        if let Some(old) = self.active.insert((r.cam, sector, cls), self.patches.len()) {
            for q in &mut self.patches[old] {
                q[18] = q[18].min(q[17].next_up().max((t + 0.035) as f32));
            }
        }
        self.patches.push(patch);
        self.last[r.cam] = t;
    }
}

/// End a coasting duplicate once two cameras showed it on top of a better observed object.
/// The decision uses only the past; the fade starts when it is made.
fn retire(v: &mut [(Object, &Actor)], cams: &[&Camera; 6]) {
    let first = v.iter().map(|o| o.0.t_first).fold(f64::INFINITY, f64::min);
    let last = v.iter().map(|o| o.0.t_last).fold(f64::NEG_INFINITY, f64::max);
    let mut dropped = vec![false; v.len()];
    // Exposure pairs that showed both in the same place: (time, frames).
    let mut proof: HashMap<(usize, usize), Vec<(f64, (usize, usize))>> = HashMap::new();
    for tick in (first * 12.) as i64..=(last * 12.) as i64 {
        let now = tick as f64 / 12.;
        let seen: Vec<_> = (0..v.len())
            .filter(|i| !dropped[*i] && v[*i].0.t_first <= now && now <= v[*i].0.t_last)
            .filter_map(|i| {
                let (rows, tr) = (&v[i].1.rows, &v[i].1.path.as_ref()?.track);
                Some((i, &rows[rows.partition_point(|r| r.release <= now).checked_sub(1)?], tr, tr.motion(now, 0.14), tr.pose(now).1))
            })
            .collect();
        for (a, &(i, r, ti, mi, yi)) in seen.iter().enumerate() {
            for &(j, q, tj, mj, yj) in &seen[a + 1..] {
                let cls = v[i].0.class;
                let (gap, dv) = ((mi.p - mj.p).norm(), (mi.v - mj.v).norm());
                if dropped[i] || dropped[j] || cls != v[j].0.class || gap > 3.9 || dv > 7. {
                    continue;
                }
                let (ai, aj) = (now - r.release, now - q.release);
                let ts = proof.entry((i, j)).or_default();
                ts.retain(|p| now - p.0 < 1.2);
                if r.cam == q.cam {
                    continue;
                }
                let frames = (r.n, q.n);
                if ai.max(aj) < 0.105 && gap < 1.8 && dv < 5.5 && tint(&r.color, &q.color, 0.36) < 15. && wrap(yi - yj).abs() < 0.42 && ts.last().is_none_or(|l| l.1 != frames) {
                    let fits = [r, q].iter().all(|o| {
                        [ti, tj].iter().all(|tr| {
                            let (p, yaw) = tr.pose(o.rt);
                            iou(body_box(o, p.xy(), yaw, cls, cams[o.cam]), o.bb) > 0.46
                        })
                    });
                    if fits {
                        ts.push((now, frames));
                    }
                }
                if ts.len() < 3 || ts[ts.len() - 1].0 - ts[0].0 < 0.15 || ai.max(aj) < 0.105 || ai.min(aj) > 0.09 || (ai - aj).abs() < 0.085 {
                    continue;
                }
                let loser = if ai > aj { i } else { j };
                dropped[loser] = true;
                v[loser].0.t_last = v[loser].0.t_last.min(now + 0.45);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sightings_fill_three_runs() {
        let mut r = [0., OPEN, TICK, OPEN, OPEN, OPEN, OPEN];
        assert!(sighted(&mut r, TICK) && r[2] == 2. * TICK);
        assert!(sighted(&mut r, 1.) && r[3] == 1. && r[4] == 1. + TICK);
        assert!(sighted(&mut r, 2.) && r[5] == 2.);
        assert!(!sighted(&mut r, 3.));
        r[1] = 2.5;
        assert!(sighted(&mut r, 3.));
    }

    /// The photograph's contour lies two pixels lower than the projected body.
    #[test]
    fn registers_to_the_mask() {
        let mut mask = Gray::new(GRID.0, GRID.1, 1);
        (100..=130).for_each(|y| (50..90).for_each(|x| mask.px_mut(x, y)[0] = 1));
        let mut xy: Vec<V2> = (50..90).flat_map(|x| (0..=30).map(move |y| V2::new(x as f64 + 0.5, 98. + y as f64))).collect();
        register(&mut xy, |_| true, &mask);
        assert!((xy[31 * 20].y - 100.).abs() < 1e-9 && (xy[31 * 20 + 30].y - 130.).abs() < 1e-9);
    }

    #[test]
    fn surface_cells_have_parents_and_mirrors() {
        let s = Surface::new(Class::Car, f64::NEG_INFINITY, OPEN);
        assert!(s.parent.iter().enumerate().all(|(i, p)| (s.cells.p[s.coarse + i] - s.cells.p[*p]).norm() < 0.12));
        assert!(s.mirror.iter().enumerate().all(|(i, m)| (s.cells.p[i].y + s.cells.p[*m].y).abs() < 0.1));
        assert!(s.glass.iter().any(|g| *g) && s.cells.mat.iter().zip(&s.glass).all(|(m, g)| !(*g && wheel(*m))));
    }

    /// Two tracks side by side; one of them is not seen any more after 1.5 s, the other until the end.
    #[test]
    fn retires_the_coasting_double_only() {
        let c = crate::associate::tests::cam();
        let run = |apart: f64, lost: usize| {
            let actors = [0, 1].map(|k| {
                let at = |t: f64| V2::new(25. + 10. * t, k as f64 * apart);
                let rows = (0..if k == lost { 18 } else { 36 }).map(|i| i as f64 / 12.).map(|t| crate::fit::tests::sight(t, k, at(t), 0., 0.)).collect();
                let mut track = Track::default();
                (0..=108).map(|i| i as f64 / 36.).for_each(|t| track.push(t, V3::new(at(t).x, at(t).y, 0.), 0., 0));
                Actor { id: 1, rows, confirm: None, votes: vec![], scores: vec![], flow_release: None, path: Some(Path { track, scan: vec![], epochs: vec![], geometry_release: None }) }
            });
            let object = |a| (Object { id: String::new(), name: None, class: Class::Car, size: Class::Car.size(), t_first: 0., t_last: 3., file: String::new(), predicted_file: None, track: Track::default() }, a);
            let mut v = actors.iter().map(object).collect::<Vec<_>>();
            retire(&mut v, &[&c; 6]);
            [v[lost].0.t_last, v[1 - lost].0.t_last]
        };
        for lost in [0, 1] {
            let [a, b] = run(0.4, lost);
            assert!(a > 1.9 && a < 2.2 && b == 3., "{a} {b}");
            assert_eq!(run(3.5, lost), [3., 3.]); // the next lane
        }
    }

    #[test]
    fn long_tracks_use_photographs_further_apart() {
        assert_eq!([24., 600.].map(|s| Skin::new(s).spacing), [0.12, 1.2]);
    }
}
