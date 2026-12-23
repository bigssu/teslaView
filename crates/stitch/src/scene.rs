//! What every step of the fit reads: exposures of the window with their labels, ranges and shutter poses, the free
//! space above the road, and the ground mosaic (the shared parts of stitch/{views,v2data,v5world}.py).
use anyhow::{ensure, Context, Result};
use ds_core::{
    car,
    cv::*,
    drive::{frame_path, Space, Windows},
    exposure::*,
    geom::*,
    img::*,
    kd::KdTree,
    npz::read_npy,
    photo::Photometry,
    ply::{self, Splat, C0},
    util::*,
    CAMS,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::{
    collections::{BTreeMap, HashSet},
    fs,
    path::Path,
};

/// Cityscapes classes, and the labels this crate adds: unsegmented, and hidden or moving.
pub const ROAD: u8 = 0;
pub const SIDEWALK: u8 = 1;
pub const BUILDING: u8 = 2;
pub const VEGETATION: u8 = 8;
pub const TERRAIN: u8 = 9;
pub const SKY: u8 = 10;
const UNKNOWN: u8 = 255;
pub const HIDDEN: u8 = 250;

/// Poses of one exposure at eight evenly spaced rows: the car moves while the shutter rolls.
pub const BANDS: usize = 8;
pub type Shutter = [Pose; BANDS];
/// Shutter band of a row of the 724x469 lattice.
pub fn band(y: usize) -> usize {
    y * BANDS / LH
}

/// Tile record of `map.json`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Tile {
    pub id: String,
    pub layer: String,
    pub file: String,
    #[serde(default)]
    pub count: usize,
    #[serde(default)]
    pub bbox: Vec<f64>,
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

impl Tile {
    pub fn measure(&mut self, a: &[Splat]) {
        let end = |f: fn(f32, f32) -> f32, start| (0..3).map(move |k| a.iter().map(|s| s[k]).fold(start, f) as f64);
        self.count = a.len();
        self.bbox = end(f32::min, f32::INFINITY).chain(end(f32::max, f32::NEG_INFINITY)).collect();
    }
}

#[derive(Serialize, Deserialize)]
pub struct SceneMap {
    pub t_end: f64,
    pub tiles: Vec<Tile>,
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

/// Object splats by tile.
pub type Objects = Vec<(Tile, Vec<Splat>)>;

pub struct Window<'a> {
    pub ws: &'a Space,
    pub span: [f64; 2],
    pub cams: Vec<Camera>,
    pub traj: Trajectory,
    pub photo: Photometry,
    pub exposures: [Vec<Exposure>; 6],
    /// Frames whose semantic map the fit uses.
    segmented: [HashSet<usize>; 6],
    lattice: Vec<Lattice>,
    range: [RangeModel; 6],
    /// Plan positions of the car.
    pub route: KdTree<2>,
    pub space: FreeSpace,
    /// Ground mosaic near the route.
    pub map: SceneMap,
}

pub const GROUND: &str = "scene/road-stitched-v2";

impl<'a> Window<'a> {
    pub fn load(ws: &'a Space) -> Result<Self> {
        let span = *Windows::load(ws)?.windows.first().context("inventory.json has no window")?;
        let rig = Rig::load(&ws.at("calib/rig.json"))?;
        let cams = CAMS.iter().map(|c| rig.get(c).cloned().with_context(|| format!("calib/rig.json has no camera {c}"))).collect::<Result<Vec<_>>>()?;
        let traj = Trajectory::load(&ws.at("poses/ego.npz"))?;
        let exposures = schedule(ws, span)?;
        let segmented = std::array::from_fn(|c| spaced(exposures[c].iter().filter(|e| !e.hold), 7.5).map(|e| e.key.n).collect());
        let steps = ((span[1] + 0.01 - span[0]) / 0.1).ceil() as usize;
        let route = KdTree::new((0..steps).map(|i| traj.world_ego(span[0] + 0.1 * i as f64).p).map(|p| [p.x, p.y]).collect());
        let mut map: SceneMap = read_json(&ws.at(format!("{GROUND}/map.json")))?;
        map.tiles.retain(|t| t.layer == "ground");
        let space = FreeSpace::new(ws, &traj, span, &map.tiles)?;
        map.tiles.retain(|t| {
            let b = &t.bbox;
            let r = (b[3] - b[0]).hypot(b[4] - b[1]) / 2.;
            route.nearest(&[(b[0] + b[3]) / 2., (b[1] + b[4]) / 2.]).0 <= 85. + r
        });
        let lattice = cams.iter().map(Lattice::new).collect();
        let (range, photo) = (RangeModel::load(ws)?, Photometry::load(ws, "stitched-ground-v2")?);
        Ok(Self { ws, span, cams, traj, photo, exposures, segmented, lattice, range, route, space, map })
    }

    pub fn shutter(&self, c: usize, e: &Exposure) -> Shutter {
        let cam = &self.cams[c];
        std::array::from_fn(|i| self.traj.world_cam(cam, e.key.t, Some((i as f64 + 0.5) * cam.height as f64 / BANDS as f64)))
    }

    /// Distance to the route in plan.
    pub fn aside(&self, x: f64, y: f64) -> f64 {
        self.route.nearest(&[x, y]).0
    }

    /// World ray of a lattice pixel: origin and unit direction (zero outside the lens).
    pub fn ray(&self, c: usize, s: &Shutter, x: usize, y: usize) -> (V3, V3) {
        let r = self.lattice[c].ray[y * LW + x];
        let pose = &s[band(y)];
        (pose.p, pose.r * V3::new(r[0] as f64, r[1] as f64, r[2] as f64))
    }

    /// Fitted exposures with depth, at least `spacing` metres of travel apart.
    pub fn frames(&self, c: usize, spacing: f64) -> impl Iterator<Item = &Exposure> {
        spaced(self.exposures[c].iter().filter(|e| !e.hold && e.depth), spacing)
    }

    /// Fitted exposures with a semantic map, at least `spacing` metres apart.
    pub fn segmented(&self, c: usize, spacing: f64) -> impl Iterator<Item = &Exposure> {
        spaced(self.exposures[c].iter().filter(move |e| self.segmented[c].contains(&e.key.n)), spacing)
    }

    /// Colour-corrected photograph.
    pub fn image(&self, c: usize, n: usize) -> Result<Rgb> {
        let m = self.raw(c, n)?;
        Ok(self.photo.apply(c, n, &m))
    }

    pub fn raw(&self, c: usize, n: usize) -> Result<Rgb> {
        let p = frame_path(self.ws, CAMS[c], n);
        let m = read_rgb(&p)?;
        ensure!((m.w, m.h) == (self.cams[c].width, self.cams[c].height), "{}: size differs from calib/rig.json", p.display());
        Ok(m)
    }

    /// Colour-corrected photograph on the lattice.
    pub fn small(&self, c: usize, n: usize) -> Result<Rgb> {
        Ok(self.photo.apply(c, n, &resize_area(&self.raw(c, n)?, LW, LH)))
    }

    /// Class of every lattice pixel.
    pub fn labels(&self, c: usize, n: usize) -> Result<Gray> {
        let read = |p: String| -> Result<Gray> {
            let p = self.ws.at(p);
            let m = read_gray(&p)?;
            ensure!((m.w, m.h) == (LW, LH), "{}: not {LW}x{LH}", p.display());
            Ok(m)
        };
        let name = format!("{}/{n:06}.png", CAMS[c]);
        let mut out = if self.segmented[c].contains(&n) { read(format!("masks/sem/{name}"))? } else { Gray::from_vec(LW, LH, 1, vec![UNKNOWN; LW * LH]) };
        let (sky, road) = (read(format!("masks/sky/{name}"))?, read(format!("masks/road/{name}"))?);
        let moving = resize_nearest(&read_gray(&self.ws.at(format!("maps/movers-v1/remove/{name}")))?, LW, LH);
        for (i, o) in out.data.iter_mut().enumerate() {
            if sky.data[i] != 0 {
                *o = SKY;
            }
            if road.data[i] != 0 {
                *o = ROAD;
            }
            if moving.data[i] != 0 || !self.lattice[c].seen[i] {
                *o = HIDDEN;
            }
        }
        Ok(out)
    }

    /// Measured range of every lattice pixel, 0 where there is none that may support standing geometry.
    pub fn ranges(&self, c: usize, e: &Exposure) -> Result<Vec<f32>> {
        if !e.depth {
            return Ok(vec![0.; LW * LH]);
        }
        let name = format!("{}/{:06}", CAMS[c], e.key.n);
        let z = read_npy(&self.ws.at(format!("depth/{name}.npy")))?.f32()?;
        let mut r = self.range[c].range(c, &self.lattice[c], &z)?.0;
        let mask = read_ids(&self.ws.at(format!("work/run/static-masks/dyn/{name}.png")))?;
        ensure!(mask.data.len() == r.len(), "work/run/static-masks/dyn/{name}.png: not {LW}x{LH}");
        r.iter_mut().zip(&mask.data).filter(|(_, &m)| m != 0).for_each(|(r, _)| *r = 0.);
        Ok(r)
    }

    /// Splats by 32 m square, as tiles named after `prefix`.
    pub fn group(&self, splats: Vec<Splat>, prefix: &str) -> Objects {
        let mut cells: BTreeMap<[i32; 2], Vec<Splat>> = BTreeMap::new();
        for a in splats {
            cells.entry([a[0], a[1]].map(|v| (v / 32.).floor() as i32)).or_default().push(a);
        }
        let tile = |[i, j]: [i32; 2]| {
            let id = format!("{prefix}_{i}_{j}");
            let rest = serde_json::json!({"kind": "static", "t_min": 0, "t_max": self.map.t_end});
            Tile { file: format!("tiles/{id}.ply"), id, layer: "objects".into(), count: 0, bbox: vec![], rest: rest.as_object().unwrap().clone() }
        };
        cells.into_iter().map(|(k, a)| (tile(k), a)).collect()
    }

    /// Write a scene directory: the ground near the route and these objects.
    pub fn write(&self, dir: &Path, objects: &Objects) -> Result<()> {
        if dir.exists() {
            fs::remove_dir_all(dir)?;
        }
        fs::create_dir_all(dir.join("tiles"))?;
        for t in &self.map.tiles {
            let src = self.ws.at(format!("{GROUND}/{}", t.file));
            crate::link(&src, &dir.join(&t.file))?;
        }
        let full = objects.par_iter().filter(|(_, a)| !a.is_empty());
        let objects = full.map(|(t, a)| {
            let mut t = t.clone();
            t.measure(a);
            ply::write(&dir.join(&t.file), a).map(|_| t)
        });
        let mut tiles = self.map.tiles.clone();
        tiles.extend(objects.collect::<Result<Vec<_>>>()?);
        for f in ["rig.json", "drive.json"] {
            fs::copy(self.ws.at(format!("{GROUND}/{f}")), dir.join(f)).with_context(|| format!("copy {GROUND}/{f}"))?;
        }
        fs::copy(self.ws.at("scene/live-v4/sky.jpg"), dir.join("sky.jpg")).context("copy scene/live-v4/sky.jpg")?;
        let mut rest = self.map.rest.clone();
        rest.insert("sky".into(), "sky.jpg".into());
        rest.insert("slice_s".into(), serde_json::json!(self.span));
        write_json_pretty(&dir.join("map.json"), &SceneMap { t_end: self.map.t_end, tiles, rest })
    }
}

/// Load exposures side by side and use them one after the other, a few in memory at a time.
pub fn in_order<'a, T: Send>(all: impl Iterator<Item = &'a Exposure>, load: impl Fn(&Exposure) -> Result<T> + Sync, mut done: impl FnMut(&Exposure, T)) -> Result<usize> {
    let all: Vec<_> = all.collect();
    for some in all.chunks(8) {
        let loaded = some.par_iter().map(|e| load(e)).collect::<Result<Vec<_>>>()?;
        some.iter().zip(loaded).for_each(|(e, v)| done(e, v));
    }
    Ok(all.len())
}

/// Exposures at least `spacing` metres of travel after the one taken before.
fn spaced<'a>(all: impl Iterator<Item = &'a Exposure>, spacing: f64) -> impl Iterator<Item = &'a Exposure> {
    let mut last = f64::NEG_INFINITY;
    all.filter(move |e| {
        let take = e.key.odo - last >= spacing;
        if take {
            last = e.key.odo;
        }
        take
    })
}

/// Road height and the volume the car swept, on a 0.4 m grid.
pub struct FreeSpace {
    origin: [f64; 2],
    w: usize,
    h: usize,
    cells: Vec<Cell>,
}

#[derive(Clone, Copy)]
pub struct Cell {
    pub ground: f32,
    /// Top of the volume the car drove through.
    pub hull: f32,
    /// The ground mosaic covers the cell; elsewhere `ground` is the height of the nearest route point.
    pub mapped: bool,
}

const STEP: f64 = 0.4;

impl FreeSpace {
    fn new(ws: &Space, traj: &Trajectory, [a, b]: [f64; 2], tiles: &[Tile]) -> Result<Self> {
        let steps = ((b - a + 4.) / 0.05).ceil() as usize;
        let route: Vec<Pose> = (0..steps).map(|i| traj.world_ego(a - 2. + 0.05 * i as f64)).collect();
        let end = |k: usize, f: fn(f64, f64) -> f64, start| route.iter().map(|p| p.p[k]).fold(start, f);
        let origin = [0, 1].map(|k| ((end(k, f64::min, f64::INFINITY) - 230.) / STEP).floor() * STEP);
        let [w, h] = [0, 1].map(|k| ((end(k, f64::max, f64::NEG_INFINITY) + 230. - origin[k]) / STEP).ceil() as usize);
        let centre = |i: usize| [origin[0] + ((i % w) as f64 + 0.5) * STEP, origin[1] + ((i / w) as f64 + 0.5) * STEP];
        let tree = KdTree::new(route.iter().map(|p| [p.p.x, p.p.y]).collect());
        let mut cells: Vec<Cell> =
            (0..w * h).into_par_iter().map(|i| Cell { ground: route[tree.nearest(&centre(i)).1].p.z as f32, hull: -1e5, mapped: false }).collect();
        let last = [origin[0] + w as f64 * STEP, origin[1] + h as f64 * STEP];
        for t in tiles.iter().filter(|t| (0..2).all(|k| t.bbox[k] < last[k] && t.bbox[k + 3] >= origin[k])) {
            for s in ply::read(&ws.at(format!("{GROUND}/{}", t.file)))? {
                let [i, j] = [0, 1].map(|k| ((s[k] as f64 - origin[k]) / STEP).floor());
                if i >= 0. && j >= 0. && i < w as f64 && j < h as f64 {
                    let c = &mut cells[j as usize * w + i as usize];
                    (c.ground, c.mapped) = (s[2], true);
                }
            }
        }
        for p in &route {
            let [i, j] = [0, 1].map(|k| ((p.p[k] - origin[k]) / STEP).floor() as usize);
            for k in (j - 13..=j + 13).flat_map(|j| (i - 13..=i + 13).map(move |i| j * w + i)) {
                let [x, y] = centre(k);
                let q = V3::new(x - p.p.x, y - p.p.y, 0.);
                let (ahead, left) = (q.dot(&p.r.column(0)), q.dot(&p.r.column(1)));
                // The body and what it nearly touches.
                if ahead >= car::REAR_X && ahead <= car::FRONT_X + 0.13 && left.abs() < car::WIDTH / 2. + 0.2 {
                    cells[k].hull = cells[k].hull.max((p.p.z + car::HEIGHT + 0.28) as f32);
                }
            }
        }
        Ok(Self { origin, w, h, cells })
    }

    /// The cell under a point; the nearest border cell outside the grid.
    pub fn at(&self, x: f64, y: f64) -> Cell {
        let i = ((x - self.origin[0]) / STEP).floor().clamp(0., self.w as f64 - 1.) as usize;
        let j = ((y - self.origin[1]) / STEP).floor().clamp(0., self.h as f64 - 1.) as usize;
        self.cells[j * self.w + i]
    }
}

pub fn unit(v: V3) -> V3 {
    v / v.norm().max(1e-8)
}

/// Splat scale and rotation from its axes (columns of `r`).
pub fn orient(a: &mut Splat, r: &M3) {
    let q = nalgebra::UnitQuaternion::from_rotation_matrix(&nalgebra::Rotation3::from_matrix_unchecked(*r));
    a[13..17].copy_from_slice(&[q.w, q.i, q.j, q.k].map(|v| v as f32));
}

/// An opaque disc facing up, standing from `time` on.
pub fn surfel(p: V3, rgb: [f64; 3], scale: [f64; 3], alpha: f64, time: f64) -> Splat {
    let mut a = [0.; 24];
    a[..3].copy_from_slice(&[p.x, p.y, p.z].map(|v| v as f32));
    a[5] = 1.;
    a[6..9].copy_from_slice(&rgb.map(|c| ((c.clamp(0., 255.) / 255. - 0.5) / C0) as f32));
    a[9] = (alpha / (1. - alpha)).ln() as f32;
    a[10..13].copy_from_slice(&scale.map(|s| s.ln() as f32));
    a[13] = 1.;
    a[18..].fill(1e9);
    a[19] = time as f32;
    a
}

/// SplitMix64 generator.
pub struct Random(pub u64);
impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    pub fn share(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn below(&mut self, n: usize) -> usize {
        ((self.next() >> 32) * n as u64 >> 32) as usize
    }
}
