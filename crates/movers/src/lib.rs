//! Moving vehicles and people: discovery and tracks from the instance masks, the measured surface of
//! each one, and the mattes that remove them from the static reconstruction.
//!
//! Every decision uses only exposures released before it, so a track can be shown live.
mod associate;
mod bake;
mod fit;
mod merge;
mod motion;
mod observe;
mod removal;
mod shape;
mod solve;

pub use bake::bake;
pub use merge::{box_clear, models, Object, Objects, Shadow, Track};
pub use removal::removal;

use anyhow::{ensure, Context as _, Result};
use ds_ai::Worker;
use ds_core::{
    cv,
    drive::{frame_path, Space},
    geom::*,
    img::{self, Img, Rgb},
    util::*,
    CAMS,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use shape::outline;

/// Masks, depth and all image coordinates of this crate live on this grid.
const GRID: (usize, usize) = (724, 469);
const STATE: &str = "work/movers/tracks.json";

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Class {
    Car,
    Bus,
    Truck,
    Person,
    Rider,
    Motorcycle,
    Bicycle,
}

impl Class {
    pub const ALL: [Class; 7] = [Class::Car, Class::Bus, Class::Truck, Class::Person, Class::Rider, Class::Motorcycle, Class::Bicycle];
    fn parse(s: &str) -> Option<Self> {
        ["car", "bus", "truck", "person", "rider", "motorcycle", "bicycle"].iter().position(|v| *v == s).map(|i| Self::ALL[i])
    }
    /// Length, width and height in metres.
    pub fn size(self) -> [f64; 3] {
        match self {
            Class::Car => [4.65, 1.88, 1.6],
            Class::Bus => [11.7, 2.55, 3.20],
            Class::Truck => [7.1, 2.40, 3.0],
            Class::Person => [0.48, 0.55, 1.70],
            Class::Rider => [1.7, 0.65, 1.65],
            Class::Motorcycle => [2., 0.75, 1.4],
            Class::Bicycle => [1.75, 0.6, 1.45],
        }
    }
    /// Vehicle, person or two-wheeler.
    fn group(self) -> u8 {
        match self {
            Class::Car | Class::Bus | Class::Truck => 0,
            Class::Person => 1,
            _ => 2,
        }
    }
}

/// Where a detection stands relative to the car's own lane.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
enum Context {
    LaneAhead,
    Roadside,
    Unresolved,
}

/// One instance mask of one exposure, with the camera pose known when the shutter closed.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct Obs {
    /// Index into `CAMS`.
    cam: usize,
    n: usize,
    /// Mask id: follows a stream of pixels in one camera, never across cameras.
    id: u16,
    cls: Class,
    score: f64,
    area: f64,
    /// Frame time, exposure time of the contact row, and when everything used here was available.
    t: f64,
    rt: f64,
    release: f64,
    bb: [f64; 4],
    foot: [f64; 2],
    /// Rough ground position, direction and distance from the camera.
    xy: V2,
    dir: V2,
    range: f64,
    /// Median Lab colour (8-bit scale).
    color: [f64; 3],
    /// Road under the car: z = a x + b y + c.
    plane: V3,
    /// Camera pose and its linear and angular velocity in the world.
    r: M3,
    o: V3,
    vel: V3,
    omega: V3,
    ego_yaw: f64,
    context: Context,
}

#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
enum State {
    Moving,
    Parked,
    Unknown,
}

/// Tri-state motion decision at one observation, from the footprints released so far.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
struct Vote {
    state: State,
    confidence: f64,
    /// Other cameras that agree.
    agree: usize,
}

/// Target poses after each filter update.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
struct Scan {
    t: f64,
    p: V3,
    v: V2,
}

/// Displayed motion of a discovered object.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct Path {
    track: Track,
    scan: Vec<Scan>,
    /// Class from each time on; the last one is final.
    epochs: Vec<(f64, Class)>,
    /// When the fitted shape alone proved motion.
    geometry_release: Option<f64>,
}

impl Path {
    fn class_at(&self, t: f64) -> Option<Class> {
        self.epochs.iter().rev().find(|e| e.0 <= t).map(|e| e.1)
    }
}

/// One hypothesis: detections joined over time and across cameras.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct Actor {
    id: u32,
    rows: Vec<Obs>,
    /// When it became a candidate, and its class then.
    confirm: Option<(f64, Class)>,
    /// One per row.
    votes: Vec<Vote>,
    /// Classifier scores of its crops: (release, score per `motion::LABELS`).
    scores: Vec<(f64, Vec<f32>)>,
    /// When pixels proved motion against the road.
    flow_release: Option<f64>,
    path: Option<Path>,
}

#[derive(Default, Serialize, Deserialize)]
struct Tracks {
    actors: Vec<Actor>,
    /// Detections in the own lane that joined no hypothesis: (camera, frame, mask id).
    loose: Vec<(usize, usize, u16)>,
}

/// Discover and track moving objects; result in `work/movers/tracks.json`.
pub fn track(ws: &Space, worker: &mut Worker) -> Result<()> {
    let rig = Rig::load(&ws.at("calib/rig.json"))?;
    let cams = CAMS.map(|c| &rig[c]);
    let events = observe::packets(ws, &cams)?;
    let mut actors = associate::associate(&events, &cams);
    let known: std::collections::HashSet<_> = actors.iter().flat_map(|a| a.rows.iter().map(|r| (r.cam, r.n, r.id))).collect();
    let loose = events.iter().flat_map(|e| &e.obs).filter(|r| r.context == Context::LaneAhead).map(|r| (r.cam, r.n, r.id)).filter(|k| !known.contains(k)).collect();
    actors.par_iter_mut().for_each(|a| a.votes = observe::classify(&a.rows));
    motion::flow(ws, &cams, &mut actors)?;
    motion::semantics(ws, &mut actors, worker)?;
    actors.par_iter_mut().for_each(|a| {
        a.path = fit::refine(a, &cams).map(|p| fit::steer(p, &a.rows, &cams));
    });
    let n = |f: fn(&Actor) -> bool| actors.iter().filter(|a| f(a)).count();
    println!("movers: {} hypotheses, {} candidates, {} tracks", actors.len(), n(|a| a.confirm.is_some()), n(|a| a.path.is_some()));
    write_json(&ws.at(STATE), &Tracks { actors, loose })
}

fn iou(a: [f64; 4], b: [f64; 4]) -> f64 {
    let i = (a[2].min(b[2]) - a[0].max(b[0])).max(0.) * (a[3].min(b[3]) - a[1].max(b[1])).max(0.);
    i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i).max(1.)
}

/// Shorten a vector to at most `max`.
fn cap(v: V2, max: f64) -> V2 {
    v * (max / v.norm().max(1e-8)).min(1.)
}

fn wrap(a: f64) -> f64 {
    a.sin().atan2(a.cos())
}

/// Component perpendicular (to the left) of a direction.
fn left(u: V2) -> V2 {
    V2::new(-u.y, u.x)
}

fn heading(v: V2) -> f64 {
    v.y.atan2(v.x)
}

/// Mean absolute Lab difference with the given weight of lightness.
fn tint(a: &[f64; 3], b: &[f64; 3], light: f64) -> f64 {
    ((a[0] - b[0]).abs() * light + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.
}

/// Native pixels per grid pixel.
fn native(cam: &Camera) -> V2 {
    V2::new(cam.width as f64 / GRID.0 as f64, cam.height as f64 / GRID.1 as f64)
}

/// Grid position of a camera point and whether the camera sees it. Points behind the lens model
/// keep the polynomial's value, as the bounds below are taken over whole bodies.
fn project(cam: &Camera, x: V3) -> (V2, bool) {
    let s = native(cam);
    let (uv, ok) = match cam.project_raw(x) {
        Some(uv) => (uv, cam.mask_at(uv)),
        None => {
            let rho = x.x.hypot(x.y);
            (V2::new(cam.params[2], cam.params[3]) + V2::new(x.x * cam.params[0], x.y * cam.params[1]) * (lens(&cam.params, rho.atan2(x.z)) / rho.max(1e-300)), false)
        }
    };
    (uv.component_div(&s), ok)
}

/// Radius over focal length of the fisheye polynomial.
fn lens(p: &[f64; 8], t: f64) -> f64 {
    let u = t * t;
    t * (1. + u * (p[4] + u * (p[5] + u * (p[6] + u * p[7]))))
}

fn bounds(uv: impl Iterator<Item = V2>) -> [f64; 4] {
    uv.fold([f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY], |b, p| [b[0].min(p.x), b[1].min(p.y), b[2].max(p.x), b[3].max(p.y)])
}

fn clip_box(b: [f64; 4]) -> [f64; 4] {
    let (w, h) = (GRID.0 as f64, GRID.1 as f64);
    [b[0].clamp(0., w), b[1].clamp(0., h), b[2].clamp(0., w), b[3].clamp(0., h)]
}

/// Image box of a class-sized body standing at `xy` in the camera of an observation.
fn body_box(o: &Obs, xy: V2, yaw: f64, cls: Class, cam: &Camera) -> [f64; 4] {
    let at = V3::new(xy.x, xy.y, o.plane.xy().dot(&xy) + o.plane.z) - o.o;
    let rot = rot_z(yaw);
    let uv: Vec<_> = outline(cls).iter().map(|p| project(cam, o.r.tr_mul(&(rot * p + at)))).collect();
    if uv.iter().any(|v| v.1) {
        clip_box(bounds(uv.iter().map(|v| v.0)))
    } else {
        [0.; 4]
    }
}

/// Class with the largest summed evidence; buses are often seen in car-like parts.
fn robust_class<'a>(rows: impl IntoIterator<Item = &'a Obs>) -> Class {
    let mut votes = [0.; 7];
    for r in rows {
        votes[r.cls as usize] += r.area.sqrt() * r.score * if r.cls == Class::Bus { 2.8 } else { 1. };
    }
    (1..7).fold(Class::Car, |b, i| if votes[i] > votes[b as usize] { Class::ALL[i] } else { b })
}

fn range_of(v: impl Iterator<Item = f64>) -> f64 {
    let (lo, hi) = v.fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), x| (a.min(x), b.max(x)));
    hi - lo
}

/// About `k` indices spread evenly over 0..n (numpy linspace, truncated, unique).
fn spread(n: usize, k: usize) -> Vec<usize> {
    let k = k.min(n);
    if k < 2 {
        return (0..k).collect();
    }
    let step = (n - 1) as f64 / (k - 1) as f64;
    let mut v: Vec<usize> = (0..k).map(|i| if i == k - 1 { n - 1 } else { (i as f64 * step) as usize }).collect();
    v.dedup();
    v
}

/// Median of each component.
fn median_of<const N: usize>(v: impl Iterator<Item = [f64; N]> + Clone) -> [f64; N] {
    std::array::from_fn(|k| median(&v.clone().map(|p| p[k]).collect::<Vec<_>>()))
}

fn on_grid<T>(m: Img<T>, p: &std::path::Path) -> Result<Img<T>> {
    ensure!((m.w, m.h) == GRID, "{}: {}x{} instead of {}x{}", p.display(), m.w, m.h, GRID.0, GRID.1);
    Ok(m)
}

/// Instance ids of a frame.
fn ids(ws: &Space, cam: usize, n: usize) -> Result<Img<u16>> {
    let p = ws.at(format!("masks/dyn/{}/{n:06}.png", CAMS[cam]));
    on_grid(img::read_ids(&p)?, &p)
}

/// Road mask of a frame, if there is one.
fn road(ws: &Space, cam: usize, n: usize) -> Result<Option<img::Gray>> {
    let p = ws.at(format!("masks/road/{}/{n:06}.png", CAMS[cam]));
    p.is_file().then(|| on_grid(img::read_gray(&p)?, &p)).transpose()
}

fn photo(ws: &Space, cam: usize, n: usize) -> Result<Rgb> {
    img::read_rgb(&frame_path(ws, CAMS[cam], n))
}

/// Luma of a frame on the grid.
fn gray(ws: &Space, cam: usize, n: usize) -> Result<img::Gray> {
    Ok(cv::resize_area(&img::read_gray(&frame_path(ws, CAMS[cam], n))?, GRID.0, GRID.1))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn spread_matches_numpy() {
        assert_eq!(spread(10, 4), [0, 3, 6, 9]);
        assert_eq!(spread(3, 16), [0, 1, 2]);
        assert_eq!(spread(1, 5), [0]);
        assert!(spread(0, 5).is_empty());
    }
    #[test]
    fn boxes_overlap() {
        assert_eq!(iou([0., 0., 10., 10.], [5., 0., 15., 10.]), 1. / 3.);
        assert_eq!(iou([0.; 4], [0.; 4]), 0.);
    }
}
