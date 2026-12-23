//! Compact copies of a scene's tiles for the browser, 33 bytes per splat instead of 96 (port of
//! viewer/tools/build-tile-cache.ts and the encoder of viewer/src/scene/tileCodec.ts).
use anyhow::Result;
use ds_core::{
    ply::{self, Splat, C0},
    util::{read_json, write_atomic, write_json},
};
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::{collections::HashMap, fs, path::Path};

/// Columns of a splat.
const COLOUR: usize = 6;
const OPACITY: usize = 9;
const SCALE: usize = 10;
const ROT: usize = 13;
const TIMES: usize = 17;
/// Times from here on mean "never".
const NEVER: f64 = 1e8;

#[derive(Deserialize)]
struct Tile {
    id: String,
    file: String,
}

#[derive(Deserialize)]
struct SceneMap {
    tiles: Vec<Tile>,
}

#[derive(Deserialize)]
struct Drive {
    x: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
}

/// JavaScript's Math.round.
fn round(v: f64) -> f64 {
    (v + 0.5).floor()
}

fn opacity(s: &Splat) -> f64 {
    1. / (1. + (-s[OPACITY] as f64).exp())
}

fn colour(s: &Splat, k: usize) -> f64 {
    0.5 + C0 * s[COLOUR + k] as f64
}

/// Rotation as an octahedral axis with 10 + 10 bits and an angle with 12, as Spark packs it.
fn quaternion(s: &Splat) -> u32 {
    let q: [f64; 4] = std::array::from_fn(|k| s[ROT + k] as f64);
    let len = q.iter().map(|v| v * v).sum::<f64>().sqrt();
    let len = if len > 0. { len } else { 1. } * if q[0] < 0. { -1. } else { 1. };
    let [w, x, y, z] = q.map(|v| v / len);
    let theta = 2. * w.min(1.).acos();
    let n = (x * x + y * y + z * z).sqrt();
    let [ax, ay, az] = if n < 1e-6 { [1., 0., 0.] } else { [x / n, y / n, z / n] };
    let sum = ax.abs() + ay.abs() + az.abs();
    let (mut u, mut v) = (ax / sum, ay / sum);
    if az < 0. {
        let sign = |v: f64| if v >= 0. { 1. } else { -1. };
        (u, v) = ((1. - v.abs()) * sign(u), (1. - u.abs()) * sign(v));
    }
    let bits = |v: f64| round((v * 0.5 + 0.5) * 1023.) as u32;
    (round(theta * (4095. / std::f64::consts::PI)) as u32) << 20 | bits(v) << 10 | bits(u)
}

/// Header, then position u16x3, ln scale u8x3, rotation u32, colour and opacity u8x4, times u16x8.
fn encode(v: &[Splat]) -> Vec<u8> {
    let mut b = [f64::MAX, f64::MAX, f64::MAX, f64::MIN, f64::MIN, f64::MIN];
    let (mut ln, mut base, mut top) = ([f64::MAX, f64::MIN], f64::MAX, f64::MIN);
    for s in v {
        for k in 0..3 {
            let (x, l) = (s[k] as f64, s[SCALE + k] as f64);
            (b[k], b[3 + k]) = (b[k].min(x), b[3 + k].max(x));
            ln = [ln[0].min(l), ln[1].max(l)];
        }
        base = base.min(s[TIMES] as f64);
        top = s[TIMES..].iter().map(|t| *t as f64).filter(|t| *t < NEVER).fold(top, f64::max);
    }
    if v.is_empty() {
        (b, ln, base, top) = ([0.; 6], [-10., 0.], 0., 0.);
    }
    ln[1] = ln[1].max(ln[0] + 1e-3);
    base = (base * 100.).floor() / 100.;
    let quantum = ((top - base) / 65534.).max(0.01);
    let time = |t: f32| if (t as f64) < NEVER { round((t as f64 - base) / quantum).clamp(0., 65534.) as u16 } else { u16::MAX };

    let mut head = json!({"v": 1, "count": v.len(), "bbox": b, "lnMin": ln[0], "lnMax": ln[1], "base": base, "quantum": quantum, "hasTimes": true}).to_string();
    head += &" ".repeat(head.len().next_multiple_of(4) - head.len());
    let mut out = b"RSB1".to_vec();
    out.extend((head.len() as u32).to_le_bytes());
    out.extend(head.as_bytes());
    let pad = |o: &mut Vec<u8>| o.resize(o.len().next_multiple_of(4), 0);
    for s in v {
        for k in 0..3 {
            let span = b[3 + k] - b[k];
            let q = if span > 0. { round((s[k] as f64 - b[k]) / span * 65535.) as u16 } else { 0 };
            out.extend(q.to_le_bytes());
        }
    }
    pad(&mut out);
    v.iter().for_each(|s| out.extend((0..3).map(|k| round((s[SCALE + k] as f64 - ln[0]) / (ln[1] - ln[0]) * 255.) as u8)));
    pad(&mut out);
    v.iter().for_each(|s| out.extend(quaternion(s).to_le_bytes()));
    v.iter().for_each(|s| out.extend([colour(s, 0), colour(s, 1), colour(s, 2), opacity(s)].map(|c| round(c * 255.).clamp(0., 255.) as u8)));
    for s in v {
        let mut t: [u16; 8] = std::array::from_fn(|k| if k < 7 { time(s[TIMES + k]) } else { 0 });
        if t[1] != u16::MAX && t[1] <= t[0] {
            t[1] = t[0] + 1;
        }
        t.iter().for_each(|t| out.extend(t.to_le_bytes()));
    }
    out
}

/// The driven path, to find the road surface.
struct Route {
    cells: HashMap<(i64, i64), Vec<[f64; 3]>>,
}

impl Route {
    const CELL: f64 = 4.;

    fn new(d: &Drive) -> Self {
        let mut cells: HashMap<(i64, i64), Vec<[f64; 3]>> = HashMap::new();
        let mut last = [f64::INFINITY; 2];
        for i in 0..d.x.len() {
            if (d.x[i] - last[0]).hypot(d.y[i] - last[1]) >= 1.5 {
                last = [d.x[i], d.y[i]];
                cells.entry(Self::cell(last)).or_default().push([last[0], last[1], d.z[i]]);
            }
        }
        Route { cells }
    }
    fn cell(p: [f64; 2]) -> (i64, i64) {
        ((p[0] / Self::CELL).floor() as i64, (p[1] / Self::CELL).floor() as i64)
    }
    /// Within the car's track and close to the road's height.
    fn on_road(&self, p: [f64; 3]) -> bool {
        let (x, y) = Self::cell([p[0], p[1]]);
        let around = (y - 1..y + 2).flat_map(|y| (x - 1..x + 2).map(move |x| (x, y)));
        let near = around.filter_map(|c| self.cells.get(&c)).flatten().map(|q| ((q[0] - p[0]).hypot(q[1] - p[1]), p[2] - q[2]));
        near.min_by(|a, b| a.0.total_cmp(&b.0)).is_some_and(|(d, dz)| d <= 2.6 && dz.abs() <= 0.6)
    }
}

/// Channel gains that make the asphalt grey, for the viewer's natural colours.
fn grade(dir: &Path, map: &SceneMap) -> Result<Option<Value>> {
    const MAX: usize = 120_000;
    let route = Route::new(&read_json(&dir.join("drive.json"))?);
    let mut found: Vec<[f64; 3]> = vec![];
    for t in &map.tiles {
        if found.len() >= MAX {
            break;
        }
        let v = ply::read(&dir.join(&t.file))?;
        for s in v.iter().step_by((v.len() / 20000).max(1)) {
            let c = [0, 1, 2].map(|k| colour(s, k));
            let (lo, hi) = (c.iter().copied().fold(f64::MAX, f64::min), c.iter().copied().fold(f64::MIN, f64::max));
            // Neither shadow nor paint, neither plants nor signs.
            let asphalt = (0.06..=0.6).contains(&(c.iter().sum::<f64>() / 3.)) && hi - lo <= 0.22;
            if opacity(s) >= 0.35 && asphalt && route.on_road([s[0], s[1], s[2]].map(f64::from)) {
                found.push(c);
            }
        }
    }
    found.truncate(MAX);
    if found.len() < 2000 {
        return Ok(None);
    }
    let road = [0, 1, 2].map(|k| {
        let mut v: Vec<f64> = found.iter().map(|c| c[k]).collect();
        *v.select_nth_unstable_by(found.len() / 2, f64::total_cmp).1
    });
    let mean = road.iter().sum::<f64>() / 3.;
    Ok(Some(json!({"gains": road.map(|c| (mean / c).clamp(0.72, 1.4)), "road": road, "samples": found.len()})))
}

/// Write `rsb/` of a finished scene.
pub fn build(dir: &Path) -> Result<()> {
    let map: SceneMap = read_json(&dir.join("map.json"))?;
    fs::create_dir_all(dir.join("rsb"))?;
    let one = |t: &Tile| -> Result<(String, Value)> {
        let v = ply::read(&dir.join(&t.file))?;
        let (file, data) = (format!("{}.rsb", t.id), encode(&v));
        write_atomic(&dir.join("rsb").join(&file), &data)?;
        Ok((t.id.clone(), json!({"file": file, "bytes": data.len(), "count": v.len(), "src": t.file})))
    };
    let tiles = map.tiles.par_iter().map(one).collect::<Result<Vec<_>>>()?;
    let has = |f: &str| dir.join(f).exists();
    let mut index = json!({
        "v": 1, "tiles": tiles.into_iter().collect::<Map<_, _>>(), "objects": has("objects.json"),
        "generated": has("generated.json"), "photo": has("ibr.json"), "ground": has("ground/ground.json"),
    });
    if let Some(g) = grade(dir, &map)? {
        index["grade"] = g;
    }
    write_json(&dir.join("rsb/index.json"), &index)
}
