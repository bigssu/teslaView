//! Splat optimisation of the standing scene, and joining the windows of a drive (port of pipeline/stitch,
//! run/parity.py and `merge` of run/growing.py).
mod appearance;
mod raster;
mod scene;
mod seed;
mod structures;
mod visibility;

use anyhow::{ensure, Context, Result};
use ds_core::{
    drive::Space,
    kd::KdTree,
    ply::{self, Splat},
    util::*,
};
use rayon::prelude::*;
use scene::*;
use serde::Deserialize;
use serde_json::json;
use std::{collections::BTreeMap, fs, path::Path};

/// Standing scene of one window, as a scene directory in `work/run/fit`.
pub fn fit(ws: &Space) -> Result<()> {
    let w = Window::load(ws)?;
    let mut objects = seed::native(&w, seed::seed(&w)?)?;
    appearance::fit(&w, &mut objects)?;

    let (columns, mut walls) = structures::find(&w)?;
    let mut accepted = visibility::guard(&w, &walls)?.into_iter();
    let found = walls.len();
    walls.retain(|_| accepted.next().unwrap());
    println!("{} splats of columns, {} of {found} walls", columns.len(), walls.len());
    // Only what is really installed takes the place of older splats.
    structures::clear(&mut objects, &columns, &walls);
    objects.extend(w.group(columns, "columns"));
    objects.extend(w.group(walls.concat(), "facade"));
    visibility::clean(&w, &mut objects)?;
    w.write(&ws.at("work/run/fit"), &objects)
}

/// Hard link where the file system allows, else copy. Only for ground tiles, which no stage rewrites in place.
fn link(src: &Path, dst: &Path) -> Result<()> {
    fs::hard_link(src, dst).or_else(|_| copy(src, dst))
}

/// Copy a file or a directory.
fn copy(src: &Path, dst: &Path) -> Result<()> {
    if !src.is_dir() {
        return fs::copy(src, dst).map(drop).with_context(|| format!("copy {}", src.display()));
    }
    fs::create_dir_all(dst)?;
    fs::read_dir(src)?.try_for_each(|e| {
        let e = e?;
        copy(&e.path(), &dst.join(e.file_name()))
    })
}

/// One tile as several windows (index and splats) see it: each splat from the window whose route passes nearest.
fn share(parts: Vec<(usize, Vec<Splat>)>, routes: &[KdTree<2>]) -> Vec<Splat> {
    let of: Vec<usize> = parts.iter().map(|p| p.0).collect();
    let nearest = |a: &Splat| {
        let d = |i: usize| routes[i].nearest(&[a[0] as f64, a[1] as f64]).0;
        of.iter().copied().min_by(|&i, &j| d(i).total_cmp(&d(j))).unwrap()
    };
    let mut all = vec![];
    for (i, a) in parts {
        all.par_extend(a.into_par_iter().filter(|a| of.len() == 1 || nearest(a) == i));
    }
    all
}

/// EASE of viewer/src/scene/objects.ts, seconds.
const FADE: f64 = 0.45;

/// Join the finished windows (in time order) into one scene directory `out`, which must not exist: ground and
/// atlas of the drive, moving objects of each window or else of the preview, and standing splats, each from the
/// window whose route passes nearest. Each window comes with the time [a, b] it covers, which can be shorter than
/// the span it was reconstructed from (`windows` of its own inventory.json).
pub fn merge(base: &Space, windows: &[(Space, [f64; 2])], out: &Path) -> Result<()> {
    #[derive(Deserialize)]
    struct Drive {
        t: Vec<f64>,
        x: Vec<f64>,
        y: Vec<f64>,
    }
    let (last, _) = windows.last().context("no window to merge")?;
    ensure!(!out.exists(), "{} exists", out.display());
    fs::create_dir_all(out.join("tiles"))?;
    let ground = base.at(GROUND);
    for f in ["rig.json", "drive.json"] {
        copy(&ground.join(f), &out.join(f))?;
    }
    copy(&last.at("work/run/fit/sky.jpg"), &out.join("sky.jpg"))?;
    copy(&base.at("work/run/atlas"), &out.join("ground"))?;
    ds_atlas::observed_atlas(&out.join("ground"))?;

    let drive: Drive = read_json(&out.join("drive.json"))?;
    let preview = base.at("work/run");
    let (mut movers, mut routes) = (vec![], vec![]);
    let mut banks: BTreeMap<String, Vec<(usize, Tile)>> = BTreeMap::new();
    let mut done = f64::NEG_INFINITY;
    for (i, (w, [a, b])) in windows.iter().enumerate() {
        let (a, b) = (*a, *b);
        let inside = (0..drive.t.len()).filter(|&k| a <= drive.t[k] && drive.t[k] <= b);
        routes.push(KdTree::new(inside.map(|k| [drive.x[k], drive.y[k]]).collect()));
        // Half-open intervals: the end of a window belongs to it.
        let end = b + 1e-8;
        // The viewer fades every object in and out; across a border the two copies of a car fade into each other.
        if a > done {
            movers.extend(ds_movers::models(&preview, done - FADE, a + FADE, &format!("p{i}"), out)?);
        }
        movers.extend(ds_movers::models(&w.at("work/run"), (done - FADE).max(a), end, &format!("w{i}"), out)?);
        done = end;
        let map: SceneMap = read_json(&w.at("work/run/fit/map.json"))?;
        for t in map.tiles.into_iter().filter(|t| t.layer == "objects") {
            banks.entry(t.id.clone()).or_default().push((i, t));
        }
    }
    movers.extend(ds_movers::models(&preview, done - FADE, f64::INFINITY, "preview", out)?);
    write_json(&out.join("objects.json"), &json!({ "objects": movers }))?;

    let mut map: SceneMap = read_json(&ground.join("map.json"))?;
    map.tiles.retain(|t| t.layer == "ground");
    map.tiles.iter().try_for_each(|t| link(&ground.join(&t.file), &out.join(&t.file)))?;
    for entries in banks.into_values() {
        let read = |(i, t): &(usize, Tile)| Ok((*i, ply::read(&windows[*i].0.at(format!("work/run/fit/{}", t.file)))?));
        let mut all = share(entries.iter().map(read).collect::<Result<_>>()?, &routes);
        let mut clear = ds_movers::box_clear(&all, &movers).into_iter();
        all.retain(|_| clear.next().unwrap());
        if all.is_empty() {
            continue;
        }
        let mut t = entries.into_iter().next().unwrap().1;
        t.measure(&all);
        t.rest.insert("t_min".into(), all.iter().map(|a| a[17]).fold(f32::INFINITY, f32::min).into());
        ply::write(&out.join(&t.file), &all)?;
        map.tiles.push(t);
    }
    map.rest.insert("sky".into(), "sky.jpg".into());
    write_json(&out.join("map.json"), &map)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_shared_tile_takes_each_splat_once() {
        // The first window drives along x = 0, the second along x = 10; both saw both splats.
        let routes = [0., 10.].map(|x| KdTree::new((0..5).map(|y| [x, y as f64]).collect()));
        let at = |x: f32, from: f32| {
            let mut a: Splat = [0.; 24];
            (a[0], a[17]) = (x, from);
            a
        };
        let parts = vec![(0, vec![at(1., 0.), at(9., 0.)]), (1, vec![at(1., 1.), at(9., 1.)])];
        let all: Vec<_> = share(parts, &routes).iter().map(|a| (a[0], a[17])).collect();
        assert_eq!(all, [(1., 0.), (9., 1.)]);
        assert_eq!(share(vec![(1, vec![at(1., 1.)])], &routes).len(), 1);
    }
}
