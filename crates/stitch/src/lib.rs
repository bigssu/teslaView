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
    fit_watched(ws, 1600, |_, _| Ok(()))
}

/// `fit` with another number of updates, showing the object splats after each step.
#[doc(hidden)]
pub fn fit_watched(ws: &Space, updates: usize, mut watch: impl FnMut(&str, &Objects) -> Result<()>) -> Result<()> {
    let w = Window::load(ws)?;
    let seeds = seed::seed(&w)?;
    watch("seed", &seeds)?;
    let (mut objects, capacity) = seed::native(&w, seeds)?;
    watch("native", &objects)?;
    let fitted = appearance::fit(&w, updates, &mut objects)?;
    watch("fit", &objects)?;

    let (columns, mut walls) = structures::find(&w)?;
    let removed = structures::clear(&mut objects, &columns, &walls);
    let mut accepted = visibility::guard(&w, &walls)?.into_iter();
    let planes = walls.len();
    walls.retain(|_| accepted.next().unwrap());
    let installed = json!({"thin": columns.len(), "wall": walls.iter().map(Vec::len).sum::<usize>(), "planes": [walls.len(), planes], "old_removed": removed});
    objects.extend(w.group(columns, "columns"));
    objects.extend(w.group(walls.concat(), "facade"));
    watch("final", &objects)?;

    let seen = visibility::clean(&w, &mut objects)?;
    w.write(&ws.at("work/run/fit"), &objects)?;
    let recipe = json!({"recipe": "v5-native-auto", "capacity": capacity, "fit": fitted, "installed": installed, "visibility": seen});
    write_json_pretty(&ws.at("work/run/recipe.json"), &recipe)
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
        movers.extend(ds_movers::models(&preview, done, a, &format!("p{i}"), out)?);
        movers.extend(ds_movers::models(&w.at("work/run"), done.max(a), end, &format!("w{i}"), out)?);
        done = end;
        let map: SceneMap = read_json(&w.at("work/run/fit/map.json"))?;
        for t in map.tiles.into_iter().filter(|t| t.layer == "objects") {
            banks.entry(t.id.clone()).or_default().push((i, t));
        }
    }
    movers.extend(ds_movers::models(&preview, done, f64::INFINITY, "preview", out)?);
    write_json(&out.join("objects.json"), &json!({ "objects": movers }))?;

    let mut map: SceneMap = read_json(&ground.join("map.json"))?;
    map.tiles.retain(|t| t.layer == "ground");
    map.tiles.iter().try_for_each(|t| link(&ground.join(&t.file), &out.join(&t.file)))?;
    for entries in banks.into_values() {
        let mut all: Vec<Splat> = vec![];
        for (i, t) in &entries {
            let a = ply::read(&windows[*i].0.at(format!("work/run/fit/{}", t.file)))?;
            let alive = ds_movers::box_clear(&a, &movers);
            let nearest = |a: &Splat| {
                let d = |i: usize| routes[i].nearest(&[a[0] as f64, a[1] as f64]).0;
                entries.iter().map(|e| e.0).min_by(|&i, &j| d(i).total_cmp(&d(j))).unwrap()
            };
            all.par_extend(a.into_par_iter().zip(alive).filter(|(a, alive)| *alive && (entries.len() == 1 || nearest(a) == *i)).map(|v| v.0));
        }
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
    map.rest.insert("windows".into(), json!(windows.iter().map(|w| w.1).collect::<Vec<_>>()));
    write_json(&out.join("map.json"), &map)
}
