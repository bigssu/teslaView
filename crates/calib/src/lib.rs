//! Camera rig calibration (port of pipeline/calib and pipeline/run/calibration.py).
//!
//! The first long enough drive of a car fits lenses, mounts and clocks. The result is stored and
//! reused; every later drive only checks it on stretches of road the fit has never seen.
mod check;
mod ground;
mod masks;
mod samples;
mod scene;

use anyhow::{bail, ensure, Context, Result};
use check::Check;
use ds_core::{
    car,
    drive::{Meta, Space, Windows},
    geom::{log, CameraSpec, Model, Pose, RigSpec, V3},
    util::{read_json, write_json_pretty},
    CAMS,
};
use scene::Scene;
use std::{fs, path::Path};

/// Median error of the held-out check, in pixels of a 1448 pixel wide picture, that no working
/// rig exceeds (three times the worst drive of the original's reference car).
const LIMIT: f64 = 5.4;

/// Put a verified rig into `calib/` of the workspace. `store` keeps the car's rig between drives:
/// `rig.json`, `check.json` and `masks/`. Masks found there without a rig are used as they are.
pub fn calibrate(ws: &Space, store: &Path) -> Result<()> {
    let meta: Meta = read_json(&ws.at("data/drive/meta.json"))?;
    for c in CAMS {
        ensure!(meta.sizes.contains_key(c), "the drive has no {c} camera; all six are needed");
    }
    fs::create_dir_all(store.join("masks"))?;
    let s = samples::Samples::load(ws)?;
    let (rig, check) = if store.join("rig.json").exists() {
        let rig: RigSpec = read_json(&store.join("rig.json"))?;
        for (n, c) in &rig.cameras {
            ensure!(meta.sizes[n] == [c.width, c.height], "the stored rig belongs to another picture size ({n}); calibrate again");
        }
        let old: Check = read_json(&store.join("check.json"))?;
        let new = check::check(ws, store, &rig, &s)?;
        let bad = new.worse_than(&old);
        write_json_pretty(&ws.at("work/calib/check.json"), &new)?;
        ensure!(bad.is_empty(), "the stored rig does not fit this drive ({}); calibrate again", bad.join(", "));
        (rig, new)
    } else {
        ensure!(
            s.train.len() >= 40,
            "too little driving to calibrate the cameras: only {} usable instants. Start with a drive of about two minutes with some turns",
            s.train.len()
        );
        let made = masks::write(ws, &store.join("masks"), &meta)?;
        let result = fit(ws, store, &meta, &s).and_then(|rig| {
            let new = check::check(ws, store, &rig, &s)?;
            write_json_pretty(&ws.at("work/calib/check.json"), &new)?;
            match new.pooled_px {
                Some(px) if px <= LIMIT => Ok((rig, new)),
                Some(px) => bail!("the calibration misses held-out landmarks by {px:.1} px; try another drive"),
                None => bail!("too little to see on the straight parts to check the calibration; try another drive, in daylight"),
            }
        });
        if result.is_err() {
            // A drive that cannot calibrate the cameras must not leave its masks to the next one.
            made.iter().try_for_each(fs::remove_file)?;
        }
        let (rig, new) = result?;
        // The rig last: it marks a complete calibration.
        write_json_pretty(&store.join("check.json"), &new)?;
        write_json_pretty(&store.join("rig.json"), &rig)?;
        (rig, new)
    };
    check.warnings.iter().for_each(|w| println!("calibration: {w}"));
    fs::create_dir_all(ws.at("calib/masks"))?;
    for c in CAMS {
        fs::copy(store.join("masks").join(format!("{c}.png")), ws.at(format!("calib/masks/{c}.png")))?;
    }
    write_json_pretty(&ws.at("calib/rig.json"), &rig)
}

fn fit(ws: &Space, store: &Path, meta: &Meta, s: &samples::Samples) -> Result<RigSpec> {
    let mut scene = Scene::new(ws, store, s.train.clone(), scene::nominal(meta))?;
    scene.run()?;
    let (axes, origin) = ground::gauge(ws, &scene)?;
    let mut rig = RigSpec { cameras: Default::default() };
    for (i, name) in CAMS.iter().enumerate() {
        let (c, [w, h]) = (&scene.cam[i], meta.sizes[*name]);
        let mount = scene.mount(i);
        let pose = Pose::new(axes.transpose() * mount.r, axes.tr_mul(&(mount.p - origin)));
        let turn = log(&(car::mount(i).transpose() * pose.r)).norm().to_degrees();
        let moved = (pose.p - V3::from(car::MOUNTS[i].1)).norm();
        let zoom = (c.p[0] / (car::FOCAL[i] * w as f64) - 1.).abs();
        println!("{name}: {turn:.1} deg, {moved:.2} m and {:.1}% zoom from the expected mount", zoom * 100.);
        ensure!(turn < 15. && moved < 0.6 && zoom < 0.25, "implausible calibration of {name}; try another drive");
        rig.cameras.insert(
            name.to_string(),
            CameraSpec {
                model: Model::Fisheye,
                width: w,
                height: h,
                params: c.p[..8].try_into()?,
                ego_cam: pose.rows(),
                time_offset_s: c.p[14],
                rs_readout_s: Some(c.p[15]),
                mask: format!("masks/{name}.png"),
            },
        );
    }
    Ok(rig)
}

fn moving(ws: &Space) -> Result<Vec<[f64; 2]>> {
    Ok(Windows::load(ws).context("inventory")?.moving)
}
