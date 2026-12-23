//! Keyframes, segmentation masks and metric depth (port of pipeline/masks and pipeline/depth).
mod depth;
mod masks;
mod views;
pub use {depth::depth, masks::masks};

use anyhow::{ensure, Context, Result};
use ds_core::{drive::*, geom::Rig, util::*, CAMS};
use std::{
    fs,
    hash::{DefaultHasher, Hash, Hasher},
};

/// Width and height of every mask and depth map.
const GRID: (usize, usize) = (724, 469);

/// Python's round(v, digits).
fn round(v: f64, digits: usize) -> f64 {
    format!("{v:.digits$}").parse().unwrap()
}

/// `masks` and `depth` go on where an interrupted run stopped. This removes the `parts` of `dir` that came from
/// another calibration, other keyframes, other `inputs` or another version of the program.
fn remove_stale(ws: &Space, rig: &Rig, dir: &str, parts: &[&str], inputs: &[&str]) -> Result<()> {
    let mut hash = DefaultHasher::new();
    env!("CARGO_PKG_VERSION").hash(&mut hash);
    CAMS.iter().for_each(|cam| rig[*cam].mask.hash(&mut hash));
    let frames = CAMS.map(|cam| format!("data/drive/cams/{cam}.json"));
    for file in ["calib/rig.json", "depth/keyframes.json"].iter().chain(inputs).copied().chain(frames.iter().map(|f| &f[..])) {
        fs::read(ws.at(file)).ok().hash(&mut hash);
    }
    let (now, mark) = (format!("{:016x}", hash.finish()), ws.at(format!("{dir}/inputs")));
    if fs::read_to_string(&mark).is_ok_and(|before| before != now) {
        for part in parts.iter().map(|p| ws.at(format!("{dir}/{p}"))).filter(|p| p.exists()) {
            fs::remove_dir_all(&part).with_context(|| format!("clear {}", part.display()))?;
        }
    }
    write_atomic(&mark, now.as_bytes())
}

/// Front frames at least `step` metres of travel apart within the moving intervals, and the frame of every
/// other camera nearest in time to each. Writes `depth/keyframes.json`.
pub fn keyframes(ws: &Space, step: f64) -> Result<()> {
    let (moving, tl) = (Windows::load(ws)?.moving, Timeline::load(ws)?);
    let front = Frames::load(ws, "front")?;
    let mut keys: Vec<Keyframe> = vec![];
    for [a, b] in moving {
        // The first poses are released 0.65 s after the first telemetry sample.
        let a = a.max(tl.t[0] + 0.65);
        let mut last = keys.iter().rev().find(|k| k.t < a).map(|k| k.odo);
        for f in front.0.iter().filter(|f| f.t >= a && f.t <= b) {
            let odo = tl.odo_at(f.t);
            if last.is_none_or(|l| odo - l >= step) {
                last = Some(odo);
                keys.push(Keyframe { n: f.n, t: f.t, t_key: f.t, odo: round(odo, 3), speed: round(tl.speed_at(f.t), 2), kind: "distance".into() });
            }
        }
    }
    keys.sort_by_key(|k| k.n);
    keys.dedup_by_key(|k| k.n);
    ensure!(!keys.is_empty(), "the drive has no moving interval to take keyframes from");
    let mut out = Keyframes::default();
    for cam in CAMS {
        let table = Frames::load(ws, cam)?;
        let mut rows: Vec<Keyframe> = keys
            .iter()
            .map(|k| {
                let f = table.nearest(k.t);
                Keyframe { n: f.n, t: f.t, ..k.clone() }
            })
            .collect();
        rows.dedup_by_key(|k| k.n);
        out.frames.insert(cam.into(), rows);
    }
    write_json_pretty(&ws.at("depth/keyframes.json"), &out)?;
    if ws.base.is_none() {
        write_json_pretty(&ws.at("work/run/preview-keys.json"), &out)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ds_core::{geom::*, img::*, npz::Npz};

    /// 10 m/s, 20 frames a second, side cameras 10 ms late, two moving intervals.
    #[test]
    fn keyframes_are_a_step_apart_in_every_camera() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("ds-perceive-{}", std::process::id()));
        let ws = Space::new(&dir);
        let t: Vec<f64> = (0..=100).map(|i| i as f64 * 0.1).collect();
        let x: Vec<f64> = t.iter().map(|t| t * 10.).collect();
        let (zero, speed) = (vec![0.; t.len()], vec![10.; t.len()]);
        let n = [t.len()];
        Npz::default().with("t", &n, &t).with("x", &n, &x).with("y", &n, &zero).with("yaw", &n, &zero).with("speed", &n, &speed).save(&ws.at("data/drive/timeline.npz"))?;
        write_json(&ws.at("inventory.json"), &Windows { moving: vec![[0., 2.], [3., 4.]], windows: vec![], window: [0., 10.] })?;
        for cam in CAMS {
            let late = if cam == "front" { 0. } else { 0.01 };
            let frame = |n: usize| Frame { n, idx: n, pts: 0., clip: String::new(), sei: Sei::default(), t: n as f64 * 0.05 + late, ego_x: 0., ego_y: 0., ego_yaw: 0., ego_speed: 10. };
            write_json(&ws.at(format!("data/drive/cams/{cam}.json")), &(0..200).map(frame).collect::<Vec<_>>())?;
        }
        keyframes(&ws, 1.75)?;
        let k = Keyframes::load(&ws)?;
        assert!(ws.at("work/run/preview-keys.json").exists());
        fs::remove_dir_all(&dir)?;
        let n = |cam: &str| k.frames[cam].iter().map(|f| f.n).collect::<Vec<_>>();
        // From 0.65 s, half a metre per frame, so every fourth frame.
        assert_eq!(n("front"), [13, 17, 21, 25, 29, 33, 37, 60, 64, 68, 72, 76, 80]);
        assert_eq!(n("front"), n("back"));
        assert_eq!((k.frames["back"][0].t, k.frames["back"][0].t_key), (13. * 0.05 + 0.01, 13. * 0.05));
        Ok(())
    }

    #[test]
    fn outputs_of_other_inputs_are_removed() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("ds-perceive-stale-{}", std::process::id()));
        let ws = Space::new(&dir);
        write_png(&ws.at("calib/m.png"), &Img::from_vec(4, 4, 1, vec![255; 16]))?;
        let ego_cam = std::array::from_fn(|i| std::array::from_fn(|j| (i == j) as u8 as f64));
        let spec = CameraSpec { model: Model::Fisheye, width: 4, height: 4, params: [2., 2., 2., 2., 0., 0., 0., 0.], ego_cam, time_offset_s: 0., rs_readout_s: None, mask: "m.png".into() };
        write_json(&ws.at("calib/rig.json"), &RigSpec { cameras: CAMS.map(|c| (c.into(), spec.clone())).into() })?;
        let rig = Rig::load(&ws.at("calib/rig.json"))?;
        // Whether a file of an earlier run is still there after a start with these inputs.
        let survives = |poses: &str| -> Result<bool> {
            write_atomic(&ws.at("masks/dyn/a"), b"")?;
            write_atomic(&ws.at("poses"), poses.as_bytes())?;
            remove_stale(&ws, &rig, "masks", &["sky", "dyn"], &["poses"])?;
            Ok(ws.at("masks/dyn/a").exists())
        };
        assert_eq!([survives("1")?, survives("1")?, survives("2")?, survives("2")?], [true, true, false, true]);
        fs::remove_dir_all(&dir)?;
        Ok(())
    }
}
