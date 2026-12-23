//! Raised ground beside the carriageway (kerbs, islands) from parallax between road patches.
use crate::{pairs::Pair, plane::pixel_to_ground};
use anyhow::Result;
use ds_core::{
    drive::Space,
    geom::{Camera, Trajectory, V2},
    npz::{read_npy, write_npy, Array},
    util::median,
};
use ds_poses::motion::Schedule;
use std::collections::HashMap;

/// Side of a height cell in metres.
pub const CELL: f64 = 1.5;

/// Height over the road plane found for a cell, from time `t` on.
#[derive(Clone, Copy, Debug)]
pub struct Raised {
    pub cell: [i64; 2],
    pub t: f64,
    pub height: f64,
}

/// `maps/ground-work/<name>-height.npy`, ordered by time.
pub fn load(ws: &Space, name: &str) -> Result<Vec<Raised>> {
    let v = read_npy(&ws.at(format!("maps/ground-work/{name}-height.npy")))?.f64()?;
    Ok(v.chunks_exact(4).map(|r| Raised { cell: [r[0] as i64, r[1] as i64], t: r[2], height: r[3] }).collect())
}

/// `live` holds a result back until the pose of its last exposure is known.
pub fn build(ws: &Space, cams: &[&Camera], s: &Schedule, pairs: &[Pair], tr: &Trajectory, live: bool) -> Result<()> {
    let mut seen: Vec<(f64, V2, f64)> = vec![];
    for p in pairs.iter().filter(|p| p.score > 0.85) {
        let sides = [p.a, p.b].map(|s1| {
            let (cam, uv, tf) = (cams[s1.c], V2::from(s1.uv.map(|v| v as f64)), s.tc[s1.k][s1.c]);
            let t = cam.row_time(tf, uv.y);
            let e = tr.world_ego(t);
            let g = pixel_to_ground(cam, tr, tf, uv, 12.).0;
            let ray = g - e.apply(cam.ego_cam.p);
            (t, g.xy(), ray.xy() / ray.z, (g - e.p).dot(&e.r.column(1)).abs())
        });
        let [(ta, ga, sa, la), (tb, gb, sb, lb)] = sides;
        // Height at which the two rays pass closest.
        let (e, j) = (ga - gb, sa - sb);
        let z = -e.dot(&j) / j.norm_squared().max(1e-8);
        let good = j.norm_squared() > 5. && (e + j * z).norm() < 0.09 && la.min(lb) > 3.4 && z > 0.045 && z < 0.30;
        if good {
            seen.push((ta.max(tb) + if live { 0.5 } else { 0. }, (ga + sa * z + gb + sb * z) / 2., z));
        }
    }
    seen.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut cells: HashMap<[i64; 2], Vec<(f64, f64)>> = HashMap::new();
    let mut rows: Vec<f64> = vec![];
    for (t, xy, z) in seen {
        let key = [(xy.x / CELL).floor() as i64, (xy.y / CELL).floor() as i64];
        let o = cells.entry(key).or_default();
        if o.last().is_none_or(|l| (t - l.0).abs() > 0.09) {
            o.push((t, z));
        }
        if o.len() >= 3 && o[o.len() - 1].0 - o[0].0 > 0.45 {
            let zz: Vec<f64> = o.iter().map(|v| v.1).collect();
            let med = median(&zz);
            if median(&zz.iter().map(|v| (v - med).abs()).collect::<Vec<_>>()) < 0.032 {
                rows.extend([key[0] as f64, key[1] as f64, t, med]);
            }
        }
    }
    let name = if live { "live" } else { "stitched" };
    write_npy(&ws.at(format!("maps/ground-work/{name}-height.npy")), &Array::new(&[rows.len() / 4, 4], &rows))
}
