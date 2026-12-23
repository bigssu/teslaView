//! Road surface, exposure model and ground splats (port of pipeline/road and pipeline/photo).
pub mod field;
pub mod pairs;
pub mod plane;

mod fit;
mod ground;
mod photo;
mod poses;
mod tile;

pub use ground::ground;
pub use photo::photo;

use anyhow::{ensure, Context as _, Result};
use ds_core::{
    drive::Space,
    geom::{Camera, Rig, Trajectory, V2},
    npz::{write_npy, Array},
};
use ds_poses::{cameras, motion::{Inputs, Schedule}};
use plane::{pixel_to_ground, RoadView};

/// At most `max` of `n` indices, evenly random but always the same, in order.
fn pick(n: usize, max: usize) -> Vec<usize> {
    let key = |i: usize| {
        let mut x = (i as u64).wrapping_add(1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    };
    let mut all: Vec<usize> = (0..n).collect();
    if n > max {
        all.select_nth_unstable_by_key(max, |i| key(*i));
        all.truncate(max);
        all.sort_unstable();
    }
    all
}

/// Refine the trajectories of the poses stage on the road surface: replaces `poses/ego.npz` and
/// `poses/ego_causal.npz` by versions with the road plane under the car, and writes
/// `work/road/causal-lag.npy` and `maps/ground-work/*-height.npy`.
pub fn road(ws: &Space) -> Result<()> {
    let rig = Rig::load(&ws.at("calib/rig.json"))?;
    let (inp, s) = (Inputs::load(ws)?, Schedule::load(ws)?);
    let pairs = &pairs::build(ws, &cameras(&rig)?, &inp, &s)?;
    let x = fit::Context::new(ws, cameras(&rig)?, inp, s);
    let (used, sample): (Vec<_>, _) = (pairs.iter().filter(|p| !p.hold).collect(), x.sample(pairs));
    let (whole, live) = rayon::join(|| fit::batch(&x, &sample), || fit::causal(&x, &used));
    let (whole, (live, lag)) = (whole?, live?);
    ensure!(lag.iter().all(|v| *v <= 0.5), "a live road pose would be known more than half a second late");
    write_npy(&ws.at("work/road/causal-lag.npy"), &Array::new(&[lag.len()], &lag))?;
    for (name, f) in [("ego", &whole), ("ego_causal", &live)] {
        let v1 = Trajectory::load(&ws.at(format!("poses/{name}_v1.npz")))?;
        let causal = name == "ego_causal";
        let ride = poses::arena(&x, &v1, f, causal);
        let fitted = if causal { None } else { Some(poses::constrain(&x, &v1, &ride, f, &sample)?) };
        poses::write(&x, name, fitted.as_ref().unwrap_or(&ride.poses), &ride, f, pairs)?;
        let tr = Trajectory::load(&ws.at(format!("poses/{name}.npz")))?;
        check(&x.cams, &x.s, &tr, pairs).with_context(|| format!("poses/{name}.npz"))?;
        field::build(ws, &x.cams, &x.s, pairs, &tr, causal)?;
    }
    Ok(())
}

/// Held-out patches must survive the way to the road and back in every camera. At night a side camera may see no
/// lit road at all: it then keeps its neutral exposure.
fn check(cams: &[&Camera], s: &Schedule, tr: &Trajectory, pairs: &[pairs::Pair]) -> Result<()> {
    ensure!(tr.poses.iter().all(|p| (p.r.determinant() - 1.).abs() < 1e-8 && p.p.iter().all(|v| v.is_finite())), "invalid poses");
    let mut dark = vec![];
    for (c, cam) in cams.iter().enumerate() {
        let held: Vec<_> = pairs.iter().filter(|p| p.hold && p.a.c == c).map(|p| p.a).collect();
        let worst = held
            .iter()
            .step_by((held.len() / 100).max(1))
            .take(100)
            .filter_map(|a| {
                let (t, uv) = (s.tc[a.k][c], V2::from(a.uv.map(|v| v as f64)));
                let (g, ok) = pixel_to_ground(cam, tr, t, uv, 12.);
                let (back, seen, _) = RoadView::new(cam, tr, t).project(g.xy(), 12.);
                (ok && seen).then(|| (back - uv).norm())
            })
            .reduce(f64::max);
        let Some(worst) = worst else {
            dark.push(&cam.name[..]);
            continue;
        };
        ensure!(worst < 0.15, "camera {}: road transfer is off by {worst:.2} px", cam.name);
    }
    if !dark.is_empty() {
        println!("no road patches in {}", dark.join(", "));
    }
    ensure!(!dark.contains(&"front") && dark.len() <= 2, "too little road recognised in {}", dark.join(", "));
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn pick_is_ordered_and_spread() {
        assert_eq!(super::pick(5, 10), [0, 1, 2, 3, 4]);
        let v = super::pick(100_000, 1000);
        assert!(v.len() == 1000 && v.is_sorted());
        assert!((v.iter().sum::<usize>() as f64 / 1000. - 50_000.).abs() < 5000.);
    }
}
