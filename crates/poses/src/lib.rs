//! Whole-drive trajectory from features and telemetry (port of pipeline/poses).
pub mod motion;

mod causal;
pub mod offline;
mod tracks;
mod wide;

use anyhow::Result;
use ds_core::{
    drive::Space,
    geom::{Camera, Rig},
    CAMS,
};

/// Rig cameras in `CAMS` order.
pub fn cameras(rig: &Rig) -> Result<Vec<&Camera>> {
    use anyhow::Context;
    CAMS.iter().map(|n| rig.get(n).with_context(|| format!("rig has no camera {n}"))).collect()
}

/// Write `poses/ego.npz` (whole-drive fit), `poses/ego_causal.npz` (past frames only), and the
/// observations and landmarks the road and depth stages reuse. `poses/*_v1.npz` keep this stage's version.
pub fn run(ws: &Space) -> Result<()> {
    let rig = Rig::load(&ws.at("calib/rig.json"))?;
    let cams = cameras(&rig)?;
    let inp = motion::Inputs::load(ws)?;
    let s = tracks::schedule(ws, &inp)?;
    println!("{} instants to track", s.ix.len());
    let (lk, cross) = rayon::join(|| tracks::run(ws, &cams, &s), || wide::run(ws, &cams, &inp, &s));
    let (lk, cross) = (lk?, cross?);
    let corr = causal::run(ws, &cams, &inp, &s, &lk)?;
    offline::run(ws, &cams, &inp, &s, &lk, cross, corr)?;
    // The road stage starts from these and replaces the others.
    for n in ["ego", "ego_causal"] {
        std::fs::copy(ws.at(format!("poses/{n}.npz")), ws.at(format!("poses/{n}_v1.npz")))?;
    }
    Ok(())
}
