//! Run one stage: `stage <workspace> track|bake|removal [install directory]`.
use anyhow::{bail, Context, Result};
use ds_core::drive::Space;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let ws = Space::new(a.get(1).context("workspace?")?);
    match a.get(2).map(String::as_str) {
        Some("track") => ds_movers::track(&ws, &mut ds_ai::Worker::start(a.get(3).context("install directory?")?.as_ref())?),
        Some("bake") => ds_movers::bake(&ws),
        Some("removal") => ds_movers::removal(&ws),
        s => bail!("unknown stage {s:?}"),
    }
}
