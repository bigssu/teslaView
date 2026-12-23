//! Run one stage on a workspace: `stage <workspace> keyframes|masks|depth [step | install directory with ai/worker.py]`.
use anyhow::{bail, Result};
use ds_core::drive::Space;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [ws, stage, rest @ ..] = &args[..] else { bail!("usage: stage <workspace> <stage> [option]") };
    let ws = Space::new(ws);
    let worker = || ds_ai::Worker::start(rest.first().map_or(".", |s| s).as_ref());
    let start = std::time::Instant::now();
    match stage.as_str() {
        "keyframes" => ds_perceive::keyframes(&ws, rest.first().map_or(Ok(1.75), |s| s.parse())?)?,
        "masks" => ds_perceive::masks(&ws, &mut worker()?)?,
        "depth" => ds_perceive::depth(&ws, &mut worker()?)?,
        _ => bail!("unknown stage {stage}"),
    }
    eprintln!("{stage}: {:.2} s", start.elapsed().as_secs_f64());
    Ok(())
}
