//! cargo run --release -p ds-atlas --example atlas_stage -- <workspace> atlas | observed
fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let [ws, stage] = &a[..] else { anyhow::bail!("usage: stage <workspace> atlas|observed") };
    let ws = ds_core::drive::Space::new(ws);
    match &stage[..] {
        "atlas" => ds_atlas::atlas(&ws),
        "observed" => ds_atlas::observed_atlas(&ws.at("work/run/atlas")),
        s => anyhow::bail!("unknown stage {s}"),
    }
}
