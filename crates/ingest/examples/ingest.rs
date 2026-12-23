//! ingest <footage> <workspace> [t0 t1]: inventory and ingest without the runner.
use ds_ingest::*;
fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let bounds = (a.len() > 3).then(|| [a[2].parse().unwrap(), a[3].parse().unwrap()]);
    let root = std::path::Path::new(&a[1]);
    let t = std::time::Instant::now();
    let inv = inventory(&footage(a[0].as_ref())?, bounds)?;
    ds_core::util::write_json(&root.join("inventory.json"), &inv)?;
    println!("inventory {:.2} s", t.elapsed().as_secs_f64());
    ingest(root, &inv, &Tools { ffmpeg: "ffmpeg".into(), cuda: std::env::var_os("CUDA").is_some() })?;
    println!("total {:.2} s", t.elapsed().as_secs_f64());
    Ok(())
}
