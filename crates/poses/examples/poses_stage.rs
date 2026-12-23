//! stage <workspace>: run the trajectory stage.
fn main() -> anyhow::Result<()> {
    let ws = ds_core::drive::Space::new(std::env::args().nth(1).expect("workspace"));
    let t = std::time::Instant::now();
    ds_poses::run(&ws)?;
    println!("poses {:.1} s", t.elapsed().as_secs_f64());
    Ok(())
}
