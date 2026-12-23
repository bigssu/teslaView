//! stage <workspace> <road|refine|photo|ground>: run one stage without the runner.
use ds_core::drive::Space;
fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let ws = Space::new(&a[1]);
    let t = std::time::Instant::now();
    match a[2].as_str() {
        "road" => ds_road::road(&ws)?,
        // The rest of `road` on the patches in work/road/pairs.npy.
        "refine" => ds_road::refine(&ws, &ds_road::pairs::load(&ws)?)?,
        "photo" => ds_road::photo(&ws)?,
        "ground" => ds_road::ground(&ws)?,
        s => anyhow::bail!("unknown stage {s}"),
    }
    println!("{} {:.2} s", a[2], t.elapsed().as_secs_f64());
    Ok(())
}
