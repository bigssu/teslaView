//! stage <window workspace> audit|sky|teacher...
use ds_core::drive::Space;
fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let ws = Space::new(&args[0]);
    for s in &args[1..] {
        let t = std::time::Instant::now();
        match s.as_str() {
            "audit" => ds_livemap::audit(&ws)?,
            "sky" => ds_livemap::sky(&ws)?,
            "teacher" => ds_livemap::teacher(&ws)?,
            _ => anyhow::bail!("unknown stage {s}"),
        }
        println!("{s} {:.1} s", t.elapsed().as_secs_f64());
    }
    Ok(())
}
