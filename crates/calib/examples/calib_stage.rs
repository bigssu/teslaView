//! stage <workspace> <store>: calibrate, or check the stored rig.
fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let t = std::time::Instant::now();
    ds_calib::calibrate(&ds_core::drive::Space::new(&a[0]), a[1].as_ref())?;
    println!("calibration {:.1} s", t.elapsed().as_secs_f64());
    Ok(())
}
