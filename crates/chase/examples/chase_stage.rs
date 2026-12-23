//! stage <window workspace> <installation> <scene> <out> <t0> <t1> [t2 ...]: adjacent clips between the given
//! times, longer ones cut as in the pipeline, as `<out>/<n>`.
use ds_chase::*;
use ds_core::drive::Space;
use std::{path::{Path, PathBuf}, time::Instant};

fn main() -> anyhow::Result<()> {
    let v: Vec<String> = std::env::args().skip(1).collect();
    let [ws, install, scene, out, times @ ..] = &v[..] else { anyhow::bail!("see the first lines of this file") };
    let times = times.iter().map(|t| t.parse()).collect::<Result<Vec<f64>, _>>()?;
    let windows: Vec<[f64; 2]> = times.windows(2).map(|w| [w[0], w[1]]).collect();
    let tools = ds_ingest::Tools { ffmpeg: "ffmpeg".into(), cuda: false };
    let mut worker = ds_ai::Worker::start(Path::new(install))?;
    let mut previous: Option<PathBuf> = None;
    for (i, r) in schedule(&windows, Selection::All).iter().enumerate() {
        let (t, dir) = (Instant::now(), Path::new(out).join(i.to_string()));
        let e = render(&Space::new(ws), Path::new(scene), r.start, r.end, previous.as_deref(), &dir, &mut worker, &tools)?;
        println!("{} {:.1} s", serde_json::to_string(&e)?, t.elapsed().as_secs_f64());
        previous = Some(dir);
    }
    Ok(())
}
