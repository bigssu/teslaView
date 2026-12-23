//! stage <workspace> fit | stage <drive workspace> merge <out> <window workspace>=<a>,<b>...
use anyhow::{bail, Context, Result};
use ds_core::drive::Space;
use std::{path::Path, time::Instant};

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let start = Instant::now();
    match a.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        [ws, "fit"] => ds_stitch::fit(&Space::new(ws))?,
        [base, "merge", out, ref windows @ ..] => {
            let window = |w: &&str| -> Result<_> {
                let (dir, span) = w.split_once('=').context("a window is <workspace>=<a>,<b>")?;
                let (a, b) = span.split_once(',').context("a span is <a>,<b>")?;
                Ok((Space::new(dir), [a.parse()?, b.parse()?]))
            };
            ds_stitch::merge(&Space::new(base), &windows.iter().map(window).collect::<Result<Vec<_>>>()?, Path::new(out))?
        }
        _ => bail!("usage: stage <workspace> fit | stage <drive workspace> merge <out> <window workspace>=<a>,<b>..."),
    }
    println!("{:.1} s", start.elapsed().as_secs_f64());
    Ok(())
}
