//! stage <workspace> fit [updates] | stage <drive workspace> merge <out> <window workspace>=<a>,<b>...
//! `fit` also writes the object splats after each step to `work/run/steps/<step>.ply`.
use anyhow::{bail, Context, Result};
use ds_core::{drive::Space, ply};
use std::{path::Path, time::Instant};

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let start = Instant::now();
    match a.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        [ws, "fit", ref updates @ ..] => {
            let ws = Space::new(ws);
            let updates = updates.first().map_or(Ok(1600), |n| n.parse())?;
            ds_stitch::fit_watched(&ws, updates, |step, objects| {
                let all: Vec<_> = objects.iter().flat_map(|o| &o.1).copied().collect();
                println!("{step}: {} splats after {:.1} s", all.len(), start.elapsed().as_secs_f64());
                ply::write(&ws.at(format!("work/run/steps/{step}.ply")), &all)
            })?;
        }
        [base, "merge", out, ref windows @ ..] => {
            let window = |w: &&str| -> Result<_> {
                let (dir, span) = w.split_once('=').context("a window is <workspace>=<a>,<b>")?;
                let (a, b) = span.split_once(',').context("a span is <a>,<b>")?;
                Ok((Space::new(dir), [a.parse()?, b.parse()?]))
            };
            ds_stitch::merge(&Space::new(base), &windows.iter().map(window).collect::<Result<Vec<_>>>()?, Path::new(out))?
        }
        _ => bail!("usage: stage <workspace> fit [updates] | stage <drive workspace> merge <out> <window workspace>=<a>,<b>..."),
    }
    println!("{:.1} s", start.elapsed().as_secs_f64());
    Ok(())
}
