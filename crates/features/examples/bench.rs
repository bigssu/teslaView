//! bench <picture a> <picture b> <mask>: match two pictures; compare with exhaustive search.
use ds_core::img::read_gray;
use ds_features::*;
use std::{collections::HashSet, time::Instant};
fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let mask = read_gray(a[2].as_ref())?;
    let t = Instant::now();
    let [f, g] = [0, 1].map(|i| extract(&read_gray(a[i].as_ref()).unwrap(), &mask, 1600, [1.; 2]));
    println!("extract {:.0} ms", t.elapsed().as_secs_f64() * 500.);
    let dist = |x: &[u8; 128], y: &[u8; 128]| x.iter().zip(y).map(|(a, b)| (*a as i32 - *b as i32).pow(2)).sum::<i32>();
    let exact: HashSet<[u32; 2]> = f.d.iter().enumerate().filter_map(|(i, d)| {
        let mut v: Vec<(i32, u32)> = g.d.iter().enumerate().map(|(j, e)| (dist(d, e), j as u32)).collect();
        v.sort_unstable();
        ((v[0].0 as f32) < 0.75 * 0.75 * v[1].0 as f32).then_some([i as u32, v[0].1])
    }).collect();
    let t = Instant::now();
    let m = matches(&f, &g, 0.75);
    let ms = t.elapsed().as_secs_f64() * 1e3;
    println!("{} exact, {} fast, {} common, {ms:.1} ms; verified {}", exact.len(), m.len(), m.iter().filter(|v| exact.contains(*v)).count(), verified(&f, &g, 0.75, 3., 650).len());
    let t = Instant::now();
    (0..10).for_each(|_| drop(verified(&f, &g, 0.75, 3., 650)));
    println!("match and verify {:.1} ms", t.elapsed().as_secs_f64() * 100.);
    Ok(())
}
