//! rig <problem.txt> <solution.bin>: same files as the original's pipeline/calib/ba.cpp.
use ds_solve::rig::*;
use std::{fs, time::Instant};

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let text = fs::read_to_string(&a[0])?;
    let mut it = text.split_ascii_whitespace().map(|v| v.parse::<f64>().unwrap());
    let mut num = || it.next().unwrap();
    let [nc, nf, np, no, iterations] = std::array::from_fn(|_| num() as usize);
    let loss = num();
    let mode = num() as usize;
    num();
    let ne = num() as usize;
    let mut b = Bundle::default();
    for _ in 0..nc {
        let p = std::array::from_fn(|_| num());
        let mount = std::array::from_fn(|_| num());
        let mean = std::array::from_fn(|_| num());
        let sigma = std::array::from_fn(|_| num());
        b.cameras.push(Camera { p, mount, mean, sigma, height: num() });
    }
    for _ in 0..nf {
        let base = std::array::from_fn(|_| num());
        let p = std::array::from_fn(|_| num());
        b.frames.push(Frame { base, p, sigma: std::array::from_fn(|_| num()) });
    }
    for _ in 0..ne {
        let [a, c, dx, dy, yaw, dist, s0, s1] = std::array::from_fn(|_| num());
        b.motion.push(Motion { a: a as u32, b: c as u32, dx, dy, yaw, dist, sigma: [s0, s1] });
    }
    for _ in 0..np {
        b.points.push(std::array::from_fn(|_| num()));
    }
    for _ in 0..no {
        let [k, c, p, dt, u, v] = std::array::from_fn(|_| num());
        b.obs.push(Obs { frame: k as u32, cam: c as u32, point: p as u32, dt, uv: [u, v] });
    }
    let t = Instant::now();
    let s = b.solve(iterations, loss, [Free::Geometry, Free::Timing, Free::Nothing][mode])?;
    println!("{} iterations, cost {:.6e} -> {:.6e}, {:.2} s", s.iterations, s.initial_cost, s.final_cost, t.elapsed().as_secs_f64());
    let out = b.cameras.iter().flat_map(|c| c.p).chain(b.frames.iter().flat_map(|f| f.p)).chain(b.points.iter().flatten().copied());
    fs::write(&a[1], out.flat_map(f64::to_le_bytes).collect::<Vec<u8>>())?;
    Ok(())
}
