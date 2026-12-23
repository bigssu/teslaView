//! Solve a `problem.bin` of the original pipeline: trajectory <problem.bin> <solution.bin> [road.bin [rays.bin]]
//! Same command line as its `trajectory_ba`, to compare the two on the same problem.
use ds_solve::trajectory::*;
use std::{fs, time::Instant};

struct In(Vec<u8>, usize);
impl In {
    fn f<const N: usize>(&mut self) -> [f64; N] {
        std::array::from_fn(|_| {
            self.1 += 8;
            f64::from_le_bytes(self.0[self.1 - 8..self.1].try_into().unwrap())
        })
    }
    fn i<const N: usize>(&mut self) -> [i32; N] {
        std::array::from_fn(|_| {
            self.1 += 4;
            i32::from_le_bytes(self.0[self.1 - 4..self.1].try_into().unwrap())
        })
    }
}

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let mut p = In(fs::read(&a[0])?, 0);
    let [nf, np, no, ne, ns, iterations, _] = p.i::<7>();
    let mut b = Bundle { loss: p.f::<1>()[0], ..Default::default() };
    b.cams = (0..6).map(|_| p.f()).collect();
    b.knots = (0..nf).map(|_| p.f()).collect();
    b.prior = (0..nf).map(|_| p.f()).collect();
    b.points = (0..np).map(|_| p.f()).collect();
    b.edges = (0..ne)
        .map(|_| {
            let [a, b, dx, dy, yaw, dist, _] = p.f::<7>();
            Edge { a: a as u32, b: b as u32, dx, dy, yaw, dist }
        })
        .collect();
    b.smooth = (0..ns)
        .map(|_| {
            let [a, b, c, u, v] = p.f::<5>();
            Smooth { knots: [a as u32, b as u32, c as u32], dt: [u, v] }
        })
        .collect();
    b.obs = (0..no)
        .map(|_| {
            let [a, b, id, cam, alpha, x, y, yaw, u, v] = p.f::<10>();
            Obs { a: a as u32, b: b as u32, point: id as u32, cam: cam as u32, alpha, base: [x, y, yaw], uv: [u, v] }
        })
        .collect();
    if let Some(f) = a.get(2) {
        let mut r = In(fs::read(f)?, 0);
        b.road = (0..nf).map(|_| r.f()).collect();
    }
    if let Some(f) = a.get(3) {
        let mut r = In(fs::read(f)?, 0);
        let [n] = r.i::<1>();
        b.patches = (0..n)
            .map(|_| Patch { knots: r.i::<4>().map(|v| v as u32), sides: [r.f(), r.f()], inv_noise: r.f::<1>()[0] })
            .collect();
    }
    let t = Instant::now();
    let s = b.solve(iterations as usize)?;
    println!("{s:?} in {:.2} s", t.elapsed().as_secs_f64());
    let out: Vec<u8> = b.knots.iter().flatten().chain(b.points.iter().flatten()).flat_map(|v| v.to_le_bytes()).collect();
    fs::write(&a[1], out)?;
    Ok(())
}
