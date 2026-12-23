//! Dense optical flow between two small gray images: cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 2, 13, 3, 5, 1.1, 0).
use ds_core::{
    cv::{gaussian_n, resize_linear},
    img::{Gray, ImgF},
};

const LEVELS: u32 = 2;
/// Half the averaging window of the displacement equations.
const HALF: isize = 6;
const ITERATIONS: usize = 3;
/// Radius and deviation of the local quadratic fits.
const N: usize = 5;
const SIGMA: f64 = 1.1;

/// Quadratic fit b1 x + b2 y + a11 x^2 + a22 y^2 + a12 xy around every pixel, stored (y, x, yy, xx, xy).
fn expand(m: &ImgF) -> Vec<[f32; 5]> {
    let (w, h) = (m.w, m.h);
    let mut g: Vec<f64> = (0..=N).map(|x| (-((x * x) as f64) / (2. * SIGMA * SIGMA)).exp()).collect();
    let total = g[0] + 2. * g[1..].iter().sum::<f64>();
    g.iter_mut().for_each(|v| *v /= total);
    let moment = |p: i32| 2. * (1..=N).map(|x| g[x] * (x as f64).powi(p)).sum::<f64>();
    let (m2, m4) = (moment(2), moment(4));
    // Inverse of the normal matrix of [1, x, y, x^2, y^2, xy] under separable weights of unit sum.
    let (xx, xy) = (1. / (m4 - m2 * m2), 1. / (m2 * m2));
    let k: Vec<[f64; 3]> = (0..=N).map(|x| [g[x], x as f64 * g[x], (x * x) as f64 * g[x]]).collect();
    let mut out = vec![[0f32; 5]; w * h];
    let mut row = vec![[0f64; 3]; w + 2 * N];
    for y in 0..h {
        for x in 0..w {
            let c = m.at(x, y) as f64;
            let mut r = [c * k[0][0], 0., 0.];
            for (d, k) in k.iter().enumerate().skip(1) {
                let (a, b) = (m.at(x, y.saturating_sub(d)) as f64, m.at(x, (y + d).min(h - 1)) as f64);
                r[0] += k[0] * (a + b);
                r[1] += k[1] * (b - a);
                r[2] += k[2] * (a + b);
            }
            row[N + x] = r;
        }
        for d in 0..N {
            row[d] = row[N];
            row[N + w + d] = row[N + w - 1];
        }
        for x in 0..w {
            let c = row[N + x];
            let (mut one, mut bx, mut by, mut cxx, mut cyy, mut cxy) = (c[0] * k[0][0], 0., c[1] * k[0][0], 0., c[2] * k[0][0], 0.);
            for (d, k) in k.iter().enumerate().skip(1) {
                let (a, b) = (row[N + x - d], row[N + x + d]);
                one += (a[0] + b[0]) * k[0];
                bx += (b[0] - a[0]) * k[1];
                cxx += (a[0] + b[0]) * k[2];
                by += (a[1] + b[1]) * k[0];
                cxy += (b[1] - a[1]) * k[1];
                cyy += (a[2] + b[2]) * k[0];
            }
            out[y * w + x] = [by / m2, bx / m2, (cyy - m2 * one) * xx, (cxx - m2 * one) * xx, cxy * xy].map(|v| v as f32);
        }
    }
    out
}

/// Normal equations of the displacement at every pixel: g11, g12, g22, h1, h2.
fn equations(a: &[[f32; 5]], b: &[[f32; 5]], flow: &[[f32; 2]], w: usize, h: usize) -> Vec<[f32; 5]> {
    let rim = |i: usize, n: usize| [0.14, 0.14, 0.4472, 0.4472, 0.4472, 1.][i.min(n - 1 - i).min(5)];
    (0..w * h)
        .map(|i| {
            let (x, y, [dx, dy]) = (i % w, i / w, flow[i]);
            let (fx, fy) = (x as f32 + dx, y as f32 + dy);
            let (x1, y1) = (fx.floor(), fy.floor());
            let (u, v, r0) = (fx - x1, fy - y1, a[i]);
            let mut r = [0., 0., r0[2], r0[3], r0[4] * 0.5];
            if x1 >= 0. && y1 >= 0. && x1 < (w - 1) as f32 && y1 < (h - 1) as f32 {
                let j = y1 as usize * w + x1 as usize;
                let s: [f32; 5] = std::array::from_fn(|k| (1. - u) * (1. - v) * b[j][k] + u * (1. - v) * b[j + 1][k] + (1. - u) * v * b[j + w][k] + u * v * b[j + w + 1][k]);
                r = [s[0], s[1], (r0[2] + s[2]) * 0.5, (r0[3] + s[3]) * 0.5, (r0[4] + s[4]) * 0.25];
            }
            let [_, _, r4, r5, r6] = r;
            let r2 = (r0[0] - r[0]) * 0.5 + r4 * dy + r6 * dx;
            let r3 = (r0[1] - r[1]) * 0.5 + r6 * dy + r5 * dx;
            let s = rim(x, w) * rim(y, h);
            [r4 * r4 + r6 * r6, (r4 + r5) * r6, r5 * r5 + r6 * r6, r4 * r2 + r6 * r3, r6 * r2 + r5 * r3].map(|v| v * s * s)
        })
        .collect()
}

/// Average the equations over the window and solve for (x, y) displacements.
fn solve(m: &[[f32; 5]], w: usize, h: usize) -> Vec<[f32; 2]> {
    let clamp = |i: isize, n: usize| i.clamp(0, n as isize - 1) as usize;
    let mut out = Vec::with_capacity(w * h);
    let mut col = vec![[0f64; 5]; w];
    let add = |s: &mut [f64; 5], v: [f64; 5], k: f64| (0..5).for_each(|c| s[c] += k * v[c]);
    for y in 0..h as isize {
        let rows = if y == 0 { (-HALF..=HALF).map(|d| (d, 1.)).collect() } else { vec![(y + HALF, 1.), (y - HALF - 1, -1.)] };
        for (r, k) in rows {
            let r = clamp(r, h) * w;
            col.iter_mut().zip(&m[r..r + w]).for_each(|(s, v)| add(s, v.map(|x| x as f64), k));
        }
        let mut s = [0f64; 5];
        (-HALF..=HALF).for_each(|d| add(&mut s, col[clamp(d, w)], 1.));
        for x in 0..w as isize {
            if x > 0 {
                add(&mut s, col[clamp(x + HALF, w)], 1.);
                add(&mut s, col[clamp(x - HALF - 1, w)], -1.);
            }
            let [g11, g12, g22, h1, h2] = s.map(|v| v / ((2 * HALF + 1) * (2 * HALF + 1)) as f64);
            let d = 1. / (g11 * g22 - g12 * g12 + 1e-3);
            out.push([((g11 * h2 - g12 * h1) * d) as f32, ((g22 * h1 - g12 * h2) * d) as f32]);
        }
    }
    out
}

/// Displacement from `a` to `b` at every pixel.
pub fn farneback(a: &Gray, b: &Gray) -> Vec<[f32; 2]> {
    let (a, b) = (a.map(|v| v as f32), b.map(|v| v as f32));
    let mut flow: Option<ImgF> = None;
    for level in (0..=LEVELS).rev() {
        let scale = 0.5f64.powi(level as i32);
        let (w, h) = ((a.w as f64 * scale).round_ties_even() as usize, (a.h as f64 * scale).round_ties_even() as usize);
        let sigma = (1. / scale - 1.) * 0.5;
        let n = ((sigma * 5.).round_ties_even() as usize | 1).max(3);
        let [ra, rb] = [&a, &b].map(|m| expand(&resize_linear(&gaussian_n(m, n, sigma), w, h)));
        let mut f = flow.map_or(vec![[0.; 2]; w * h], |p| resize_linear(&p, w, h).data.as_chunks().0.iter().map(|v: &[f32; 2]| v.map(|x| x * 2.)).collect());
        for _ in 0..ITERATIONS {
            f = solve(&equations(&ra, &rb, &f, w, h), w, h);
        }
        flow = Some(ImgF::from_vec(w, h, 2, f.into_flattened()));
    }
    flow.unwrap().data.as_chunks().0.to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ds_core::img::Img;
    #[test]
    fn recovers_a_shift() {
        let f = |x: f32, y: f32| ((x * 0.21).sin() * (y * 0.17).cos() * 60. + ((x + 2. * y) * 0.07).sin() * 50. + 120.) as u8;
        let im = |dx: f32, dy: f32| Img::from_vec(160, 120, 1, (0..160 * 120).map(|i| f((i % 160) as f32 - dx, (i / 160) as f32 - dy)).collect());
        let v = farneback(&im(0., 0.), &im(1.5, -0.75));
        for (x, y) in [(40, 40), (80, 60), (120, 90)] {
            let [dx, dy] = v[y * 160 + x];
            assert!((dx - 1.5).abs() < 0.1 && (dy + 0.75).abs() < 0.1, "{dx} {dy}");
        }
    }
}
