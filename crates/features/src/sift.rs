//! SIFT as in OpenCV (cv2.SIFT_create with enable_precise_upscale), so that thresholds and
//! feature counts keep their meaning.
use ds_core::{
    cv::{gaussian, reflect},
    img::{Gray, ImgF},
};
use rayon::prelude::*;
use std::f32::consts::TAU;

const LAYERS: usize = 3;
const SIGMA: f64 = 1.6;
const BORDER: usize = 5;

struct Key {
    /// Position and scale in pixels of the doubled picture.
    x: f32,
    y: f32,
    size: f32,
    response: f32,
    /// Radians.
    angle: f32,
    octave: usize,
    layer: usize,
}

/// Doubled picture whose pixel (2x, 2y) is pixel (x, y) of the input.
fn upscale(m: &Gray) -> ImgF {
    let (w, h) = (m.w, m.h);
    let mut o = ImgF::new(2 * w, 2 * h, 1);
    o.data.par_chunks_mut(2 * w).enumerate().for_each(|(y, row)| {
        let (a, b) = (m.row(y / 2), m.row(reflect((y / 2 + y % 2) as isize, h)));
        for x in 0..w {
            let n = reflect(x as isize + 1, w);
            let (p, q) = ((a[x] as f32 + b[x] as f32) * 0.5, (a[n] as f32 + b[n] as f32) * 0.5);
            row[2 * x] = p;
            row[2 * x + 1] = (p + q) * 0.5;
        }
    });
    o
}

fn halve(m: &ImgF) -> ImgF {
    let (w, h) = (m.w / 2, m.h / 2);
    ImgF::from_vec(w, h, 1, (0..h).flat_map(|y| (0..w).map(move |x| m.at(2 * x, 2 * y))).collect())
}

/// Angle in [0, 2 pi).
#[inline]
fn angle(y: f32, x: f32) -> f32 {
    let (ax, ay) = (x.abs(), y.abs());
    let c = ax.min(ay) / (ax.max(ay) + f32::MIN_POSITIVE);
    let c2 = c * c;
    // OpenCV's fastAtan2 polynomial, exact to 0.3 degrees.
    let a = (((-0.044_326_555 * c2 + 0.155_578_65) * c2 - 0.325_808_4) * c2 + 0.999_787_84) * c;
    let a = if ax >= ay { a } else { TAU / 4. - a };
    let a = if x < 0. { TAU / 2. - a } else { a };
    if y < 0. { TAU - a } else { a }
}

/// Sub-pixel position of an extremum; None if it is unstable, weak or on an edge.
fn refine(dog: &[ImgF], mut l: usize, mut x: usize, mut y: usize, contrast: f32, edge: f32) -> Option<(Key, usize, usize)> {
    let s = 1. / 255.;
    let (w, h) = (dog[0].w, dog[0].h);
    let mut step = [0f32; 3];
    for turn in 0..=5 {
        if turn == 5 {
            return None;
        }
        let v = |dl: isize, dy: isize, dx: isize| dog[(l as isize + dl) as usize].at((x as isize + dx) as usize, (y as isize + dy) as usize) * s;
        let c = v(0, 0, 0);
        let g = [(v(0, 0, 1) - v(0, 0, -1)) * 0.5, (v(0, 1, 0) - v(0, -1, 0)) * 0.5, (v(1, 0, 0) - v(-1, 0, 0)) * 0.5];
        let xx = v(0, 0, 1) + v(0, 0, -1) - 2. * c;
        let yy = v(0, 1, 0) + v(0, -1, 0) - 2. * c;
        let ss = v(1, 0, 0) + v(-1, 0, 0) - 2. * c;
        let xy = (v(0, 1, 1) - v(0, 1, -1) - v(0, -1, 1) + v(0, -1, -1)) * 0.25;
        let xs = (v(1, 0, 1) - v(1, 0, -1) - v(-1, 0, 1) + v(-1, 0, -1)) * 0.25;
        let ys = (v(1, 1, 0) - v(1, -1, 0) - v(-1, 1, 0) + v(-1, -1, 0)) * 0.25;
        let sol = nalgebra::Matrix3::new(xx, xy, xs, xy, yy, ys, xs, ys, ss).lu().solve(&nalgebra::Vector3::from(g))?;
        step = [-sol.x, -sol.y, -sol.z];
        if step.iter().all(|v| v.abs() < 0.5) {
            let value = c + 0.5 * (g[0] * step[0] + g[1] * step[1] + g[2] * step[2]);
            let (tr, det) = (xx + yy, xx * yy - xy * xy);
            if value.abs() * (LAYERS as f32) < contrast || det <= 0. || tr * tr * edge >= (edge + 1.).powi(2) * det {
                return None;
            }
            let key = Key {
                x: x as f32 + step[0],
                y: y as f32 + step[1],
                size: SIGMA as f32 * 2f32.powf((l as f32 + step[2]) / LAYERS as f32),
                response: value.abs(),
                angle: 0.,
                octave: 0,
                layer: l,
            };
            return Some((key, x, y));
        }
        if step.iter().any(|v| !v.is_finite() || v.abs() > 1e6) {
            return None;
        }
        let go = |p: usize, d: f32| p as isize + d.round_ties_even() as isize;
        let (nx, ny, nl) = (go(x, step[0]), go(y, step[1]), go(l, step[2]));
        let inside = |v: isize, n: usize| v >= BORDER as isize && v < (n - BORDER) as isize;
        if !(1..=LAYERS as isize).contains(&nl) || !inside(nx, w) || !inside(ny, h) {
            return None;
        }
        (x, y, l) = (nx as usize, ny as usize, nl as usize);
    }
    unreachable!("the loop returns, last step {step:?}")
}

/// Dominant gradient directions around a pixel.
fn directions(m: &ImgF, x: usize, y: usize, scale: f32) -> Vec<f32> {
    const N: usize = 36;
    let r = (4.5 * scale).round_ties_even() as isize;
    let k = -1. / (2. * (1.5 * scale).powi(2));
    let mut t = [0f32; N];
    for j in (y as isize - r).max(1)..=(y as isize + r).min(m.h as isize - 2) {
        let (up, row, down) = (m.row(j as usize - 1), m.row(j as usize), m.row(j as usize + 1));
        for i in (x as isize - r).max(1)..=(x as isize + r).min(m.w as isize - 2) {
            let c = i as usize;
            let (dx, dy) = (row[c + 1] - row[c - 1], up[c] - down[c]);
            let d2 = ((i - x as isize).pow(2) + (j - y as isize).pow(2)) as f32;
            let bin = (angle(dy, dx) * (N as f32 / TAU)).round_ties_even() as usize % N;
            t[bin] += (d2 * k).exp() * (dx * dx + dy * dy).sqrt();
        }
    }
    let at = |i: usize, d: usize| t[(i + N + d - 2) % N];
    let hist: [f32; N] = std::array::from_fn(|i| (at(i, 0) + at(i, 4)) / 16. + (at(i, 1) + at(i, 3)) / 4. + at(i, 2) * 0.375);
    let top = hist.iter().fold(0f32, |a, b| a.max(*b)) * 0.8;
    (0..N)
        .filter_map(|j| {
            let (a, b, c) = (hist[(j + N - 1) % N], hist[j], hist[(j + 1) % N]);
            (b > a && b > c && b >= top).then(|| {
                let bin = (j as f32 + 0.5 * (a - c) / (a - 2. * b + c)).rem_euclid(N as f32);
                bin * (TAU / N as f32)
            })
        })
        .collect()
}

/// 4 x 4 x 8 gradient histogram in the direction and scale of the key.
fn describe(m: &ImgF, k: &Key, x: f32, y: f32, scale: f32) -> [f32; 128] {
    const D: usize = 4;
    const N: usize = 8;
    let width = 3. * scale;
    let r = ((width * 2f32.sqrt() * (D as f32 + 1.) * 0.5).round_ties_even() as isize).min((m.w as f32).hypot(m.h as f32) as isize);
    let (px, py) = (x.round_ties_even() as isize, y.round_ties_even() as isize);
    // Angles are counter-clockwise while y points down in the picture.
    let (s, c) = k.angle.sin_cos();
    let (s, c) = (s / width, c / width);
    let mut hist = [0f32; (D + 2) * (D + 2) * (N + 2)];
    for i in (1 - py).max(-r)..=(m.h as isize - 2 - py).min(r) {
        let j = (py + i) as usize;
        let (up, row, down) = (m.row(j - 1), m.row(j), m.row(j + 1));
        for d in (1 - px).max(-r)..=(m.w as isize - 2 - px).min(r) {
            let (fx, fy) = (d as f32, i as f32);
            let (cr, rr) = (fx * c - fy * s, fx * s + fy * c);
            let (rb, cb) = (rr + 1.5, cr + 1.5);
            if !(rb > -1. && rb < D as f32 && cb > -1. && cb < D as f32) {
                continue;
            }
            let q = (px + d) as usize;
            let (dx, dy) = (row[q + 1] - row[q - 1], up[q] - down[q]);
            let mag = (dx * dx + dy * dy).sqrt() * ((cr * cr + rr * rr) * -0.125).exp();
            let ob = (angle(dy, dx) - k.angle) * (N as f32 / TAU);
            let (r0, c0, o0) = (rb.floor(), cb.floor(), ob.floor());
            let (fr, fc, fo) = (rb - r0, cb - c0, ob - o0);
            let o = (o0 as isize).rem_euclid(N as isize) as usize;
            let base = ((r0 as isize + 1) as usize * (D + 2) + (c0 as isize + 1) as usize) * (N + 2) + o;
            for (row, wr) in [(0, 1. - fr), (D + 2, fr)] {
                for (col, wc) in [(0, 1. - fc), (1, fc)] {
                    let (at, v) = (base + (row + col) * (N + 2), mag * wr * wc);
                    hist[at] += v * (1. - fo);
                    hist[at + 1] += v * fo;
                }
            }
        }
    }
    let mut out = [0f32; 128];
    for i in 0..D {
        for j in 0..D {
            let at = ((i + 1) * (D + 2) + j + 1) * (N + 2);
            hist[at] += hist[at + N];
            hist[at + 1] += hist[at + N + 1];
            out[(i * D + j) * N..][..N].copy_from_slice(&hist[at..at + N]);
        }
    }
    let norm = |v: &[f32]| v.iter().map(|a| a * a).sum::<f32>().sqrt();
    let top = norm(&out) * 0.2;
    out.iter_mut().for_each(|v| *v = v.min(top));
    let f = 512. / norm(&out).max(f32::EPSILON);
    out.map(|v| (v * f).round_ties_even().min(255.))
}

/// Strongest `max` features, then those of them inside `mask`. Zero-based pixel coordinates.
pub fn detect(m: &Gray, mask: &Gray, max: usize, contrast: f32, edge: f32) -> Vec<([f32; 2], [f32; 128])> {
    let mut base = gaussian(&upscale(m), (SIGMA * SIGMA - 1.).sqrt());
    let octaves = ((base.w.min(base.h) as f64).log2() - 2.).round_ties_even() as usize + 1;
    let blur: Vec<f64> = (1..LAYERS + 3)
        .map(|i| {
            let s = |i: usize| SIGMA * 2f64.powf(i as f64 / LAYERS as f64);
            (s(i).powi(2) - s(i - 1).powi(2)).sqrt()
        })
        .collect();
    let floor = (0.5 * contrast / LAYERS as f32 * 255.).floor();
    let (mut pyramid, mut keys): (Vec<Vec<ImgF>>, Vec<Key>) = (vec![], vec![]);
    for o in 0..octaves {
        if base.w.min(base.h) <= 2 * BORDER {
            break;
        }
        let mut g = vec![base];
        for s in &blur {
            g.push(gaussian(g.last().unwrap(), *s));
        }
        let dog: Vec<ImgF> = g.windows(2).map(|w| ImgF::from_vec(w[0].w, w[0].h, 1, w[0].data.iter().zip(&w[1].data).map(|(a, b)| b - a).collect())).collect();
        let (w, h) = (dog[0].w, dog[0].h);
        let found: Vec<Vec<Key>> = (0..LAYERS * (h - 2 * BORDER))
            .into_par_iter()
            .map(|t| {
                let (l, y) = (1 + t / (h - 2 * BORDER), BORDER + t % (h - 2 * BORDER));
                let rows: [&[f32]; 9] = std::array::from_fn(|i| dog[l - 1 + i / 3].row(y - 1 + i % 3));
                let mut out = vec![];
                for x in BORDER..w - BORDER {
                    let v = rows[4][x];
                    let peak = if v > floor {
                        rows.iter().all(|r| r[x - 1] <= v && r[x] <= v && r[x + 1] <= v)
                    } else if v < -floor {
                        rows.iter().all(|r| r[x - 1] >= v && r[x] >= v && r[x + 1] >= v)
                    } else {
                        false
                    };
                    if !peak {
                        continue;
                    }
                    let Some((k, cx, cy)) = refine(&dog, l, x, y, contrast, edge) else { continue };
                    let f = (1 << o) as f32;
                    for angle in directions(&g[k.layer], cx, cy, k.size) {
                        out.push(Key { x: k.x * f, y: k.y * f, size: k.size * f, angle, octave: o, ..k });
                    }
                }
                out
            })
            .collect();
        keys.extend(found.into_iter().flatten());
        base = halve(&g[LAYERS]);
        pyramid.push(g);
    }
    // Neighbouring extrema can converge to the same place.
    keys.sort_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)).then(b.size.total_cmp(&a.size)).then(a.angle.total_cmp(&b.angle)));
    keys.dedup_by(|a, b| a.x == b.x && a.y == b.y && a.size == b.size && a.angle == b.angle);
    if keys.len() > max {
        let mut r: Vec<f32> = keys.iter().map(|k| k.response).collect();
        let cut = *r.select_nth_unstable_by(max - 1, |a, b| b.total_cmp(a)).1;
        keys.retain(|k| k.response >= cut);
    }
    keys.retain(|k| {
        let (x, y) = ((k.x * 0.5 + 0.5) as usize, (k.y * 0.5 + 0.5) as usize);
        mask.at(x.min(mask.w - 1), y.min(mask.h - 1)) != 0
    });
    keys.par_iter()
        .map(|k| {
            let f = 1. / (1 << k.octave) as f32;
            ([k.x * 0.5, k.y * 0.5], describe(&pyramid[k.octave][k.layer], k, k.x * f, k.y * f, k.size * f))
        })
        .collect()
}
