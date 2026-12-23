//! The same patch of road found in two exposures: every picture is laid out on a flat 2.5 cm grid
//! around the car, and corners are matched between those plans by normalised correlation.
use anyhow::{ensure, Result};
use ds_core::{
    car,
    cv::{good_features, remap_linear, to_gray, Border},
    drive::{frame_path, Space, Windows},
    geom::{Camera, Trajectory, V2, V3},
    img::{read_rgb, Gray, Rgb},
    npz::{read_npy, write_npy, Array},
    CAMS,
};
use ds_poses::motion::{knots, Inputs, Schedule};
use rayon::prelude::*;
use std::collections::VecDeque;

const CELL: f64 = 0.025;
/// Half the plan's extent in metres.
const HALF: f64 = 12.1;
/// Half patch and search radius in cells.
const HP: usize = 13;
const RAD: usize = 24;
const PATCH: usize = 2 * HP + 1;

/// One sighting: scheduled instant, camera, pixel (COLMAP centres).
#[derive(Clone, Copy, Debug)]
pub struct Sight {
    pub k: usize,
    pub c: usize,
    pub uv: [f32; 2],
}

/// Later sighting first.
#[derive(Clone, Copy, Debug)]
pub struct Pair {
    pub a: Sight,
    pub b: Sight,
    pub score: f32,
    /// Lead over the second best position.
    pub margin: f32,
    /// Kept out of the fit; chosen by place, so no other pair sees the same road.
    pub hold: bool,
    pub world: [f32; 2],
}

/// `work/road/pairs.npy`
pub fn save(ws: &Space, pairs: &[Pair]) -> Result<()> {
    let rows: Vec<f32> = pairs
        .iter()
        .flat_map(|p| {
            let s = |s: &Sight| [s.k as f32, s.c as f32, s.uv[0], s.uv[1]];
            let (a, b) = (s(&p.a), s(&p.b));
            [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3], p.score, p.margin, p.hold as u8 as f32, p.world[0], p.world[1]]
        })
        .collect();
    write_npy(&ws.at("work/road/pairs.npy"), &Array::new(&[pairs.len(), 13], &rows))
}

pub fn load(ws: &Space) -> Result<Vec<Pair>> {
    let v = read_npy(&ws.at("work/road/pairs.npy"))?.f32()?;
    let s = |r: &[f32]| Sight { k: r[0] as usize, c: r[1] as usize, uv: [r[2], r[3]] };
    Ok(v.chunks_exact(13).map(|r| Pair { a: s(r), b: s(&r[4..]), score: r[8], margin: r[9], hold: r[10] != 0., world: [r[11], r[12]] }).collect())
}

/// Where each cell of the flat plan around the car lies in the picture.
struct Plan {
    w: usize,
    h: usize,
    mx: Vec<f32>,
    my: Vec<f32>,
    valid: Vec<bool>,
    /// Position of cell (0, 0) in the car frame.
    origin: V2,
}

impl Plan {
    fn new(cam: &Camera) -> Result<Self> {
        let n = ((2. * HALF + 0.002) / CELL).ceil() as usize;
        let at = |i: usize| i as f64 * CELL - HALF;
        let cells: Vec<(V2, bool)> = (0..n * n)
            .into_par_iter()
            .map(|i| {
                let (x, y) = (at(i % n), at(i / n));
                let ray = cam.ego_cam.apply_inv(V3::new(x, y, 0.));
                let body = x > car::REAR_X && x < car::FRONT_X && y.abs() < car::WIDTH / 2.;
                let uv = cam.project_raw(ray);
                let ok = uv.is_some_and(|u| cam.mask_at(u)) && x * x + y * y < 144. && ray.z > 0.05 && !body;
                (uv.unwrap_or(V2::repeat(-1e9)), ok)
            })
            .collect();
        let used = || (0..n * n).filter(|&i| cells[i].1);
        let (x0, x1) = (used().map(|i| i % n).min(), used().map(|i| i % n).max());
        let (Some(x0), Some(x1), Some(y0), Some(y1)) = (x0, x1, used().next().map(|i| i / n), used().last().map(|i| i / n)) else {
            anyhow::bail!("camera {} does not see the road near the car", cam.name)
        };
        let (w, h) = (x1 + 1 - x0, y1 + 1 - y0);
        ensure!(w > 2 * PATCH && h > 2 * PATCH, "camera {} sees too little road near the car", cam.name);
        let crop: Vec<&(V2, bool)> = (y0..=y1).flat_map(|y| &cells[y * n + x0..=y * n + x1]).collect();
        Ok(Self {
            w,
            h,
            mx: crop.iter().map(|c| c.0.x as f32 - 0.5).collect(),
            my: crop.iter().map(|c| c.0.y as f32 - 0.5).collect(),
            valid: crop.iter().map(|c| c.1).collect(),
            origin: V2::new(at(x0), at(y0)),
        })
    }

    /// Pixel of a plan position.
    fn pixel(&self, cam: &Camera, p: V2) -> Option<V2> {
        let q = self.origin + p * CELL;
        cam.project_raw(cam.ego_cam.apply_inv(V3::new(q.x, q.y, 0.)))
    }
}

/// Neither grass, nor deep shadow, nor strongly coloured (yellow paint passes).
fn road_colour(p: &[u8]) -> bool {
    let [r, g, b] = [p[0], p[1], p[2]].map(|v| v as f32);
    let grass = g > r * 1.30 + 5. && g > b * 1.15 + 4.;
    let strong = r.max(g).max(b) - r.min(g).min(b) > 70. && !(r > b * 1.22 && g > b * 1.15);
    !(grass || r + g + b < 62. || strong)
}

/// Keep cells whose whole patch is set; cells beyond the border count as set.
fn erode(m: &mut [bool], w: usize) {
    let h = m.len() / w;
    let mut line = |start: usize, step: usize, n: usize| {
        let mut out = vec![true; n];
        for back in [false, true] {
            let mut left = 0;
            for i in 0..n {
                let i = if back { n - 1 - i } else { i };
                left = if m[start + i * step] { left - (left > 0) as usize } else { HP + 1 };
                out[i] &= left == 0;
            }
        }
        out.iter().enumerate().for_each(|(i, v)| m[start + i * step] = *v);
    };
    (0..h).for_each(|y| line(y * w, 1, w));
    (0..w).for_each(|x| line(x, w, h));
}

/// A picture on the plan, the cells whose patch is all road, and the corners to look for.
struct View {
    gray: Gray,
    road: Vec<bool>,
    corners: Vec<[usize; 2]>,
}

impl View {
    fn new(plan: &Plan, im: &Rgb) -> Self {
        let (w, h) = (plan.w, plan.h);
        let rgb = remap_linear(im, &plan.mx, &plan.my, w, Border::Constant(0));
        let gray = to_gray(&rgb);
        let mut road: Vec<bool> = rgb.data.chunks_exact(3).zip(&plan.valid).map(|(p, v)| *v && road_colour(p)).collect();
        erode(&mut road, w);
        let rim = HP + 2;
        for (i, v) in road.iter_mut().enumerate() {
            let (x, y) = (i % w, i / w);
            *v &= x >= rim && y >= rim && x < w - rim && y < h - rim;
        }
        // The two best corners of every 3 m tile.
        let mask = Gray::from_vec(w, h, 1, road.iter().map(|v| *v as u8).collect());
        let mut corners = vec![];
        for y in (0..h).step_by(120) {
            for x in (0..w).step_by(120) {
                let (tw, th) = ((w - x).min(120), (h - y).min(120));
                let m = mask.crop(x, y, tw, th);
                if m.data.iter().any(|v| *v != 0) {
                    let found = good_features(&gray.crop(x, y, tw, th), 2, 0.025, 17., Some(&m), 7);
                    corners.extend(found.iter().map(|c| [c[0] as usize + x, c[1] as usize + y]));
                }
            }
        }
        Self { gray, road, corners }
    }
}

/// Bilinear value, zero outside the image.
#[inline]
fn bilinear(m: &Gray, x: f64, y: f64) -> f32 {
    let (fx, fy) = (x.floor(), y.floor());
    let (a, b) = ((x - fx) as f32, (y - fy) as f32);
    let (ix, iy) = (fx as isize, fy as isize);
    if ix >= 0 && iy >= 0 && (ix as usize) + 1 < m.w && (iy as usize) + 1 < m.h {
        let i = iy as usize * m.w + ix as usize;
        let v = |i: usize| m.data[i] as f32;
        return (v(i) * (1. - a) + v(i + 1) * a) * (1. - b) + (v(i + m.w) * (1. - a) + v(i + m.w + 1) * a) * b;
    }
    let v = |x: isize, y: isize| if x >= 0 && y >= 0 && (x as usize) < m.w && (y as usize) < m.h { m.data[y as usize * m.w + x as usize] as f32 } else { 0. };
    (v(ix, iy) * (1. - a) + v(ix + 1, iy) * a) * (1. - b) + (v(ix, iy + 1) * (1. - a) + v(ix + 1, iy + 1) * a) * b
}

type Patch = [[i16; PATCH]; PATCH];

/// cv2.matchTemplate(TM_CCOEFF_NORMED) at the allowed positions, -1 elsewhere.
/// `m` is `n + PATCH - 1` cells wide and high.
fn correlate(m: &[i16], t: &Patch, n: usize, allowed: impl Fn(usize) -> bool) -> Vec<f32> {
    let w = n + PATCH - 1;
    let area = (PATCH * PATCH) as i64;
    let (st, stt) = t.iter().flatten().fold((0i64, 0i64), |s, &v| (s.0 + v as i64, s.1 + v as i64 * v as i64));
    let vt = (area * stt - st * st) as f64;
    // Sums over the window from an integral image of values and squares.
    let mut sum = vec![[0i64; 2]; (w + 1) * (w + 1)];
    for y in 0..w {
        let mut row = [0i64; 2];
        for x in 0..w {
            let v = m[y * w + x] as i64;
            row = [row[0] + v, row[1] + v * v];
            let up = sum[y * (w + 1) + x + 1];
            sum[(y + 1) * (w + 1) + x + 1] = [up[0] + row[0], up[1] + row[1]];
        }
    }
    (0..n * n)
        .map(|i| {
            if !allowed(i) {
                return -1.;
            }
            let (x, y) = (i % n, i / n);
            let s = |c: usize| {
                let at = |x: usize, y: usize| sum[y * (w + 1) + x][c];
                at(x + PATCH, y + PATCH) - at(x, y + PATCH) - at(x + PATCH, y) + at(x, y)
            };
            let (si, sii) = (s(0), s(1));
            let vi = (area * sii - si * si) as f64;
            if vi <= 0.5 * area as f64 {
                return 0.;
            }
            let dot: i32 = t.iter().enumerate().map(|(j, r)| m[(y + j) * w + x..][..PATCH].iter().zip(r).map(|(a, b)| *a as i32 * *b as i32).sum::<i32>()).sum();
            ((area * dot as i64 - si * st) as f64 / (vi * vt).sqrt()) as f32
        })
        .collect()
}

/// Distinct maximum with a parabola through its neighbours: position, score, lead.
fn peak(mut r: Vec<f32>, n: usize, delta: usize) -> Option<([f64; 2], f32, f32)> {
    let mut i = 0;
    for k in 1..r.len() {
        if r[k] > r[i] {
            i = k;
        }
    }
    let (x, y, hi) = (i % n, i / n, r[i]);
    if hi < 0.78 || x < 1 || y < 1 || x >= n - 1 || y >= n - 1 {
        return None;
    }
    let offset = |a: f32, b: f32| (0.5 * (a - b) / (a + b - 2. * hi).min(-1e-6)).clamp(-0.65, 0.65) as f64;
    let at = [x as f64 + offset(r[i - 1], r[i + 1]), y as f64 + offset(r[i - n], r[i + n])];
    for v in y.saturating_sub(delta)..(y + delta + 1).min(n) {
        r[v * n + x.saturating_sub(delta)..v * n + (x + delta + 1).min(n)].fill(-1.);
    }
    let margin = hi - r.into_iter().fold(f32::MIN, f32::max);
    (margin > 0.065).then_some((at, hi, margin))
}

/// Find the patch around corner `c` of `a` in `b`, near `guess`, where `rot` turns the axes of `a`
/// into those of `b`. Returns the position in `b`, the score and its lead.
fn locate(a: &View, c: [usize; 2], b: &View, guess: V2, rot: [f64; 2]) -> Option<(V2, f32, f32)> {
    const N: usize = 2 * RAD + 1;
    const W: usize = N + PATCH - 1;
    const BACK: usize = 7;
    let (w, h) = (a.gray.w, a.gray.h);
    let t: Patch = std::array::from_fn(|y| std::array::from_fn(|x| a.gray.data[(c[1] + y - HP) * w + c[0] + x - HP] as i16));
    let area = (PATCH * PATCH) as f64;
    let mean = t.iter().flatten().map(|v| *v as f64).sum::<f64>() / area;
    if t.iter().flatten().map(|v| (*v as f64 - mean).powi(2)).sum::<f64>() / area < 25. {
        return None;
    }
    let turn = |x: f64, y: f64| V2::new(rot[0] * x - rot[1] * y, rot[1] * x + rot[0] * y);
    let at = |x: f64, y: f64| guess + turn(x, y);
    // Positions whose patch lies fully on the road of the other picture.
    let free: Vec<bool> = (0..N * N)
        .map(|i| {
            let p = at((i % N) as f64 - RAD as f64, (i / N) as f64 - RAD as f64);
            let (x, y) = (p.x.round_ties_even(), p.y.round_ties_even());
            x >= 0. && y >= 0. && (x as usize) < b.gray.w && (y as usize) < b.gray.h && b.road[y as usize * b.gray.w + x as usize]
        })
        .collect();
    if !free.iter().any(|v| *v) {
        return None;
    }
    let half = (RAD + HP) as f64;
    let area: Vec<i16> = (0..W * W)
        .map(|i| {
            let p = at((i % W) as f64 - half, (i / W) as f64 - half);
            bilinear(&b.gray, p.x, p.y).round_ties_even() as i16
        })
        .collect();
    let (pt, score, margin) = peak(correlate(&area, &t, N, |i| free[i]), N, 4)?;
    // The match must lead back to the corner.
    let (ix, iy) = (pt[0].floor(), pt[1].floor());
    let (fx, fy) = ((pt[0] - ix) as f32, (pt[1] - iy) as f32);
    let found: Patch = std::array::from_fn(|y| {
        std::array::from_fn(|x| {
            let i = (iy as usize + y) * W + ix as usize + x;
            let v = |i: usize| area[i] as f32;
            ((v(i) * (1. - fx) + v(i + 1) * fx) * (1. - fy) + (v(i + W) * (1. - fx) + v(i + W + 1) * fx) * fy).round_ties_even() as i16
        })
    });
    let side = 2 * (HP + BACK) + 1;
    let around: Vec<i16> = (0..side * side)
        .map(|i| {
            let x = (c[0] + i % side).saturating_sub(HP + BACK).min(w - 1);
            let y = (c[1] + i / side).saturating_sub(HP + BACK).min(h - 1);
            a.gray.data[y * w + x] as i16
        })
        .collect();
    let (back, ..) = peak(correlate(&around, &found, 2 * BACK + 1, |_| true), 2 * BACK + 1, 3)?;
    if (back[0] - BACK as f64).hypot(back[1] - BACK as f64) > 0.95 {
        return None;
    }
    Some((guess + turn(pt[0] - RAD as f64, pt[1] - RAD as f64), score, margin))
}

/// Match road patches between every exposure and those up to 17 m before it.
pub fn build(ws: &Space, cams: &[&Camera], inp: &Inputs, s: &Schedule) -> Result<Vec<Pair>> {
    let ds = &s.distance;
    let moving = Windows::load(ws)?.moving;
    let mut keep = knots(s, &inp.tl.t, &inp.stop).sk;
    let mut last = f64::NEG_INFINITY;
    for k in 0..s.t.len() {
        if moving.iter().any(|[a, b]| s.t[k] >= a - 2. && s.t[k] <= b + 2.) && ds[k] - last > 1.05 {
            keep.push(k);
            last = ds[k];
        }
    }
    keep.sort_unstable();
    keep.dedup();
    keep.retain(|&k| !s.stop[k]);
    let plans = cams.iter().map(|c| Plan::new(c)).collect::<Result<Vec<_>>>()?;
    let tr = Trajectory::load(&ws.at("poses/ego_causal_v1.npz"))?;
    // Position and heading (cos, sin) of the car at the middle of every exposure.
    let pose: Vec<[(V2, f64); 6]> = keep
        .iter()
        .map(|&k| {
            std::array::from_fn(|i| {
                let e = tr.world_ego(cams[i].row_time(s.tc[k][i], cams[i].height as f64 / 2.));
                (e.p.xy(), e.r[(1, 0)].atan2(e.r[(0, 0)]))
            })
        })
        .collect();
    let turn = |a: f64, v: V2| V2::new(a.cos() * v.x - a.sin() * v.y, a.sin() * v.x + a.cos() * v.y);
    let before = |j: usize, off: f64| keep.partition_point(|&k| ds[k] <= ds[keep[j]] - off).checked_sub(1);
    let targets = |j: usize| -> Vec<usize> {
        let mut v = vec![j];
        v.extend([1.7, 5.2, 8.4, 12.5, 17.].iter().filter_map(|o| before(j, *o)).filter(|&q| s.t[keep[j]] - s.t[keep[q]] < 8.));
        v.sort_unstable();
        v.dedup();
        v
    };
    let one = |views: &VecDeque<[View; 6]>, first: usize, j: usize| -> Vec<Pair> {
        let mut out = vec![];
        let k = keep[j];
        for ci in 0..6 {
            let (a, (p, yaw)) = (&views[j - first][ci], pose[j][ci]);
            let world: Vec<V2> = a.corners.iter().map(|c| p + turn(yaw, plans[ci].origin + V2::new(c[0] as f64, c[1] as f64) * CELL)).collect();
            for q in targets(j) {
                for cj in (0..6).filter(|cj| q != j || ci < *cj) {
                    let (b, plan, (pb, yb)) = (&views[q - first][cj], &plans[cj], pose[q][cj]);
                    let (sn, cs) = (yaw - yb).sin_cos();
                    for (c, w) in a.corners.iter().zip(&world) {
                        let guess = (turn(-yb, w - pb) - plan.origin) / CELL;
                        let inside = guess.x >= 5. && guess.x < plan.w as f64 - 5. && guess.y >= 5. && guess.y < plan.h as f64 - 5.;
                        if !inside || !plan.valid[guess.y as usize * plan.w + guess.x as usize] {
                            continue;
                        }
                        let Some((found, score, margin)) = locate(a, *c, b, guess, [cs, sn]) else { continue };
                        let ua = plans[ci].pixel(cams[ci], V2::new(c[0] as f64, c[1] as f64));
                        let (Some(ua), Some(ub)) = (ua, plan.pixel(cams[cj], found)) else { continue };
                        let sight = |k: usize, c: usize, u: V2| Sight { k, c, uv: [u.x as f32, u.y as f32] };
                        out.push(Pair {
                            a: sight(k, ci, ua),
                            b: sight(keep[q], cj, ub),
                            score,
                            margin,
                            hold: (w.x.floor() as i64 * 5519 + w.y.floor() as i64 * 7699) % 5 == 0,
                            world: [w.x as f32, w.y as f32],
                        });
                    }
                }
            }
        }
        out
    };
    // Pictures stay in memory only while a later exposure can still refer to them.
    let (mut views, mut first, mut pairs) = (VecDeque::new(), 0, vec![]);
    for begin in (0..keep.len()).step_by(8) {
        let end = (begin + 8).min(keep.len());
        while first < begin && (before(begin, 17.).is_some_and(|q| q > first) || s.t[keep[begin]] - s.t[keep[first]] >= 8.) {
            views.pop_front();
            first += 1;
        }
        let new: Vec<View> = (begin * 6..end * 6)
            .into_par_iter()
            .map(|i| Ok(View::new(&plans[i % 6], &read_rgb(&frame_path(ws, CAMS[i % 6], s.ns[keep[i / 6]][i % 6]))?)))
            .collect::<Result<_>>()?;
        let mut new = new.into_iter();
        for _ in begin..end {
            views.push_back(std::array::from_fn(|_| new.next().unwrap()));
        }
        pairs.extend((begin..end).into_par_iter().map(|j| one(&views, first, j)).collect::<Vec<_>>().concat());
    }
    let held = pairs.iter().filter(|p| p.hold).count();
    println!("road: {} exposures, {} matched patches, {held} held out", keep.len(), pairs.len());
    Ok(pairs)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Smooth random texture.
    fn texture(x: f64, y: f64) -> f64 {
        (1..9).map(|i| {
            let (a, f) = (i as f64 * 2.4, 0.12 + 0.05 * i as f64);
            (f * (x * a.cos() + y * a.sin()) + a).sin()
        }).sum::<f64>() * 11. + 110.
    }

    #[test]
    fn a_turned_and_shifted_patch_is_found_to_a_fraction_of_a_cell() {
        let n = 160;
        let view = |f: &dyn Fn(f64, f64) -> f64| View {
            gray: Gray::from_vec(n, n, 1, (0..n * n).map(|i| f((i % n) as f64, (i / n) as f64).round() as u8).collect()),
            road: vec![true; n * n],
            corners: vec![],
        };
        let (sn, cs) = 0.2f64.sin_cos();
        let a = view(&|x, y| texture(x, y));
        // Cell p of `a` is cell R (p - 80) + (83.3, 77.8) of `b`.
        let b = view(&|x, y| {
            let (u, v) = (x - 83.3, y - 77.8);
            texture(cs * u + sn * v + 80., -sn * u + cs * v + 80.)
        });
        let (p, score, _) = locate(&a, [80, 80], &b, V2::new(80., 80.), [cs, sn]).unwrap();
        assert!((p - V2::new(83.3, 77.8)).norm() < 0.1 && score > 0.99, "{p} {score}");
        let mut m = vec![true; 40 * 40];
        m[20 * 40 + 20] = false;
        erode(&mut m, 40);
        assert_eq!(m.iter().filter(|v| !**v).count(), PATCH * PATCH);
    }
}
