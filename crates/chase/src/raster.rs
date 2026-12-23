//! Pinhole splat rendering on the CPU: sorted, constant colour (port of pipeline/livemap/raster.cpp).
use ds_core::{geom::*, ply::{Splat, C0}};
use rayon::prelude::*;

/// Values per pixel: premultiplied red, green, blue (0..255), coverage, coverage-weighted range.
const CH: usize = 5;
/// Rows drawn by one task.
const BAND: usize = 16;
/// Pixels blended at once.
const LANES: usize = 8;
/// Splats farther from the camera than this (metres) are not drawn.
const REACH: f32 = 135.;

pub struct Layer {
    w: usize,
    h: usize,
    /// Row stride: whole SIMD blocks may run past the right edge.
    pitch: usize,
    /// One plane per value within each row: `[(y * CH + channel) * pitch + x]`.
    data: Vec<f32>,
}

impl Layer {
    /// Transparent over `background` (interleaved RGB), or over nothing.
    pub fn new(w: usize, h: usize, background: Option<&[f32]>) -> Self {
        let pitch = w + LANES - 1;
        let mut data = vec![0.; pitch * h * CH];
        if let Some(b) = background {
            data.par_chunks_mut(pitch * CH).zip(b.par_chunks(w * 3)).for_each(|(row, b)| {
                for (x, p) in b.chunks_exact(3).enumerate() {
                    (0..3).for_each(|c| row[c * pitch + x] = p[c]);
                }
            });
        }
        Self { w, h, pitch, data }
    }
    #[inline]
    fn at(&self, x: usize, y: usize, c: usize) -> f32 {
        self.data[(y * CH + c) * self.pitch + x]
    }
    pub fn rgb(&self, x: usize, y: usize) -> [f32; 3] {
        [0, 1, 2].map(|c| self.at(x, y, c))
    }
    pub fn alpha(&self, x: usize, y: usize) -> f32 {
        self.at(x, y, 3)
    }
    /// Mean distance from the camera of what covers the pixel, 0 for nothing.
    pub fn range(&self, x: usize, y: usize) -> f32 {
        let a = self.alpha(x, y);
        if a > 1e-3 { self.at(x, y, 4) / a } else { 0. }
    }

    /// Draw the splats that exist at time `t`, far to near. `k` = fx, fy, cx, cy.
    pub fn draw<'a>(&mut self, pose: &Pose, k: [f64; 4], t: f32, splats: impl ParallelIterator<Item = &'a Splat>) {
        let (w, h, pitch) = (self.w, self.h, self.pitch);
        let mut discs: Vec<Disc> = splats.filter_map(|s| Disc::new(pose, k.map(|v| v as f32), t, s, w as f32, h as f32)).collect();
        discs.par_sort_by(|a, b| b.range.total_cmp(&a.range));
        let rows = |d: &Disc| ((d.y - d.ry).max(0.) as usize, ((d.y + d.ry).max(-1.) as isize).min(h as isize - 1));
        let mut bands = vec![vec![]; h.div_ceil(BAND)];
        for (i, d) in discs.iter().enumerate() {
            let (a, b) = rows(d);
            if b >= a as isize {
                bands[a / BAND..=b as usize / BAND].iter_mut().for_each(|l| l.push(i as u32));
            }
        }
        self.data.par_chunks_mut(BAND * pitch * CH).zip(&bands).enumerate().for_each(|(j, (out, list))| {
            for &i in list {
                let d = &discs[i as usize];
                let (a, b) = rows(d);
                let (x0, x1) = ((d.x - d.rx).max(0.) as usize, ((d.x + d.rx) as isize).min(w as isize - 1));
                if x1 < x0 as isize {
                    continue;
                }
                for y in a.max(j * BAND)..=(b as usize).min((j + 1) * BAND - 1) {
                    d.row(y, x0, x1 as usize, pitch, &mut out[(y - j * BAND) * pitch * CH..][..pitch * CH]);
                }
            }
        });
    }
}

/// A splat as an ellipse on the image.
struct Disc {
    x: f32,
    y: f32,
    /// Inverse covariance: xx, xy, yy.
    inv: [f32; 3],
    rx: f32,
    ry: f32,
    alpha: f32,
    rgb: [f32; 3],
    range: f32,
}

impl Disc {
    fn new(q: &Pose, [fx, fy, cx, cy]: [f32; 4], t: f32, s: &Splat, w: f32, h: f32) -> Option<Self> {
        if !(t >= s[17] && t < s[18]) {
            return None;
        }
        let turn = |v: [f32; 3]| -> [f32; 3] { std::array::from_fn(|i| (0..3).map(|j| q.r[(j, i)] * v[j] as f64).sum::<f64>() as f32) };
        let [x, y, z] = turn(std::array::from_fn(|i| (s[i] as f64 - q.p[i]) as f32));
        if z < 0.25 {
            return None;
        }
        let iz = 1. / z;
        let (px, py) = (fx * x * iz + cx, fy * y * iz + cy);
        if px < -70. || px > w + 70. || py < -70. || py > h + 70. {
            return None;
        }
        let range = (x * x + y * y + z * z).sqrt();
        if range > REACH {
            return None;
        }
        let [qw, qx, qy, qz] = [s[13], s[14], s[15], s[16]];
        let axes = [
            [1. - 2. * (qy * qy + qz * qz), 2. * (qx * qy + qw * qz), 2. * (qx * qz - qw * qy)],
            [2. * (qx * qy - qw * qz), 1. - 2. * (qx * qx + qz * qz), 2. * (qy * qz + qw * qx)],
            [s[3], s[4], s[5]],
        ];
        let (mut a, mut b, mut c) = (0., 0., 0.);
        for (axis, size) in axes.into_iter().zip(&s[10..13]) {
            let e = turn(axis);
            let size = size.exp();
            let u = size * (fx * iz * e[0] - fx * x * iz * iz * e[2]);
            let v = size * (fy * iz * e[1] - fy * y * iz * iz * e[2]);
            a += u * u;
            b += u * v;
            c += v * v;
        }
        let det = a * c - b * b;
        // Half a pixel of blur, paid for with opacity.
        a += 0.22;
        c += 0.22;
        let d = (a * c - b * b).max(1e-6);
        let alpha = (det.max(0.) / d).sqrt() / (1. + (-s[9]).exp());
        if alpha < 0.002 {
            return None;
        }
        let rgb = [s[6], s[7], s[8]].map(|v| (0.5 + C0 as f32 * v) * 255.);
        Some(Self { x: px, y: py, inv: [c / d, -b / d, a / d], rx: (3. * a.sqrt()).min(120.), ry: (3. * c.sqrt()).min(120.), alpha, rgb, range })
    }

    /// Blend the columns x0..=x1 of one row.
    #[inline]
    fn row(&self, y: usize, x0: usize, x1: usize, pitch: usize, out: &mut [f32]) {
        let dy = y as f32 + 0.5 - self.y;
        let to = [self.rgb[0], self.rgb[1], self.rgb[2], 1., self.range];
        for x0 in (x0..=x1).step_by(LANES) {
            let mut k = [0f32; LANES];
            for (i, k) in k.iter_mut().enumerate() {
                let dx = (x0 + i) as f32 + 0.5 - self.x;
                let rr = dx * dx * self.inv[0] + 2. * dx * dy * self.inv[1] + dy * dy * self.inv[2];
                *k = if rr > 9. || i > x1 - x0 { 0. } else { exp(-0.5 * rr) * self.alpha };
            }
            for (plane, to) in out.chunks_exact_mut(pitch).zip(to) {
                let p: &mut [f32; LANES] = (&mut plane[x0..x0 + LANES]).try_into().unwrap();
                for (p, k) in p.iter_mut().zip(k) {
                    *p += k * (to - *p);
                }
            }
        }
    }
}

/// e^t for -80 < t <= 0 within 3e-7 (relative), in operations the compiler turns into SIMD.
#[inline]
fn exp(t: f32) -> f32 {
    const SHIFT: f32 = 12582912.; // 1.5 * 2^23: adding it rounds to an integer held in the low bits
    let m = t * std::f32::consts::LOG2_E + SHIFT;
    let r = t - (m - SHIFT) * std::f32::consts::LN_2;
    let p = 1. + r * (1. + r * (0.5 + r * (1. / 6. + r * (1. / 24. + r * (1. / 120. + r * (1. / 720.))))));
    f32::from_bits(m.to_bits().wrapping_add(127) << 23) * p
}

#[cfg(test)]
mod tests {
    use super::*;
    use ds_core::ply;

    #[test]
    fn exponential() {
        for i in 0..4500 {
            let t = -i as f32 * 1e-3;
            assert!((exp(t) / t.exp() - 1.).abs() < 4e-7, "{t}");
        }
    }

    /// An opaque upright square one metre wide, with its centre 10 m ahead (camera frame = world frame).
    fn square(x: f32, z: f32, rgb: f32) -> Splat {
        let mut s = [0.; ply::FIELDS.len()];
        s[..6].copy_from_slice(&[x, 0., z, 0., 0., 1.]);
        s[6..9].fill((rgb / 255. - 0.5) / C0 as f32);
        s[9] = 20.;
        s[10..13].copy_from_slice(&[(0.5f32).ln(), (0.5f32).ln(), -9.]);
        s[13] = 1.;
        s[18] = 10.;
        s
    }

    #[test]
    fn near_covers_far_and_time_gates() {
        let k = [100., 100., 32., 24.];
        let mut l = Layer::new(64, 48, None);
        let v = [square(0., 10., 200.), square(0., 20., 50.), square(1., 5., 90.)];
        l.draw(&Pose::IDENTITY, k, 1., v[..2].par_iter());
        assert!((l.rgb(32, 24)[0] - 197.).abs() < 1. && l.alpha(32, 24) > 0.98, "{:?}", l.rgb(32, 24));
        assert!((l.range(32, 24) - 10.).abs() < 0.2);
        assert_eq!((l.alpha(5, 24), l.range(5, 24)), (0., 0.));
        let before = l.data.clone();
        l.draw(&Pose::IDENTITY, k, 10., v.par_iter()); // all of them have ended
        assert_eq!(l.data, before);
    }
}
