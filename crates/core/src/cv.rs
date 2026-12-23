//! Image kernels with OpenCV's conventions (pixel grid, borders, kernel sizes), so thresholds
//! tuned against cv2 keep their meaning. `tests/golden.rs` checks them against cv2 output.
use crate::img::{Gray, Img, ImgF, Rgb};
use rayon::prelude::*;

pub trait Pix: Copy + Default + Send + Sync {
    fn f(self) -> f32;
    fn of(v: f32) -> Self;
}
impl Pix for u8 {
    fn f(self) -> f32 {
        self as f32
    }
    fn of(v: f32) -> u8 {
        v.round_ties_even() as u8
    }
}
impl Pix for u16 {
    fn f(self) -> f32 {
        self as f32
    }
    fn of(v: f32) -> u16 {
        v.round_ties_even() as u16
    }
}
impl Pix for f32 {
    fn f(self) -> f32 {
        self
    }
    fn of(v: f32) -> f32 {
        v
    }
}

/// BORDER_REFLECT_101 index.
#[inline]
pub fn reflect(i: isize, n: usize) -> usize {
    let n = n as isize;
    if n == 1 {
        return 0;
    }
    let mut i = i;
    while i < 0 || i >= n {
        i = if i < 0 { -i } else { 2 * n - 2 - i };
    }
    i as usize
}

pub fn to_gray(m: &Rgb) -> Gray {
    // OpenCV's 15-bit fixed-point BT.601 weights.
    let data = m.data.chunks_exact(m.c).map(|p| ((p[0] as u32 * 9798 + p[1] as u32 * 19235 + p[2] as u32 * 3735 + (1 << 14)) >> 15) as u8).collect();
    Img::from_vec(m.w, m.h, 1, data)
}

pub fn resize_nearest<T: Pix>(m: &Img<T>, w: usize, h: usize) -> Img<T> {
    let mut o = Img::new(w, h, m.c);
    let xs: Vec<usize> = (0..w).map(|x| ((x as f64 * m.w as f64 / w as f64) as usize).min(m.w - 1)).collect();
    for y in 0..h {
        let sy = ((y as f64 * m.h as f64 / h as f64) as usize).min(m.h - 1);
        for (x, &sx) in xs.iter().enumerate() {
            o.px_mut(x, y).copy_from_slice(m.px(sx, sy));
        }
    }
    o
}

/// One output sample per entry: (first source index, weights).
type Taps = Vec<(usize, Vec<f32>)>;

/// `bias` is added to every result before rounding.
fn separable<T: Pix>(m: &Img<T>, tx: &Taps, ty: &Taps, bias: f32) -> Img<T> {
    let (w, h, c) = (tx.len(), ty.len(), m.c);
    let mut o = Img::new(w, h, c);
    o.data.par_chunks_mut((w * c).max(1)).enumerate().for_each(|(y, out)| {
        let (y0, wy) = &ty[y];
        let mut col = vec![0f32; m.w * c];
        for (k, &v) in wy.iter().enumerate() {
            col.iter_mut().zip(m.row(y0 + k)).for_each(|(a, b)| *a += v * b.f());
        }
        for (x, (x0, wx)) in tx.iter().enumerate() {
            for k in 0..c {
                let s: f32 = wx.iter().enumerate().map(|(i, &v)| v * col[(x0 + i) * c + k]).sum();
                out[x * c + k] = T::of(s + bias);
            }
        }
    });
    o
}

/// cv2.INTER_LINEAR.
pub fn resize_linear<T: Pix>(m: &Img<T>, w: usize, h: usize) -> Img<T> {
    let taps = |n: usize, s: usize| -> Taps {
        (0..n)
            .map(|i| {
                let p = (i as f64 + 0.5) * s as f64 / n as f64 - 0.5;
                let f = p.floor();
                if f < 0. || s == 1 {
                    (0, vec![1.])
                } else if f as usize >= s - 1 {
                    (s - 1, vec![1.])
                } else {
                    (f as usize, vec![1. - (p - f) as f32, (p - f) as f32])
                }
            })
            .collect()
    };
    separable(m, &taps(w, m.w), &taps(h, m.h), 0.)
}

/// cv2.INTER_AREA: box average when shrinking, linear when either side grows.
pub fn resize_area<T: Pix>(m: &Img<T>, w: usize, h: usize) -> Img<T> {
    if (w, h) == (m.w, m.h) {
        return m.clone();
    }
    if w > m.w || h > m.h {
        return resize_linear(m, w, h);
    }
    let taps = |n: usize, s: usize| -> Taps {
        let r = s as f64 / n as f64;
        (0..n)
            .map(|i| {
                let (a, b) = (i as f64 * r, ((i + 1) as f64 * r).min(s as f64));
                let i0 = (a + 1e-9) as usize;
                let i1 = ((b - 1e-9).ceil() as usize).min(s);
                let v: Vec<f32> = (i0..i1).map(|k| ((((k + 1) as f64).min(b) - (k as f64).max(a)) / (b - a)) as f32).collect();
                (i0, v)
            })
            .collect()
    };
    // Halving integers, OpenCV rounds quarters, and one half goes up instead of to even.
    let halved = (m.w, m.h) == (2 * w, 2 * h) && std::mem::size_of::<T>() < 4;
    separable(m, &taps(w, m.w), &taps(h, m.h), if halved { 0.125 } else { 0. })
}

#[derive(Clone, Copy, PartialEq)]
pub enum Border<T> {
    Constant(T),
    Replicate,
    Reflect101,
}

/// Bilinear sample at zero-centred (x, y), all channels into `out`.
#[inline]
pub fn sample<T: Pix>(m: &Img<T>, x: f32, y: f32, border: Border<T>, out: &mut [f32]) {
    let (fx, fy) = (x.floor(), y.floor());
    let (ax, ay) = (x - fx, y - fy);
    let (ix, iy) = (fx as isize, fy as isize);
    out.fill(0.);
    for (dy, wy) in [(0, 1. - ay), (1, ay)] {
        for (dx, wx) in [(0, 1. - ax), (1, ax)] {
            let (px, py, k) = (ix + dx, iy + dy, wx * wy);
            if k == 0. {
                continue;
            }
            if px >= 0 && py >= 0 && (px as usize) < m.w && (py as usize) < m.h {
                out.iter_mut().zip(m.px(px as usize, py as usize)).for_each(|(o, v)| *o += k * v.f());
            } else {
                match border {
                    Border::Constant(v) => out.iter_mut().for_each(|o| *o += k * v.f()),
                    Border::Replicate => {
                        let q = m.px(px.clamp(0, m.w as isize - 1) as usize, py.clamp(0, m.h as isize - 1) as usize);
                        out.iter_mut().zip(q).for_each(|(o, v)| *o += k * v.f());
                    }
                    Border::Reflect101 => {
                        let q = m.px(reflect(px, m.w), reflect(py, m.h));
                        out.iter_mut().zip(q).for_each(|(o, v)| *o += k * v.f());
                    }
                }
            }
        }
    }
}

/// cv2.remap INTER_LINEAR. NaN coordinates read the border constant.
pub fn remap_linear<T: Pix>(m: &Img<T>, mx: &[f32], my: &[f32], w: usize, border: Border<T>) -> Img<T> {
    let (h, c) = (mx.len() / w, m.c);
    let mut o = Img::new(w, h, c);
    o.data.par_chunks_mut(w * c).enumerate().for_each(|(y, row)| {
        let mut buf = vec![0f32; c];
        for x in 0..w {
            let (px, py) = (mx[y * w + x], my[y * w + x]);
            // Far outside values would overflow the index cast below.
            let ok = px.abs() < 1e6 && py.abs() < 1e6;
            if ok {
                sample(m, px, py, border, &mut buf);
            } else {
                buf.fill(if let Border::Constant(v) = border { v.f() } else { 0. });
            }
            row[x * c..(x + 1) * c].iter_mut().zip(&buf).for_each(|(o, &v)| *o = T::of(v));
        }
    });
    o
}

pub fn remap_nearest<T: Pix>(m: &Img<T>, mx: &[f32], my: &[f32], w: usize, constant: T) -> Img<T> {
    let (h, c) = (mx.len() / w, m.c);
    let mut o = Img::from_vec(w, h, c, vec![constant; w * h * c]);
    o.data.par_chunks_mut(w * c).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let (px, py) = (mx[y * w + x].round_ties_even(), my[y * w + x].round_ties_even());
            if px >= 0. && py >= 0. && px < m.w as f32 && py < m.h as f32 {
                row[x * c..(x + 1) * c].copy_from_slice(m.px(px as usize, py as usize));
            }
        }
    });
    o
}

/// out[x] = sum over taps of k[i] src(i)[x]. Works through blocks that stay in registers.
fn blend(out: &mut [f32], k: &[f32], src: &[&[f32]]) {
    const N: usize = 64;
    let mut at = 0;
    let mut whole = out.chunks_exact_mut(N);
    for o in whole.by_ref() {
        let mut sum = [0f32; N];
        for (v, s) in k.iter().zip(src) {
            let s: &[f32; N] = s[at..at + N].try_into().unwrap();
            (0..N).for_each(|x| sum[x] = v.mul_add(s[x], sum[x]));
        }
        o.copy_from_slice(&sum);
        at += N;
    }
    let rest = whole.into_remainder();
    rest.fill(0.);
    for (v, s) in k.iter().zip(src) {
        rest.iter_mut().zip(&s[at..]).for_each(|(o, s)| *o = v.mul_add(*s, *o));
    }
}

fn conv_sep(m: &ImgF, kx: &[f32], ky: &[f32]) -> ImgF {
    let (w, h, c) = (m.w, m.h, m.c);
    let (rx, ry) = (kx.len() / 2, ky.len() / 2);
    let mut tmp = ImgF::new(w, h, c);
    tmp.data.par_chunks_mut(w * c).enumerate().for_each_init(Vec::new, |pad: &mut Vec<f32>, (y, out)| {
        let r = m.row(y);
        let px = |i: usize| {
            let i = reflect(i as isize - rx as isize, w);
            &r[i * c..(i + 1) * c]
        };
        pad.clear();
        (0..rx).for_each(|i| pad.extend_from_slice(px(i)));
        pad.extend_from_slice(r);
        (rx + w..2 * rx + w).for_each(|i| pad.extend_from_slice(px(i)));
        let src: Vec<&[f32]> = (0..kx.len()).map(|i| &pad[i * c..]).collect();
        blend(out, kx, &src);
    });
    let mut o = ImgF::new(w, h, c);
    o.data.par_chunks_mut(w * c).enumerate().for_each(|(y, out)| {
        let src: Vec<&[f32]> = (0..ky.len()).map(|i| tmp.row(reflect(y as isize + i as isize - ry as isize, h))).collect();
        blend(out, ky, &src);
    });
    o
}

pub fn gaussian_kernel(n: usize, sigma: f64) -> Vec<f32> {
    // OpenCV's exact small kernels when sigma is not given.
    if sigma <= 0. && n <= 7 && n % 2 == 1 {
        return match n {
            1 => vec![1.],
            3 => vec![0.25, 0.5, 0.25],
            5 => vec![0.0625, 0.25, 0.375, 0.25, 0.0625],
            _ => vec![0.03125, 0.109375, 0.21875, 0.28125, 0.21875, 0.109375, 0.03125],
        };
    }
    let s = if sigma > 0. { sigma } else { 0.3 * ((n as f64 - 1.) * 0.5 - 1.) + 0.8 };
    let v: Vec<f64> = (0..n).map(|i| (-(i as f64 - (n as f64 - 1.) / 2.).powi(2) / (2. * s * s)).exp()).collect();
    let t: f64 = v.iter().sum();
    v.iter().map(|x| (x / t) as f32).collect()
}

/// cv2.GaussianBlur(m, (0, 0), sigma) for float images.
pub fn gaussian(m: &ImgF, sigma: f64) -> ImgF {
    gaussian_n(m, ((sigma * 8. + 1.).round_ties_even() as usize) | 1, sigma)
}

pub fn gaussian_n(m: &ImgF, n: usize, sigma: f64) -> ImgF {
    let k = gaussian_kernel(n, sigma);
    conv_sep(m, &k, &k)
}

/// Mean over an n x n window (cv2.blur).
pub fn box_blur(m: &ImgF, n: usize) -> ImgF {
    let k = vec![1. / n as f32; n];
    conv_sep(m, &k, &k)
}

/// 3x3 Sobel derivatives (d/dx, d/dy).
pub fn sobel(m: &ImgF) -> (ImgF, ImgF) {
    let (d, s) = ([-1., 0., 1.], [1., 2., 1.]);
    (conv_sep(m, &d, &s), conv_sep(m, &s, &d))
}

pub fn pyr_down(m: &Img<u8>) -> Img<u8> {
    let k = [0.0625, 0.25, 0.375, 0.25, 0.0625];
    let b = conv_sep(&m.map(|v| v as f32), &k, &k);
    let (w, h) = (m.w.div_ceil(2), m.h.div_ceil(2));
    let mut o = Img::new(w, h, m.c);
    for y in 0..h {
        for x in 0..w {
            for k in 0..m.c {
                o.px_mut(x, y)[k] = (b.px(2 * x, 2 * y)[k] + 0.5) as u8;
            }
        }
    }
    o
}

/// Structuring element as half-widths per row offset.
pub struct Element(Vec<(isize, isize, isize)>);
impl Element {
    pub fn rect(w: usize, h: usize) -> Self {
        let (ax, ay) = (w as isize / 2, h as isize / 2);
        Self((0..h as isize).map(|y| (y - ay, -ax, w as isize - 1 - ax)).collect())
    }
    /// cv2.getStructuringElement(MORPH_ELLIPSE, (w, h)).
    pub fn ellipse(w: usize, h: usize) -> Self {
        let (r, c) = (h as isize / 2, w as isize / 2);
        let inv = if r > 0 { 1. / (r * r) as f64 } else { 0. };
        Self(
            (0..h as isize)
                .filter_map(|i| {
                    let dy = i - r;
                    (dy.abs() <= r).then(|| {
                        let dx = (c as f64 * ((r * r - dy * dy) as f64 * inv).sqrt()).round_ties_even() as isize;
                        (dy, (c - dx).max(0) - c, (c + dx + 1).min(w as isize) - 1 - c)
                    })
                })
                .collect(),
        )
    }
}

fn morph<T: Pix + PartialOrd>(m: &Img<T>, e: &Element, max: bool) -> Img<T> {
    let (w, h) = (m.w as isize, m.h as isize);
    let pick = |a: T, b: T| if (b > a) == max { b } else { a };
    // Every element contains its centre. Whole rows are compared at a time, which the compiler vectorises.
    let mut o = m.clone();
    o.data.par_chunks_mut(m.w).enumerate().for_each(|(y, out)| {
        for &(dy, a, b) in e.0.iter().filter(|r| (0..h).contains(&(y as isize + r.0))) {
            let r = m.row((y as isize + dy) as usize);
            for s in a.max(1 - w)..=b.min(w - 1) {
                let (to, from) = ((-s).max(0) as usize, s.max(0) as usize);
                out[to..].iter_mut().zip(&r[from..]).for_each(|(o, v)| *o = pick(*o, *v));
            }
        }
    });
    o
}

/// Single-channel maximum filter; pixels outside the image never win (cv2 default border).
pub fn dilate<T: Pix + PartialOrd>(m: &Img<T>, e: &Element) -> Img<T> {
    morph(m, e, true)
}
pub fn erode<T: Pix + PartialOrd>(m: &Img<T>, e: &Element) -> Img<T> {
    morph(m, e, false)
}
pub fn open<T: Pix + PartialOrd>(m: &Img<T>, e: &Element) -> Img<T> {
    dilate(&erode(m, e), e)
}
pub fn close<T: Pix + PartialOrd>(m: &Img<T>, e: &Element) -> Img<T> {
    erode(&dilate(m, e), e)
}

/// Exact Euclidean distance to the nearest zero pixel (scipy distance_transform_edt;
/// cv2.distanceTransform with DIST_MASK_PRECISE).
pub fn distance(m: &Gray) -> ImgF {
    let (w, h) = (m.w, m.h);
    let inf = 1e20f64;
    fn dt(f: &[f64], out: &mut [f64], v: &mut [usize], z: &mut [f64]) {
        let n = f.len();
        let mut k = 0;
        v[0] = 0;
        z[0] = f64::NEG_INFINITY;
        z[1] = f64::INFINITY;
        for q in 1..n {
            loop {
                let p = v[k];
                let s = ((f[q] + (q * q) as f64) - (f[p] + (p * p) as f64)) / (2 * (q - p)) as f64;
                if s <= z[k] {
                    k -= 1;
                    continue;
                }
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = f64::INFINITY;
                break;
            }
        }
        k = 0;
        for (q, o) in out.iter_mut().enumerate() {
            while z[k + 1] < q as f64 {
                k += 1
            }
            *o = (q as f64 - v[k] as f64).powi(2) + f[v[k]];
        }
    }
    let mut cols = vec![0f64; w * h]; // column-major
    cols.par_chunks_mut(h).enumerate().for_each(|(x, c)| {
        let f: Vec<f64> = (0..h).map(|y| if m.data[y * w + x] == 0 { 0. } else { inf }).collect();
        dt(&f, c, &mut vec![0; h], &mut vec![0.; h + 1]);
    });
    let mut o = ImgF::new(w, h, 1);
    o.data.par_chunks_mut(w).enumerate().for_each(|(y, r)| {
        let f: Vec<f64> = (0..w).map(|x| cols[x * h + y]).collect();
        let mut d = vec![0.; w];
        dt(&f, &mut d, &mut vec![0; w], &mut vec![0.; w + 1]);
        r.iter_mut().zip(d).for_each(|(a, b)| *a = b.sqrt() as f32);
    });
    o
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Blob {
    pub x0: usize,
    pub y0: usize,
    /// Exclusive.
    pub x1: usize,
    pub y1: usize,
    pub area: usize,
    pub cx: f64,
    pub cy: f64,
}

/// 8-connected components of the nonzero pixels, numbered in raster order. Label 0 (and
/// `blobs[0]`, left empty) is the background.
pub fn components(m: &Gray) -> (Img<u32>, Vec<Blob>) {
    let (w, h) = (m.w, m.h);
    let mut lab = Img::<u32>::new(w, h, 1);
    let mut blobs = vec![Blob::default()];
    let mut stack = vec![];
    for s in 0..w * h {
        if m.data[s] == 0 || lab.data[s] != 0 {
            continue;
        }
        let id = blobs.len() as u32;
        let mut b = Blob { x0: w, y0: h, ..Default::default() };
        lab.data[s] = id;
        stack.push(s);
        while let Some(i) = stack.pop() {
            let (x, y) = (i % w, i / w);
            b = Blob { x0: b.x0.min(x), y0: b.y0.min(y), x1: b.x1.max(x + 1), y1: b.y1.max(y + 1), area: b.area + 1, cx: b.cx + x as f64, cy: b.cy + y as f64 };
            for ny in y.saturating_sub(1)..(y + 2).min(h) {
                for nx in x.saturating_sub(1)..(x + 2).min(w) {
                    let j = ny * w + nx;
                    if m.data[j] != 0 && lab.data[j] == 0 {
                        lab.data[j] = id;
                        stack.push(j);
                    }
                }
            }
        }
        b.cx /= b.area as f64;
        b.cy /= b.area as f64;
        blobs.push(b);
    }
    (lab, blobs)
}

/// cv2.goodFeaturesToTrack (minimum-eigenvalue score, 3x3 Sobel).
pub fn good_features(m: &Gray, max: usize, quality: f32, min_dist: f32, mask: Option<&Gray>, block: usize) -> Vec<[f32; 2]> {
    let (w, h) = (m.w, m.h);
    let (gx, gy) = sobel(&m.map(|v| v as f32));
    let scale = 1. / (4. * block as f32 * 255.);
    let mut t = ImgF::new(w, h, 3);
    t.data.par_chunks_mut(3).enumerate().for_each(|(i, o)| {
        let (a, b) = (gx.data[i] * scale, gy.data[i] * scale);
        o.copy_from_slice(&[a * a, a * b, b * b]);
    });
    let n = block as f32 * block as f32;
    let t = box_blur(&t, block);
    let eig = ImgF::from_vec(w, h, 1, t.data.par_chunks(3).map(|v| {
        let (a, b, c) = (v[0] * n * 0.5, v[1] * n, v[2] * n * 0.5);
        a + c - ((a - c).powi(2) + b * b).sqrt()
    }).collect());
    let inside = |i: usize| mask.is_none_or(|k| k.data[i] != 0);
    let top = eig.data.iter().enumerate().filter(|(i, _)| inside(*i)).fold(0f32, |a, (_, &v)| a.max(v));
    let thr = top * quality;
    let peak = dilate(&eig, &Element::rect(3, 3));
    let mut c: Vec<usize> = (1..h.saturating_sub(1))
        .flat_map(|y| (1..w.saturating_sub(1)).map(move |x| y * w + x))
        .filter(|&i| eig.data[i] > thr && eig.data[i] == peak.data[i] && inside(i))
        .collect();
    c.sort_by(|&a, &b| eig.data[b].total_cmp(&eig.data[a]).then(b.cmp(&a)));
    let cell = min_dist.max(1.).round() as usize;
    let gw = w.div_ceil(cell);
    let mut grid = vec![vec![]; gw * h.div_ceil(cell)];
    let mut out: Vec<[f32; 2]> = vec![];
    for i in c {
        let (x, y) = (i % w, i / w);
        let (cx, cy) = (x / cell, y / cell);
        let near = (cy.saturating_sub(1)..(cy + 2).min(h.div_ceil(cell))).any(|j| {
            (cx.saturating_sub(1)..(cx + 2).min(gw)).any(|k| {
                grid[j * gw + k].iter().any(|&p: &usize| {
                    let q = out[p];
                    (q[0] - x as f32).powi(2) + (q[1] - y as f32).powi(2) < min_dist * min_dist
                })
            })
        });
        if min_dist >= 1. && near {
            continue;
        }
        grid[cy * gw + cx].push(out.len());
        out.push([x as f32, y as f32]);
        if out.len() == max {
            break;
        }
    }
    out
}

pub struct LkParams {
    pub win: usize,
    pub levels: usize,
    pub iters: usize,
    pub eps: f32,
}
impl Default for LkParams {
    fn default() -> Self {
        Self { win: 21, levels: 3, iters: 30, eps: 0.01 }
    }
}

/// Image pyramid with Scharr gradients, reusable across Lucas-Kanade calls.
pub struct LkPyramid(Vec<(ImgF, ImgF, ImgF)>);
impl LkPyramid {
    pub fn new(m: &Gray, levels: usize, win: usize) -> Self {
        let mut out = vec![];
        let mut cur = m.clone();
        loop {
            let f = cur.map(|v| v as f32);
            let (d, s) = ([-1., 0., 1.], [3. / 32., 10. / 32., 3. / 32.]);
            let (gx, gy) = (conv_sep(&f, &d, &s), conv_sep(&f, &s, &d));
            out.push((f, gx, gy));
            if out.len() > levels || cur.w.div_ceil(2) <= win || cur.h.div_ceil(2) <= win {
                return Self(out);
            }
            cur = pyr_down(&cur);
        }
    }
}

#[inline]
fn bil(m: &ImgF, x: f32, y: f32) -> f32 {
    let (fx, fy) = (x.floor(), y.floor());
    let (a, b) = (x - fx, y - fy);
    let (ix, iy) = (fx as isize, fy as isize);
    let g = |x: isize, y: isize| m.data[reflect(y, m.h) * m.w + reflect(x, m.w)];
    if ix >= 0 && iy >= 0 && (ix as usize) + 1 < m.w && (iy as usize) + 1 < m.h {
        let i = iy as usize * m.w + ix as usize;
        let d = &m.data;
        return (d[i] * (1. - a) + d[i + 1] * a) * (1. - b) + (d[i + m.w] * (1. - a) + d[i + m.w + 1] * a) * b;
    }
    (g(ix, iy) * (1. - a) + g(ix + 1, iy) * a) * (1. - b) + (g(ix, iy + 1) * (1. - a) + g(ix + 1, iy + 1) * a) * b
}

/// Bilinear n x n window with its first sample at (x, y). All samples share one pair of weights.
fn window(m: &ImgF, x: f32, y: f32, n: usize, out: &mut [f32]) {
    let (fx, fy) = (x.floor(), y.floor());
    let (a, b) = (x - fx, y - fy);
    if fx < 0. || fy < 0. || fx as usize + n >= m.w || fy as usize + n >= m.h {
        out.iter_mut().enumerate().for_each(|(k, o)| *o = bil(m, x + (k % n) as f32, y + (k / n) as f32));
        return;
    }
    let w = [(1. - a) * (1. - b), a * (1. - b), (1. - a) * b, a * b];
    for (r, o) in out.chunks_exact_mut(n).enumerate() {
        let i = (fy as usize + r) * m.w + fx as usize;
        let (p, q) = (&m.data[i..i + n + 1], &m.data[i + m.w..i + m.w + n + 1]);
        for (c, o) in o.iter_mut().enumerate() {
            *o = p[c] * w[0] + p[c + 1] * w[1] + q[c] * w[2] + q[c + 1] * w[3];
        }
    }
}

/// cv2 mirrors the image at its border, but takes gradients there as zero. Coarse levels are hardly larger than the
/// window, so this decides which points survive. Redo a gradient `window` that reaches outside.
fn fade(m: &ImgF, x: f32, y: f32, n: usize, out: &mut [f32]) {
    let (fx, fy) = (x.floor(), y.floor());
    if fx >= 0. && fy >= 0. && (fx as usize) + n < m.w && (fy as usize) + n < m.h {
        return;
    }
    let (a, b) = (x - fx, y - fy);
    let g = |x: isize, y: isize| {
        let inside = x >= 0 && y >= 0 && x < m.w as isize && y < m.h as isize;
        if inside { m.data[y as usize * m.w + x as usize] } else { 0. }
    };
    for (k, o) in out.iter_mut().enumerate() {
        let (x, y) = (fx as isize + (k % n) as isize, fy as isize + (k / n) as isize);
        *o = (g(x, y) * (1. - a) + g(x + 1, y) * a) * (1. - b) + (g(x, y + 1) * (1. - a) + g(x + 1, y + 1) * a) * b;
    }
}

/// Dot product in eight parallel sums, one AVX register.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut s = [0f32; 8];
    let (x, y) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: f32 = x.remainder().iter().zip(y.remainder()).map(|(p, q)| p * q).sum();
    for (p, q) in x.zip(y) {
        for i in 0..8 {
            s[i] += p[i] * q[i];
        }
    }
    s.iter().sum::<f32>() + tail
}

/// Mean absolute difference of the win x win windows around `p` in `a` and `q` in `b`, the `err`
/// output of cv2.calcOpticalFlowPyrLK.
pub fn lk_error(a: &LkPyramid, b: &LkPyramid, p: [f32; 2], q: [f32; 2], win: usize) -> f32 {
    let half = (win as f32 - 1.) / 2.;
    let (mut u, mut v) = (vec![0.; win * win], vec![0.; win * win]);
    window(&a.0[0].0, p[0] - half, p[1] - half, win, &mut u);
    window(&b.0[0].0, q[0] - half, q[1] - half, win, &mut v);
    u.iter().zip(&v).map(|(a, b)| (a - b).abs()).sum::<f32>() / u.len() as f32
}

/// cv2.calcOpticalFlowPyrLK. `guess` seeds the target positions. None = lost.
pub fn lucas_kanade(a: &LkPyramid, b: &LkPyramid, pts: &[[f32; 2]], guess: Option<&[[f32; 2]]>, p: &LkParams) -> Vec<Option<[f32; 2]>> {
    let half = (p.win as f32 - 1.) / 2.;
    let n = p.win * p.win;
    pts.par_iter()
        .enumerate()
        .map(|(i, &pt)| {
            let top = (a.0.len().min(b.0.len()) - 1).min(p.levels);
            let start = guess.map_or(pt, |g| g[i]);
            let mut q = start.map(|v| v / (1 << top) as f32);
            let (mut iv, mut gx, mut gy, mut diff) = (vec![0f32; n], vec![0f32; n], vec![0f32; n], vec![0f32; n]);
            for l in (0..=top).rev() {
                let s = (1 << l) as f32;
                let (ia, ax, ay) = &a.0[l];
                let ib = &b.0[l].0;
                let c = [pt[0] / s - half, pt[1] / s - half];
                let out = |v: [f32; 2]| v[0].floor() < -(p.win as f32) || v[1].floor() < -(p.win as f32) || v[0].floor() >= ia.w as f32 || v[1].floor() >= ia.h as f32;
                if out(c) {
                    if l == 0 {
                        return None;
                    }
                    q = q.map(|v| v * 2.);
                    continue;
                }
                window(ia, c[0], c[1], p.win, &mut iv);
                window(ax, c[0], c[1], p.win, &mut gx);
                window(ay, c[0], c[1], p.win, &mut gy);
                fade(ax, c[0], c[1], p.win, &mut gx);
                fade(ay, c[0], c[1], p.win, &mut gy);
                let (h11, h12, h22) = (dot(&gx, &gx), dot(&gx, &gy), dot(&gy, &gy));
                let det = h11 * h22 - h12 * h12;
                let min_eig = (h11 + h22 - ((h11 - h22).powi(2) + 4. * h12 * h12).sqrt()) / (2 * n) as f32;
                // cv2's minEigThreshold of 1e-4, in its units of gradient^2 / 1024.
                if min_eig < 1e-4 * 1024. || det < f32::EPSILON {
                    if l == 0 {
                        return None;
                    }
                    q = q.map(|v| v * 2.);
                    continue;
                }
                let mut prev = [0f32; 2];
                for j in 0..p.iters {
                    let o = [q[0] - half, q[1] - half];
                    if out(o) {
                        if l == 0 {
                            return None;
                        }
                        break;
                    }
                    window(ib, o[0], o[1], p.win, &mut diff);
                    diff.iter_mut().zip(&iv).for_each(|(d, i)| *d -= i);
                    let (b1, b2) = (dot(&diff, &gx), dot(&diff, &gy));
                    let d = [(h12 * b2 - h22 * b1) / det, (h12 * b1 - h11 * b2) / det];
                    q = [q[0] + d[0], q[1] + d[1]];
                    if d[0] * d[0] + d[1] * d[1] <= p.eps * p.eps {
                        break;
                    }
                    if j > 0 && (d[0] + prev[0]).abs() < 0.01 && (d[1] + prev[1]).abs() < 0.01 {
                        q = [q[0] - d[0] * 0.5, q[1] - d[1] * 0.5];
                        break;
                    }
                    prev = d;
                }
                if l > 0 {
                    q = q.map(|v| v * 2.);
                }
            }
            Some(q)
        })
        .collect()
}

/// q = [a, -b; b, a] p + t, as (a, b, tx, ty).
pub type Similarity = [f64; 4];

pub fn transform(m: &Similarity, p: [f64; 2]) -> [f64; 2] {
    [m[0] * p[0] - m[1] * p[1] + m[2], m[1] * p[0] + m[0] * p[1] + m[3]]
}

/// Least-squares similarity between point pairs. None if all `p` coincide.
fn similarity_fit<'a>(pairs: impl Iterator<Item = (&'a [f32; 2], &'a [f32; 2])> + Clone) -> Option<Similarity> {
    let n = pairs.clone().count() as f64;
    let mut c = [0f64; 4];
    pairs.clone().for_each(|(p, q)| [p[0], p[1], q[0], q[1]].iter().zip(&mut c).for_each(|(v, c)| *c += *v as f64 / n));
    let (mut a, mut b, mut s) = (0., 0., 0.);
    for (p, q) in pairs {
        let (x, y, u, v) = (p[0] as f64 - c[0], p[1] as f64 - c[1], q[0] as f64 - c[2], q[1] as f64 - c[3]);
        a += x * u + y * v;
        b += x * v - y * u;
        s += x * x + y * y;
    }
    (s > 0.).then(|| [a / s, b / s, c[2] - (a * c[0] - b * c[1]) / s, c[3] - (b * c[0] + a * c[1]) / s])
}

/// cv2.estimateAffinePartial2D (RANSAC, same random sequence) with at most `tries` tries: model and inliers.
pub fn similarity(p: &[[f32; 2]], q: &[[f32; 2]], threshold: f64, tries: usize) -> Option<(Similarity, Vec<bool>)> {
    let n = p.len();
    if n < 2 {
        return None;
    }
    let mut state = u64::MAX;
    let mut uniform = || {
        state = (state as u32 as u64).wrapping_mul(4164903690).wrapping_add(state >> 32);
        (state as u32 % n as u32) as usize
    };
    let mut best: (usize, Vec<bool>) = (1, vec![]);
    let (mut iter, mut limit) = (0, tries);
    while iter < limit {
        iter += 1;
        let i = if n == 2 { 0 } else { uniform() };
        let mut j = if n == 2 { 1 } else { uniform() };
        while j == i {
            j = uniform();
        }
        let Some(m) = similarity_fit([i, j].iter().map(|&k| (&p[k], &q[k]))) else { continue };
        let ok: Vec<bool> = p.iter().zip(q).map(|(p, q)| {
            let e = transform(&m, p.map(f64::from));
            ((e[0] - q[0] as f64).powi(2) + (e[1] - q[1] as f64).powi(2)) as f32 <= (threshold * threshold) as f32
        }).collect();
        let good = ok.iter().filter(|v| **v).count();
        if good > best.0 {
            best = (good, ok);
            let miss = 1. - (good as f64 / n as f64).powi(2);
            if miss < f64::MIN_POSITIVE {
                break;
            }
            let (num, den) = (0.01f64.ln(), miss.ln());
            limit = if den >= 0. || -num >= limit as f64 * -den { limit } else { (num / den).round_ties_even() as usize };
        }
    }
    let ok = best.1;
    let m = similarity_fit(p.iter().zip(q).zip(&ok).filter(|v| *v.1).map(|v| v.0))?;
    Some((m, ok))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn similarity_survives_outliers() {
        let m = [1.1, 0.2, 5., -3.];
        let p: Vec<[f32; 2]> = (0..30).map(|i| [(i * 37 % 100) as f32, (i * 61 % 90) as f32]).collect();
        let q: Vec<[f32; 2]> = p.iter().enumerate().map(|(i, p)| if i % 3 == 0 { [i as f32, 200.] } else { transform(&m, p.map(f64::from)).map(|v| v as f32) }).collect();
        let (r, ok) = similarity(&p, &q, 1., 2000).unwrap();
        assert!(r.iter().zip(m).all(|(a, b)| (a - b).abs() < 1e-3), "{r:?}");
        assert_eq!(ok.iter().filter(|v| **v).count(), 20);
    }
}
