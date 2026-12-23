//! One pseudo-view: the front camera's photographs warped into another camera through measured depth
//! (the rendering part of pipeline/ibr/teacher.py). No colour is invented: every pixel is a photograph's.
use crate::flow::farneback;
use ds_core::{
    cv::{dilate, erode, gaussian, reflect, to_gray, Element},
    geom::*,
    img::{Gray, Img, ImgF, Rgb},
};

/// Output image, and the grid (a fifth of it) that carries the geometry.
pub const OW: usize = 1440;
pub const OH: usize = 900;
const UP: usize = 5;
const L: usize = OW / UP;
const H: usize = OH / UP;
/// Grid of the photographs' depth, labels and row poses.
pub const SW: usize = 362;
pub const SH: usize = 234;

/// Focal length of the output, pixels: 50 degrees vertically.
pub fn focal() -> f64 {
    (OH / 2) as f64 / 25f64.to_radians().tan()
}

fn smooth(x: f32) -> f32 {
    let x = x.clamp(0., 1.);
    x * x * (3. - 2. * x)
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn single(v: V3) -> [f32; 3] {
    [v.x as f32, v.y as f32, v.z as f32]
}

/// World-from-camera pose of every row of the small grid for one exposure.
pub struct Rows(pub Vec<Pose>);

impl Rows {
    pub fn new(cam: &Camera, tr: &Trajectory, t: f64) -> Self {
        Self((0..SH).map(|y| tr.world_cam(cam, t, Some((y as f64 + 0.5) * cam.height as f64 / SH as f64))).collect())
    }
    fn middle(&self) -> &Pose {
        &self.0[SH / 2]
    }
}

/// A photograph with corrected colours.
pub struct Photo {
    pub im: Rgb,
    /// Share of moving objects around each cell of the small grid.
    pub movers: ImgF,
    pub rows: Rows,
    /// Pose of the middle row.
    pub pose: Pose,
}

/// A keyframe with depth, as a sheet of points on the small grid.
pub struct Key {
    /// Relative to the pose of the middle row.
    pub points: Vec<[f32; 3]>,
    pub valid: Vec<bool>,
    /// Sky, moving, road, depth confidence.
    pub labels: ImgF,
    pub rows: Rows,
}

/// What a view is made from.
pub struct Shot<'a> {
    pub cam: &'a Camera,
    /// The photograph that owns the view and the one after or before it.
    pub base: &'a Photo,
    pub other: &'a Photo,
    /// Share of `other` where both agree.
    pub blend: f32,
    /// Keyframes around the base photograph and its place between them.
    pub keys: [&'a Key; 2],
    pub between: f32,
}

pub struct View {
    pose: Pose,
    /// World directions of the grid with unit depth, and the inverse depth of the road along them.
    ray: Vec<[f32; 3]>,
    road: Vec<f32>,
}

/// Rendered images. `weight`: 0 unknown to 255 certain; `sky`: 255 where nothing stands in front of the sky.
pub struct Out {
    pub rgb: Rgb,
    pub weight: Gray,
    pub sky: Gray,
    /// Centimetres.
    pub depth: Img<u16>,
}

/// Bilinear sample with the border replicated.
#[inline]
fn tap<const C: usize>(m: &[f32], w: usize, h: usize, [x, y]: [f32; 2]) -> [f32; C] {
    let (x, y) = (x.clamp(0., (w - 1) as f32), y.clamp(0., (h - 1) as f32));
    let (i, j) = ((x as usize).min(w - 2), (y as usize).min(h - 2));
    let (a, b) = (x - i as f32, y - j as f32);
    let p = &m[(j * w + i) * C..][..2 * C];
    let q = &m[((j + 1) * w + i) * C..][..2 * C];
    std::array::from_fn(|k| (p[k] * (1. - a) + p[C + k] * a) * (1. - b) + (q[k] * (1. - a) + q[C + k] * a) * b)
}

/// The same on a photograph.
#[inline]
fn colour(m: &Rgb, [x, y]: [f32; 2]) -> [u8; 3] {
    let (x, y) = (x.clamp(0., (m.w - 1) as f32), y.clamp(0., (m.h - 1) as f32));
    let (i, j) = ((x as usize).min(m.w - 2), (y as usize).min(m.h - 2));
    let (a, b) = (x - i as f32, y - j as f32);
    let p = &m.data[(j * m.w + i) * 3..][..6];
    let q = &m.data[((j + 1) * m.w + i) * 3..][..6];
    let f = |v: u8| v as f32;
    std::array::from_fn(|k| ((f(p[k]) * (1. - a) + f(p[3 + k]) * a) * (1. - b) + (f(q[k]) * (1. - a) + f(q[3 + k]) * a) * b + 0.5) as u8)
}

/// Calls `f` with the grid enlarged to the output size (cv2.INTER_LINEAR) for the pixels of row `y` whose cell is wanted.
fn enlarge<const C: usize>(m: &[[f32; C]], want: &Gray, y: usize, mut f: impl FnMut(usize, [f32; C])) {
    let at = |i: usize, n: usize| {
        let p = ((i as f32 + 0.5) / UP as f32 - 0.5).clamp(0., (n - 1) as f32);
        let k = (p as usize).min(n - 2);
        (k, p - k as f32)
    };
    let (j, b) = at(y, H);
    let mix = |p: &[f32; C], q: &[f32; C], a: f32| -> [f32; C] { std::array::from_fn(|k| p[k] + (q[k] - p[k]) * a) };
    let down = |x: usize| mix(&m[j * L + x], &m[(j + 1) * L + x], b);
    for (cell, _) in want.row(y / UP).iter().enumerate().filter(|v| *v.1 > 0) {
        for x in cell * UP..(cell + 1) * UP {
            let (i, a) = at(x, L);
            f(x, mix(&down(i), &down(i + 1), a));
        }
    }
}

/// Square extremum filter; pixels outside the image never win.
fn extreme(m: &Gray, r: usize, pick: impl Fn(u8, u8) -> u8) -> Gray {
    let (w, h) = (m.w, m.h);
    let mut a = m.clone();
    for (o, s) in a.data.chunks_exact_mut(w).zip(m.data.chunks_exact(w)) {
        for d in 1..=r {
            o[d..].iter_mut().zip(s).for_each(|(o, s)| *o = pick(*o, *s));
            o.iter_mut().zip(&s[d..]).for_each(|(o, s)| *o = pick(*o, *s));
        }
    }
    let mut b = a.clone();
    for (y, o) in b.data.chunks_exact_mut(w).enumerate() {
        for j in y.saturating_sub(r)..(y + r + 1).min(h) {
            o.iter_mut().zip(a.row(j)).for_each(|(o, s)| *o = pick(*o, *s));
        }
    }
    b
}

/// Sums over 9 x 9 pixels, borders mirrored.
fn box9(m: &Gray) -> Vec<u16> {
    let (w, h) = (m.w, m.h);
    let mut col = vec![0u16; w];
    let mut out = vec![0u16; w * h];
    for (y, out) in out.chunks_exact_mut(w).enumerate() {
        let y = y as isize;
        let row = |j: isize| m.row(reflect(j, h));
        if y == 0 {
            (-4..=4).for_each(|j| col.iter_mut().zip(row(j)).for_each(|(c, v)| *c += *v as u16));
        } else {
            col.iter_mut().zip(row(y + 4)).zip(row(y - 5)).for_each(|((c, a), b)| *c = *c + *a as u16 - *b as u16);
        }
        let mut s: u16 = (-4..=4).map(|x| col[reflect(x, w)]).sum();
        for (x, o) in out.iter_mut().enumerate() {
            let x = x as isize;
            if x > 0 {
                s = s + col[reflect(x + 4, w)] - col[reflect(x - 5, w)];
            }
            *o = s;
        }
    }
    out
}

impl View {
    pub fn new(pose: Pose, tr: &Trajectory, t: f64) -> Self {
        let f = focal() / UP as f64;
        let ray = (0..L * H).map(|i| pose.r * V3::new(((i % L) as f64 + 0.5 - L as f64 / 2.) / f, ((i / L) as f64 + 0.5 - H as f64 / 2.) / f, 1.));
        let ray: Vec<[f32; 3]> = ray.map(single).collect();
        let ego = tr.world_ego(t);
        let (n, h) = tr.ground_plane(t);
        let n = ego.r * n;
        let height = ((pose.p - ego.p).dot(&n) + h).max(1.) as f32;
        let n = single(n);
        let road = ray.iter().map(|r| (-dot(*r, n) / height).clamp(0., 0.5)).collect();
        Self { pose, ray, road }
    }

    /// Small-grid position at which an exposure sees each cell at inverse depth `z`, and a weight that falls to
    /// zero at the image border. NaN: not asked, weight 0.
    fn project(&self, cam: &Camera, rows: &Rows, z: &[f32]) -> (Vec<[f32; 2]>, Vec<f32>) {
        let [fx, fy, cx, cy, k @ ..] = cam.params.map(|v| v as f32);
        let (sx, sy) = (SW as f32 / cam.width as f32, SH as f32 / cam.height as f32);
        // Columns of the rotation and the offset of the view's centre.
        let rows: Vec<([[f32; 3]; 3], [f32; 3])> = rows.0.iter().map(|q| (std::array::from_fn(|c| single(q.r.column(c).into())), single(self.pose.p - q.p))).collect();
        let lens = |v: [f32; 3]| {
            let rho = v[0].hypot(v[1]);
            let a = rho.atan2(v[2]);
            let u = a * a;
            let f = a * (1. + u * (k[0] + u * (k[1] + u * (k[2] + u * k[3])))) / rho.max(1e-6);
            [(fx * v[0] * f + cx) * sx - 0.5, (fy * v[1] * f + cy) * sy - 0.5]
        };
        let see = |i: usize, row: usize| {
            let (r, d) = &rows[row];
            let v: [f32; 3] = std::array::from_fn(|c| self.ray[i][c] + d[c] * z[i]);
            [dot(v, r[0]), dot(v, r[1]), dot(v, r[2])]
        };
        (0..L * H)
            .map(|i| {
                if z[i].is_nan() {
                    return ([0.; 2], 0.);
                }
                let mut v = see(i, SH / 2);
                let mut p = lens(v);
                // Rolling shutter: use the pose of the row that sees the point.
                for _ in 0..2 {
                    let y = p[1].clamp(0., (SH - 1) as f32);
                    let j = y as usize;
                    let (a, b) = (see(i, j), see(i, (j + 1).min(SH - 1)));
                    v = std::array::from_fn(|c| a[c] + (y - j as f32) * (b[c] - a[c]));
                    p = lens(v);
                }
                let rim = p[0].min((SW - 1) as f32 - p[0]).min(p[1]).min((SH - 1) as f32 - p[1]);
                (p, if v[2] > 0.06 { smooth((rim - 1.) / 12.) } else { 0. })
            })
            .unzip()
    }

    /// Inverse depth of a keyframe's sheet seen from here, -1 where it does not reach. Back faces own nothing.
    fn surface(&self, key: &Key) -> Vec<f32> {
        let r = self.pose.r.transpose();
        let shift = single(r * (key.rows.middle().p - self.pose.p));
        let r: [[f32; 3]; 3] = std::array::from_fn(|k| single(r.row(k).transpose()));
        let f = focal() as f32 / UP as f32;
        let v: Vec<Option<[f32; 3]>> = key
            .points
            .iter()
            .zip(&key.valid)
            .map(|(p, ok)| {
                let q: [f32; 3] = std::array::from_fn(|k| dot(r[k], *p) + shift[k]);
                (*ok && q[2] > 0.5).then(|| [q[0] / q[2] * f + L as f32 / 2. - 0.5, q[1] / q[2] * f + H as f32 / 2. - 0.5, 1. / q[2]])
            })
            .collect();
        let mut z = vec![-1f32; L * H];
        let mut triangle = |i: usize, j: usize, k: usize| {
            let (Some(a), Some(b), Some(c)) = (v[i], v[j], v[k]) else { return };
            let (ux, uy, vx, vy) = (b[0] - a[0], b[1] - a[1], c[0] - a[0], c[1] - a[1]);
            let d = ux * vy - uy * vx;
            if d < 1e-5 {
                return;
            }
            let span = |k: usize, n: usize| {
                let (lo, hi) = (a[k].min(b[k]).min(c[k]).ceil().max(0.), a[k].max(b[k]).max(c[k]).floor().min(n as f32 - 1.));
                lo as usize..(hi + 1.) as usize
            };
            for y in span(1, H) {
                for x in span(0, L) {
                    let (dx, dy) = (x as f32 - a[0], y as f32 - a[1]);
                    let (m, n) = ((dx * vy - dy * vx) / d, (ux * dy - uy * dx) / d);
                    if m >= -0.00001 && n >= -0.00001 && m + n <= 1.00001 {
                        let o = &mut z[y * L + x];
                        *o = o.max(a[2] + m * (b[2] - a[2]) + n * (c[2] - a[2]));
                    }
                }
            }
        };
        for i in (0..SH - 1).flat_map(|y| (0..SW - 1).map(move |x| y * SW + x)) {
            triangle(i, i + 1, i + SW);
            triangle(i + 1, i + SW + 1, i + SW);
        }
        z
    }

    /// Inverse depth, its reliability, and the cells that are certainly road or sky.
    fn geometry(&self, s: &Shot) -> (Vec<f32>, Vec<f32>, Vec<bool>, Vec<bool>) {
        let d = s.keys.map(|k| self.surface(k));
        let f = s.between;
        let relief: Vec<f32> = (0..L * H)
            .map(|i| match (d[0][i], d[1][i]) {
                (a, b) if a > 0. && b > 0. => (1. - f) * a + f * b,
                (a, b) if b > 0. => b.max(a),
                (a, _) => a.max(0.),
            })
            .collect();
        // Labels both keyframes agree on, asked only where they decide something.
        let look = |z: Vec<f32>, f: fn([f32; 4], f32) -> f32| {
            let mut low = vec![1f32; L * H];
            for k in s.keys {
                let (p, ok) = self.project(s.cam, &k.rows, &z);
                (0..L * H).for_each(|i| low[i] = low[i].min(f(tap(&k.labels.data, SW, SH, p[i]), ok[i])));
            }
            low
        };
        let ask = |z: &[f32], f: &dyn Fn(usize) -> bool| -> Vec<f32> { (0..L * H).map(|i| if f(i) { z[i] } else { f32::NAN }).collect() };
        let road = look(ask(&self.road, &|i| self.road[i] > 0.004 && d.iter().all(|d| d[i] <= self.road[i] + 0.008)), |a, ok| if a[1] < 0.02 { a[2] * ok } else { 0. });
        let ground: Vec<bool> = road.iter().map(|v| *v > 0.86).collect();
        let sky = look(ask(&[0.; L * H], &|i| d[0][i] <= 0. && d[1][i] <= 0. && !ground[i]), |a, ok| if a[1] < 0.02 { a[0] * ok } else { 0. });
        let sky: Vec<bool> = sky.iter().map(|v| *v > 0.965).collect();
        let solid = |i: usize| d[0][i] > 0. && d[1][i] > 0.;
        // -1 where something moves.
        let support = look(ask(&relief, &|i| ground[i] || solid(i)), |a, ok| if a[1] > 0.035 { -1. } else if a[3] > 0.05 { ok } else { 0. });
        let z: Vec<f32> = (0..L * H).map(|i| if ground[i] { self.road[i] } else if sky[i] { 0. } else { relief[i] }).collect();

        // Disagreement of the two keyframes and depth steps count by the image shift they would cause.
        let base = (self.pose.p - s.base.pose.p).norm() as f32;
        let scale = focal() as f32 * base;
        let m = ImgF::from_vec(L, H, 1, z.clone());
        let e = Element::rect(3, 3);
        let (hi, lo) = (dilate(&m, &e), erode(&m, &e));
        let far = (-0.09 * (base - 5.).max(0.)).exp();
        let weight = (0..L * H)
            .map(|i| {
                if support[i] < 0. {
                    0.
                } else if ground[i] {
                    0.97
                } else if solid(i) {
                    let (a, b) = (scale * (d[1][i] - d[0][i]) / 4.2, scale * (hi.data[i] - lo.data[i]) / 14.);
                    0.81 * (-a * a - b * b).exp() * support[i] * if z[i] > 1. / 25. { 0.62 } else { 1. } * far
                } else {
                    0.
                }
            })
            .collect();
        (z, weight, ground, sky)
    }

    /// Photograph position of every cell, border weight (0 outside `ok`), and where the photograph is usable.
    fn aim(&self, cam: &Camera, photo: &Photo, z: &[f32]) -> (Vec<[f32; 2]>, Vec<f32>, Vec<bool>) {
        let (p, mut rim) = self.project(cam, &photo.rows, z);
        let (sx, sy) = (cam.width as f32 / SW as f32, cam.height as f32 / SH as f32);
        let uv: Vec<[f32; 2]> = p.iter().map(|p| [(p[0] + 0.5) * sx - 0.5, (p[1] + 0.5) * sy - 0.5]).collect();
        let good = (0..L * H).map(|i| {
            let clear = tap::<1>(&photo.movers.data, SW, SH, p[i])[0] < 0.012;
            (rim[i] > 0. && clear && cam.mask_at(V2::new(uv[i][0] as f64 + 0.5, uv[i][1] as f64 + 0.5))) as u8
        });
        let good = erode(&Gray::from_vec(L, H, 1, good.collect()), &Element::rect(3, 3));
        let ok: Vec<bool> = good.data.iter().map(|v| *v > 0).collect();
        rim.iter_mut().zip(&ok).filter(|v| !v.1).for_each(|v| *v.0 = 0.);
        (uv, rim, ok)
    }

    pub fn render(&self, s: &Shot) -> Out {
        let (z, mut weight, ground, sky) = self.geometry(s);
        let (uv, rim, ok) = self.aim(s.cam, s.base, &z);
        let (uv2, _, ok2) = self.aim(s.cam, s.other, &z);
        weight.iter_mut().zip(strength(&uv)).zip(&rim).for_each(|((w, s), r)| *w *= s * r);

        // A small residual flow aligns the second photograph on standing surfaces.
        let small = |m: &Rgb, uv: &[[f32; 2]]| to_gray(&Rgb::from_vec(L, H, 3, uv.iter().flat_map(|p| colour(m, *p)).collect()));
        let flow = farneback(&small(&s.base.im, &uv), &small(&s.other.im, &uv2));
        let flow = gaussian(&ImgF::from_vec(L, H, 2, flow.into_flattened()), 1.);
        let aims: Vec<[f32; 4]> = (0..L * H)
            .map(|i| {
                let v = flow.px(i % L, i / L);
                let q = if !ground[i] && weight[i] > 0.1 && ok2[i] && v[0].hypot(v[1]) < 0.15 {
                    tap(uv2.as_flattened(), L, H, [(i % L) as f32 + v[0], (i / L) as f32 + v[1]])
                } else {
                    uv2[i]
                };
                [uv[i][0], uv[i][1], q[0], q[1]]
            })
            .collect();

        let (mut one, mut two) = (Rgb::new(OW, OH, 3), Rgb::new(OW, OH, 3));
        let mut diff = Gray::new(OW, OH, 1);
        // Only cells that can end up in the view, and the 12 pixels the filters below look around them.
        let own = Gray::from_vec(L, H, 1, (0..L * H).map(|i| (weight[i] > 0. || sky[i] && ok[i]) as u8).collect());
        let near = extreme(&own, 3, u8::max);
        for y in 0..OH {
            enlarge(&aims, &near, y, |x, a| {
                let (p, q) = (colour(&s.base.im, [a[0], a[1]]), colour(&s.other.im, [a[2], a[3]]));
                one.px_mut(x, y).copy_from_slice(&p);
                two.px_mut(x, y).copy_from_slice(&q);
                diff.data[y * OW + x] = (0..3).map(|k| p[k].abs_diff(q[k])).max().unwrap();
            });
        }
        let around = box9(&diff);
        // Sky labels are coarse: thin dark wires and poles must not count as open sky.
        let luma = to_gray(&one);
        let closed = extreme(&extreme(&luma, 5, u8::max), 5, u8::min);
        let wire = Gray::from_vec(OW, OH, 1, closed.data.iter().zip(&luma.data).map(|(a, b)| (a - b > 9) as u8).collect());
        let wire = extreme(&wire, 2, u8::max);

        let flag = |v: bool| v as u8 as f32;
        let cells: Vec<[f32; 6]> = (0..L * H).map(|i| [weight[i], flag(weight[i] > 0.), flag(ok[i]), flag(ok2[i]), flag(sky[i] && ok[i]), z[i]]).collect();
        for (i, p) in one.data.chunks_exact_mut(3).enumerate() {
            if own.data[i / OW / UP * L + i % OW / UP] == 0 {
                p.fill(0);
            }
        }
        let mut out = Out { rgb: one, weight: Gray::new(OW, OH, 1), sky: Gray::new(OW, OH, 1), depth: Img::new(OW, OH, 1) };
        for y in 0..OH {
            enlarge(&cells, &own, y, |x, [w, all, ok, ok2, sky, z]| {
                let i = y * OW + x;
                let (near, own) = (around[i] as f32 / 81., diff.data[i] as f32);
                let sky = sky > 0.999 && wire.data[i] == 0;
                // The second photograph can veto uncertain geometry, never extend it.
                let v = if sky || ok <= 0.999 || all < 0.999 { 0. } else { w * smooth((30. - near) / 19.) };
                let v = (v.clamp(0., 1.) * 255. + 0.5) as u8;
                let p = out.rgb.px_mut(x, y);
                if v < 4 && !sky {
                    p.fill(0);
                    return;
                }
                if ok2 > 0.999 && w > 0.07 {
                    let k = s.blend * smooth((8. - near) / 5.) * smooth((10. - own) / 6.);
                    p.iter_mut().zip(two.px(x, y)).for_each(|(p, q)| *p = (*p as f32 + (*q as f32 - *p as f32) * k + 0.5) as u8);
                }
                if sky {
                    out.sky.data[i] = 255;
                } else {
                    out.weight.data[i] = v;
                    out.depth.data[i] = (100. / z.max(0.001)).round_ties_even().min(65535.) as u16;
                }
            });
        }
        out
    }
}

/// Reject inverse folds, enlargement, streaks and undersampling, from the singular values of the photograph's
/// pixels per output pixel.
fn strength(uv: &[[f32; 2]]) -> Vec<f32> {
    let slope = |a: usize, b: usize, n: f32| -> [f32; 2] { std::array::from_fn(|c| (uv[b][c] - uv[a][c]) / (n * UP as f32)) };
    let along = |i: usize, x: usize, n: usize, step: usize| match x {
        0 => slope(i, i + step, 1.),
        _ if x == n - 1 => slope(i - step, i, 1.),
        _ => slope(i - step, i + step, 2.),
    };
    (0..L * H)
        .map(|i| {
            let (a, b) = (along(i, i % L, L, 1), along(i, i / L, H, L));
            let det = a[0] * b[1] - a[1] * b[0];
            let s = a[0] * a[0] + a[1] * a[1] + b[0] * b[0] + b[1] * b[1];
            let large = ((s + (s * s - 4. * det * det).max(0.).sqrt()) * 0.5).sqrt();
            let small = det / large.max(0.001);
            smooth((small - 0.28) / 0.75) * smooth((16. - large) / 6.) * smooth((14. - large / small.max(0.04)) / 6.)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A textured wall 30 m ahead, photographed twice, is seen correctly from 2 m behind and above.
    #[test]
    fn wall_keeps_its_texture_and_depth() {
        let forward = M3::from_columns(&[-V3::y(), -V3::z(), V3::x()]);
        let mut spec = CameraSpec {
            model: Model::Fisheye,
            width: 724,
            height: 468,
            params: [420., 420., 362., 234., 0.02, -0.004, 0., 0.],
            ego_cam: Default::default(),
            time_offset_s: 0.,
            rs_readout_s: Some(0.02),
            mask: String::new(),
        };
        spec.ego_cam = Pose::new(forward, V3::new(0., 0., 1.5)).rows();
        let cam = Camera::new("front", &spec, vec![true; 724 * 468]).unwrap();
        let t: Vec<f64> = (0..20).map(|i| i as f64 * 0.1).collect();
        let tr = Trajectory::new(t.clone(), t.iter().map(|t| Pose::new(M3::identity(), V3::new(4. * t, 0., 0.))).collect()).unwrap();
        // Where a ray meets the wall, and the wall's colour there.
        let hit = |p: V3, d: V3| p + d * ((30. - p.x) / d.x);
        let paint = |q: V3| 128. + 60. * (q.y * 0.9).sin() * (q.z * 0.7).cos();
        let ray = |q: &Pose, x: f64, y: f64| q.r * cam.unproject(V2::new(x, y)).unwrap();
        let photo = |t: f64| {
            let q: Vec<Pose> = (0..468).map(|y| tr.world_cam(&cam, t, Some(y as f64 + 0.5))).collect();
            let im = (0..724 * 468).flat_map(|i| [paint(hit(q[i / 724].p, ray(&q[i / 724], (i % 724) as f64 + 0.5, (i / 724) as f64 + 0.5))).round() as u8; 3]);
            Photo { im: Rgb::from_vec(724, 468, 3, im.collect()), movers: ImgF::new(SW, SH, 1), rows: Rows::new(&cam, &tr, t), pose: tr.world_cam(&cam, t, None) }
        };
        let key = |t: f64| {
            let rows = Rows::new(&cam, &tr, t);
            let at = |i: usize| hit(rows.0[i / SW].p, ray(&rows.0[i / SW], ((i % SW) as f64 + 0.5) * 2., ((i / SW) as f64 + 0.5) * 2.)) - rows.middle().p;
            Key { points: (0..SW * SH).map(|i| single(at(i))).collect(), valid: vec![true; SW * SH], labels: ImgF::from_vec(SW, SH, 4, [0., 0., 0., 1.].repeat(SW * SH)), rows }
        };
        let (base, other, keys) = (photo(0.5), photo(0.6), [key(0.4), key(0.8)]);
        let shot = Shot { cam: &cam, base: &base, other: &other, blend: 0.4, keys: [&keys[0], &keys[1]], between: 0.25 };
        let pose = Pose::new(forward, V3::new(0., 0.3, 2.5));
        let out = View::new(pose.clone(), &tr, 0.5).render(&shot);
        let mut known = 0;
        for i in (0..OW * OH).filter(|i| out.weight.data[*i] > 0) {
            let d = V3::new(((i % OW) as f64 + 0.5 - 720.) / focal(), ((i / OW) as f64 + 0.5 - 450.) / focal(), 1.);
            let c = paint(hit(pose.p, pose.r * d));
            assert!((out.rgb.data[3 * i] as f64 - c).abs() < 4., "pixel {i}: {} instead of {c}", out.rgb.data[3 * i]);
            assert!((out.depth.data[i] as i32 - 3000).abs() <= 2, "depth {}", out.depth.data[i]);
            known += 1;
        }
        assert!(known > OW * OH / 2, "only {known} pixels known");
        assert!(out.sky.data.iter().all(|v| *v == 0));
    }

    #[test]
    fn filters_match_their_definition() {
        let (w, h) = (23, 17);
        let m = Gray::from_vec(w, h, 1, (0..w * h).map(|i| (i * i * 7 % 251) as u8).collect());
        let (sum, max) = (box9(&m), extreme(&m, 5, u8::max));
        for (x, y) in (0..h).flat_map(|y| (0..w).map(move |x| (x, y))) {
            let near = |r: isize| (-r..=r).flat_map(move |j| (-r..=r).map(move |i| (x as isize + i, y as isize + j)));
            assert_eq!(sum[y * w + x], near(4).map(|(i, j)| m.at(reflect(i, w), reflect(j, h)) as u16).sum::<u16>());
            let inside = near(5).filter(|&(i, j)| i >= 0 && j >= 0 && i < w as isize && j < h as isize);
            assert_eq!(max.at(x, y), inside.map(|(i, j)| m.at(i as usize, j as usize)).max().unwrap());
        }
    }
}
