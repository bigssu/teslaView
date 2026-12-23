//! A small procedural street with known geometry, ray cast through the real camera model.
use ds_core::{geom::*, img::*, kd::KdTree};
use rayon::prelude::*;

pub const ROAD: u8 = 0;
const SIDEWALK: u8 = 1;
const BUILDING: u8 = 2;
const POLE: u8 = 5;
const VEGETATION: u8 = 8;
const TERRAIN: u8 = 9;
pub const SKY: u8 = 10;
pub const CAR: u8 = 13;
const FAR: f64 = 160.;

fn hash(a: i64, b: i64, c: i64) -> f64 {
    let mut h = (a as u64).wrapping_mul(0x9E3779B97F4A7C15) ^ (b as u64).wrapping_mul(0xC2B2AE3D27D4EB4F) ^ (c as u64).wrapping_mul(0x165667B19E3779F9);
    h = (h ^ (h >> 31)).wrapping_mul(0xBF58476D1CE4E5B9);
    h = (h ^ (h >> 29)).wrapping_mul(0x94D049BB133111EB);
    (h >> 11) as f64 / (1u64 << 53) as f64
}

/// Value noise in [-1, 1] at wavelength `l`, faded out where a pixel covers more than half of it.
fn noise(x: f64, y: f64, l: f64, foot: f64, seed: i64) -> f64 {
    let fade = (l / (2. * foot) - 0.5).clamp(0., 1.);
    if fade == 0. {
        return 0.;
    }
    let (x, y) = (x / l, y / l);
    let (i, j) = (x.floor(), y.floor());
    let s = |t: f64| t * t * (3. - 2. * t);
    let (a, b) = (s(x - i), s(y - j));
    let (i, j) = (i as i64, j as i64);
    let h = |p, q| hash(i + p, j + q, seed);
    fade * 2. * ((h(0, 0) * (1. - a) + h(1, 0) * a) * (1. - b) + (h(0, 1) * (1. - a) + h(1, 1) * a) * b - 0.5)
}

/// 1 inside [a, b], softened over the pixel footprint.
fn band(v: f64, a: f64, b: f64, foot: f64) -> f64 {
    let e = foot.max(0.004);
    ((v - a) / e + 0.5).clamp(0., 1.) * ((b - v) / e + 0.5).clamp(0., 1.)
}

#[derive(Clone, Copy, Debug)]
enum Shape {
    Box,
    Ellipsoid,
}

#[derive(Clone, Copy, Debug)]
struct Solid {
    /// Centre and half extents in the solid's own (yawed) frame.
    c: V3,
    h: V3,
    yaw: f64,
    /// (sin, cos) of yaw.
    dir: (f64, f64),
    shape: Shape,
    class: u8,
    /// Nonzero for cars.
    id: u16,
    tint: V3,
    /// Glass band for car cabins.
    cabin: bool,
}

struct Hit {
    t: f64,
    class: u8,
    id: u16,
    rgb: V3,
}

/// Moving car on the road's own coordinates.
struct Mover {
    s0: f64,
    lat: f64,
    speed: f64,
    id: u16,
    tint: V3,
}

pub struct World {
    pub ego: Trajectory,
    seed: i64,
    /// Road centreline samples every 0.25 m: x, y, yaw.
    path: Vec<[f64; 3]>,
    /// Arc length of the path at the ego's start.
    ego0: f64,
    solids: Vec<Solid>,
    grid: Grid,
    /// (lateral offset, arc length) of the path on a 0.25 m raster.
    field: Vec<[f32; 2]>,
    movers: Vec<Mover>,
}

struct Grid {
    x0: f64,
    y0: f64,
    w: usize,
    h: usize,
    cells: Vec<Vec<u32>>,
}
const CELL: f64 = 8.;
const FIELD: f64 = 0.25;

fn car(x: f64, y: f64, yaw: f64, id: u16, tint: V3) -> [Solid; 2] {
    let b = |z: f64, h: V3, back: f64, cabin| Solid {
        c: V3::new(x - back * yaw.cos(), y - back * yaw.sin(), z),
        h,
        yaw,
        dir: yaw.sin_cos(),
        shape: Shape::Box,
        class: CAR,
        id,
        tint,
        cabin,
    };
    [b(0.56, V3::new(2.3, 0.92, 0.36), 0., false), b(1.18, V3::new(1.25, 0.76, 0.28), 0.25, true)]
}

impl World {
    /// `seconds` of driving with a left and a right turn, reproducible from `seed`.
    pub fn new(seconds: f64, seed: u64) -> Self {
        let seed = seed as i64;
        let dt = 0.01;
        let n = (seconds / dt) as usize + 60;
        let speed = |t: f64| 9. * (t / 3.).min(1.).max(0.05) + 1.2 * (t * 0.5).sin();
        // Left and right turns alternate every 7 s.
        let rate = |t: f64| 0.24 * ((t - 2.) * std::f64::consts::TAU / 14.).sin().powi(3);
        let ext = 170.;
        let (mut x, mut y, mut a) = (0., 0., 0.4);
        let mut ego = vec![];
        let mut pts = vec![];
        for i in 0..n {
            let t = i as f64 * dt;
            ego.push((t, x, y, a));
            pts.push([x, y, a]);
            let v = speed(t);
            let m = a + rate(t) * dt / 2.;
            x += v * dt * m.cos();
            y += v * dt * m.sin();
            a += rate(t) * dt;
        }
        // Resample the centreline by arc length and extend it straight at both ends.
        let mut path = vec![];
        let first = pts[0];
        let steps = (ext / FIELD) as i64;
        for k in (1..=steps).rev() {
            let d = k as f64 * FIELD;
            path.push([first[0] - d * first[2].cos(), first[1] - d * first[2].sin(), first[2]]);
        }
        let ego0 = path.len() as f64 * FIELD;
        let (mut acc, mut next) = (0., 0.);
        for w in pts.windows(2) {
            let d = (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]);
            while next < acc + d {
                let u = (next - acc) / d;
                path.push(std::array::from_fn(|k| w[0][k] + u * (w[1][k] - w[0][k])));
                next += FIELD;
            }
            acc += d;
        }
        let last = pts[pts.len() - 1];
        for k in 0..steps {
            let d = next - acc + k as f64 * FIELD;
            path.push([last[0] + d * last[2].cos(), last[1] + d * last[2].sin(), last[2]]);
        }

        let tree = KdTree::new(path.iter().map(|p| [p[0], p[1]]).collect());
        let lat_of = |x: f64, y: f64| {
            let (_, i) = tree.nearest(&[x, y]);
            let p = path[i];
            let (dx, dy) = (x - p[0], y - p[1]);
            (-p[2].sin() * dx + p[2].cos() * dy, i as f64 * FIELD + p[2].cos() * dx + p[2].sin() * dy)
        };
        let lim = |k: usize, f: fn(f64, f64) -> f64, s: f64| path.iter().map(|p| p[k]).fold(s, f);
        let (x0, y0) = (lim(0, f64::min, 1e9) - 40., lim(1, f64::min, 1e9) - 40.);
        let (x1, y1) = (lim(0, f64::max, -1e9) + 40., lim(1, f64::max, -1e9) + 40.);

        let mut solids: Vec<Solid> = vec![];
        let mut crowns = vec![];
        let mut put = |s: Solid, clear: f64| {
            let r = s.h.x.hypot(s.h.y);
            let (sn, cs) = s.yaw.sin_cos();
            let free = (-4..=4).all(|i| {
                (-4..=4).all(|j| {
                    let (a, b) = (i as f64 / 4. * s.h.x, j as f64 / 4. * s.h.y);
                    let l = lat_of(s.c.x + cs * a - sn * b, s.c.y + sn * a + cs * b).0;
                    l < -clear || l > clear + 3.5
                })
            });
            if free && solids.iter().all(|o| (o.c - s.c).xy().norm() > 0.7 * (r + o.h.x.hypot(o.h.y))) {
                solids.push(s);
                true
            } else {
                false
            }
        };
        let place = |s: f64, lat: f64| {
            let p = path[((s / FIELD) as usize).min(path.len() - 1)];
            (p[0] - lat * p[2].sin(), p[1] + lat * p[2].cos(), p[2])
        };
        let total = path.len() as f64 * FIELD;
        let r = |k: i64, j: i64| hash(k, j, seed);
        let grey = |k: i64, lo: f64, hi: f64| V3::new(lo + (hi - lo) * r(k, 91), lo + (hi - lo) * r(k, 92), lo + (hi - lo) * r(k, 93));
        for side in [0i64, 1] {
            for k in 0..(total / 15.) as i64 {
                let key = 1000 * (side + 1) + k;
                let h = V3::new(5. + 1.8 * r(key, 1), 4. + 3. * r(key, 2), 2.5 + 4.5 * r(key, 3));
                let lat = if side == 0 { -8.6 - h.y - 3. * r(key, 4) } else { 12.1 + h.y + 3. * r(key, 4) };
                let (x, y, yaw) = place(k as f64 * 15. + 7., lat);
                put(Solid { c: V3::new(x, y, h.z), h, yaw, dir: yaw.sin_cos(), shape: Shape::Box, class: BUILDING, id: 0, tint: grey(key, 90., 200.), cabin: false }, 6.5);
            }
            for k in 0..(total / 11.) as i64 {
                let key = 5000 * (side + 1) + k;
                let (x, y, yaw) = place(k as f64 * 11. + 4. * r(key, 1), if side == 0 { -5.3 } else { 8.8 });
                let tree = r(key, 2) < 0.6;
                let hz = if tree { 1.3 } else { 2.6 };
                let w = if tree { 0.16 } else { 0.07 };
                let base = Solid { c: V3::new(x, y, hz), h: V3::new(w, w, hz), yaw, dir: yaw.sin_cos(), shape: Shape::Box, class: if tree { VEGETATION } else { POLE }, id: 0, tint: grey(key, 60., 110.), cabin: false };
                if put(base, 4.6) && tree {
                    let e = 1.1 + 0.7 * r(key, 3);
                    crowns.push(Solid { c: V3::new(x, y, 2.6 + e), h: V3::new(e, e, e * 1.1), shape: Shape::Ellipsoid, tint: V3::new(70., 105., 55.), ..base });
                }
            }
        }
        solids.extend(crowns);
        let mut id = 1u16;
        for k in 0..(total / 13.) as i64 {
            if r(k, 70) < 0.55 {
                let (x, y, yaw) = place(k as f64 * 13. + 3. * r(k, 71), -3.05);
                solids.extend(car(x, y, yaw, id, grey(k + 700, 40., 220.)));
                id += 1;
            }
        }
        let mut movers = vec![Mover { s0: 19., lat: 0., speed: f64::NAN, id, tint: V3::new(190., 40., 35.) }];
        for k in 0..(seconds / 3.) as i64 + 4 {
            movers.push(Mover { s0: 35. + k as f64 * 45. + 10. * r(k, 81), lat: 3.5, speed: -(8. + 3. * r(k, 82)), id: id + 1 + k as u16, tint: grey(k + 900, 50., 220.) });
        }

        let (w, h) = (((x1 - x0) / CELL).ceil() as usize, ((y1 - y0) / CELL).ceil() as usize);
        let mut grid = Grid { x0, y0, w, h, cells: vec![vec![]; w * h] };
        for (i, s) in solids.iter().enumerate() {
            grid.add(i as u32, s);
        }
        let (fw, fh) = grid.field_size();
        let field = (0..fw * fh)
            .into_par_iter()
            .map(|i| {
                let (l, s) = lat_of(x0 + (i % fw) as f64 * FIELD, y0 + (i / fw) as f64 * FIELD);
                [l as f32, s as f32]
            })
            .collect();
        let poses = ego
            .iter()
            .map(|&(t, x, y, a)| {
                // Suspension motion: a few tenths of a degree and about a centimetre.
                let pitch = 0.004 * (2.1 * t).sin() + 0.002 * (7. * t).sin();
                let roll = 0.004 * (1.3 * t).cos() + rate(t) * 0.03;
                Pose::new(rot_z(a) * exp(V3::new(roll, pitch, 0.)), V3::new(x, y, 0.008 * (3. * t).sin()))
            })
            .collect();
        let ego = Trajectory::new(ego.iter().map(|e| e.0).collect(), poses).unwrap();
        World { ego, seed, path, ego0, solids, grid, field, movers }
    }

    /// Cars at time t as solids.
    fn cars(&self, t: f64) -> Vec<Solid> {
        let place = |s: f64, lat: f64| {
            let u = (s / FIELD).clamp(0., self.path.len() as f64 - 1.001);
            let (i, f) = (u as usize, u.fract());
            let (a, b) = (self.path[i], self.path[i + 1]);
            let p: [f64; 3] = std::array::from_fn(|k| a[k] + f * (b[k] - a[k]));
            (p[0] - lat * p[2].sin(), p[1] + lat * p[2].cos(), p[2])
        };
        self.movers
            .iter()
            .flat_map(|m| {
                let travelled = if m.speed.is_nan() { 0.94 * 9. * t.max(0.) } else { m.speed * t };
                let (x, y, yaw) = place(self.ego0 + m.s0 + travelled, m.lat);
                car(x, y, yaw + if m.lat > 1. { std::f64::consts::PI } else { 0. }, m.id, m.tint)
            })
            .collect()
    }

    /// Whether an instance id belongs to a moving car.
    pub fn moves(&self, id: u16) -> bool {
        self.movers.iter().any(|m| m.id == id)
    }

    fn ground(&self, p: V3, foot: f64) -> (u8, V3) {
        let (fw, fh) = self.grid.field_size();
        let (u, v) = ((p.x - self.grid.x0) / FIELD, (p.y - self.grid.y0) / FIELD);
        let n = |l: f64, k: i64| noise(p.x, p.y, l, foot, self.seed + k);
        let grass = |k| V3::new(96., 108., 74.) * (1. + 0.22 * n(0.13, k) + 0.2 * n(0.7, k + 1) + 0.1 * n(4., k + 2));
        if u < 0. || v < 0. || u >= (fw - 1) as f64 || v >= (fh - 1) as f64 {
            return (TERRAIN, grass(20));
        }
        let (i, j, a, b) = (u as usize, v as usize, u.fract(), v.fract());
        let g = |k: usize| {
            let at = |p: usize| self.field[p][k] as f64;
            let q = j * fw + i;
            (at(q) * (1. - a) + at(q + 1) * a) * (1. - b) + (at(q + fw) * (1. - a) + at(q + fw + 1) * a) * b
        };
        let (lat, s) = (g(0), g(1));
        if !(-4.3..=7.8).contains(&lat) {
            if (-7.2..=10.7).contains(&lat) {
                let joint = band((s / 1.5).fract() * 1.5, 0.0, 0.03, foot) + band((lat / 1.5).rem_euclid(1.) * 1.5, 0., 0.03, foot);
                return (SIDEWALK, V3::repeat(158.) * (1. + 0.09 * n(0.09, 10) + 0.07 * n(0.6, 11)) * (1. - 0.4 * joint.min(1.)));
            }
            return (TERRAIN, grass(30));
        }
        let mut c = 92. * (1. + 0.16 * n(0.07, 1) + 0.13 * n(0.23, 2) + 0.12 * n(1.1, 3) + 0.1 * n(6., 4));
        // Repair patches give the road unique large-scale texture.
        let (pi, pj) = ((s / 5.).floor(), (lat / 2.5).floor());
        if hash(pi as i64, pj as i64, self.seed + 5) < 0.18 {
            c *= 0.74 + 0.5 * hash(pi as i64, pj as i64, self.seed + 6);
        }
        let mut rgb = V3::repeat(c);
        let mut paint = |m: f64, col: V3| {
            if m > 0. {
                rgb += (col * (1. + 0.05 * n(0.15, 7)) - rgb) * m
            }
        };
        let white = V3::new(214., 214., 208.);
        paint(band(lat, -1.82, -1.68, foot), white);
        paint(band(lat, 5.18, 5.32, foot), white);
        let dash = band(s.rem_euclid(9.), 0.2, 3.2, foot);
        paint(band(lat, 1.68, 1.82, foot) * dash, V3::new(212., 172., 60.));
        // Crossings every 60 m.
        let cross = band(s.rem_euclid(60.), 30., 33., foot) * band(lat.rem_euclid(1.), 0.25, 0.75, foot);
        paint(cross * band(lat, -1.6, 5.1, foot), white);
        (ROAD, rgb)
    }

    fn solid(&self, s: &Solid, o: V3, d: V3, best: f64) -> Option<(f64, V3, V3)> {
        let (sn, cs) = s.dir;
        let q = o - s.c;
        let o = V3::new(cs * q.x + sn * q.y, -sn * q.x + cs * q.y, q.z);
        let v = V3::new(cs * d.x + sn * d.y, -sn * d.x + cs * d.y, d.z);
        match s.shape {
            Shape::Box => {
                let (mut lo, mut hi, mut axis) = (1e-3, best, 3);
                for k in 0..3 {
                    let inv = 1. / v[k];
                    let (a, b) = ((-s.h[k] - o[k]) * inv, (s.h[k] - o[k]) * inv);
                    let (a, b) = (a.min(b), a.max(b));
                    if a > lo {
                        lo = a;
                        axis = k;
                    }
                    hi = hi.min(b);
                    if !(lo < hi) {
                        return None;
                    }
                }
                if axis == 3 {
                    return None;
                }
                let mut n = V3::zeros();
                n[axis] = -v[axis].signum();
                Some((lo, o + v * lo, n))
            }
            Shape::Ellipsoid => {
                let (p, w) = (o.component_div(&s.h), v.component_div(&s.h));
                let (a, b, c) = (w.norm_squared(), p.dot(&w), p.norm_squared() - 1.);
                let disc = b * b - a * c;
                let t = (-b - disc.max(0.).sqrt()) / a;
                if disc <= 0. || t < 1e-3 || t >= best {
                    return None;
                }
                let x = o + v * t;
                Some((t, x, x.component_div(&s.h).component_div(&s.h).normalize()))
            }
        }
    }

    fn shade(&self, s: &Solid, x: V3, n: V3, foot: f64) -> V3 {
        // Surface coordinates: along the wall and up, or the top face.
        let (u, v) = if n.x.abs() > 0.7 { (x.y, x.z) } else if n.y.abs() > 0.7 { (x.x, x.z) } else { (x.x, x.y) };
        let key = self.seed + (s.c.x * 13.) as i64 * 7919 + (s.c.y * 13.) as i64 + (n.x * 2. + n.y * 5.) as i64;
        let nz = |l: f64, k: i64| noise(u, v, l, foot, key + k);
        let (sn, cs) = s.dir;
        let nw = V3::new(cs * n.x - sn * n.y, sn * n.x + cs * n.y, n.z);
        let light = 0.62 + 0.38 * nw.dot(&V3::new(0.45, 0.35, 0.82)).max(0.);
        let c = match s.class {
            BUILDING => {
                let mut c = s.tint * (1. + 0.14 * nz(0.16, 1) + 0.12 * nz(0.9, 2) + 0.08 * nz(3.5, 3));
                if n.z.abs() < 0.5 {
                    let (gu, gv) = ((u + s.h.x + 20.) / 2.4, (v + s.h.z) / 2.9);
                    let win = band(gu.fract(), 0.22, 0.74, foot / 2.4) * band(gv.fract(), 0.32, 0.8, foot / 2.9);
                    let g = hash(gu as i64, gv as i64, key);
                    c += (V3::new(40., 48., 58.) * (0.6 + 1.6 * g) - c) * win;
                }
                c
            }
            CAR => {
                let mut c = s.tint * (1. + 0.05 * nz(0.3, 1));
                if s.cabin && n.z.abs() < 0.5 {
                    c = V3::new(28., 32., 38.) * (1. + 0.3 * nz(0.4, 2));
                } else if n.y.abs() > 0.7 {
                    let wheel = [-1.42, 1.42].map(|w| (x.x - w).hypot(x.z + 0.26)).into_iter().fold(9f64, f64::min);
                    if wheel < 0.33 {
                        c = V3::repeat(if wheel < 0.18 { 120. } else { 24. });
                    }
                } else if n.x.abs() > 0.7 && x.y.abs() > 0.6 && (0.0..0.2).contains(&x.z) {
                    c = V3::new(200., 60., 50.);
                }
                c
            }
            VEGETATION => s.tint * (1. + 0.45 * noise(x.x + x.z, x.y - x.z, 0.17, foot, key) + 0.35 * noise(x.x - x.z, x.y + x.z, 0.6, foot, key + 1)),
            _ => s.tint * (1. + 0.15 * nz(0.2, 1)),
        };
        c * light
    }

    fn cast(&self, o: V3, d: V3, cars: &[Solid], px: f64) -> Hit {
        let mut best = FAR;
        let mut hit: Option<(&Solid, V3, V3)> = None;
        let mut test = |s| {
            if let Some((t, x, n)) = self.solid(s, o, d, best) {
                best = t;
                hit = Some((s, x, n));
            }
            best
        };
        for s in cars {
            // Skip cars whose bounding circle the ray's ground track misses.
            let q = s.c - o;
            if (q.x * d.y - q.y * d.x).powi(2) < 6.2 * (d.x * d.x + d.y * d.y) && q.x * d.x + q.y * d.y > -3. {
                test(s);
            }
        }
        self.grid.walk(o, d, |i| test(&self.solids[i as usize]));
        if d.z < 0. {
            let t = -o.z / d.z;
            if t < best {
                let x = o + d * t;
                let foot = t * px / (-d.z).max(0.03).sqrt();
                let (class, rgb) = self.ground(x, foot);
                return Hit { t, class, id: 0, rgb };
            }
        }
        match hit {
            Some((s, x, n)) => Hit { t: best, class: s.class, id: s.id, rgb: self.shade(s, x, n, best * px * 1.2) },
            None => {
                let k = d.z.max(0.).sqrt();
                let cloud = 14. * noise(d.x / (d.z + 0.15), d.y / (d.z + 0.15), 0.5, 0.01, self.seed + 50);
                Hit { t: f64::INFINITY, class: SKY, id: 0, rgb: V3::new(205. - 75. * k + cloud, 217. - 52. * k + cloud, 232. - 18. * k + cloud) }
            }
        }
    }

    /// Ray cast one exposure on a w x h grid covering the whole sensor, with its rolling shutter.
    pub fn render(&self, cam: &Camera, rays: &[Option<V3>], (w, h): (usize, usize), t: f64, gain: f64) -> Shot {
        let mut s = Shot { rgb: Img::new(w, h, 3), z: vec![0.; w * h], class: Img::new(w, h, 1), id: Img::new(w, h, 1) };
        let px = 1. / (cam.params[0] * w as f64 / cam.width as f64);
        let vig = |x: usize, y: usize| 1. - 0.14 * (((x as f64 / w as f64 - 0.5).powi(2) + (y as f64 / h as f64 - 0.5).powi(2)) * 2.);
        (s.rgb.data.par_chunks_mut(3 * w), s.z.par_chunks_mut(w), s.class.data.par_chunks_mut(w), s.id.data.par_chunks_mut(w))
            .into_par_iter()
            .enumerate()
            .for_each(|(y, (rgb, z, class, id))| {
                let row = (y as f64 + 0.5) * cam.height as f64 / h as f64;
                let pose = self.ego.world_ego(cam.row_time(t, row)) * cam.ego_cam;
                let cars = self.cars(cam.row_time(t, row));
                for x in 0..w {
                    let Some(r) = rays[y * w + x] else {
                        rgb[3 * x..3 * x + 3].copy_from_slice(&[6, 6, 7]);
                        class[x] = 255;
                        continue;
                    };
                    let q = self.cast(pose.p, pose.r * r, &cars, px);
                    for k in 0..3 {
                        let grain = (hash((y * w + x) as i64, (t * 1e4) as i64, k as i64) - 0.5) * 3.;
                        rgb[3 * x + k] = (q.rgb[k] * gain * vig(x, y) + grain).clamp(0., 255.) as u8;
                    }
                    class[x] = q.class;
                    id[x] = q.id;
                    if q.t.is_finite() {
                        z[x] = (q.t * r.z) as f32;
                    }
                }
            });
        s
    }
}

pub struct Shot {
    pub rgb: Rgb,
    /// Metres along the camera axis, 0 = sky.
    pub z: Vec<f32>,
    /// Cityscapes train id, 255 = car body or outside the lens.
    pub class: Gray,
    pub id: Img<u16>,
}

/// Unit rays of a w x h grid over the sensor; None where the body mask hides the world.
pub fn grid_rays(cam: &Camera, (w, h): (usize, usize)) -> Vec<Option<V3>> {
    (0..w * h)
        .into_par_iter()
        .map(|i| {
            let uv = V2::new((i % w) as f64 + 0.5, (i / w) as f64 + 0.5).component_mul(&V2::new(cam.width as f64 / w as f64, cam.height as f64 / h as f64));
            cam.unproject(uv).filter(|_| cam.mask_at(uv))
        })
        .collect()
}

impl Grid {
    fn field_size(&self) -> (usize, usize) {
        let k = (CELL / FIELD) as usize;
        (self.w * k + 1, self.h * k + 1)
    }
    fn add(&mut self, i: u32, s: &Solid) {
        let r = s.h.x.hypot(s.h.y);
        let c = |v: f64, o: f64, n: usize| (((v - o) / CELL).floor().max(0.) as usize).min(n - 1);
        for y in c(s.c.y - r, self.y0, self.h)..=c(s.c.y + r, self.y0, self.h) {
            for x in c(s.c.x - r, self.x0, self.w)..=c(s.c.x + r, self.x0, self.w) {
                self.cells[y * self.w + x].push(i);
            }
        }
    }
    /// Visit cells along the ray until `f`'s nearest hit lies before the next cell.
    fn walk(&self, o: V3, d: V3, mut f: impl FnMut(u32) -> f64) {
        let mut best = FAR;
        let (mut x, mut y) = (((o.x - self.x0) / CELL).floor() as i64, ((o.y - self.y0) / CELL).floor() as i64);
        let next = |c: i64, o: f64, base: f64, d: f64| if d == 0. { f64::INFINITY } else { (base + (c + (d > 0.) as i64) as f64 * CELL - o) / d };
        let (mut tx, mut ty) = (next(x, o.x, self.x0, d.x), next(y, o.y, self.y0, d.y));
        let mut t = 0.;
        while t < best {
            if x < 0 || y < 0 || x >= self.w as i64 || y >= self.h as i64 {
                break;
            }
            for &i in &self.cells[y as usize * self.w + x as usize] {
                best = best.min(f(i));
            }
            if tx < ty {
                t = tx;
                x += if d.x > 0. { 1 } else { -1 };
                tx = next(x, o.x, self.x0, d.x);
            } else {
                t = ty;
                y += if d.y > 0. { 1 } else { -1 };
                ty = next(y, o.y, self.y0, d.y);
            }
        }
    }
}
