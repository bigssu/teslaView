//! Class-sized closed bodies: end caps, underside and tyres included. Local axes x nose, y left, z up.
use crate::Class;
use ds_core::geom::{M3, V3};
use nalgebra::{Rotation3, UnitQuaternion};
use std::{f64::consts::PI, sync::OnceLock};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Material {
    Body,
    Window,
    Head,
    Tyre,
    Rim,
    Hub,
}
use Material::*;

/// Corners in order, a vector on the outer side, material.
type Patch = ([V3; 4], V3, Material);

fn patches(cls: Class) -> Vec<Patch> {
    let [l, w, h] = cls.size();
    let mut out: Vec<Patch> = vec![];
    let v = V3::new;
    // Half length, width, roof and shoulder height as fractions of the size.
    let profile: &[[f64; 4]] = match cls {
        Class::Bus | Class::Truck => &[
            [-1., 0.89, 0.89, 0.74],
            [-0.98, 0.98, 0.97, 0.83],
            [-0.90, 1., 1., 0.87],
            [0.82, 1., 1., 0.87],
            [0.96, 0.99, 0.97, 0.81],
            [1., 0.90, 0.86, 0.72],
        ],
        Class::Car => &[
            [-1., 0.78, 0.54, 0.43],
            [-0.94, 0.96, 0.62, 0.48],
            [-0.82, 1., 0.80, 0.53],
            [-0.61, 0.99, 0.98, 0.53],
            [-0.40, 0.98, 1., 0.54],
            [0.17, 0.98, 0.97, 0.54],
            [0.48, 1., 0.64, 0.51],
            [0.86, 0.98, 0.56, 0.44],
            [1., 0.81, 0.48, 0.39],
        ],
        _ => {
            person(cls, &mut out);
            return out;
        }
    };
    let base = if cls == Class::Bus { 0.11 } else { 0.15 };
    let rings: Vec<[V3; 10]> = profile
        .iter()
        .map(|&[x, wide, top, shoulder]| {
            let (x, y, z, s, b) = (x * l / 2., wide * w * 0.5, top * h, shoulder * h, base * h);
            let u = (0.12 * h).min((z - s) * 0.38);
            let q = (0.06 * h).min((s - b) * 0.24);
            let half = [(0.83, b), (0.98, b + q), (1., s), (0.85, z - u), (0.69, z)];
            std::array::from_fn(|i| if i < 5 { v(x, -half[i].0 * y, half[i].1) } else { v(x, half[9 - i].0 * y, half[9 - i].1) })
        })
        .collect();
    for r in rings.windows(2) {
        let (a, b) = (&r[0], &r[1]);
        for j in 0..10 {
            let k = (j + 1) % 10;
            let q = (a[j] + a[k] + b[j] + b[k]) * 0.25;
            let glass = cls == Class::Car && [2, 3, 5, 6].contains(&j) && q.z > 0.62 * h;
            out.push(([a[j], b[j], b[k], a[k]], v(0., q.y, q.z - h * 0.48), if glass { Window } else { Body }));
        }
    }
    for (e, n) in [(&rings[0], -1.), (&rings[rings.len() - 1], 1.)] {
        for j in 0..4 {
            out.push(([e[j], e[9 - j], e[8 - j], e[j + 1]], v(n, 0., 0.), Body));
        }
    }
    let rad = if cls == Class::Bus { (0.19 * h).min(0.54) } else { (0.205 * h).min(0.48) };
    for xc in [-0.315 * l, 0.31 * l] {
        for sg in [-1., 1.] {
            for j in 0..24 {
                let (a, b) = (j as f64 * PI / 12., (j + 1) as f64 * PI / 12.);
                let pt = |a: f64, k: f64, off: f64| v(xc + rad * k * a.cos(), sg * (w * 0.498 + off), rad * (1. + k * a.sin()));
                for (ri, ro, off, mat) in [(0.001, 0.54, 0.012, Hub), (0.54, 0.72, 0.011, Rim), (0.72, 1., 0.004, Tyre)] {
                    out.push(([pt(a, ri, off), pt(a, ro, off), pt(b, ro, off), pt(b, ri, off)], v(0., sg, 0.), mat));
                }
                out.push(([pt(a, 1., 0.004), pt(a, 1., -0.19), pt(b, 1., -0.19), pt(b, 1., 0.004)], v(a.cos(), 0., a.sin()), Tyre));
            }
        }
    }
    out
}

/// Head, torso and limbs; riders sit forward above two wheels. A rigid stand-in, not a gait.
fn person(cls: Class, out: &mut Vec<Patch>) {
    let size = V3::from(cls.size());
    let mut limb = |a: [f64; 3], b: [f64; 3], rx: f64, ry: f64, mat: Material| {
        let (a, b) = (V3::from(a).component_mul(&size), V3::from(b).component_mul(&size));
        let axis = (b - a) / (b - a).norm().max(1e-8);
        let u = axis.cross(&if axis.y.abs() < 0.8 { V3::y() } else { V3::x() }).normalize();
        let v = axis.cross(&u);
        let rings = [(0., 0.18), (0.15, 0.82), (0.45, 1.), (0.83, 0.8), (1., 0.16)].map(|(f, frac)| {
            std::array::from_fn::<V3, 13, _>(|i| {
                let t = i as f64 * PI / 6.;
                a + (b - a) * f + (u * (t.cos() * rx) + v * (t.sin() * ry)) * frac
            })
        });
        for r in rings.windows(2) {
            let mean = r[0].iter().sum::<V3>() / 13.;
            for j in 0..12 {
                out.push(([r[0][j], r[0][j + 1], r[1][j + 1], r[1][j]], r[0][j] + r[0][j + 1] - mean * 2., mat));
            }
        }
    };
    let seated = cls != Class::Person;
    let pick = |a: f64, b: f64| if seated { a } else { b };
    let (lx, hz) = (pick(0.12, 0.), pick(0.46, 0.52));
    limb([0., 0., hz], [lx, 0., 0.84], 0.12, 0.18, Body);
    limb([lx, 0., 0.83], [lx + 0.015, 0., 1.], 0.10, 0.09, Head);
    for s in [-1., 1.] {
        limb([lx, s * 0.28, 0.80], [lx + 0.07, s * 0.36, 0.65], 0.055, 0.05, Body);
        limb([lx + 0.07, s * 0.36, 0.65], [lx + pick(0.20, 0.01), s * 0.38, 0.53], 0.044, 0.043, Head);
        let knee = [pick(0.13, 0.045 * s), s * 0.17, 0.27];
        limb([0., s * 0.15, hz], knee, 0.082, 0.072, Body);
        limb(knee, [pick(-0.06, -0.035 * s), s * 0.18, 0.045], 0.063, 0.052, Body);
        limb([-0.05, s * 0.18, 0.043], [0.065, s * 0.18, 0.035], 0.05, 0.052, Tyre);
    }
    if seated {
        let rad = 0.195 * size.z;
        for x in [-0.31, 0.31] {
            for i in 0..24 {
                let p = |j: usize, y: f64| {
                    let a = j as f64 * PI / 12.;
                    V3::new(x * size.x + rad * a.cos(), y, rad + rad * a.sin())
                };
                let a = i as f64 * PI / 12.;
                out.push(([p(i, -0.034), p(i + 1, -0.034), p(i + 1, 0.034), p(i, 0.034)], V3::new(a.cos(), 0., a.sin()), Tyre));
            }
        }
    }
}

/// Surface cells of a class body.
pub struct Samples {
    pub p: Vec<V3>,
    pub n: Vec<V3>,
    /// Splat axes (metres) and orientation (w, x, y, z).
    pub s: Vec<[f64; 3]>,
    pub q: Vec<[f64; 4]>,
    pub mat: Vec<Material>,
    pub patch: Vec<usize>,
}

pub fn samples(cls: Class, pitch: f64) -> Samples {
    let mut o = Samples { p: vec![], n: vec![], s: vec![], q: vec![], mat: vec![], patch: vec![] };
    for (i, ([a, b, c, d], out, mat)) in patches(cls).into_iter().enumerate() {
        let cells = |x: V3, y: V3| (x.norm().max(y.norm()) / pitch).ceil().max(1.) as usize;
        let (nu, nv) = (cells(b - a, c - d), cells(d - a, c - b));
        for k in 0..nu * nv {
            let (u, v) = (((k % nu) as f64 + 0.5) / nu as f64, ((k / nu) as f64 + 0.5) / nv as f64);
            let du = ((b - a) * (1. - v) + (c - d) * v) / nu as f64;
            let dv = ((d - a) * (1. - u) + (c - b) * u) / nv as f64;
            let n = du.cross(&dv);
            let n = n / n.norm().max(1e-12);
            let n = if n.dot(&out) >= 0. { n } else { -n };
            let t = du / du.norm().max(1e-12);
            let bit = n.cross(&t);
            let q = UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(M3::from_columns(&[t, bit, n])));
            o.p.push((a * (1. - u) + b * u) * (1. - v) + (d * (1. - u) + c * u) * v);
            o.n.push(n);
            o.q.push([q.w, q.i, q.j, q.k]);
            o.s.push([0.67 * du.norm(), 0.67 * dv.dot(&bit).abs(), pitch * 0.16].map(|v| v.max(0.003)));
            o.mat.push(mat);
            o.patch.push(i);
        }
    }
    o
}

/// Points whose projection spans the silhouette of a class body.
pub fn outline(cls: Class) -> &'static [V3] {
    static CACHE: [OnceLock<Vec<V3>>; 7] = [const { OnceLock::new() }; 7];
    CACHE[cls as usize].get_or_init(|| {
        let [l, w, _] = cls.size();
        let mut v: Vec<V3> = patches(cls).iter().filter(|p| matches!(p.2, Body | Window)).flat_map(|p| p.0).collect();
        v.extend([-0.315, 0.31].iter().flat_map(|x| [-1., 1.].map(|s| V3::new(x * l, s * 0.49 * w, 0.))));
        v.iter_mut().for_each(|p| *p = p.map(|c| (c * 1e5).round_ties_even() / 1e5));
        v.sort_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)).then(a.z.total_cmp(&b.z)));
        v.dedup();
        v
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bodies_are_closed_outward_and_class_sized() {
        for c in Class::ALL {
            let size = V3::from(c.size());
            let s = samples(c, 0.06);
            assert!(s.p.iter().all(|p| p.x.abs() < size.x * 0.75 && p.y.abs() < size.y * 0.75 + 0.1 && p.z > -0.1 && p.z < size.z * 1.02), "{c:?}");
            // Orientation: z axis along the unit normal.
            for (n, q) in s.n.iter().zip(&s.q) {
                let q = UnitQuaternion::new_unchecked(nalgebra::Quaternion::new(q[0], q[1], q[2], q[3]));
                assert!((q * V3::z() - n).norm() < 1e-6);
            }
            assert!(outline(c).len() > 20);
        }
        // The roof faces up, the underside down.
        let s = samples(Class::Car, 0.05);
        let up = |z: f64| s.p.iter().zip(&s.n).zip(&s.mat).filter(|((p, _), m)| (p.z - z).abs() < 0.01 && p.y.abs() < 0.5 && **m == Body).map(|((_, n), _)| n.z).fold(0., |a, b| a + b);
        assert!(up(1.6) > 0. && up(0.24) < 0.);
    }
}
