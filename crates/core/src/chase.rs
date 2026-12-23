//! The viewer's default chase camera as a pure function of drive time (port of viewer/tools/chase-track.ts,
//! src/camera/chasePose.ts and the parts of src/scene/drive.ts and three.js they use). The viewer overlays its
//! own cars on videos rendered from these poses, so both must agree to the last printed digit.
use crate::{geom::*, util::read_json};
use anyhow::{ensure, Result};
use nalgebra::{Quaternion, Rotation3, UnitQuaternion};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// `drive.json` of a scene, the columns the camera and the renderers use.
#[derive(Clone, Debug, Deserialize)]
pub struct Drive {
    pub t: Vec<f64>,
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    #[serde(default)]
    pub z: Vec<f64>,
    /// Radians, unwrapped on loading.
    pub yaw: Vec<f64>,
    pub speed: Vec<f64>,
    pub duration: Option<f64>,
}

impl Drive {
    pub fn load(scene: &Path) -> Result<Self> {
        let p = scene.join("drive.json");
        let mut d: Drive = read_json(&p)?;
        let n = d.t.len();
        if d.z.is_empty() {
            d.z = vec![0.; n];
        }
        ensure!(n >= 2 && [&d.x, &d.y, &d.z, &d.yaw, &d.speed].iter().all(|v| v.len() == n), "{}: columns differ in length", p.display());
        d.yaw = crate::util::unwrap(&d.yaw);
        // The viewer holds the speed in single precision.
        d.speed.iter_mut().for_each(|v| *v = *v as f32 as f64);
        Ok(d)
    }

    /// Linear interpolation of a column, clamped at the ends.
    pub fn at(&self, col: &[f64], t: f64) -> f64 {
        let i = self.t.partition_point(|&v| v <= t).saturating_sub(1).min(self.t.len() - 2);
        let (t0, t1) = (self.t[i], self.t[i + 1]);
        let a = if t1 > t0 { ((t - t0) / (t1 - t0)).clamp(0., 1.) } else { 0. };
        col[i] + (col[i + 1] - col[i]) * a
    }

    /// Vertical field of view (degrees) and pose of the chase camera: x right, y up, looking along -z.
    pub fn chase(&self, t: f64, aspect: f64) -> (f64, V3, UnitQuaternion<f64>) {
        // Horizon 28 % from the top, the car 62 % down and centred, as on Tesla's own view.
        const DIST: f64 = 16.2;
        const PIVOT: [f64; 2] = [1.45, 0.8];
        let (elev, tilt) = (16.9 * D2R, 5.3 * D2R);
        let end = self.duration.unwrap_or(self.t[self.t.len() - 1]);

        // Smoothed heading (slightly ahead, so the camera does not lag in turns) and height.
        let (mut hw, mut h, mut zw, mut z) = (0., 0., 0., 0.);
        for k in -12..=12 {
            let dt = k as f64 * 0.05;
            let (a, b) = ((-0.5 * (dt / 0.25).powi(2)).exp(), (-0.5 * (dt / 0.2).powi(2)).exp());
            h += a * self.at(&self.yaw, (t + 0.05 + dt).clamp(0., end));
            hw += a;
            z += b * self.at(&self.z, (t + dt).clamp(0., end));
            zw += b;
        }
        let (heading, z) = (h / hw, z / zw);
        let (mut vw, mut v) = (0., 0.);
        for k in 0..9 {
            let lag = k as f64 * 0.3;
            let w = (-lag / 1.2).exp();
            v += w * self.at(&self.speed, (t - lag).max(0.)).max(0.);
            vw += w;
        }
        let speed = v / vw;

        // Landscape keeps at least the reference's horizontal view; portrait keeps the car readable.
        let least = 2. * ((64. * D2R / 2.).tan() / aspect).atan() / D2R;
        let fov = if aspect >= 1. { least.max(50.) } else { least.clamp(50., 74.) };
        let (s, c) = heading.sin_cos();
        let pivot = V3::new(self.at(&self.x, t) + c * PIVOT[0], self.at(&self.y, t) + s * PIVOT[0], z + PIVOT[1]);
        let a = heading + std::f64::consts::PI;
        let d = DIST * if aspect < 1. { 0.78 } else { 1. } * (1. + 0.004 * speed.min(25.));
        let pos = V3::new(pivot.x + a.cos() * elev.cos() * d, pivot.y + a.sin() * elev.cos() * d, pivot.z + elev.sin() * d);
        // three.js lookAt with z up, then the tilt that puts the car in the lower part of the frame.
        let bz = (pos - pivot).normalize();
        let bx = V3::z().cross(&bz).normalize();
        let q = quaternion(&M3::from_columns(&[bx, bz.cross(&bx), bz]));
        let r = Quaternion::new((tilt / 2.).cos(), (tilt / 2.).sin(), 0., 0.);
        (fov, pos, UnitQuaternion::new_unchecked(q * r))
    }
}

const D2R: f64 = std::f64::consts::PI / 180.;

/// three.js Quaternion.setFromRotationMatrix; the sign of the result is part of the format.
fn quaternion(m: &M3) -> Quaternion<f64> {
    let e = |i, j| m[(i, j)];
    let trace = m.trace();
    if trace > 0. {
        let s = 0.5 / (trace + 1.).sqrt();
        return Quaternion::new(0.25 / s, (e(2, 1) - e(1, 2)) * s, (e(0, 2) - e(2, 0)) * s, (e(1, 0) - e(0, 1)) * s);
    }
    let i = if e(0, 0) > e(1, 1) && e(0, 0) > e(2, 2) { 0 } else if e(1, 1) > e(2, 2) { 1 } else { 2 };
    let (j, k) = ((i + 1) % 3, (i + 2) % 3);
    let s = 2. * (1. + e(i, i) - e(j, j) - e(k, k)).sqrt();
    let mut v = [0.; 3];
    v[i] = 0.25 * s;
    v[j] = (e(i, j) + e(j, i)) / s;
    v[k] = (e(i, k) + e(k, i)) / s;
    Quaternion::new((e(k, j) - e(j, k)) / s, v[0], v[1], v[2])
}

/// One camera of a track.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Frame {
    /// Drive time, seconds.
    pub t: f64,
    /// Scene frame, metres.
    pub pos: [f64; 3],
    /// x, y, z, w; the camera looks along its -z with +y up.
    pub quat: [f64; 4],
}

impl Frame {
    /// World-from-camera pose with this project's axes (x right, y down, z forward).
    pub fn world_cam(&self) -> Pose {
        let [x, y, z, w] = self.quat;
        let r = Rotation3::from(UnitQuaternion::new_normalize(Quaternion::new(w, x, y, z))).into_inner();
        Pose::new(r * M3::from_diagonal(&V3::new(1., -1., -1.)), self.pos.into())
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Track {
    pub pose: String,
    pub fps: f64,
    pub width: usize,
    pub height: usize,
    /// Degrees.
    pub vfov: f64,
    pub near: f64,
    pub frames: Vec<Frame>,
}

/// JavaScript's `+v.toFixed(d)`: the nearest decimal, exact ties away from zero.
fn fixed(v: f64, d: i32) -> f64 {
    let s = 10f64.powi(d);
    let p = v.abs() * s;
    let mut n = p.round();
    // p itself is rounded: undo the step when the exact product lies below the tie.
    if p.fract() == 0.5 && v.abs().mul_add(s, -p) < 0. {
        n -= 1.;
    }
    (n / s).copysign(v) + 0.
}

/// Chase camera for every frame from t0 to t1 inclusive.
pub fn track(scene: &Path, t0: f64, t1: f64, fps: f64, width: usize, height: usize) -> Result<Track> {
    let drive = Drive::load(scene)?;
    let aspect = width as f64 / height as f64;
    let frames: Vec<Frame> = (0..)
        .map(|i| t0 + i as f64 / fps)
        .take_while(|&t| t <= t1 + 1e-9)
        .map(|t| {
            let (_, p, q) = drive.chase(t, aspect);
            Frame { t: fixed(t, 4), pos: [p.x, p.y, p.z].map(|v| fixed(v, 4)), quat: [q.i, q.j, q.k, q.w].map(|v| fixed(v, 6)) }
        })
        .collect();
    ensure!(!frames.is_empty(), "empty chase interval {t0}..{t1} s");
    let vfov = fixed(drive.chase(t0, aspect).0, 4);
    Ok(Track { pose: "chase".into(), fps, width, height, vfov, near: 0.3, frames })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rounds_like_javascript() {
        assert_eq!(fixed(0.03125, 4), 0.0313);
        assert_eq!(fixed(-0.03125, 4), -0.0313);
        assert_eq!([fixed(1.00005, 4), fixed(2.00005, 4)], [1.0001, 2.]); // doubles above and below the tie
        assert!(fixed(-1e-9, 4).is_sign_positive());
    }
    #[test]
    fn follows_a_straight_drive() {
        let t: Vec<f64> = (0..200).map(|i| i as f64 * 0.05).collect();
        let n = t.len();
        // Heading west across the +-pi seam at 10 m/s.
        let yaw = (0..n).map(|i| if i % 2 == 0 { 3.1415 } else { -3.1415 }).collect::<Vec<_>>();
        let d = Drive { x: t.iter().map(|v| -10. * v).collect(), y: vec![5.; n], z: vec![1.; n], yaw: crate::util::unwrap(&yaw), speed: vec![10.; n], duration: None, t };
        let (fov, p, q) = d.chase(5., 1.6);
        assert_eq!(fov, 50.);
        let dist = 16.2 * 1.04;
        assert!((p - V3::new(-51.45 + (16.9 * D2R).cos() * dist, 5., 1.8 + (16.9 * D2R).sin() * dist)).norm() < 0.01, "{p}");
        // Looks forward (west) and 11.6 degrees down.
        let f = q * -V3::z();
        assert!((f - V3::new(-(11.6 * D2R).cos(), 0., -(11.6 * D2R).sin())).norm() < 1e-3, "{f}");
        let fr = Frame { t: 5., pos: p.into(), quat: [q.i, q.j, q.k, q.w] };
        assert!((fr.world_cam().r * V3::z() - f).norm() < 1e-9);
    }
}
