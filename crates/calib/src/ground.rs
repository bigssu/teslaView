//! The car's own axes: it moves straight ahead and pivots about the rear axle; the road's height
//! comes from a plane sweep behind the car. Only the roll rests on the expected mounts.
use crate::scene::Scene;
use anyhow::{ensure, Result};
use ds_core::{
    car,
    cv::{gaussian, sample, Border},
    drive::{frame_path, Space},
    geom::{exp, rot_z, M3, V3},
    img::{read_gray, ImgF},
    util::{median, percentile, unwrap},
    CAMS,
};
use ds_solve::trajectory::fisheye;
use nalgebra::{Matrix2, Vector2};
use rayon::prelude::*;

const BACK: usize = 1;
const NX: usize = 68;
const NY: usize = 33;
/// Heights tried, in centimetres from -36 to 36.
const NZ: usize = 73;

/// Contrast-normalised picture of the rear camera.
fn picture(ws: &Space, n: usize) -> Result<ImgF> {
    let m = read_gray(&frame_path(ws, CAMS[BACK], n))?.map(|v| v as f32);
    let (mut a, b) = (gaussian(&m, 0.8), gaussian(&m, 4.));
    a.data.iter_mut().zip(&b.data).for_each(|(a, b)| *a -= b);
    let power = gaussian(&a.map(|v| v * v), 7.);
    a.data.iter_mut().zip(&power.data).for_each(|(a, p)| *a = (*a / p.max(3.).sqrt()).clamp(-3., 3.));
    Ok(a)
}

fn look(s: &Scene, k: usize, m: &ImgF, x: V3) -> f32 {
    let p: [f64; 8] = s.cam[BACK].p[..8].try_into().unwrap();
    let mut uv = (0., s.size[BACK][1] / 2.);
    // The row decides when the point was seen.
    for _ in 0..2 {
        let d = s.view(k, BACK, uv.1).apply_inv(x);
        uv = fisheye([d.x, d.y, d.z], p);
    }
    let mut out = [0f32];
    sample(m, uv.0 as f32 - 0.5, uv.1 as f32 - 0.5, Border::Constant(0.), &mut out);
    out[0]
}

/// Height of the road along the car's `axes`.
fn road_height(ws: &Space, s: &Scene, axes: &M3) -> Result<f64> {
    let near = |k: &usize| {
        s.shots[*k].seg == s.shots[k + 1].seg && (s.car(*k, 0.).p - s.car(k + 1, 0.).p).norm() < 3.5
    };
    let pairs: Vec<usize> = (0..s.shots.len() - 1).filter(near).collect();
    let height = |&k: &usize| -> Result<[f64; 3]> {
        let (a, b) = (picture(ws, s.shots[k].ns[BACK])?, picture(ws, s.shots[k + 1].ns[BACK])?);
        let ego = s.car(k, 0.);
        let score: Vec<f64> = (0..NZ)
            .map(|z| {
                let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
                for i in 0..NX * NY {
                    let x = -8.5 + (i % NX) as f64 * (6.1 / (NX - 1) as f64);
                    let y = -1.2 + (i / NX) as f64 * (2.4 / (NY - 1) as f64);
                    let p = ego.apply(axes * V3::new(x, y, z as f64 / 100. - 0.36));
                    let (u, v) = (look(s, k, &a, p) as f64, look(s, k + 1, &b, p) as f64);
                    ab += u * v;
                    aa += u * u;
                    bb += v * v;
                }
                ab / ((aa * bb).sqrt() + 1e-9)
            })
            .collect();
        let best = (0..NZ).max_by(|a, b| score[*a].total_cmp(&score[*b])).unwrap();
        Ok([best as f64 / 100. - 0.36, score[best], score[best] - percentile(&score, 25.)])
    };
    let all = pairs.par_iter().map(height).collect::<Result<Vec<_>>>()?;
    let good: Vec<f64> = all.iter().filter(|r| r[1] > 0.29 && r[2] > 0.2 && r[0].abs() < 0.35).map(|r| r[0]).collect();
    ensure!(good.len() >= 5, "the road behind the car shows too little texture to find its height");
    println!(
        "road height {:.3} m ({:.3} to {:.3}) from {} of {} pairs",
        median(&good),
        percentile(&good, 16.),
        percentile(&good, 84.),
        good.len(),
        all.len()
    );
    Ok(median(&good))
}

/// Axes and origin of the car frame (ground under the rear axle) in the provisional one.
pub fn gauge(ws: &Space, s: &Scene) -> Result<(M3, V3)> {
    let yaw = unwrap(&(0..s.shots.len()).map(|k| s.yaw(k)).collect::<Vec<_>>());
    // Sideways motion between instants = turn * lever arm - forward motion * heading error.
    let rows: Vec<[f64; 3]> = (0..s.shots.len() - 1)
        .filter(|&k| s.shots[k].seg == s.shots[k + 1].seg)
        .map(|k| {
            let (h, turn) = ((yaw[k] + yaw[k + 1]) / 2., yaw[k + 1] - yaw[k]);
            let d = s.car(k + 1, 0.).p - s.car(k, 0.).p;
            [2. * (turn / 2.).sin(), -(h.cos() * d.x + h.sin() * d.y), h.sin() * d.x - h.cos() * d.y]
        })
        .collect();
    let mut fit = Vector2::zeros();
    for _ in 0..60 {
        let (mut h, mut g) = (Matrix2::identity() * 1e-9, Vector2::zeros());
        for r in &rows {
            let a = Vector2::new(r[0], r[1]);
            let w = 1. / (1. + ((a.dot(&fit) - r[2]) / 0.018).powi(2)).sqrt();
            h += a * a.transpose() * w;
            g += a * (r[2] * w);
        }
        fit = h.try_inverse().unwrap_or_default() * g;
    }
    // Up or down motion per metre ahead, seen from the car: how far the provisional frame is pitched.
    // Instants are under a metre apart; over a few metres the nodding of the body averages out.
    let climb: Vec<f64> = (0..s.shots.len())
        .flat_map(|a| (a + 1..s.shots.len()).map(move |b| (a, b)))
        .filter(|&(a, b)| s.shots[a].seg == s.shots[b].seg)
        .filter_map(|(a, b)| {
            let (a, b) = (s.car(a, 0.), s.car(b, 0.));
            let d = (a.apply_inv(b.p) - b.apply_inv(a.p)) / 2.;
            (d.x > 4.).then(|| (d.z / d.x).atan())
        })
        .collect();
    ensure!(!climb.is_empty(), "the car hardly moves in this drive");
    let pitch = median(&climb);
    let axes = rot_z(fit.y) * exp(V3::y() * -pitch);
    let height = road_height(ws, s, &axes)?;
    let mounts: Vec<V3> = (0..6).map(|c| axes.tr_mul(&s.mount(c).p)).collect();
    // The rear lens cannot lie behind the bumper.
    let x = fit.x.min(mounts[BACK].x - car::REAR_X);
    let y = mounts[2..].iter().map(|p| p.y).sum::<f64>() / 4.;
    println!("rear axle at {:.3} m ({:.3} allowed), heading {:.2} deg, pitch {:.2} deg", fit.x, x, fit.y.to_degrees(), pitch.to_degrees());
    Ok((axes, axes * V3::new(x, y, height)))
}
