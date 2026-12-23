//! Forward-only odometry: each instant uses landmarks triangulated from earlier pictures.
use crate::{
    motion::{assemble, bracket, corr_at, correction, export, runs, Corr, Inputs, Quality, Schedule},
    tracks::Tracks,
};
use anyhow::{Context, Result};
use ds_core::{
    drive::Space,
    geom::{exp, log, rot_z, skew, Camera, Pose, M3, V3},
    npz::Npz,
    util::{interp, median},
};
use nalgebra::{SMatrix, SVector, SymmetricEigen};
use rayon::prelude::*;
use std::collections::HashMap;

type M6 = SMatrix<f64, 6, 6>;
type V6 = SVector<f64, 6>;

/// Normal equations of a landmark's rays, relative to its first camera centre.
#[derive(Clone, Copy)]
struct Landmark {
    m: M3,
    b: V3,
    at: V3,
    count: usize,
}

/// One in thirteen tracks never enters a fit; the depth audit measures against them.
pub fn held_out(id: usize, group: usize) -> bool {
    (id * 9176 + group * 37 + 17).is_multiple_of(13)
}

/// Write `poses/ego_causal.npz` and return the corrections at the scheduled instants.
pub fn run(ws: &Space, cams: &[&Camera], inp: &Inputs, s: &Schedule, lk: &[Tracks]) -> Result<Vec<Corr>> {
    let (t, base, tl) = (&inp.tl.t, &inp.base, Npz::open(&ws.at("data/drive/timeline.npz"))?);
    let gps = (tl.f64("gps_x")?, tl.f64("gps_y")?);
    let focal: Vec<f64> = cams.iter().map(|c| (c.params[0] + c.params[1]) / 2.).collect();
    let mut state: Vec<HashMap<u32, Landmark>> = vec![HashMap::new(); 6];
    let (mut r, mut pos) = (rot_z(base[0][2]), V3::zeros());
    let (mut vel, mut omega, mut drift) = (V3::zeros(), V3::zeros(), [0.; 2]);
    let (mut corr, mut tracks, mut noise): (Vec<Corr>, Vec<f64>, Vec<[f64; 2]>) = Default::default();
    for (k, &i) in s.ix.iter().enumerate() {
        let j = s.ix[k.saturating_sub(1)];
        let dt = t[i] - t[j];
        let (dx, dy, turn) = (base[i][0] - base[j][0], base[i][1] - base[j][1], base[i][2] - base[j][2]);
        let dist = dx.hypot(dy);
        let moving = !(inp.stop[i] && (k == 0 || inp.stop[j]));
        let (mut rp, mut pp) = (r, pos);
        if k > 0 && moving {
            rp = rot_z(turn) * r;
            pp += V3::new(dx, dy, vel.z.clamp(-0.7, 0.7) * dt.min(0.15) * 0.6);
            // GPS is already smoothed by the car; follow only its slow difference to the odometer.
            let f = 1. - (-dt / 7.).exp();
            drift[0] += (gps.0[i] - base[i][0] - drift[0]) * f;
            drift[1] += (gps.1[i] - base[i][1] - drift[1]) * f;
        }
        let v = rp.tr_mul(&V3::new(inp.tl.speed[i] * base[i][2].cos(), inp.tl.speed[i] * base[i][2].sin(), vel.z));
        let w = V3::new(omega.x, omega.y, if dt > 0. && moving { turn / dt } else { 0. });
        // Rays at the car's pose of this instant: every row has its own exposure time.
        let rays: Vec<Vec<(u32, V3, V3)>> = cams
            .par_iter()
            .enumerate()
            .map(|(c, cam)| {
                (lk[c].ptr[k]..lk[c].ptr[k + 1])
                    .filter_map(|n| {
                        let uv = lk[c].uv[n].map(|v| v as f64);
                        let ray = cam.ego_cam.r * cam.unproject(uv.into())?;
                        let tau = cam.row_time(s.tc[k][c], uv[1]) - s.t[k];
                        let turn = exp(w * tau);
                        Some((lk[c].id[n], turn * cam.ego_cam.p + v * tau, turn * ray))
                    })
                    .collect()
            })
            .collect();
        let (mut count, mut resid) = (0., 4.);
        if moving && k > 0 && dt < 0.65 {
            // Landmark, lever arm, ray, focal length.
            let mut used: Vec<(V3, V3, V3, f64)> = vec![];
            for (c, rays) in rays.iter().enumerate() {
                for (id, o, ray) in rays {
                    let Some(l) = state[c].get(id).filter(|l| l.count >= 3 && !held_out(*id as usize, c)) else { continue };
                    if SymmetricEigen::new(l.m).eigenvalues.min() / l.count as f64 > 4e-5 {
                        used.push((l.at + l.m.try_inverse().context("singular landmark")? * l.b, *o, *ray, focal[c]));
                    }
                }
            }
            if used.len() > 10 {
                let sd = V6::from([0.0014, 0.0014, 0.00115, 0.009 + 0.013 * dist, 0.008 + 0.011 * dist, 0.010 + 0.012 * dist]);
                let prec = sd.map(|v| 1. / (v * v));
                let mut delta = V6::zeros();
                for it in 0..3 {
                    let (mut h, mut g) = (M6::from_diagonal(&prec), delta.component_mul(&prec));
                    let (mut errs, mut near) = (vec![], 0);
                    for (x, o, ray, f) in &used {
                        let e = rp.tr_mul(&(x - pp));
                        let l = e - o;
                        let range = l.norm().max(1e-6);
                        let u = l / range;
                        let e2 = (u - ray) * *f;
                        let err = e2.norm();
                        let depth = l.dot(ray);
                        if !(depth > 1. && depth < 240. && err < 35.) {
                            continue;
                        }
                        let weight = 0.1 / (1. + (err / (3.4 + 1.2 * it as f64)).powi(2)).powf(1.6);
                        near += (err < 5.) as usize;
                        if weight > 0.025 {
                            errs.push(err);
                        }
                        let p = (M3::identity() - u * u.transpose()) * (f / range);
                        let mut jac = SMatrix::<f64, 3, 6>::zeros();
                        jac.fixed_view_mut::<3, 3>(0, 0).copy_from(&(p * skew(e)));
                        jac.fixed_view_mut::<3, 3>(0, 3).copy_from(&-p);
                        h += jac.transpose() * jac * weight;
                        g += jac.transpose() * e2 * weight;
                    }
                    let mut step = -h.cholesky().context("causal pose is not determined")?.solve(&g);
                    step.iter_mut().zip(&sd).for_each(|(s, d)| *s = s.clamp(-3. * d, 3. * d));
                    rp *= exp(step.fixed_rows::<3>(0).into_owned());
                    pp += rp * step.fixed_rows::<3>(3);
                    delta += step;
                    count = near as f64;
                    resid = if errs.is_empty() { 8. } else { median(&errs) };
                }
            }
        }
        if k > 0 && moving {
            // Pull slowly towards telemetry after the visual update, so that old landmarks cannot
            // veto it. Height and tilt have no absolute reference and decay.
            let f = 1. - (-dt / 1.5).exp();
            pp.x += (base[i][0] + drift[0] - pp.x) * f;
            pp.y += (base[i][1] + drift[1] - pp.y) * f;
            pp.z *= (-dt / 0.8).exp();
            let c = log(&(rot_z(-base[i][2]) * rp)).component_mul(&V3::new(-dt / 2.3, -dt / 2.3, -dt / 1.5).map(f64::exp));
            rp = rot_z(base[i][2]) * exp(c);
        }
        if k > 0 && moving && dt > 0.001 {
            vel = vel * 0.55 + (pp - pos) * (0.45 / dt);
            omega = (omega * 0.6 + log(&r.tr_mul(&rp)) * (0.4 / dt)).map(|v| v.clamp(-1., 1.));
        } else {
            (vel, omega) = (V3::zeros(), V3::zeros());
        }
        (r, pos) = (rp, pp);
        corr.push(correction(base[i], &Pose::new(r, pos)));
        tracks.push(count);
        let f = 1. + resid.min(8.) / 4.;
        let q = count.max(1.).sqrt();
        noise.push([(0.8 / q).max(0.035) * f, ((1.8 / q).max(0.06) * f).to_radians()]);
        // Only tracks alive in this picture can continue, so the rest is dropped.
        state.par_iter_mut().zip(&rays).for_each(|(old, rays)| {
            let next = rays
                .iter()
                .map(|(id, o, ray)| {
                    let (o, u) = (r * o + pos, r * ray);
                    let mut l = old.get(id).copied().unwrap_or(Landmark { m: M3::zeros(), b: V3::zeros(), at: o, count: 0 });
                    let a = M3::identity() - u * u.transpose();
                    l.m += a;
                    l.b += a * (o - l.at);
                    l.count += 1;
                    (*id, l)
                })
                .collect();
            *old = next;
        });
    }
    let poses = t.iter().zip(base).map(|(&t, &b)| assemble(b, corr_at(&s.t, &corr, t))).collect();
    let column = |c: usize| -> Vec<f64> {
        let v: Vec<f64> = noise.iter().map(|n| n[c]).collect();
        let mut out: Vec<f64> = t.iter().map(|&t| interp(t, &s.t, &v)).collect();
        runs(&inp.stop).into_iter().for_each(|(a, b)| {
            let first = out[a];
            out[a..=b].fill(first);
        });
        out
    };
    let support = |(i, &t): (usize, &f64)| {
        let (j, a) = bracket(&s.t, t);
        (if inp.stop[i] {
            0.
        } else if a > 0. {
            tracks[j].min(tracks[j + 1])
        } else {
            tracks[j]
        }) as i32
    };
    let q = Quality { sigma_pos: column(0), sigma_rot: column(1), tracks: t.iter().enumerate().map(support).collect() };
    export(ws, "ego_causal", t, poses, &q, &inp.stop)?;
    println!("causal trajectory: median {} landmarks per instant", median(&tracks));
    Ok(corr)
}
