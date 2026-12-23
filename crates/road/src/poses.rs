//! Second version of the trajectories: the height, grade and crossfall of the road are chosen
//! smoothly (pictures observe them only weakly), and the car rides on that road.
use crate::fit::{Context, Ray};
use crate::pairs::Pair;
use anyhow::{ensure, Context as _, Result};
use ds_core::{
    geom::{rot_z, Pose, Trajectory, M3, V3},
    npz::Npz,
    util::{interp, unwrap},
};
use ds_poses::motion::{assemble, bracket, corr_at, correction, runs, Corr};
use ds_solve::{
    skyline::Skyline,
    trajectory::{Bundle, Edge, Obs, Patch, Smooth},
};
use nalgebra::{Matrix2, SymmetricEigen, Vector2};
use rayon::prelude::*;

/// Poses with the road under them, at every timeline sample.
pub struct Ride {
    pub poses: Vec<Pose>,
    /// Grade and crossfall of the road along the heading (nose up, left side up).
    pub pitch: Vec<f64>,
    pub roll: Vec<f64>,
}

/// Rz(yaw) Ry(-pitch) Rx(roll)
fn attitude(yaw: f64, pitch: f64, roll: f64) -> M3 {
    let ((sp, cp), (sr, cr)) = (pitch.sin_cos(), roll.sin_cos());
    rot_z(yaw) * M3::new(cp, 0., -sp, 0., 1., 0., sp, 0., cp) * M3::new(1., 0., 0., 0., cr, -sr, 0., sr, cr)
}

fn angles(r: &M3) -> [f64; 3] {
    [r[(1, 0)].atan2(r[(0, 0)]), r[(2, 0)].clamp(-1., 1.).asin(), r[(2, 1)].atan2(r[(2, 2)])]
}

/// Upward normal of the road in the world.
fn normal(yaw: f64, pitch: f64, roll: f64) -> V3 {
    let (nx, ny) = (-pitch.sin() * roll.cos(), -roll.sin());
    V3::new(yaw.cos() * nx - yaw.sin() * ny, yaw.sin() * nx + yaw.cos() * ny, pitch.cos() * roll.cos())
}

/// scipy.ndimage.gaussian_filter1d
fn smooth(v: &[f64], sigma: f64) -> Vec<f64> {
    let r = (4. * sigma + 0.5) as isize;
    let k: Vec<f64> = (-r..=r).map(|i| (-0.5 * (i as f64 / sigma).powi(2)).exp()).collect();
    let (sum, n) = (k.iter().sum::<f64>(), v.len() as isize);
    let at = |i: isize| v[if i.rem_euclid(2 * n) < n { i.rem_euclid(2 * n) } else { 2 * n - 1 - i.rem_euclid(2 * n) } as usize];
    (0..n).map(|i| k.iter().zip(-r..).map(|(w, d)| w * at(i + d)).sum::<f64>() / sum).collect()
}

/// numpy.gradient
fn gradient(v: &[f64]) -> Vec<f64> {
    let e = v.len() - 1;
    (0..=e).map(|i| if i == 0 { v[1] - v[0] } else if i == e { v[e] - v[e - 1] } else { (v[i + 1] - v[i - 1]) / 2. }).collect()
}

/// Choose the road under the first-version poses, given the suspension state `f` over it.
pub fn arena(x: &Context, v1: &Trajectory, f: &[Corr], live: bool) -> Ride {
    let n = v1.poses.len();
    let mut ds = vec![0.; n];
    for i in 1..n {
        ds[i] = ds[i - 1] + (x.inp.base[i][0] - x.inp.base[i - 1][0]).hypot(x.inp.base[i][1] - x.inp.base[i - 1][1]);
    }
    let a: Vec<[f64; 3]> = v1.poses.iter().map(|p| angles(&p.r)).collect();
    let yaw: Vec<f64> = a.iter().map(|a| a[0]).collect();
    // Attitude and height of the road as the poses and the suspension see it.
    let pr: Vec<f64> = (0..n).map(|i| a[i][1] - f[i][0]).collect();
    let rr: Vec<f64> = (0..n).map(|i| a[i][2] - f[i][1]).collect();
    let z0: Vec<f64> = (0..n).map(|i| v1.poses[i].p.z - f[i][2]).collect();
    let (mut pitch, mut roll, mut height) = (vec![0.; n], vec![0.; n], vec![0.; n]);
    if live {
        let (mut zp, mut slope, mut bank, mut mean, mut length) = (0., 0., 0., Vector2::zeros(), 0.);
        for i in 1..n {
            let dd = ds[i] - ds[i - 1];
            let (sl, sg) = (1. - (-dd / 29.).exp(), 1. - (-dd / 46.).exp());
            zp += sl * (0.58 * z0[i] - zp);
            slope += sl * (0.32 * pr[i] - slope);
            bank += sg * (0.34 * rr[i] - bank);
            let (s, c) = yaw[i].sin_cos();
            length += dd;
            mean += (Vector2::new(c * slope - s * bank, s * slope + c * bank) - mean) * (dd / (120. + length));
            pitch[i] = slope - (mean.x * c + mean.y * s) + (zp - height[i - 1]) / 55.;
            roll[i] = bank - (mean.y * c - mean.x * s);
            height[i] = height[i - 1] + dd * pitch[i];
        }
    } else {
        // Per metre of road. The integrated grade is anchored to the smoothed height, and the mean
        // road is level, since telemetry has no absolute inclination.
        let m = ds[n - 1] as usize + 2;
        let on = |v: &[f64]| -> Vec<f64> { (0..m).map(|i| interp(i as f64, &ds, v)).collect() };
        let roadz: Vec<f64> = smooth(&on(&z0), 31.).iter().map(|v| 0.62 * v).collect();
        let (rp, ro) = (smooth(&on(&pr), 35.), smooth(&on(&rr), 37.));
        let (sg, cg): (Vec<f64>, Vec<f64>) = on(&unwrap(&yaw)).iter().map(|a| a.sin_cos()).unzip();
        let mut gp: Vec<f64> = gradient(&roadz).iter().zip(&rp).map(|(s, r)| 0.65 * s + 0.35 * r).collect();
        let mut gr: Vec<f64> = ro.iter().map(|r| 0.34 * r).collect();
        let gx = (0..m).map(|i| cg[i] * gp[i] - sg[i] * gr[i]).sum::<f64>() / m as f64;
        let gy = (0..m).map(|i| sg[i] * gp[i] + cg[i] * gr[i]).sum::<f64>() / m as f64;
        for i in 0..m {
            gp[i] -= cg[i] * gx + sg[i] * gy;
            gr[i] -= cg[i] * gy - sg[i] * gx;
        }
        let anchor = 1. / (38. * 38.);
        let mut h = Skyline::zeros((0..m).map(|i: usize| i.saturating_sub(1)).collect());
        let mut z: Vec<f64> = roadz.iter().map(|v| v * anchor).collect();
        for i in 0..m {
            *h.at(i, i) = anchor + (i > 0) as u8 as f64 + (i + 1 < m) as u8 as f64;
            if i > 0 {
                *h.at(i, i - 1) = -1.;
                z[i] += gp[i - 1];
                z[i - 1] -= gp[i - 1];
            }
        }
        h.factor().expect("anchored chain is positive definite");
        h.solve(&mut z);
        let slope = gradient(&z);
        // Level the mean normal again, using crossfall only.
        for _ in 0..4 {
            let (mut a, mut b) = (Matrix2::zeros(), Vector2::zeros());
            for i in 0..m {
                let side = Vector2::new(-sg[i], cg[i]);
                a += side * side.transpose();
                b += Vector2::new(cg[i], sg[i]) * (-slope[i].sin() * gr[i].cos()) - side * gr[i].sin();
            }
            // Minimum-norm solution: a straight road leaves one direction undetermined.
            let e = SymmetricEigen::new(a);
            let cut = e.eigenvalues.amax() * 2. * f64::EPSILON;
            let w: Vector2<f64> = (0..2).filter(|&k| e.eigenvalues[k].abs() > cut).map(|k| {
                let u = e.eigenvectors.column(k);
                u * (u.dot(&b) / e.eigenvalues[k])
            }).sum();
            (0..m).for_each(|i| gr[i] += cg[i] * w.y - sg[i] * w.x);
        }
        let grid: Vec<f64> = (0..m).map(|i| i as f64).collect();
        for i in 0..n {
            pitch[i] = interp(ds[i], &grid, &slope);
            roll[i] = interp(ds[i], &grid, &gr);
            height[i] = interp(ds[i], &grid, &z) - z[0];
        }
    }
    let mut poses: Vec<Pose> = (0..n)
        .map(|i| {
            let [p, r, h, dx, dy, w] = f[i];
            let road = attitude(yaw[i] + w, pitch[i], roll[i]);
            let at = v1.poses[i].p;
            Pose::new(road * attitude(0., p, r), V3::new(at.x + dx, at.y + dy, height[i] + h / road[(2, 2)].max(0.99)))
        })
        .collect();
    let origin = poses[0].p;
    poses.iter_mut().for_each(|p| p.p -= origin);
    Ride { poses, pitch, roll }
}

/// Landmarks and corrections of the first whole-drive fit (`work/poses/offline-fit.npz`).
struct Landmarks {
    corr: Vec<Corr>,
    pts: Vec<V3>,
    /// Sightings per landmark, one landmark after the other.
    n: Vec<usize>,
    k: Vec<usize>,
    cam: Vec<usize>,
    uv: Vec<[f64; 2]>,
}

impl Landmarks {
    fn load(x: &Context) -> Result<Self> {
        let z = Npz::open(&x.ws.at("work/poses/offline-fit.npz"))?;
        let int = |k: &str| -> Result<Vec<usize>> { Ok(z.i64(k)?.into_iter().map(|v| v as usize).collect()) };
        let s = Self {
            corr: z.f64("corr")?.as_chunks().0.to_vec(),
            pts: z.f64("pts")?.chunks_exact(3).map(V3::from_column_slice).collect(),
            n: int("n")?,
            k: int("k")?,
            cam: int("cam")?,
            uv: z.f64("uv")?.as_chunks().0.to_vec(),
        };
        let m: usize = s.n.iter().sum();
        let ok = s.pts.len() == s.n.len() && [s.k.len(), s.cam.len(), s.uv.len()] == [m; 3] && s.k.iter().all(|k| *k < x.s.t.len()) && s.cam.iter().all(|c| *c < 6) && s.n.iter().all(|n| *n > 0);
        ensure!(ok && s.corr.len() == x.blocks().len(), "work/poses/offline-fit.npz does not belong to this schedule");
        Ok(s)
    }

    /// The bundle problem of the first fit with its telemetry factors, without landmark positions.
    fn bundle(&self, x: &Context) -> Result<Bundle> {
        let z = Npz::open(&x.ws.at("data/drive/timeline.npz"))?;
        let base = &x.inp.base;
        let drift = |v: Vec<f64>, c: usize| smooth(&v.iter().zip(base).map(|(v, b)| v - b[c]).collect::<Vec<_>>(), 24.);
        let (gx, gy) = (drift(z.f64("gps_x")?, 0), drift(z.f64("gps_y")?, 1));
        let mut prior: Vec<[f64; 5]> = x.blocks().iter().map(|&i| [gx[i], gy[i], 0.034, 2.2, 0.70]).collect();
        prior[0] = [0., 0., 0.034, 0.01, 0.01];
        let cams = x
            .cams
            .iter()
            .map(|c| {
                let r = c.ego_cam.r.transpose();
                let v = [&c.params[..], r.as_slice(), c.ego_cam.p.as_slice()].concat();
                v.try_into().unwrap()
            })
            .collect();
        let (ids, tk) = (&x.k.ids, &x.tk);
        let at = |j: usize| base[x.s.ix[x.k.sk[j]]];
        let (mut edges, mut smooth) = (vec![], vec![]);
        for j in (0..tk.len() - 1).filter(|&j| ids[j] != ids[j + 1]) {
            let (p, q, dt) = (at(j), at(j + 1), tk[j + 1] - tk[j]);
            let (dx, dy, a, b) = (q[0] - p[0], q[1] - p[1], ids[j] as u32, ids[j + 1] as u32);
            edges.push(Edge { a, b, dx, dy, yaw: (p[2] + q[2]) / 2., dist: dx.hypot(dy) });
            if j > 0 && ids[j - 1] != ids[j] && dt.max(tk[j] - tk[j - 1]) < 0.55 {
                smooth.push(Smooth { knots: [ids[j - 1] as u32, a, b], dt: [tk[j] - tk[j - 1], dt] });
            }
        }
        let point = self.n.iter().enumerate().flat_map(|(i, &n)| std::iter::repeat_n(i as u32, n));
        let obs = point
            .enumerate()
            .map(|(i, point)| {
                let (k, c, uv) = (self.k[i], self.cam[i], self.uv[i]);
                let t = x.cams[c].row_time(x.s.tc[k][c], uv[1]);
                let (j, alpha) = bracket(tk, t);
                Obs { a: ids[j] as u32, b: ids[j + 1] as u32, point, cam: c as u32, alpha, base: x.inp.sample(t), uv }
            })
            .collect();
        Ok(Bundle { cams, prior, edges, smooth, obs, ..Default::default() })
    }
}

/// Fit poses and landmarks again with the road as a prior and the road patches as observations.
pub fn constrain(x: &Context, v1: &Trajectory, ride: &Ride, f: &[Corr], pairs: &[&Pair]) -> Result<Vec<Pose>> {
    let (ids, base, t) = (&x.k.ids, &x.inp.base, &x.inp.tl.t);
    let blocks = x.blocks();
    let fit = Landmarks::load(x)?;
    // The bundle's world has its origin where telemetry starts, not at the first pose.
    let first = base[blocks[0]];
    let shift = V3::new(fit.corr[0][3] + first[0], fit.corr[0][4] + first[1], fit.corr[0][5]);
    let mut b = fit.bundle(x)?;
    b.loss = 4.5;
    b.knots = blocks.iter().map(|&i| correction(base[i], &Pose::new(ride.poses[i].r, ride.poses[i].p + shift))).collect();
    b.road = b.knots.iter().map(|k| std::array::from_fn(|q| if q < 6 { k[q] } else { [0.0009, 0.0009, 0.0018, 0.025, 0.025, 0.010][q - 6] })).collect();
    b.road[0][9..].fill(1e-5);
    // Carry every landmark along with the pose that saw it in the middle of its track.
    let mut end = 0;
    for (p, n) in fit.pts.iter().zip(&fit.n) {
        end += n;
        let i = x.s.ix[fit.k[end - n / 2 - 1]];
        b.points.push((ride.poses[i].apply(v1.poses[i].apply_inv(p - shift)) + shift).into());
    }
    let road: Vec<(V3, f64)> = (0..t.len())
        .map(|i| {
            let n = normal(angles(&ride.poses[i].r)[0], ride.pitch[i], ride.roll[i]);
            (n, f[i][2] - n.dot(&(ride.poses[i].p + shift)))
        })
        .collect();
    b.patches = pairs
        .par_iter()
        .map(|p| {
            let mut knots = [0; 4];
            let mut sides = [[0.; 16]; 2];
            for (i, s) in [&p.a, &p.b].into_iter().enumerate() {
                let r = Ray::new(x, s, v1)?;
                let (j, u) = bracket(&x.tk, r.t);
                (knots[2 * i], knots[2 * i + 1]) = (ids[j] as u32, ids[j + 1] as u32);
                let at = x.inp.sample(r.t);
                let (m, w) = bracket(t, r.t);
                let n = road[m].0 + (road[m + 1].0 - road[m].0) * w;
                let d = road[m].1 + (road[m + 1].1 - road[m].1) * w;
                let (sn, cs) = at[2].sin_cos();
                sides[i] = [u, at[0], at[1], cs, sn, 0., r.ray.x, r.ray.y, r.ray.z, r.o.x, r.o.y, r.o.z, n.x, n.y, n.z, d];
            }
            Ok(Patch { knots, sides, inv_noise: ((p.score as f64 - 0.4) / 0.55).clamp(0.5, 1.) / 0.018 })
        })
        .collect::<Result<_>>()?;
    let s = b.solve(40).context("road bundle")?;
    println!("road bundle: {} landmarks, {} patches, {} iterations, cost {:.0} -> {:.0}", b.points.len(), b.patches.len(), s.iterations, s.initial_cost, s.final_cost);
    let knots: Vec<Corr> = ids.iter().map(|&i| b.knots[i]).collect();
    let mut poses: Vec<Pose> = t.iter().zip(base).map(|(&t, b)| assemble(*b, corr_at(&x.tk, &knots, t))).collect();
    let origin = poses[0].p;
    poses.iter_mut().for_each(|p| p.p -= origin);
    Ok(poses)
}

/// Write `poses/<name>.npz`: the arrays of the first version, with new poses and the road.
/// `ride.poses` are the poses the suspension state `f` belongs to.
pub fn write(x: &Context, name: &str, poses: &[Pose], ride: &Ride, f: &[Corr], pairs: &[Pair]) -> Result<()> {
    let (n, t, stop) = (poses.len(), &x.inp.tl.t, &x.inp.stop);
    let mut times: Vec<f64> = pairs.iter().filter(|p| !p.hold).map(|p| x.s.t[p.a.k]).collect();
    times.sort_by(f64::total_cmp);
    // Pose, road pitch and roll, then pitch, roll and height of the body over the road.
    let mut rows: Vec<(Pose, [f64; 5])> = (0..n)
        .map(|i| {
            let (rp, ro) = (ride.pitch[i], ride.roll[i]);
            let up = poses[i].r.tr_mul(&normal(angles(&poses[i].r)[0], rp, ro));
            let h = f[i][2] + (poses[i].p.z - ride.poses[i].p.z) * rp.cos() * ro.cos();
            (poses[i], [rp, ro, up.x.clamp(-1., 1.).asin(), up.y.atan2(up.z), h])
        })
        .collect();
    for (a, b) in runs(stop) {
        let first = rows[a];
        rows[a..=b].fill(first);
    }
    let mut z = Npz::open(&x.ws.at(format!("poses/{name}_v1.npz")))?;
    let (mut flag, mut sigma, mut seen) = (z.i64("quality_flag")?, z.f64("sigma_rot")?, vec![]);
    ensure!(flag.len() == n, "poses/{name}_v1.npz does not match the timeline");
    for i in 0..n {
        let near = times.partition_point(|v| *v <= t[i]) - times.partition_point(|v| *v < t[i] - 0.35);
        let near = if stop[i] { 0 } else { near };
        // 8: moving, but hardly any road patches support the attitude.
        let weak = near < 4 && !stop[i];
        flag[i] |= if weak { 8 } else { 0 };
        sigma[i] = sigma[i].max(if weak { 0.009 } else { 0.002 });
        seen.push(near as i32);
    }
    let flat: Vec<f64> = rows.iter().flat_map(|r| r.0.rows().concat()).collect();
    z = z.with("T_world_ego", &[n, 4, 4], &flat).with("sigma_rot", &[n], &sigma).with("n_road_pairs", &[n], &seen);
    z = z.with("quality_flag", &[n], &flag.iter().map(|v| *v as u8).collect::<Vec<_>>());
    for (k, name) in ["road_pitch", "road_roll", "susp_pitch", "susp_roll", "susp_heave"].iter().enumerate() {
        z = z.with(name, &[n], &rows.iter().map(|r| r.1[k]).collect::<Vec<_>>());
    }
    z.save(&x.ws.at(format!("poses/{name}.npz")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attitude_angles_round_trip_and_match_the_plane_normal() {
        let r = attitude(2.1, 0.03, -0.05);
        let a = angles(&r);
        assert!((a[0] - 2.1).abs() < 1e-12 && (a[1] - 0.03).abs() < 1e-12 && (a[2] + 0.05).abs() < 1e-12);
        assert!((r.column(2) - normal(2.1, 0.03, -0.05)).norm() < 1e-12);
        assert_eq!(gradient(&[0., 1., 4.]), [1., 2., 3.]);
    }
}
