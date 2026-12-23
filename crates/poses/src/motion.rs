//! Telemetry baseline, knots and pose assembly shared by the trajectory and road fits.
use anyhow::Result;
use ds_core::{
    drive::{Space, Timeline},
    geom::{exp, log, rot_z, Pose, Trajectory, V3},
    npz::Npz,
    util::unwrap,
};

/// Planar pose of the car: x, y, yaw.
pub type Base = [f64; 3];
/// Correction to a planar pose: rotation vector in the car frame, offset in the world frame.
pub type Corr = [f64; 6];

/// Frames the feature trackers look at (`work/poses/schedule.npz`).
pub struct Schedule {
    /// Index into the timeline.
    pub ix: Vec<usize>,
    pub t: Vec<f64>,
    /// Frame number and time of the nearest picture of each camera, in `ds_core::CAMS` order.
    pub ns: Vec<[usize; 6]>,
    pub tc: Vec<[f64; 6]>,
    pub stop: Vec<bool>,
    /// Travelled distance.
    pub distance: Vec<f64>,
}

impl Schedule {
    pub fn load(ws: &Space) -> Result<Self> {
        let z = Npz::open(&ws.at("work/poses/schedule.npz"))?;
        let six = |v: Vec<f64>| -> Vec<[f64; 6]> { v.chunks_exact(6).map(|r| r.try_into().unwrap()).collect() };
        Ok(Self {
            ix: z.f64("ix")?.into_iter().map(|v| v as usize).collect(),
            t: z.f64("t")?,
            ns: six(z.f64("ns")?).into_iter().map(|r| r.map(|v| v as usize)).collect(),
            tc: six(z.f64("tc")?),
            stop: z.f64("stop")?.into_iter().map(|v| v != 0.).collect(),
            distance: z.f64("distance")?,
        })
    }
}

/// Telemetry with poses held constant during each stop.
pub struct Inputs {
    pub tl: Timeline,
    pub base: Vec<Base>,
    pub stop: Vec<bool>,
}

impl Inputs {
    pub fn load(ws: &Space) -> Result<Self> {
        let tl = Timeline::load(ws)?;
        let stop: Vec<bool> = tl.speed.iter().map(|v| v.abs() < 0.01).collect();
        let yaw = unwrap(&tl.yaw);
        let mut base: Vec<Base> = (0..yaw.len()).map(|i| [tl.x[i], tl.y[i], yaw[i]]).collect();
        for (a, b) in runs(&stop) {
            let first = base[a];
            base[a..=b].fill(first);
        }
        Ok(Self { tl, base, stop })
    }

    /// Baseline at any time, linear between samples.
    pub fn sample(&self, t: f64) -> Base {
        let (j, a) = bracket(&self.tl.t, t);
        std::array::from_fn(|k| self.base[j][k] + (self.base[j + 1][k] - self.base[j][k]) * a)
    }
}

/// First and last index of every run of `true`.
pub fn runs(v: &[bool]) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = vec![];
    for (i, _) in v.iter().enumerate().filter(|(_, s)| **s) {
        match out.last_mut() {
            Some(r) if r.1 + 1 == i => r.1 = i,
            _ => out.push((i, i)),
        }
    }
    out
}

/// Rz(yaw) exp(correction), with the offset added.
pub fn assemble(b: Base, c: Corr) -> Pose {
    Pose::new(rot_z(b[2]) * exp(V3::new(c[0], c[1], c[2])), V3::new(b[0] + c[3], b[1] + c[4], c[5]))
}

/// Correction that `assemble` turns back into `p`.
pub fn correction(b: Base, p: &Pose) -> Corr {
    let w = log(&(rot_z(-b[2]) * p.r));
    [w.x, w.y, w.z, p.p.x - b[0], p.p.y - b[1], p.p.z]
}

/// Knots of the trajectory fit.
pub struct Knots {
    /// Schedule entry of each knot.
    pub sk: Vec<usize>,
    /// Parameter block of each knot. Knots within one stop share a block.
    pub ids: Vec<usize>,
    /// Whether the knot is the first of its block.
    pub first: Vec<bool>,
}

pub fn knots(s: &Schedule, t: &[f64], stop: &[bool]) -> Knots {
    let n = s.ix.len();
    let mut sk = vec![0];
    for k in 1..n {
        let (i, j) = (s.ix[k], *sk.last().unwrap());
        let border = stop[i] || stop[s.ix[k - 1]] || (k + 1 < n && stop[s.ix[k + 1]]);
        if border || s.distance[k] - s.distance[j] >= 1.7 || t[i] - t[s.ix[j]] >= 0.14 || k == n - 1 {
            sk.push(k);
        }
    }
    let mut first = vec![true];
    first.extend(sk.windows(2).map(|w| !(stop[s.ix[w[0]]] && stop[s.ix[w[1]]])));
    let mut id = 0;
    let ids = first
        .iter()
        .enumerate()
        .map(|(i, f)| {
            id += (i > 0 && *f) as usize;
            id
        })
        .collect();
    Knots { sk, ids, first }
}

/// Interval of `ts` that holds `t` and the position within it, clamped to the ends.
pub fn bracket(ts: &[f64], t: f64) -> (usize, f64) {
    let j = ts.partition_point(|v| *v <= t).saturating_sub(1).min(ts.len() - 2);
    (j, ((t - ts[j]) / (ts[j + 1] - ts[j])).clamp(0., 1.))
}

/// Linear interpolation of corrections given at `ts`.
pub fn corr_at(ts: &[f64], c: &[Corr], t: f64) -> Corr {
    let (j, a) = bracket(ts, t);
    std::array::from_fn(|k| c[j][k] * (1. - a) + c[j + 1][k] * a)
}

/// Accuracy estimate of each sample of a trajectory file.
pub struct Quality {
    pub sigma_pos: Vec<f64>,
    pub sigma_rot: Vec<f64>,
    pub tracks: Vec<i32>,
}

/// Write `poses/<name>.npz`: origin at the first sample, exactly constant during stops.
pub fn export(ws: &Space, name: &str, t: &[f64], mut poses: Vec<Pose>, q: &Quality, stop: &[bool]) -> Result<Trajectory> {
    let origin = poses[0].p;
    poses.iter_mut().for_each(|p| p.p -= origin);
    for (a, b) in runs(stop) {
        let first = poses[a];
        poses[a..=b].fill(first);
    }
    // 1 standing still, 2 moving with little visual support, 4 just after a gap in the telemetry.
    let need = if name == "ego" { 215 } else { 600 };
    let mut flag: Vec<u8> = (0..t.len()).map(|i| if stop[i] { 1 } else { 2 * (q.tracks[i] < need) as u8 }).collect();
    for j in (1..t.len()).filter(|&j| t[j] - t[j - 1] > 0.075) {
        for (f, x) in flag.iter_mut().zip(t) {
            if (t[j]..t[j] + 0.35).contains(x) {
                *f |= 4;
            }
        }
    }
    let n = t.len();
    let rows: Vec<f64> = poses.iter().flat_map(|p| p.rows().concat()).collect();
    Npz::default()
        .with("t", &[n], t)
        .with("T_world_ego", &[n, 4, 4], &rows)
        .with("sigma_pos", &[n], &q.sigma_pos)
        .with("sigma_rot", &[n], &q.sigma_rot)
        .with("n_tracks", &[n], &q.tracks)
        .with("quality_flag", &[n], &flag)
        .save(&ws.at(format!("poses/{name}.npz")))?;
    Trajectory::new(t.to_vec(), poses)
}
