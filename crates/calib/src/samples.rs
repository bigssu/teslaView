//! Instants for the fit and for the check, chosen from telemetry alone.
use anyhow::Result;
use ds_core::{
    drive::{Frames, Space, Timeline},
    util::{interp, unwrap},
    CAMS,
};

/// One instant seen by all cameras.
#[derive(Clone, Debug)]
pub struct Shot {
    pub t: f64,
    /// Telemetry pose and its rate: x y yaw, vx vy yaw rate.
    pub base: [f64; 6],
    /// Stretch of road it belongs to.
    pub seg: usize,
    pub ns: [usize; 6],
    /// Exposures relative to `t`.
    pub dt: [f64; 6],
}

pub struct Samples {
    /// The stretches with the most turning.
    pub train: Vec<Shot>,
    /// Up to three straight stretches kept out of the fit.
    pub hold: Vec<Vec<Shot>>,
    /// Telemetry, for the scale check.
    pub tl: Timeline,
}

/// Stretches used by the fit.
const STRETCHES: usize = 8;

impl Samples {
    pub fn load(ws: &Space) -> Result<Self> {
        let tl = Timeline::load(ws)?;
        let frames = CAMS.iter().map(|c| Frames::load(ws, c)).collect::<Result<Vec<_>>>()?;
        let (t, yaw, n) = (&tl.t, unwrap(&tl.yaw), tl.t.len());
        let range = |a: usize, b: usize| {
            let r = yaw[a..=b].iter().fold([f64::MAX, f64::MIN], |r, v| [r[0].min(*v), r[1].max(*v)]);
            r[1] - r[0]
        };
        let at = |v: f64| t.partition_point(|x| *x < v);
        let ahead = |i: usize, d: f64| tl.odo.partition_point(|x| *x < tl.odo[i] + d);
        let far = |i: usize, j: usize, v: &[(usize, usize)]| v.iter().all(|&(l, h)| t[j] < t[l] - 0.4 || t[i] > t[h] + 0.4);
        let moving = crate::moving(ws)?;
        let stretches = |step: usize, d: f64| -> Vec<(f64, usize, usize)> {
            let each = |&[lo, hi]: &[f64; 2]| {
                let ok = move |j: usize| j < n && t[j] <= hi;
                (at(lo)..at(hi)).step_by(step).map(move |i| (i, ahead(i, d))).filter(move |v| ok(v.1)).collect::<Vec<_>>()
            };
            moving.iter().flat_map(each).map(|(i, j)| (range(i, j), i, j)).collect()
        };
        let mut straight = stretches(9, 16.);
        straight.retain(|&(_, i, j)| tl.speed[i..=j].iter().all(|v| *v > 0.5));
        let mut holds: Vec<(usize, usize)> = vec![];
        if let Some(&(_, i, j)) = straight.iter().min_by(|a, b| a.0.total_cmp(&b.0)) {
            holds.push((i, j));
            for _ in 0..2 {
                // The straight stretch farthest from those already held.
                let gap = |i: usize| holds.iter().map(|h| (tl.odo[i] - tl.odo[h.0]).abs()).fold(f64::MAX, f64::min);
                let free = straight.iter().filter(|s| s.0 <= 6f64.to_radians() && far(s.1, s.2, &holds));
                let Some(&(_, i, j)) = free.max_by(|a, b| gap(a.1).total_cmp(&gap(b.1)).then(b.0.total_cmp(&a.0))) else { break };
                holds.push((i, j));
            }
        }
        let mut turning = stretches(12, 13.);
        // The fit takes the car to move along its heading.
        turning.retain(|&(_, i, j)| far(i, j, &holds) && tl.speed[i..=j].iter().all(|v| *v >= 0.));
        turning.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut chosen: Vec<(usize, usize)> = vec![];
        for (_, i, j) in turning {
            if chosen.len() < STRETCHES && chosen.iter().all(|&(l, h)| j < l || i > h) {
                chosen.push((i, j));
            }
        }
        chosen.sort_unstable();
        let shots = |seg: usize, (i, j): (usize, usize)| -> Vec<Shot> {
            let mut ks: Vec<usize> = (0..18).map(|s| ahead(i, (tl.odo[j] - tl.odo[i]) * s as f64 / 17.).min(n - 1)).collect();
            ks.dedup();
            let shot = |k: usize| {
                let f: [_; 6] = std::array::from_fn(|c| frames[c].nearest(t[k]));
                let rate = (interp(t[k] + 0.07, t, &yaw) - interp(t[k] - 0.07, t, &yaw)) / 0.14;
                let v = tl.speed[k];
                let base = [tl.x[k], tl.y[k], yaw[k], v * yaw[k].cos(), v * yaw[k].sin(), rate];
                Shot { t: t[k], base, seg, ns: f.map(|f| f.n), dt: f.map(|f| f.t - t[k]) }
            };
            ks.into_iter().map(shot).filter(|s| s.dt.iter().all(|d| d.abs() < 0.021)).collect()
        };
        let train = chosen.iter().enumerate().flat_map(|(s, &r)| shots(s, r)).collect();
        let hold = holds.iter().map(|&r| shots(0, r)).filter(|h| h.len() >= 10).collect();
        Ok(Samples { train, hold, tl })
    }
}
