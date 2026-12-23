//! Metric tracks: a class-sized body on the road is fitted to the silhouettes released so far, and a
//! bounded 36 Hz controller follows the fits.
use crate::{solve::{least_squares, lstsq, V as Vector}, *};
use nalgebra::DMatrix;

const TICK: f64 = 1. / 36.;
/// Tolerance when comparing times on the 36 Hz grid.
const EPS: f64 = 1e-7;

/// Rows, class and cameras of one fit problem.
pub struct Body<'a> {
    pub rows: &'a [Obs],
    pub cls: Class,
    pub cams: &'a [&'a Camera; 6],
}

/// Position at the reference time and velocity.
#[derive(Clone, Copy)]
pub struct Motion {
    pub p: V2,
    pub v: V2,
}

impl Motion {
    fn at(&self, dt: f64) -> V2 {
        self.p + self.v * dt
    }
}

pub fn ground(r: &Obs, xy: V2) -> f64 {
    r.plane.x * xy.x + r.plane.y * xy.y + r.plane.z
}

impl Body<'_> {
    /// Silhouette box of a rolling body as the shutter of a row saw it, unclipped.
    fn edges(&self, r: &Obs, xy: V2, vel: V2, yaw: f64, scale: V3) -> [f64; 4] {
        let cam = self.cams[r.cam];
        let (s, p) = (native(cam), &cam.params);
        let factor = cam.rs_readout_s / GRID.1 as f64;
        let proj = |w: V3| {
            let l = r.r.tr_mul(&w);
            let rho = l.x.hypot(l.y);
            let f = cam.radial(rho.atan2(l.z)) / rho.max(1e-12);
            V2::new((l.x * f * p[0] + p[2]) / s.x, (l.y * f * p[1] + p[3]) / s.y)
        };
        let rot = rot_z(yaw);
        let base = V3::new(xy.x, xy.y, ground(r, xy)) - r.o;
        let rel = V3::new(vel.x, vel.y, 0.) - r.vel;
        bounds(outline(self.cls).iter().map(|v| {
            let w = base + rot * v.component_mul(&scale);
            let dt = (proj(w).y - r.foot[1]) * factor;
            proj(w + (rel - r.omega.cross(&w)) * dt)
        }))
    }

    /// Fit rows `i` with constant velocity (or at rest) about `t0`; free body dimensions unless given.
    /// Returns motion, dimensions relative to the class and the median silhouette error in sigmas.
    pub fn fit(&self, i: &[usize], t0: f64, start: Option<Motion>, prior: Option<Motion>, size: Option<V3>, still: bool) -> (Motion, V3, f64) {
        struct Row<'a> {
            r: &'a Obs,
            t: f64,
            w: [f64; 4],
            g: V2,
            /// Range uncertainty of the contact point; none beyond 130 m.
            sigma: Option<f64>,
        }
        let rows: Vec<Row> = i
            .iter()
            .map(|&i| {
                let r = &self.rows[i];
                let [w, h] = [0, 1].map(|k| (r.bb[k + 2] - r.bb[k]).max(3.));
                let (w, h) = ((w * 0.08).max(2.), (h * 0.063).max(1.3));
                let g = r.xy - r.dir * 0.75;
                let d = (g - r.o.xy()).norm();
                Row { r, t: r.rt - t0, w: [w, h, w, h], g, sigma: (d < 130.).then_some(0.55 + 0.0017 * d * d) }
            })
            .collect();
        let start = start.unwrap_or_else(|| {
            let near: Vec<&Row> = rows.iter().filter(|r| r.sigma.is_some()).collect();
            let u = if near.len() >= 3 { near } else { rows.iter().collect() };
            let b = lstsq(DMatrix::from_fn(u.len(), 2, |i, j| if j == 0 { u[i].t } else { 1. }), &DMatrix::from_fn(u.len(), 2, |i, j| u[i].g[j]));
            Motion { p: V2::new(b[(1, 0)], b[(1, 1)]), v: cap(V2::new(b[(0, 0)], b[(0, 1)]), 28.) }
        });
        let silhouette = |x: &Vector| {
            let (vel, yaw) = if still { (V2::zeros(), x[2]) } else { (V2::new(x[2], x[3]), x[3].atan2(x[2])) };
            let scale = size.unwrap_or_else(|| V3::new(x[x.len() - 3], x[x.len() - 2], x[x.len() - 1]));
            (vel, yaw, scale)
        };
        let raw = |x: &Vector, out: &mut Vec<f64>| {
            let (vel, yaw, scale) = silhouette(x);
            for r in &rows {
                let b = self.edges(r.r, V2::new(x[0], x[1]) + vel * r.t, vel, yaw, scale);
                for k in 0..4 {
                    // Clipped or pole-split masks only bound the visible silhouette from inside.
                    let e = (b[k].clamp(0.5, [723.5, 468.5][k % 2]) - r.r.bb[k]) / r.w[k];
                    let outside = if k < 2 { e < 0. } else { e > 0. };
                    out.push(if outside { e * 0.79 } else { e });
                }
            }
        };
        let body = V3::from(self.cls.size());
        let residual = |x: &Vector| {
            let mut out = Vec::with_capacity(rows.len() * 6 + 9);
            raw(x, &mut out);
            let (vel, yaw, scale) = silhouette(x);
            let u = V2::new(yaw.cos(), yaw.sin());
            // The observed contact lies within the footprint. This also breaks the head/side-view ambiguity.
            for r in &rows {
                if let Some(s) = r.sigma {
                    let d = r.g - V2::new(x[0], x[1]) - vel * r.t;
                    out.push((d.dot(&u).abs() - 0.5 * body.x * scale.x).max(0.) / s);
                    out.push((d.dot(&left(u)).abs() - 0.5 * body.y * scale.y).max(0.) / s);
                }
            }
            if let Some(q) = prior {
                out.extend([(x[0] - q.p.x) / 2.6, (x[1] - q.p.y) / 2.6, (vel.x - q.v.x) / 4., (vel.y - q.v.y) / 4.]);
            }
            if size.is_none() {
                out.extend([0.09, 0.07, 0.08].iter().enumerate().map(|(k, s)| (rows.len() as f64).sqrt() * (scale[k] - 1.) / s));
            }
            out.extend([vel.x, vel.y].map(|v| (v.abs() - 32.).max(0.) * 1.3));
            Vector::from_vec(out)
        };
        let mut x = vec![start.p.x, start.p.y];
        x.extend(if still { vec![heading(start.v)] } else { vec![start.v.x, start.v.y] });
        let (mut lo, mut hi) = (vec![f64::NEG_INFINITY; x.len()], vec![f64::INFINITY; x.len()]);
        if size.is_none() {
            x.extend([1.; 3]);
            lo.extend([0.76, 0.80, 0.76]);
            hi.extend([1.30, 1.20, 1.27]);
        }
        match least_squares(residual, Vector::from_vec(x), &Vector::from_vec(lo), &Vector::from_vec(hi)) {
            None => (start, V3::repeat(1.), f64::INFINITY),
            Some(x) => {
                let mut e = vec![];
                raw(&x, &mut e);
                e.iter_mut().for_each(|v| *v = v.abs());
                let (v, _, scale) = silhouette(&x);
                (Motion { p: V2::new(x[0], x[1]), v }, scale, median(&e))
            }
        }
    }
}

/// Track of a candidate that the classifier supports, or None if it never proves to move.
pub fn refine(a: &Actor, cams: &[&Camera; 6]) -> Option<Path> {
    let (confirm, cls) = a.confirm?;
    let begin = motion::category(&a.scores, cls)?.max(confirm);
    let rows = &a.rows;
    let mut b = Body { rows, cls: robust_class(rows.iter().filter(|r| r.release <= begin)), cams };
    let limit = if b.cls == Class::Person { 9. } else { 39. };
    let one = Some(V3::repeat(1.));
    let mut epochs = vec![(begin, b.cls)];
    let mut geometry: Option<f64> = None;
    let mut fits: Option<Motion> = None;
    let (mut anchor, mut seen, mut tried) = (0., -999., -1e9);
    let (mut last, mut good, mut positive) = (None, None, 0);
    let mut plane = &rows[0];
    let (mut xy, mut vel, mut z, mut yaw) = (V2::zeros(), V2::zeros(), 0., 0.);
    let mut out = Track::default();
    let mut scan = vec![];
    let end = ((rows[rows.len() - 1].release + 0.84) * 36.).floor() as i64;
    for j in (begin * 36.).ceil() as i64..=end {
        let t = j as f64 / 36.;
        let k = rows.partition_point(|r| r.release <= t).max(1) - 1;
        let mut ii: Vec<usize> = vec![];
        if k >= 2 && last.is_none_or(|l| k > l) && t - tried >= 0.08 && (fits.is_none() || t - anchor >= 0.095) {
            ii = (0..=k).filter(|i| rows[*i].rt >= t - 0.92).collect();
            ii = spread(ii.len(), 16).into_iter().map(|i| ii[i]).collect();
        }
        let span = |i: &[usize]| range_of(i.iter().map(|i| rows[*i].rt));
        if ii.len() >= 3 && span(&ii) >= 0.075 {
            if b.cls == Class::Car {
                let recent: Vec<&Obs> = rows[k.saturating_sub(12)..=k].iter().filter(|r| t - r.release < 0.55).collect();
                let bus = recent.iter().filter(|r| r.cls == Class::Bus && r.score > 0.82).count();
                if bus >= 3 && bus as f64 >= 0.42 * recent.len() as f64 {
                    b.cls = Class::Bus;
                    epochs.push((t, b.cls));
                }
            }
            tried = t;
            let seed = fits.map(|m| Motion { p: m.at(t - anchor), v: m.v });
            let (mut cur, _, mut err) = b.fit(&ii, t, seed, seed, one, false);
            if seed.is_some() && err > 1.2 {
                let alt = b.fit(&ii, t, None, seed, one, false);
                if alt.2 < err {
                    (cur, _, err) = alt;
                }
            }
            let o = &rows[k];
            if let Some(seed) = seed {
                let mut d = cur.p - seed.p;
                let mut ok = d.dot(&o.dir).abs() < 2.5 + 0.115 * o.range + 12. * (t - anchor) && d.dot(&left(o.dir)).abs() < 1.5 + 0.021 * o.range + 4. * (t - anchor) && err < 3.1;
                if !ok && t - seen > 0.36 && ii.len() >= 4 {
                    let (trial, _, e) = b.fit(&ii, t, None, None, one, false);
                    if e < 1.45 && (trial.p - seed.p).norm() < 2.5 + 0.22 * o.range + 8. * (t - seen) {
                        (cur, d, ok) = (trial, trial.p - seed.p, true);
                    }
                }
                if !ok && t - seen > 0.22 {
                    // A clipped outgoing silhouette can bias the range by tens of metres. The incoming
                    // camera gives a fresh target; the display still follows its bounded controller.
                    let jj: Vec<usize> = ii.iter().copied().filter(|l| rows[*l].cam == o.cam && rows[*l].id == o.id).collect();
                    if jj.len() >= 3 && span(&jj) > 0.09 {
                        let (trial, _, e) = b.fit(&jj, t, None, None, one, false);
                        if e < 2.1 && (trial.p - seed.p).norm() < 12. + 0.52 * o.range && trial.v.norm() < 40. {
                            (cur, d, ok) = (trial, trial.p - seed.p, true);
                        }
                    }
                }
                if ok {
                    fits = Some(Motion { p: seed.p + d * 0.83, v: cap(seed.v + cap(cur.v - seed.v, 6. + 12. * (t - anchor)) * 0.65, limit) });
                    (anchor, seen, plane) = (t, t, o);
                }
            } else {
                // Moving or parked is decided on what was seen so far, never in hindsight.
                let (_, _, stat) = b.fit(&ii, t, Some(cur), None, one, true);
                let (speed, vote) = (cur.v.norm(), a.votes[k]);
                let pixels = a.flow_release.is_some_and(|f| f <= t);
                if stat > (err * 1.53).max(0.82) && err < 1.65 && 3.1 < speed && speed < 32.5 && span(&ii) >= 0.18 {
                    if good != Some(k) {
                        positive += 1;
                        good = Some(k);
                    }
                } else {
                    positive = 0;
                }
                if vote.state == State::Parked && !pixels {
                    continue;
                }
                let likely = o.context != Context::Roadside && err < 1.8 && stat > (err * 1.32).max(0.55) && 2.4 < speed && speed < 35. && span(&ii) >= 0.14;
                let large = matches!(b.cls, Class::Bus | Class::Truck) || o.score > 0.94 && stat > (err * 1.32).max(0.62) && span(&ii) >= 0.17;
                if vote.state == State::Moving || o.context == Context::LaneAhead || likely || positive >= 2 || geometry.is_none() && err < 2.85 && large {
                    geometry = Some(t);
                }
                if !pixels && geometry.is_none() || err > 2.8 {
                    continue;
                }
                cur.v = cap(cur.v, limit);
                (xy, vel, z, yaw) = (cur.p, cur.v, ground(o, cur.p), heading(cur.v));
                fits = Some(cur);
                (anchor, seen, plane) = (t, t, o);
            }
            last = Some(k);
            let m = fits.unwrap();
            scan.push(Scan { t, p: { let p = m.at(t - anchor); V3::new(p.x, p.y, ground(plane, p)) }, v: m.v });
        }
        if fits.is_none() {
            continue;
        }
        let vote = a.votes[k];
        if vote.state == State::Parked && vote.confidence >= 0.84 && vote.agree > 0 && (t - seen > 0.28 || a.votes[k.saturating_sub(6)..=k].iter().filter(|v| v.state == State::Parked).count() >= 5) {
            break;
        }
        if t - seen > 1.25 {
            if t - rows[k].release > 0.35 {
                break;
            }
            // A new local component is a measurement, not a licence to wait: reset only on a coherent fit.
            let jj: Vec<usize> = (0..=k).filter(|i| rows[*i].rt >= t - 0.85 && rows[*i].cam == rows[k].cam && rows[*i].id == rows[k].id).collect();
            if jj.len() >= 3 {
                let (trial, _, e) = b.fit(&jj[jj.len().saturating_sub(10)..], t, None, None, one, false);
                if e < 2.4 {
                    fits = Some(Motion { p: trial.p, v: cap(trial.v, limit) });
                    (anchor, seen, plane) = (t, t, &rows[k]);
                }
            }
            if t - seen > 1.55 {
                break;
            }
        }
        let m = fits.unwrap();
        let cmd = cap(m.v + (m.at(t - anchor) - xy) * 6.5, limit);
        vel += cap(cmd - vel, 2.8);
        xy += vel * TICK;
        z += (ground(plane, xy) - z).clamp(-0.13, 0.13);
        yaw += wrap(heading(m.v) - yaw).clamp(-0.095, 0.095);
        out.push(t + TICK, V3::new(xy.x, xy.y, z), yaw, (t - rows[k].release > TICK || t - seen > 0.32) as u8);
    }
    (!out.t.is_empty()).then_some(Path { track: out, scan, epochs, geometry_release: geometry })
}

/// Position at which a body of known size and heading fills the observed box best.
fn localize(o: &Obs, yaw: f64, cls: Class, guess: V2, cam: &Camera) -> V2 {
    let b = o.bb;
    let wh = [0, 1].map(|k| (b[k + 2] - b[k]).max(4.));
    let (u, n) = (o.dir, left(o.dir));
    let steps = [(o.range * 0.06).max(1.), 0.32];
    let residual = |q: V2| {
        let v = body_box(o, q, yaw, cls, cam);
        let mid = |k: usize| (v[k] + v[k + 2] - b[k] - b[k + 2]) * 0.5 / (wh[k] * 0.09).max(2.);
        let size = |k: usize, s: f64| ((v[k + 2] - v[k]).max(3.) / wh[k]).ln() / s;
        [mid(0), mid(1), size(0, 0.30), size(1, 0.17), u.dot(&(q - o.xy)) / (2.8 + 0.14 * o.range)]
    };
    let mut x = guess;
    for _ in 0..3 {
        let v = residual(x);
        let j = [(u, steps[0]), (n, steps[1])].map(|(d, s)| {
            let r = residual(x + d * s);
            std::array::from_fn::<f64, 5, _>(|i| (r[i] - v[i]) / s)
        });
        let sum = |a: &[f64; 5], b: &[f64; 5]| (0..5).map(|i| a[i] * b[i] / (v[i].abs() / 2.).max(1.)).sum::<f64>();
        let (a, c, d) = (sum(&j[0], &j[0]) + 0.009, sum(&j[0], &j[1]), sum(&j[1], &j[1]) + 0.009);
        let (e, f) = (-sum(&j[0], &v), -sum(&j[1], &v));
        let det = a * d - c * c;
        x += u * ((d * e - c * f) / det).clamp(-steps[0] * 2., steps[0] * 2.) + n * ((a * f - c * e) / det).clamp(-2., 2.);
    }
    x
}

/// Steer the track to the newest silhouette: a long, range-biased fit must not steer through the
/// clear side view of an incoming camera. Speed and turn stay bounded.
pub fn steer(mut path: Path, rows: &[Obs], cams: &[&Camera; 6]) -> Path {
    #[derive(Clone, Copy)]
    struct Sight<'a> {
        t: f64,
        p: V2,
        v: V2,
        fit: f64,
        yaw: f64,
        r: &'a Obs,
    }
    let release: Vec<f64> = rows.iter().map(|r| r.release).collect();
    let mut hist: Vec<((usize, u16), Sight)> = vec![];
    let (mut j, mut si) = (0, 0);
    let mut state: Option<(V2, V2, f64)> = None;
    let mut lock = None;
    let mut anchor = (-1e4, V2::zeros(), V2::zeros(), 0.);
    let mut before: Option<V2> = None;
    let mut cls = None;
    let mut scan = vec![];
    for i in 0..path.track.t.len() {
        let td = path.track.t[i];
        let t = td - TICK;
        let raw = V2::new(path.track.x[i], path.track.y[i]);
        let psi = path.track.yaw[i];
        // The first pose has no predecessor: take the velocity that was fitted.
        let rv = before.map_or(path.scan.first().map_or(V2::zeros(), |s| s.v), |b| cap((raw - b) / TICK, 39.));
        before = Some(raw);
        let c = path.class_at(t + EPS).unwrap_or(path.epochs[0].1);
        if cls != Some(c) {
            hist.clear();
            cls = Some(c);
        }
        while j < rows.len() && release[j] <= t + EPS {
            let r = &rows[j];
            j += 1;
            if t - r.rt > 0.45 {
                continue;
            }
            let (key, cam) = ((r.cam, r.id), cams[r.cam]);
            let at = hist.iter().position(|h| h.0 == key);
            let prev = at.map(|i| hist[i].1);
            let mut best = (-1., V2::zeros(), 0.);
            for a in [Some(psi), Some(r.ego_yaw), prev.filter(|p| r.rt > p.t + 0.012).map(|p| p.yaw)].into_iter().flatten() {
                let p = localize(r, a, c, r.xy, cam);
                let q = iou(r.bb, body_box(r, p, a, c, cam));
                if q > best.0 {
                    best = (q, p, a);
                }
            }
            let (fit, mut p, yaw) = best;
            let mut v = if state.is_some() { rv } else { V2::zeros() };
            if let Some(h) = prev {
                let span = (r.rt - h.t).max(0.02);
                if span < 0.55 {
                    // Resist noise along the sightline, follow the bearing promptly.
                    let pred = h.p + h.v * span;
                    let d = p - pred;
                    let along = r.dir * d.dot(&r.dir);
                    let across = d - along;
                    v = cap(h.v + cap((across * 0.32 + along * 0.10) / span.max(0.09), 4.2), 35.);
                    p = pred + across * 0.76 + along * (0.30 + span).clamp(0.33, 0.8);
                }
            }
            let s = Sight { t: r.rt, p, v, fit, yaw, r };
            match at {
                Some(i) => hist[i].1 = s,
                None => hist.push((key, s)),
            }
        }
        let mut best: Option<(f64, (usize, u16), V2, &Sight)> = None;
        for (key, h) in &hist {
            let age = t - h.t;
            if age > 0.26 || h.fit < 0.29 {
                continue;
            }
            let edge = h.r.bb[0].min(724. - h.r.bb[2]);
            let score = h.fit * (-age * 5.).exp() * if edge < 2. { 0.6 } else { 1. } * (h.r.area / 230.).sqrt().min(1.);
            if best.is_none_or(|b| score > b.0) {
                best = Some((score, *key, h.p + h.v * age, h));
            }
        }
        // The controller starts from the pose at `t`, one tick before the one it shows.
        let (mut target, mut feed, mut ang) = (raw - rv * TICK, rv, psi);
        if let Some((strength, key, pos, h)) = best {
            let quality = iou(body_box(h.r, raw - rv * (td - h.r.rt), psi, c, cams[h.r.cam]), h.r.bb);
            if strength > 0.18 && (quality < 0.57 || lock == Some(key) && quality < 0.71) {
                lock = Some(key);
                (target, feed, ang) = (pos, h.v, h.yaw);
                anchor = (t, pos, h.v, h.yaw);
            } else {
                lock = None;
            }
        } else if lock.is_some() && t - anchor.0 < 0.52 {
            (target, feed, ang) = (anchor.1 + anchor.2 * (t - anchor.0), anchor.2, anchor.3);
        } else {
            lock = None;
        }
        let (mut xy, mut vel, mut yaw) = state.unwrap_or((target, feed, ang));
        vel += cap(cap(feed + (target - xy) * 12., 39.) - vel, 5.5);
        let from = xy;
        xy += vel * TICK;
        // A box gives the axis but not front or back: turn towards the direction of travel.
        if lock.is_some() && feed.norm() > 2. && feed.dot(&V2::new(ang.cos(), ang.sin())) < 0. {
            ang += std::f64::consts::PI;
        }
        yaw += wrap(ang - yaw).clamp(-0.13, 0.13);
        state = Some((xy, vel, yaw));
        (path.track.x[i], path.track.y[i], path.track.yaw[i]) = (xy.x, xy.y, yaw);
        while si < path.scan.len() && path.scan[si].t <= t + EPS {
            scan.push(Scan { t, p: V3::new(from.x, from.y, path.track.z[i]), v: vel });
            si += 1;
        }
    }
    Path { scan, ..path }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::associate::tests::cam;

    /// Exact silhouette of a car as a camera `turn` radians left of the direction of travel sees it.
    pub fn sight(t: f64, cam: usize, at: V2, yaw: f64, turn: f64) -> Obs {
        // Camera axes: x right, y down, z ahead.
        let r = rot_z(turn) * M3::new(0., 0., 1., -1., 0., 0., 0., -1., 0.);
        let mut o = Obs { cam, r, ..observe::tests::view(t, at, 1) };
        o.bb = body_box(&o, at, yaw, Class::Car, &associate::tests::cam());
        o
    }

    /// Silhouettes of a car that crosses in front of a driving camera.
    #[test]
    fn recovers_position_and_velocity() {
        let c = cam();
        let cams = [&c; 6];
        // Camera axes: x right, y down, z ahead.
        let r = M3::new(0., 0., 1., -1., 0., 0., 0., -1., 0.);
        let truth = Motion { p: V2::new(30., 6.), v: V2::new(9., -5.) };
        let mut rows: Vec<Obs> = (0..12).map(|i| Obs { r, plane: V3::zeros(), ..observe::tests::view(i as f64 * 0.08, truth.at(i as f64 * 0.08), 1) }).collect();
        for o in &mut rows {
            o.bb = Body { rows: &[], cls: Class::Car, cams: &cams }.edges(o, truth.at(o.rt), truth.v, heading(truth.v), V3::repeat(1.));
        }
        let b = Body { rows: &rows, cls: Class::Car, cams: &cams };
        let all: Vec<usize> = (0..12).collect();
        let (m, s, e) = b.fit(&all, 0., None, None, None, false);
        assert!((m.p - truth.p).norm() < 0.3 && (m.v - truth.v).norm() < 0.3 && e < 0.05 && (s - V3::repeat(1.)).norm() < 0.05, "{:?} {:?} {s:?} {e}", m.p, m.v);
        let still = b.fit(&all, 0., Some(m), None, Some(s), true).2;
        assert!(still > 1., "{still}");
        let o = &rows[5];
        let p = localize(o, heading(truth.v), Class::Car, o.xy + V2::new(2., -1.), &c);
        assert!((p - truth.at(o.rt)).norm() < 0.5);
    }

    /// A car at 10 m/s turns left in front of the camera; halfway the next camera takes over.
    #[test]
    fn shown_path_follows_a_turning_car() {
        let c = cam();
        let cams = [&c; 6];
        let yaw = |t: f64| 0.1 * t - 0.9;
        let vel = |t: f64| V2::new(yaw(t).cos(), yaw(t).sin()) * 10.;
        let at = |t: f64| V2::new(30., 8.) + left(vel(0.) - vel(t)) / 0.1;
        let rows: Vec<Obs> = (0..28).map(|i| (i as f64 * 0.08, i / 14)).map(|(t, k)| sight(t, k, at(t), yaw(t), k as f64 * -0.3)).collect();
        let seen = rows[27].release;
        let mut scores = vec![0.01; 16];
        scores[0] = 0.8;
        let votes = vec![Vote { state: State::Unknown, confidence: 0.5, agree: 0 }; 28];
        let a = Actor { id: 1, rows, confirm: Some((0.2, Class::Car)), votes, scores: vec![(0.2, scores)], flow_release: None, path: None };
        let check = |p: &Path, from: f64, to: f64| {
            for t in p.track.t.iter().copied().filter(|t| (from..=to).contains(t)) {
                let (x, h) = p.track.pose(t);
                let (d, turn) = ((x.xy() - at(t)).norm(), wrap(h - yaw(t)).to_degrees());
                assert!(d < 0.35 && turn.abs() < 6., "shown at {t:.2}: {d:.2} m, {turn:.1} degrees off");
            }
            for s in p.scan.iter().filter(|s| (from..=to).contains(&s.t)) {
                let (d, v) = ((s.p.xy() - at(s.t)).norm(), (s.v - vel(s.t)).norm());
                assert!(d < 0.35 && v < 1., "pose at {:.2}: {d:.2} m, {v:.2} m/s off", s.t);
            }
        };
        let p = refine(&a, &cams).unwrap();
        assert!(p.track.t[0] < 0.7 && (p.track.t[p.track.t.len() - 1] - seen - 0.84).abs() < 0.04);
        check(&p, 0., seen);
        let q = steer(p.clone(), &a.rows, &cams);
        check(&q, 0., seen);
        // Nothing to correct: the same path, not one that runs ahead.
        assert!((q.track.pose(1.5).0 - p.track.pose(1.5).0).norm() < 0.05);
        // A fit that is too far away and back to front: the silhouettes win, also just after the last one.
        let mut bad = p;
        bad.track.x.iter_mut().for_each(|x| *x += 12.);
        bad.track.yaw.iter_mut().for_each(|y| *y += std::f64::consts::PI);
        check(&steer(bad, &a.rows, &cams), 1.4, seen + 0.45);
    }
}
