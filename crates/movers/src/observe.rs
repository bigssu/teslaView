//! Detections in readout order, and whether their footprints moved on the road.
use crate::{Class, Context, Obs, State, Vote, GRID, *};
use ds_core::{drive::{Frames, Instance}, npz::read_npy};
use nalgebra::DMatrix;
use std::collections::{BTreeMap, HashMap};

/// Detections of one exposure.
pub struct Event {
    pub release: f64,
    pub cam: usize,
    pub obs: Vec<Obs>,
}

/// All detections with an instance mask, in the order their shutters closed.
pub fn packets(ws: &Space, cams: &[&Camera; 6]) -> Result<Vec<Event>> {
    let tr = Trajectory::load(&ws.at("poses/ego_causal.npz"))?;
    let lag = read_npy(&ws.at("work/road/causal-lag.npy"))?.f64()?;
    let ready: Vec<f64> = tr.t.iter().zip(&lag).map(|(t, l)| t + l).collect();
    let mut todo = vec![];
    for c in 0..6 {
        let table = Frames::load(ws, CAMS[c])?;
        todo.extend(masked(ws, c)?.into_iter().filter_map(|n| table.by_n(n).ok().map(|f| (c, n, f.t))));
    }
    let mut events: Vec<Event> = todo.par_iter().map(|&(c, n, t)| exposure(ws, cams[c], c, n, t, &tr, &ready)).collect::<Result<Vec<_>>>()?.into_iter().flatten().collect();
    events.sort_by(|a, b| a.release.total_cmp(&b.release).then(CAMS[a.cam].cmp(CAMS[b.cam])).then(a.obs[0].n.cmp(&b.obs[0].n)));
    Ok(events)
}

/// Frames of a camera that have an instance mask, in order.
pub fn masked(ws: &Space, cam: usize) -> Result<Vec<usize>> {
    let dir = ws.at(format!("masks/dyn/{}", CAMS[cam]));
    let mut v = vec![];
    for e in std::fs::read_dir(&dir).with_context(|| format!("list {}", dir.display()))? {
        let p = e?.path();
        if p.extension().is_some_and(|e| e == "json") {
            v.extend(p.file_stem().and_then(|s| s.to_str()?.parse::<usize>().ok()).filter(|_| p.with_extension("png").is_file()));
        }
    }
    v.sort();
    Ok(v)
}

fn exposure(ws: &Space, cam: &Camera, c: usize, n: usize, t: f64, tr: &Trajectory, ready: &[f64]) -> Result<Option<Event>> {
    let tm = t + cam.time_offset_s;
    let now = t.max(tm + cam.rs_readout_s.abs() / 2.);
    let entities: Vec<Instance> = read_json(&ws.at(format!("masks/dyn/{}/{n:06}.json", CAMS[c])))?;
    let entities: Vec<_> = entities.into_iter().filter_map(|e| Some((Class::parse(&e.class)?, e))).filter(|(_, e)| e.area >= 30 && e.bbox[2] - e.bbox[0] >= 4 && e.bbox[3] - e.bbox[1] >= 5).collect();
    // Two consecutive poses released before the shutter closed, carried forward to it.
    let mut k = tr.t.partition_point(|v| *v <= now).saturating_sub(1);
    while k > 0 && ready[k - 1].max(ready[k]) > now {
        k -= 1;
    }
    if entities.is_empty() || k == 0 {
        return Ok(None);
    }
    let (a, b) = (&tr.poses[k - 1], &tr.poses[k]);
    let step = tr.t[k] - tr.t[k - 1];
    let vel = (b.p - a.p) / step;
    let omega = log(&(b.r * a.r.transpose())) / step;
    let ahead = tm - tr.t[k];
    let e = Pose::new(exp(omega * ahead) * b.r, b.p + vel * ahead);
    let view = e * cam.ego_cam;
    let (ne, h) = tr.ground_plane(tr.t[k]);
    let nw = e.r * ne;
    let slope = -nw.xy() / nw.z;
    let plane = V3::new(slope.x, slope.y, e.p.z - slope.dot(&e.p.xy()) - h / nw.z);

    let mask = ids(ws, c, n)?;
    let road = road(ws, c, n)?;
    let pic = cv::resize_area(&photo(ws, c, n)?, GRID.0, GRID.1);
    let mut obs = vec![];
    for (cls, ent) in entities {
        let [l, t0, r, bt] = ent.bbox;
        let px: Vec<(usize, usize)> = (t0..bt.min(GRID.1)).flat_map(|y| (l..r.min(GRID.0)).map(move |x| (x, y))).filter(|&(x, y)| mask.at(x, y) == ent.id).collect();
        if px.len() < 25 || r - l > 600 || bt - t0 > 360 {
            continue;
        }
        let ys: Vec<f64> = px.iter().map(|p| p.1 as f64 + 0.5).collect();
        let low = percentile(&ys, 95.);
        let xs: Vec<f64> = px.iter().map(|p| p.0 as f64 + 0.5).filter({
            let mut y = ys.iter();
            move |_| *y.next().unwrap() >= low
        }).collect();
        let foot = [median(&xs), percentile(&ys, 98.8)];
        let mid = (l + r) as f64 / 2.;
        // A detection outside the lens circle has no direction.
        let ray = |x: f64, y: f64| cam.unproject(V2::new(x, y).component_mul(&native(cam))).map(|v| view.r * v);
        let (Some(low), Some(top), Some(ctr)) = (ray(foot[0], foot[1]), ray(mid, t0 as f64 + 0.5), ray(mid, (bt + t0) as f64 / 2.)) else { continue };
        let dir = ctr.xy() / ctr.xy().norm().max(1e-9);
        // Distance from the ground contact when near, from the apparent height when far.
        let rg = -(nw.dot(&(view.p - e.p)) + h) / nw.dot(&low).min(-0.001) * low.xy().norm();
        let elev = |v: V3| v.z / v.xy().norm().max(0.03);
        let rh = (cls.size()[2] / (elev(top) - elev(low)).max(0.008)).clamp(2., 140.);
        let w = if !(2. < rg && rg < 145.) { 0. } else if rg < 38. { 0.68 } else { 0.34 };
        let range = w * rg + (1. - w) * rh + 0.75;
        if !(2.3..=120.).contains(&range) {
            continue;
        }
        let xy = view.p.xy() + dir * range;
        let ego_yaw = e.r[(1, 0)].atan2(e.r[(0, 0)]);
        let ground = |d: V2| {
            let f = V2::new(ego_yaw.cos(), ego_yaw.sin());
            let (x, y) = (foot[0] as usize, foot[1] as usize);
            let on = road.as_ref().map(|m| {
                let v: Vec<u8> = ((y + 1).min(468)..(y + 9).min(469)).flat_map(|y| m.row(y)[x.saturating_sub(4)..(x + 5).min(724)].iter().copied()).collect();
                v.iter().filter(|v| **v > 0).count() as f64 / v.len() as f64
            });
            if f.dot(&d) > 2. && f.perp(&d).abs() < 2.8 && on.is_none_or(|v| v > 0.35) {
                Context::LaneAhead
            } else if on.is_some_and(|v| v < 0.25) {
                Context::Roadside
            } else {
                Context::Unresolved
            }
        };
        obs.push(Obs {
            cam: c,
            n,
            id: ent.id,
            cls,
            score: ent.score,
            area: ent.area as f64,
            t,
            rt: cam.row_time(t, foot[1] * native(cam).y),
            release: now,
            bb: [l, t0, r, bt].map(|v| v as f64 + 0.5),
            foot,
            xy,
            dir,
            range,
            color: median_of(px.iter().step_by((ent.area / 100).max(1)).map(|&(x, y)| lab(pic.px(x, y)))),
            plane,
            r: view.r,
            o: view.p,
            vel: vel + omega.cross(&(view.p - e.p)),
            omega,
            ego_yaw,
            context: ground(xy - view.p.xy()),
        });
    }
    Ok((!obs.is_empty()).then_some(Event { release: now, cam: c, obs }))
}

/// cv2's 8-bit CIE Lab of an sRGB pixel.
fn lab(p: &[u8]) -> [f64; 3] {
    let c: [f64; 3] = std::array::from_fn(|i| {
        let v = p[i] as f64 / 255.;
        if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
    });
    let f = |a: f64, b: f64, d: f64, white: f64| {
        let t = (a * c[0] + b * c[1] + d * c[2]) / white;
        if t > 0.008856 { t.cbrt() } else { 7.787 * t + 16. / 116. }
    };
    let (x, y, z) = (f(0.412453, 0.357580, 0.180423, 0.950456), f(0.212671, 0.715160, 0.072169, 1.), f(0.019334, 0.119193, 0.950227, 1.088754));
    [(116. * y - 16.) * 2.55, 500. * (x - y) + 128., 200. * (y - z) + 128.].map(|v| v.round().clamp(0., 255.))
}

/// Displacement of the footprint over at least a second: moving, parked or unknown.
struct Measure {
    state: State,
    confidence: f64,
    velocity: V2,
}

/// Distance along a sightline is weak: errors are weighted per direction, and the result has to be
/// metres on the road, not flow relative to the car.
fn measure(rows: &[&Obs]) -> Option<Measure> {
    if rows.len() < 4 || rows[rows.len() - 1].rt - rows[0].rt < 1. {
        return None;
    }
    let r: Vec<&Obs> = spread(rows.len(), 16).into_iter().map(|i| rows[i]).collect();
    let n = r.len() as f64;
    let t0 = r.iter().map(|o| o.rt).sum::<f64>() / n;
    let p0 = r.iter().map(|o| o.xy).sum::<V2>() / n;
    let axes = |i: usize| {
        let o = r[i / 2];
        if i.is_multiple_of(2) { o.dir / (o.range * 0.17).max(1.2) } else { left(o.dir) / (o.range * 0.025).max(0.5) }
    };
    let target = DMatrix::from_fn(2 * r.len(), 1, |i, _| axes(i).dot(&(r[i / 2].xy - p0)));
    let solve = |cols: usize| {
        let x = DMatrix::from_fn(2 * r.len(), cols, |i, j| axes(i)[j % 2] * if j < 2 { 1. } else { r[i / 2].rt - t0 });
        let mut w = vec![1.; target.len()];
        let (mut b, mut e) = (DMatrix::zeros(cols, 1), DMatrix::zeros(0, 1));
        for _ in 0..3 {
            let scale = |m: &DMatrix<f64>| DMatrix::from_fn(m.nrows(), m.ncols(), |i, j| m[(i, j)] * w[i]);
            b = solve::lstsq(scale(&x), &scale(&target));
            e = &x * &b - &target;
            w = e.iter().map(|v| 1. / (v.abs() / 1.3).max(1.).sqrt()).collect();
        }
        (b, median(&e.as_slice().chunks(2).map(|v| v[0].hypot(v[1])).collect::<Vec<_>>()))
    };
    let (_, es) = solve(2);
    let (b, em) = solve(4);
    let vel = V2::new(b[2], b[3]);
    let speed = vel.norm();
    let (a, z) = (r[0], r[r.len() - 1]);
    let disp = speed * range_of(r.iter().map(|o| o.rt));
    let advance = z.o.xy() - a.o.xy();
    let rel = (z.xy - z.o.xy()) - (a.xy - a.o.xy());
    let matched = advance.norm() > 4. && rel.norm() < 0.30 * advance.norm() && (vel.dot(&advance.normalize()) - speed).abs() < 2.2;
    let moving = disp > 2.2 && 1.6 < speed && speed < 37. && es > (em * 1.9).max(0.95) && em < 2.7 || matched && disp > 3. && es > (1.45 * em).max(0.65);
    let parked = speed < 1.25 && disp < 1.85 && es < 1.1;
    let (state, c) = if moving {
        (State::Moving, (0.52 + 0.12 * (es - em) + 0.05 * speed.min(4.)).clamp(0.53, 0.97))
    } else if parked {
        (State::Parked, (0.94 - 0.16 * es - 0.105 * speed).clamp(0.52, 0.96))
    } else {
        (State::Unknown, 0.5)
    };
    Some(Measure { state, confidence: (c * 1e3).round() / 1e3, velocity: vel.map(|v| (v * 100.).round() / 100.) })
}

/// One decision per observation; cameras that disagree cancel each other.
pub fn classify(rows: &[Obs]) -> Vec<Vote> {
    let mut hist: HashMap<(usize, u16), Vec<&Obs>> = HashMap::new();
    let mut votes: BTreeMap<(usize, u16), (f64, Option<Measure>)> = BTreeMap::new();
    rows.iter()
        .map(|r| {
            let (k, t) = ((r.cam, r.id), r.release);
            let h = hist.entry(k).or_default();
            h.retain(|a| r.rt - a.rt <= 2.3);
            h.push(r);
            if votes.get(&k).is_none_or(|v| t - v.0 > 0.18) {
                votes.insert(k, (t, measure(h)));
            }
            let (mut state, mut confidence, vel) = votes[&k].1.as_ref().map_or((State::Unknown, 0.5, V2::zeros()), |m| (m.state, m.confidence, m.velocity));
            let other: Vec<&Measure> = votes.iter().filter(|(q, v)| q.0 != r.cam && t - v.0 < 0.38).filter_map(|(_, v)| v.1.as_ref()).filter(|m| m.state != State::Unknown).collect();
            let agree = other.iter().filter(|m| m.state == state && (m.velocity - vel).norm() < 4.).count();
            if agree > 0 {
                confidence = (confidence + 0.08).min(0.99);
            }
            if state != State::Unknown && other.iter().any(|m| m.state != state) {
                (state, confidence) = (State::Unknown, 0.5);
            }
            Vote { state, confidence, agree }
        })
        .collect()
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// A camera driving along x at 10 m/s sees an object at `at(t)`.
    pub fn view(t: f64, at: V2, id: u16) -> Obs {
        let o = V3::new(10. * t, 0., 1.4);
        let d = at - o.xy();
        Obs {
            cam: 0, n: (t * 36.) as usize, id, cls: Class::Car, score: 0.98, area: 900., t, rt: t, release: t, bb: [0.; 4], foot: [0.; 2],
            xy: at, dir: d.normalize(), range: d.norm(), color: [100.; 3], plane: V3::zeros(), r: M3::identity(), o, vel: V3::zeros(),
            omega: V3::zeros(), ego_yaw: 0., context: Context::Unresolved,
        }
    }

    #[test]
    fn parked_and_moving_footprints() {
        let run = |f: &dyn Fn(f64) -> V2| classify(&(0..12).map(|i| view(i as f64 * 0.175, f(i as f64 * 0.175), 1)).collect::<Vec<_>>());
        let parked = run(&|_| V2::new(40., 4.));
        assert_eq!(parked[3].state, State::Unknown); // less than a second
        assert_eq!(parked[11].state, State::Parked);
        assert_eq!(run(&|t| V2::new(25. + 11. * t, 3.))[11].state, State::Moving);
    }

    #[test]
    fn lab_matches_opencv() {
        // cv2.cvtColor(np.uint8([[[r, g, b]]]), cv2.COLOR_RGB2LAB)
        for (p, q) in [([255, 255, 255], [255., 128., 128.]), ([200, 30, 40], [110., 191., 168.]), ([12, 80, 160], [89., 140., 79.])] {
            let v = lab(&p);
            assert!(v.iter().zip(q).all(|(a, b)| (a - b).abs() <= 1.), "{v:?} {q:?}");
        }
    }
}
