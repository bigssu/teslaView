//! Join detections over time and across cameras, using only what was released before each decision.
//!
//! A mask id follows pixels within one camera; two ids visible in one exposure are never the same object.
use crate::{observe::Event, solve::assignment, *};
use std::collections::{BTreeMap, HashMap, HashSet};

/// An actor and, per camera, the rows of its current mask id.
struct Hypothesis {
    actor: Actor,
    local: BTreeMap<usize, Vec<usize>>,
}

pub fn associate(events: &[Event], cams: &[&Camera; 6]) -> Vec<Actor> {
    let mut all: Vec<Hypothesis> = vec![];
    let mut active: Vec<usize> = vec![];
    let mut binding: HashMap<(usize, u16), usize> = HashMap::new();
    let mut pending: HashMap<(usize, u16), Vec<Obs>> = HashMap::new();
    for e in events {
        let (now, c) = (e.release, e.cam);
        active.retain(|&h| now - all[h].actor.rows.last().unwrap().release < 1.40);
        let visible: HashSet<u16> = e.obs.iter().map(|o| o.id).collect();
        let mut used = HashSet::new();
        let mut fresh = vec![];
        for o in &e.obs {
            let k = (c, o.id);
            if let Some(&i) = binding.get(&k).filter(|i| active.contains(i) && !used.contains(*i)) {
                let h = &mut all[i];
                let last = &h.actor.rows[*h.local[&c].last().unwrap()];
                if now - last.release < 0.8 && last.id == o.id {
                    h.local.get_mut(&c).unwrap().push(h.actor.rows.len());
                    h.actor.rows.push(o.clone());
                    used.insert(i);
                    continue;
                }
            }
            let rows = pending.entry(k).or_default();
            rows.retain(|r| now - r.release < 0.68);
            rows.push(o.clone());
            if rows.len() >= 2 && (now - rows[0].release >= 0.045 || o.area > 1000.) {
                // Buffered detections become available only now: a late handover never rewrites the past.
                fresh.push(pending.remove(&k).unwrap());
            }
        }
        let avail: Vec<usize> = active.iter().copied().filter(|h| !used.contains(h)).collect();
        let score: Vec<Vec<f64>> = avail.iter().map(|&h| fresh.iter().map(|r| cost(&all[h], r, &visible, cams)).collect()).collect();
        let mut owner = vec![None; fresh.len()];
        for (i, j) in assignment(avail.len(), fresh.len(), &|i, j| score[i][j]) {
            if score[i][j] < 1.27 {
                owner[j] = Some(avail[i]);
            }
        }
        for (rows, owner) in fresh.into_iter().zip(owner) {
            let i = owner.unwrap_or_else(|| {
                let id = all.len() as u32 + 1;
                all.push(Hypothesis { actor: Actor { id, rows: vec![], confirm: None, votes: vec![], scores: vec![], flow_release: None, path: None }, local: BTreeMap::new() });
                active.push(all.len() - 1);
                all.len() - 1
            });
            binding.insert((c, rows[0].id), i);
            let h = &mut all[i];
            let n = h.actor.rows.len();
            h.local.insert(c, (n..n + rows.len()).collect());
            h.actor.rows.extend(rows.into_iter().map(|r| Obs { release: now, ..r }));
        }
        for &h in &active {
            let a = &mut all[h].actor;
            let r = &a.rows;
            if a.confirm.is_some() || r[r.len() - 1].release != now || r.len() < 3 {
                continue;
            }
            let span = now - r[0].release;
            let good = |n: usize, score: f64, area: f64| r[r.len().saturating_sub(n)..].iter().filter(|r| r.score > score && r.area >= area).count();
            if span >= 0.07 && good(5, 0.86, 55.) >= 2 || span >= 0.08 && good(12, 0.955, 100.) >= 3 {
                a.confirm = Some((now, robust_class(r)));
            }
        }
    }
    all.into_iter().map(|h| h.actor).collect()
}

/// Ground position; a bus first seen as a car has its centre further away.
fn centre(r: &Obs, cls: Class) -> V2 {
    if cls == Class::Bus && r.cls == Class::Car { r.xy + r.dir * (0.42 * r.range).min(20.) } else { r.xy }
}

/// Position at `t` and velocity from the last 0.7 s.
fn anchor(rows: &[&Obs], t: f64, cls: Class) -> (V2, V2) {
    let last = rows[rows.len() - 1].rt;
    let r: Vec<_> = rows[rows.len().saturating_sub(22)..].iter().filter(|r| last - r.rt < 0.70).map(|r| (r.rt, centre(r, cls))).collect();
    let n = r.len() as f64;
    let (tm, pm) = (r.iter().map(|v| v.0).sum::<f64>() / n, r.iter().map(|v| v.1).sum::<V2>() / n);
    let (mut a, mut b) = (V2::zeros(), 0.);
    for (t, p) in &r {
        a += (p - pm) * (t - tm);
        b += (t - tm).powi(2);
    }
    let vel = cap(a / b.max(0.018), 33.);
    (V2::from(median_of(r.iter().map(|(s, p)| (p + vel * (t - s)).into()))), vel)
}

/// Cost of continuing a hypothesis with a new mask id; 99 rules it out.
fn cost(h: &Hypothesis, new: &[Obs], visible: &HashSet<u16>, cams: &[&Camera; 6]) -> f64 {
    let all = &h.actor.rows;
    let new: Vec<&Obs> = new.iter().collect();
    let o = new[new.len() - 1];
    let t = o.rt;
    let (cl, old) = (robust_class(new.iter().copied()), robust_class(&all[all.len().saturating_sub(24)..]));
    let bus = cl == Class::Bus || old == Class::Bus;
    let cls = if bus { Class::Bus } else { cl };
    let seen = h.local.get(&o.cam).is_some_and(|r| visible.contains(&all[*r.last().unwrap()].id));
    if cl.group() != old.group() || t - all[all.len() - 1].rt > 1.3 || seen {
        return 99.;
    }
    let color = median_of(new.iter().map(|r| r.color));
    let mut best = 99f64;
    for (&cam, rows) in &h.local {
        let rows: Vec<&Obs> = rows.iter().map(|i| &all[*i]).collect();
        let last = rows[rows.len() - 1];
        let same = cam == o.cam;
        if !same {
            best = best.min(across_cameras(&rows, &new, cams));
        }
        let dt = t - last.rt;
        if !(-0.08..=1.3).contains(&dt) {
            continue;
        }
        let (pred, vel) = anchor(&rows, t, cls);
        let (pos, v2) = anchor(&new, t, cls);
        let along = (pos - pred).dot(&o.dir).abs();
        let across = (pos - pred).dot(&left(o.dir)).abs();
        let col = tint(&last.color, &color, 0.32);
        let overlap = if same { iou(last.bb, o.bb) } else { 0. };
        let gap = dt.max(0.);
        if same && (gap > 0.68 || overlap < 0.09 && across > 1.1 + 0.018 * o.range || last.cls != o.cls && bus && overlap < 0.3) {
            continue;
        }
        let lat = if bus { 3.4 } else { 1.55 } + 0.023 * o.range + (gap * 5.).min(4.);
        let ax = if bus { 7. } else { 3.2 } + 0.18 * o.range + (gap * 9.).min(8.);
        if col > if bus { 18. } else { 15. } || across > lat * 1.7 || along > ax * 1.9 {
            continue;
        }
        let mut s = 0.70 * across / lat + 0.52 * along / ax + 0.46 * col / 14. + 0.35 * gap - 0.60 * overlap;
        if bus && cl != old {
            s += 0.21;
        }
        if new.len() >= 3 && t - new[0].rt > 0.17 && rows.len() >= 4 {
            s += ((v2 - vel).norm() / 39.).min(0.55);
        }
        best = best.min(s);
    }
    best
}

/// Best overlap of a box carried into another camera, over the plausible distances.
fn transfer(a: &Obs, b: &Obs, cams: &[&Camera; 6]) -> f64 {
    let (src, dst) = (cams[a.cam], cams[b.cam]);
    let [l, t, r, bt] = a.bb;
    if (r - l).min(bt - t) < 4. {
        return 0.;
    }
    let rays: Vec<V3> = (0..25)
        .filter_map(|i| src.unproject(V2::new(l + (r - l) * (i % 5) as f64 / 4., t + (bt - t) * (i / 5) as f64 / 4.).component_mul(&native(src))))
        .map(|v| a.r * v)
        .collect();
    [0.42, 0.58, 0.78, 1., 1.32, 1.75]
        .iter()
        .filter_map(|k| {
            let local: Vec<V3> = rays.iter().map(|w| b.r.tr_mul(&(w * (b.range.max(4.) * k) + a.o - b.o))).collect();
            let uv: Vec<_> = local.iter().map(|p| project(dst, *p)).collect();
            (uv.iter().any(|v| v.1) && local.iter().all(|p| p.z > 0.)).then(|| iou(clip_box(bounds(uv.iter().map(|v| v.0))), b.bb))
        })
        .fold(0., f64::max)
}

/// Handover between cameras: simultaneous masks that coincide, or an exit at one image edge
/// followed by an entry at the neighbour's.
fn across_cameras(rows: &[&Obs], new: &[&Obs], cams: &[&Camera; 6]) -> f64 {
    let (mut scores, mut colors) = (vec![], vec![]);
    for b in &new[new.len().saturating_sub(3)..] {
        let gap = |a: &Obs| (a.rt - b.rt).abs();
        let a = rows[rows.len().saturating_sub(8)..].iter().min_by(|x, y| gap(x).total_cmp(&gap(y))).unwrap();
        if gap(a) <= 0.10 {
            colors.push(tint(&a.color, &b.color, 0.30));
            scores.push(transfer(a, b, cams));
        }
    }
    let (a, b) = (rows[rows.len() - 1], new[new.len() - 1]);
    let gap = b.rt - a.rt;
    let edge = |o: &Obs| o.bb[0].min(724. - o.bb[2]);
    let angle = a.dir.dot(&b.dir).clamp(-1., 1.).acos().to_degrees();
    let col = tint(&a.color, &b.color, 0.24);
    let near: Vec<_> = rows[rows.len().saturating_sub(18)..].iter().filter(|r| b.rt - r.rt < 0.68).collect();
    let leaves = near.len() > 1 && edge(a) <= edge(near[0]) + 2.;
    let height = |o: &Obs| (o.bb[3] - o.bb[1]) * cams[o.cam].width as f64 / (724. * cams[o.cam].params[1]);
    let ratio = height(a) / height(b).max(0.0001);
    let mut seam = 99.;
    if (-0.08..0.58).contains(&gap) && edge(a) < 9. && edge(b) < 42. && angle < 16. + (gap.max(0.) * 12.).min(5.) && leaves && col < 14. && 0.30 < ratio && ratio < 3.7 {
        seam = 0.22 + 0.027 * angle + 0.020 * col + 0.32 * gap.max(0.) + 0.15 * (height(a) / height(b)).ln().abs();
    }
    if scores.is_empty() || median(&colors) > 15. {
        return seam;
    }
    let (ov, top) = (median(&scores), scores.iter().copied().fold(0., f64::max));
    if ov > 0.26 && top > 0.35 { seam.min(0.82 - ov + 0.031 * median(&colors)) } else { seam }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::observe::tests::view;

    pub fn cam() -> Camera {
        let spec = CameraSpec { model: Model::Fisheye, width: 724, height: 469, params: [900., 900., 362., 234.5, 0., 0., 0., 0.], ego_cam: Pose::IDENTITY.rows(), time_offset_s: 0., rs_readout_s: None, mask: String::new() };
        Camera::new("front", &spec, vec![true; 724 * 469]).unwrap()
    }

    /// Two cars pass each other; one mask id is replaced halfway.
    #[test]
    fn joins_a_new_mask_id_and_keeps_objects_apart() {
        let events: Vec<Event> = (0..20)
            .map(|i| {
                let t = i as f64 * 0.1;
                let mut a = view(t, V2::new(30. + 12. * t, 0.), if i < 10 { 1 } else { 5 });
                let mut b = view(t, V2::new(60. - 8. * t, 4.), 2);
                (a.bb, b.bb) = ([300., 200., 360., 240.], [100. - 3. * i as f64, 200., 150. - 3. * i as f64, 240.]);
                b.color = [160., 128., 128.];
                Event { release: t, cam: 0, obs: vec![a, b] }
            })
            .collect();
        let c = cam();
        let v = associate(&events, &[&c; 6]);
        assert_eq!(v.len(), 2);
        assert_eq!(v.iter().map(|a| a.rows.len()).collect::<Vec<_>>(), [20, 20]);
        assert!(v[0].rows.iter().any(|r| r.id == 1) && v[0].rows.iter().any(|r| r.id == 5) && v[1].rows.iter().all(|r| r.id == 2));
        // The first detection of the new id was buffered until the second one.
        assert_eq!(v[0].rows[10].release, v[0].rows[11].release);
        assert_eq!(v[0].confirm, Some((0.2, Class::Car)));
    }
}
