//! Mattes that remove moving objects from the photographs of the static scene.
//!
//! Hindsight along one continuous mask id is fine here: it only decides which past pixels to drop
//! and never feeds back into the live tracks.
use crate::{fit::Body, solve::{similarity, Similarity}, *};
use anyhow::Context as _;
use ds_core::{
    cv::*,
    drive::{Frames, Keyframes, Windows},
    img::{encode_png, Gray},
    npz::read_npy,
};
use nalgebra::DMatrix;
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// Camera and mask id.
type Key = (usize, u16);

/// White = remove, for every native frame of the moving intervals: `maps/movers-v1/remove/<cam>/<n>.png`.
/// A frame too far from any segmented one gets no file: its content is unknown, not empty.
pub fn removal(ws: &Space) -> Result<()> {
    let rig = Rig::load(&ws.at("calib/rig.json"))?;
    let cams = CAMS.map(|c| &rig[c]);
    let tracks: Tracks = read_json(&ws.at(STATE))?;
    let verdicts = landmarks(ws, &cams, &tracks)?;
    let keep = policy(&tracks, &verdicts, &cams);
    // The nearest exposure of a camera can lie just outside the interval of the front clock.
    let keys: Vec<_> = Keyframes::load(ws)?.frames.into_values().flatten().collect();
    let spans: Vec<[f64; 2]> = Windows::load(ws)?
        .moving
        .iter()
        .filter_map(|&[a, b]| {
            let t = keys.iter().filter(|k| k.t_key >= a && k.t_key <= b).map(|k| k.t);
            let (lo, hi) = t.fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), t| (l.min(t), h.max(t)));
            (lo <= hi).then(|| [a.min(lo), b.max(hi).next_up()])
        })
        .collect();
    let dir = ws.at("maps/movers-v1/remove");
    if dir.exists() {
        std::fs::remove_dir_all(&dir).with_context(|| format!("clear {}", dir.display()))?;
    }
    let mut index = serde_json::Map::new();
    for (c, cam) in cams.iter().enumerate() {
        let report = camera(ws, c, cam, &keep, &spans)?;
        println!("movers: removal {} {report}", cam.name);
        index.insert(cam.name.clone(), report);
    }
    write_json(&ws.at("maps/movers-v1/remove-index.json"), &index)
}

/// Evidence about one mask id over a period.
#[derive(Clone)]
struct Verdict {
    lo: f64,
    hi: f64,
    state: State,
    confidence: f64,
    /// Number of cameras; more than one means a joint fit.
    cameras: usize,
    joint: bool,
}

/// A stretch of one mask id with its still and translating fits.
struct Chunk {
    key: Key,
    rows: Vec<Obs>,
    cls: Class,
    color: [f64; 3],
    fit: Compared,
    state: State,
    confidence: f64,
    depth: Option<Displacement>,
}

/// The same silhouettes explained by one still footprint and by one translating body.
struct Compared {
    x: V2,
    speed: f64,
    moving: f64,
    still: f64,
    baseline: f64,
    first: f64,
    last: f64,
}

fn compare(rows: &[Obs], cls: Class, cams: &[&Camera; 6]) -> Compared {
    let b = Body { rows, cls, cams };
    let i = spread(rows.len(), 24);
    let mid = i.iter().map(|i| rows[*i].rt).sum::<f64>() / i.len() as f64;
    let (m, size, moving) = b.fit(&i, mid, None, None, None, false);
    let (x, _, still) = b.fit(&i, mid, Some(m), None, Some(size), true);
    let ends = |f: fn(f64, f64) -> f64| rows.iter().map(|r| r.release).reduce(f).unwrap();
    Compared { x: x.p, speed: m.v.norm(), moving, still, baseline: range_of(rows.iter().map(|r| r.rt)), first: ends(f64::min), last: ends(f64::max) }
}

/// Speed of the pixels lifted by the depth maps, and whether they fit a line.
#[derive(Clone, Copy)]
struct Displacement {
    speed: f64,
    reliable: bool,
}

fn displacement(ws: &Space, rows: &[Obs], cam: &Camera) -> Result<Option<Displacement>> {
    let mut pts: Vec<(f64, V2, f64)> = vec![];
    for i in spread(rows.len(), 14) {
        let r = &rows[i];
        let path = ws.at(format!("depth/{}/{:06}.npy", CAMS[r.cam], r.n));
        if !path.is_file() {
            continue;
        }
        let mask = ids(ws, r.cam, r.n)?;
        let px: Vec<usize> = (0..mask.data.len()).filter(|i| mask.data[*i] == r.id).collect();
        if px.len() < 12 {
            continue;
        }
        let depth = read_npy(&path)?;
        anyhow::ensure!(depth.shape == [GRID.1, GRID.0], "{}: shape {:?}", path.display(), depth.shape);
        let depth = depth.f32()?;
        let ys: Vec<f64> = px.iter().map(|i| (i / GRID.0) as f64).collect();
        let (lo, hi) = (percentile(&ys, 55.), percentile(&ys, 93.));
        let good: Vec<usize> = px.into_iter().zip(ys).filter(|(i, y)| depth[*i] > 1. && depth[*i] < 140. && *y >= lo && *y < hi).map(|v| v.0).collect();
        if good.len() < 12 {
            continue;
        }
        let xy: Vec<[f64; 2]> = good
            .iter()
            .step_by((good.len() / 50).max(1))
            .filter_map(|&i| {
                let ray = cam.unproject(V2::new((i % GRID.0) as f64 + 0.5, (i / GRID.0) as f64 + 0.5).component_mul(&native(cam)))?;
                let p = r.r * ray * (depth[i] as f64 / ray.z.max(0.12)) + r.o;
                Some([p.x, p.y])
            })
            .collect();
        if xy.is_empty() {
            continue;
        }
        let xy = V2::from(median_of(xy.into_iter()));
        let range = (xy - r.o.xy()).norm();
        if (0.5..1.8).contains(&(range / r.range)) {
            pts.push((r.rt, xy, range));
        }
    }
    if pts.len() < 4 || range_of(pts.iter().map(|p| p.0)) < 1. {
        return Ok(None);
    }
    let mid = pts.iter().map(|p| p.0).sum::<f64>() / pts.len() as f64;
    let b = solve::lstsq(DMatrix::from_fn(pts.len(), 2, |i, j| if j == 0 { pts[i].0 - mid } else { 1. }), &DMatrix::from_fn(pts.len(), 2, |i, j| pts[i].1[j]));
    let (v, x) = (V2::new(b[(0, 0)], b[(0, 1)]), V2::new(b[(1, 0)], b[(1, 1)]));
    let scatter = median(&pts.iter().map(|p| (p.1 - x - v * (p.0 - mid)).norm()).collect::<Vec<_>>());
    let range = median(&pts.iter().map(|p| p.2).collect::<Vec<_>>());
    Ok(Some(Displacement { speed: v.norm(), reliable: scatter < (0.06 * range).max(0.75) }))
}

/// Compare whole contact tracks, also jointly across cameras, as still or translating bodies.
fn landmarks(ws: &Space, cams: &[&Camera; 6], tracks: &Tracks) -> Result<HashMap<Key, Vec<Verdict>>> {
    let mut groups: BTreeMap<Key, Vec<&Obs>> = BTreeMap::new();
    for r in tracks.actors.iter().flat_map(|a| &a.rows) {
        groups.entry((r.cam, r.id)).or_default().push(r);
    }
    let mut parts: Vec<(Key, Vec<Obs>)> = vec![];
    for (key, mut rows) in groups {
        rows.sort_by(|a, b| a.rt.total_cmp(&b.rt));
        let mut part: Vec<Obs> = vec![];
        for r in rows {
            if part.last().is_some_and(|l| r.rt - l.rt > 0.68 || r.rt - part[0].rt > 5.8) {
                parts.push((key, std::mem::take(&mut part)));
            }
            part.push(r.clone());
        }
        parts.push((key, part));
    }
    parts.retain(|(_, r)| r.len() >= 5 && r[r.len() - 1].rt - r[0].rt >= 0.46);
    let mut chunks: Vec<Chunk> = parts
        .into_par_iter()
        .map(|(key, rows)| {
            let cls = robust_class(&rows);
            let f = compare(&rows, cls, cams);
            let (mut state, mut confidence) = (State::Unknown, 0.5);
            if f.baseline >= 1. && f.speed < 1.4 && f.still < 1.25 {
                (state, confidence) = (State::Parked, 0.79);
            }
            if f.baseline >= 1. && 2.1 < f.speed && f.speed < 37. && f.still > (1.5 * f.moving).max(0.9) && f.moving < 2.35 {
                (state, confidence) = (State::Moving, 0.83);
            }
            Ok(Chunk { key, cls, color: median_of(rows.iter().map(|r| r.color)), fit: f, state, confidence, depth: displacement(ws, &rows, cams[key.0])?, rows })
        })
        .collect::<Result<_>>()?;
    chunks.sort_by(|a, b| a.fit.last.total_cmp(&b.fit.last));

    let mut out: HashMap<Key, Vec<Verdict>> = HashMap::new();
    let mut family: HashMap<Key, Vec<usize>> = HashMap::new();
    for (j, b) in chunks.iter().enumerate() {
        let apart = |a: &Chunk| (a.fit.x - b.fit.x).norm();
        let mut prior: Vec<usize> = (0..chunks.len())
            .filter(|&i| {
                let a = &chunks[i];
                a.key.0 != b.key.0 && a.fit.last <= b.fit.last && a.fit.last >= b.fit.first - 0.55 && a.fit.first <= b.fit.last && apart(a) < 12. && tint(&a.color, &b.color, 0.22) < 9. && a.cls == b.cls
            })
            .collect();
        prior.sort_by(|x, y| apart(&chunks[*x]).total_cmp(&apart(&chunks[*y])));
        let mut join = vec![j];
        let new_camera = |join: &[usize], i: usize| join.iter().all(|k| chunks[*k].key.0 != chunks[i].key.0);
        for i in prior {
            if join.len() < 3 && new_camera(&join, i) {
                join.push(i);
            }
        }
        for a in join.clone() {
            for &i in family.get(&chunks[a].key).into_iter().flatten() {
                let g = &chunks[i];
                if new_camera(&join, i) && b.fit.last - g.fit.first < 9. && apart(g) < 14. && tint(&g.color, &b.color, 0.22) < 9. {
                    join.push(i);
                }
            }
        }
        if join.len() > 1 {
            // A jump in depth between cameras is not motion: fit all silhouettes to one body.
            let mut rows: Vec<Obs> = join.iter().flat_map(|i| chunks[*i].rows.iter().cloned()).collect();
            rows.sort_by(|a, b| a.rt.total_cmp(&b.rt));
            let z = compare(&rows, b.cls, cams);
            let verdict = if z.baseline >= 1. && z.speed < 1.85 && z.still < 2.5 && z.still < (1.32 * z.moving).max(1.15) {
                Some((State::Parked, 0.81))
            } else if z.baseline >= 1. && 2.5 < z.speed && z.speed < 38. && z.still > (1.48 * z.moving).max(1.) && z.moving < 2.55 {
                Some((State::Moving, 0.85))
            } else if join.iter().any(|i| chunks[*i].state == State::Moving) && z.still <= 1.25 * z.moving && z.speed < 3. {
                Some((State::Unknown, 0.63))
            } else {
                None
            };
            if let Some((state, confidence)) = verdict {
                let depth: Vec<Displacement> = join.iter().filter_map(|i| chunks[*i].depth).collect();
                for &i in &join {
                    let g = &chunks[i];
                    family.insert(g.key, join.clone());
                    let v = Verdict { lo: g.fit.first - 0.1, hi: g.rows[g.rows.len() - 1].release + 0.1, state, confidence, cameras: join.len(), joint: true };
                    out.entry(g.key).or_default().push(checked(v, &depth));
                }
            }
        }
        if b.state != State::Unknown {
            let v = Verdict { lo: b.fit.first - 0.1, hi: b.fit.last + 0.1, state: b.state, confidence: b.confidence, cameras: 1, joint: false };
            out.entry(b.key).or_default().push(checked(v, b.depth.as_slice()));
        }
    }
    Ok(out)
}

/// Let the depth maps confirm or contradict a verdict.
fn checked(mut v: Verdict, depth: &[Displacement]) -> Verdict {
    let mut sure = depth.iter().filter(|d| d.reliable).peekable();
    if sure.peek().is_none() {
        return v;
    }
    if sure.all(|d| v.state == State::Parked && d.speed > 3.5 || v.state == State::Moving && d.speed < 1.25) {
        if v.joint {
            v.confidence = (v.confidence - 0.12).max(0.52);
        } else {
            (v.state, v.confidence) = (State::Unknown, 0.5);
        }
    } else if v.state != State::Unknown {
        v.confidence = (v.confidence + 0.04).min(0.96);
    }
    v
}

/// Mask ids to remove, by camera and frame.
type Keep = HashMap<(usize, usize), BTreeSet<u16>>;

/// Moving objects go. So does anything in the own lane whose motion is unknown: a phantom car there
/// is worse than a hole.
fn policy(tracks: &Tracks, verdicts: &HashMap<Key, Vec<Verdict>>, cams: &[&Camera; 6]) -> Keep {
    let mut keep = Keep::new();
    let none = vec![];
    for a in &tracks.actors {
        let cls = a.confirm.map_or(Class::Car, |c| c.1);
        let category = motion::category(&a.scores, cls);
        if category.is_none() && a.scores.iter().any(|s| s.1[motion::SIGN] > 0.25) {
            continue;
        }
        let shown = a.path.as_ref().map(|p| (p.track.t[0], p.track.t[p.track.t.len() - 1]));
        // Observations that the displayed track explains, and those among them known to move.
        let mut explained = vec![false; a.rows.len()];
        let mut witness: Vec<(f64, usize)> = vec![];
        if let (Some(p), Some((first, last))) = (&a.path, shown) {
            for (r, e) in a.rows.iter().zip(&mut explained) {
                let (at, yaw) = p.track.pose(r.rt);
                let cls = p.class_at(r.release).unwrap_or(p.epochs[p.epochs.len() - 1].1);
                *e = first <= r.rt && r.rt <= last && iou(body_box(r, at.xy(), yaw, cls, cams[r.cam]), r.bb) >= 0.38;
                if *e {
                    let v = verdicts.get(&(r.cam, r.id)).unwrap_or(&none);
                    witness.extend(v.iter().filter(|v| v.state == State::Moving && v.confidence >= 0.75 && v.lo <= r.release && r.release <= v.hi).map(|_| (r.rt, r.cam)));
                }
            }
        }
        let mut sure: HashMap<Key, Vec<(f64, State)>> = HashMap::new();
        for (r, v) in a.rows.iter().zip(&a.votes).filter(|(_, v)| v.state != State::Unknown && v.confidence >= 0.64) {
            sure.entry((r.cam, r.id)).or_default().push((r.t, v.state));
        }
        for ((r, v), explained) in a.rows.iter().zip(&a.votes).zip(explained) {
            let key = (r.cam, r.id);
            let (lane, side) = (r.context == Context::LaneAhead, r.context == Context::Roadside);
            let mut state = v.state;
            if state == State::Unknown {
                let near = sure.get(&key).into_iter().flatten().min_by(|a, b| (a.0 - r.t).abs().total_cmp(&(b.0 - r.t).abs()));
                state = near.filter(|n| (n.0 - r.t).abs() < 1.3).map_or(state, |n| n.1);
            }
            let pixels = !side && category.is_some() && a.flow_release.is_some_and(|f| r.t >= f - 0.35);
            let mut remove = state == State::Moving || state == State::Unknown && (lane || pixels);
            let best = verdicts.get(&key).into_iter().flatten().filter(|v| v.lo <= r.release && r.release <= v.hi).reduce(|a, b| {
                if (b.cameras, b.joint, b.confidence) > (a.cameras, a.joint, a.confidence) { b } else { a }
            });
            if let Some(b) = best {
                state = b.state;
                remove = state == State::Moving || state == State::Unknown && lane;
            }
            if state == State::Unknown && !best.is_some_and(|b| b.joint) && !side && shown.is_some_and(|(a, b)| a <= r.t && r.t <= b) {
                remove = true;
            }
            if state == State::Unknown && best.is_none() && explained && witness.iter().any(|w| w.1 != r.cam && (w.0 - r.t).abs() < 1.15) {
                remove = true;
            }
            if remove {
                keep.entry((r.cam, r.n)).or_default().insert(r.id);
            }
        }
    }
    for &(c, n, id) in &tracks.loose {
        keep.entry((c, n)).or_default().insert(id);
    }
    keep
}

/// Grid picture with the pyramid for tracking.
struct Frame {
    gray: Gray,
    pyramid: LkPyramid,
}

const LK: LkParams = LkParams { win: 21, levels: 3, iters: 30, eps: 0.01 };

/// Mattes of one camera; returns counts and the runs of frames without support.
fn camera(ws: &Space, c: usize, cam: &Camera, keep: &Keep, spans: &[[f64; 2]]) -> Result<serde_json::Value> {
    let table = Frames::load(ws, CAMS[c])?;
    let t: BTreeMap<usize, f64> = table.0.iter().map(|f| (f.n, f.t)).collect();
    let known: Vec<usize> = observe::masked(ws, c)?.into_iter().filter(|n| t.contains_key(n)).collect();
    let mut jobs: Vec<(usize, Vec<usize>)> = vec![];
    let mut gaps: Vec<[usize; 2]> = vec![];
    for (&n, &tn) in t.iter().filter(|(_, t)| spans.iter().any(|s| **t >= s[0] && **t < s[1])) {
        let j = known.partition_point(|k| *k < n);
        let near: Vec<usize> = if known.get(j) == Some(&n) { vec![n] } else { known[j.saturating_sub(1)..(j + 1).min(known.len())].iter().copied().filter(|k| (t[k] - tn).abs() <= 0.34).collect() };
        if !near.is_empty() {
            jobs.push((n, near));
        } else if let Some(g) = gaps.last_mut().filter(|g| g[1] + 1 == n) {
            g[1] = n;
        } else {
            gaps.push([n, n]);
        }
    }
    let dir = ws.at(format!("maps/movers-v1/remove/{}", CAMS[c]));
    std::fs::create_dir_all(&dir)?;
    let blank = encode_png(&Gray::new(cam.width, cam.height, 1))?;
    let mut nonempty = 0;
    for part in jobs.chunks(24) {
        let sources: BTreeSet<usize> = part.iter().flat_map(|j| j.1.iter().copied()).collect();
        let mattes: BTreeMap<usize, Gray> = sources.into_par_iter().filter_map(|k| keep.get(&(c, k)).map(|i| Ok((k, matte(ws, c, k, i)?)))).collect::<Result<_>>()?;
        // Frames between a distant source and its target, visited in steps.
        let chain = |k: usize, n: usize| -> Vec<usize> {
            if k == n {
                return vec![n];
            }
            let mut mid: Vec<usize> = if (t[&k] - t[&n]).abs() > 0.17 { t.range(k.min(n) + 1..k.max(n)).map(|v| *v.0).collect() } else { vec![] };
            if k > n {
                mid.reverse();
            }
            std::iter::once(k).chain(mid.into_iter().skip(3).step_by(4)).chain([n]).collect()
        };
        let moves: Vec<(usize, Vec<Vec<usize>>)> = part.iter().map(|(n, near)| (*n, near.iter().filter(|k| mattes.get(k).is_some_and(|m| m.data.iter().any(|v| *v > 0))).map(|k| chain(*k, *n)).collect())).collect();
        let needed: BTreeSet<usize> = moves.iter().flat_map(|m| &m.1).filter(|c| c.len() > 1).flatten().copied().collect();
        let frames: HashMap<usize, Frame> = needed
            .into_par_iter()
            .map(|n| {
                let gray = gray(ws, c, n)?;
                Ok((n, Frame { pyramid: LkPyramid::new(&gray, LK.levels, LK.win), gray }))
            })
            .collect::<Result<_>>()?;
        nonempty += moves
            .into_par_iter()
            .map(|(n, chains)| {
                let mut out = Gray::new(GRID.0, GRID.1, 1);
                for chain in chains {
                    let mut m = mattes[&chain[0]].clone();
                    for s in chain.windows(2) {
                        m = warp(&frames[&s[0]], &frames[&s[1]], &m);
                    }
                    out.data.iter_mut().zip(&m.data).for_each(|(o, v)| *o |= v);
                }
                let any = out.data.iter().any(|v| *v > 0);
                let png = if any { encode_png(&enlarge(&dilate(&out, &Element::ellipse(5, 5)), cam))? } else { blank.clone() };
                write_atomic(&dir.join(format!("{n:06}.png")), &png)?;
                Ok(any as usize)
            })
            .collect::<Result<Vec<_>>>()?
            .iter()
            .sum::<usize>();
    }
    let segmented = jobs.iter().filter(|j| j.1 == [j.0]).count();
    Ok(serde_json::json!({"segmented": segmented, "propagated": jobs.len() - segmented, "nonempty": nonempty, "unsupported_runs": gaps}))
}

/// Nearest native pixels of a grid mask.
fn enlarge(m: &Gray, cam: &Camera) -> Gray {
    let axis = |n: usize, g: usize| -> Vec<usize> { (0..n).map(|i| ((i as f64 + 0.5) * g as f64 / n as f64) as usize).collect() };
    let (xs, ys) = (axis(cam.width, GRID.0), axis(cam.height, GRID.1));
    Gray::from_vec(cam.width, cam.height, 1, ys.iter().flat_map(|y| { let row = m.row(*y); xs.iter().map(|x| row[*x]) }).collect())
}

/// Pixels of the given ids and the dark road under them.
fn matte(ws: &Space, c: usize, n: usize, remove: &BTreeSet<u16>) -> Result<Gray> {
    let mut b = ids(ws, c, n)?.map(|v| if remove.contains(&v) { 255 } else { 0 });
    let Some(road) = road(ws, c, n)?.filter(|_| b.data.iter().any(|v| *v > 0)) else { return Ok(b) };
    let g = gray(ws, c, n)?;
    let near = dilate(&b, &Element::rect(9, 9));
    let (w, h) = GRID;
    // Mean brightness over 19 x 15 pixels.
    let rows: Vec<u32> = (0..h).flat_map(|y| (0..w).map(move |x| (x, y))).map(|(x, y)| (-9..=9).map(|d| g.at(reflect(x as isize + d, w), y) as u32).sum()).collect();
    let mut shadow = vec![];
    for y in 0..h {
        for x in 0..w {
            let dark = g.at(x, y);
            if near.at(x, y) == 0 || road.at(x, y) == 0 || dark >= 100 || b.at(x, y) > 0 || !(y.saturating_sub(6)..y).any(|v| b.at(x, v) > 0) {
                continue;
            }
            let mean = (-7..=7).map(|d| rows[reflect(y as isize + d, h) * w + x]).sum::<u32>() as f64 / 285.;
            if (dark as f64) < 0.74 * mean.round() {
                shadow.push((x, y));
            }
        }
    }
    shadow.into_iter().for_each(|(x, y)| b.px_mut(x, y)[0] = 255);
    Ok(b)
}

/// Carry a mask to another exposure, component by component.
fn warp(a: &Frame, b: &Frame, mask: &Gray) -> Gray {
    let (w, h) = GRID;
    let mut out = Gray::new(w, h, 1);
    let (labels, blobs) = components(mask);
    for (i, s) in blobs.iter().enumerate().skip(1) {
        let part = labels.map(|v| (v == i as u32) as u8);
        let pts = good_features(&a.gray, 48, 0.008, 3., Some(&part), 3);
        let m = track_points(a, b, &pts).unwrap_or_else(|| {
            // Too few corners: shift to where the picture looks the same, else assume no motion.
            let (dx, dy) = best_shift(&a.gray, &b.gray, s);
            [1., 0., dx, dy]
        });
        // Nearest source pixel of every target pixel in the moved box.
        let det = m[0] * m[0] + m[1] * m[1];
        let ends = bounds([(s.x0, s.y0), (s.x1, s.y0), (s.x0, s.y1), (s.x1, s.y1)].iter().map(|p| V2::from(solve::transform(&m, [p.0 as f64, p.1 as f64]))));
        let clip = |v: f64, n: usize| v.clamp(0., n as f64) as usize;
        for y in clip(ends[1] - 2., h)..clip(ends[3] + 3., h) {
            for x in clip(ends[0] - 2., w)..clip(ends[2] + 3., w) {
                let (dx, dy) = (x as f64 - m[2], y as f64 - m[3]);
                let (u, v) = (((m[0] * dx + m[1] * dy) / det + 0.5).floor(), ((m[0] * dy - m[1] * dx) / det + 0.5).floor());
                if u >= 0. && v >= 0. && u < w as f64 && v < h as f64 && part.at(u as usize, v as usize) > 0 {
                    out.px_mut(x, y)[0] = 255;
                }
            }
        }
    }
    out
}

fn track_points(a: &Frame, b: &Frame, pts: &[[f32; 2]]) -> Option<Similarity> {
    let (p, q): (Vec<_>, Vec<_>) = lucas_kanade(&a.pyramid, &b.pyramid, pts, None, &LK).into_iter().zip(pts).filter_map(|(q, p)| Some((*p, q?))).unzip();
    let back = lucas_kanade(&b.pyramid, &a.pyramid, &q, None, &LK);
    let (p, q): (Vec<_>, Vec<_>) = p.into_iter().zip(q).zip(back).filter(|((p, _), r)| r.is_some_and(|r| (r[0] - p[0]).hypot(r[1] - p[1]) < 1.8)).map(|v| v.0).unzip();
    if p.len() < 3 {
        return None;
    }
    similarity(&p, &q, 1.9).map(|m| m.0).filter(|m| { let d = m[0] * m[0] + m[1] * m[1]; 0.56 < d && d < 1.72 })
}

/// Shift with the highest normalised correlation of the box of a component (cv2 TM_CCOEFF_NORMED).
fn best_shift(a: &Gray, b: &Gray, s: &Blob) -> (f64, f64) {
    let (w, h) = (s.x1 - s.x0, s.y1 - s.y0);
    let n = (w * h) as f64;
    let stats = |m: &Gray, x: usize, y: usize| {
        let (mut sum, mut sq) = (0u64, 0u64);
        for r in y..y + h {
            for v in &m.row(r)[x..x + w] {
                sum += *v as u64;
                sq += *v as u64 * *v as u64;
            }
        }
        (sum as f64, sq as f64 - (sum as f64).powi(2) / n)
    };
    let (sa, va) = stats(a, s.x0, s.y0);
    let mut best = (0.48, (0., 0.));
    for y in s.y0.saturating_sub(20)..=(s.y1 + 20).min(b.h) - h {
        for x in s.x0.saturating_sub(24)..=(s.x1 + 24).min(b.w) - w {
            let (sb, vb) = stats(b, x, y);
            let dot: u64 = (0..h).map(|r| a.row(s.y0 + r)[s.x0..s.x1].iter().zip(&b.row(y + r)[x..x + w]).map(|(p, q)| (*p as u32 * *q as u32) as u64).sum::<u64>()).sum();
            let v = (dot as f64 - sa * sb / n) / (va * vb).sqrt();
            if v > best.0 {
                best = (v, (x as f64 - s.x0 as f64, y as f64 - s.y0 as f64));
            }
        }
    }
    best.1
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texture(dx: f64) -> Gray {
        let f = |x: f64, y: f64| 128. + 50. * (x * 0.31 + (y * 0.17).sin() * 3.).sin() + 50. * (y * 0.37 + (x * 0.11).cos() * 2.).cos();
        Gray::from_vec(GRID.0, GRID.1, 1, (0..GRID.0 * GRID.1).map(|i| f((i % GRID.0) as f64 - dx, (i / GRID.0) as f64) as u8).collect())
    }

    #[test]
    fn masks_follow_the_picture() {
        let frame = |g: Gray| Frame { pyramid: LkPyramid::new(&g, LK.levels, LK.win), gray: g };
        let (a, b) = (frame(texture(0.)), frame(texture(7.)));
        let mut m = Gray::new(GRID.0, GRID.1, 1);
        (100..140).for_each(|y| (200..260).for_each(|x| m.px_mut(x, y)[0] = 255));
        let o = warp(&a, &b, &m);
        assert!(o.at(207, 120) > 0 && o.at(266, 120) > 0 && o.at(206, 120) == 0 && o.at(267, 120) == 0);
        assert_eq!(best_shift(&a.gray, &b.gray, &components(&m).1[1]), (7., 0.));
    }

    #[test]
    fn depth_overrules_a_single_camera() {
        let v = Verdict { lo: 0., hi: 1., state: State::Parked, confidence: 0.79, cameras: 1, joint: false };
        let d = |speed| Displacement { speed, reliable: true };
        assert_eq!(checked(v.clone(), &[d(5.)]).state, State::Unknown);
        assert_eq!(checked(v.clone(), &[d(0.5), d(5.)]).confidence, 0.79 + 0.04);
        assert_eq!(checked(Verdict { joint: true, ..v }, &[d(5.)]).state, State::Parked);
    }

    #[test]
    fn unknown_in_lane_is_removed_and_parked_stays() {
        let row = |i: usize, context| Obs { n: i, context, ..observe::tests::view(i as f64 * 0.1, V2::new(30., 0.), 3) };
        let vote = |state| Vote { state, confidence: 0.8, agree: 0 };
        let actor = |context, state| Actor { id: 1, rows: vec![row(0, context)], confirm: None, votes: vec![vote(state)], scores: vec![], flow_release: None, path: None };
        let ids = |a: Actor| policy(&Tracks { actors: vec![a], loose: vec![] }, &HashMap::new(), &[&associate::tests::cam(); 6]).len();
        assert_eq!(ids(actor(Context::LaneAhead, State::Unknown)), 1);
        assert_eq!(ids(actor(Context::LaneAhead, State::Parked)), 0);
        assert_eq!(ids(actor(Context::Roadside, State::Unknown)), 0);
        assert_eq!(ids(actor(Context::Roadside, State::Moving)), 1);
    }
}
