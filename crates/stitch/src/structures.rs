//! Thin columns, signs and facades: components of the semantic maps triangulated over several photographs, tested
//! along their height, and put in place of the seeds that fill the same space (port of stitch/v5structures.py and
//! v5release.py).
use crate::{scene::*, seed::*};
use anyhow::Result;
use ds_core::{cv::*, exposure::*, geom::*, img::*, kd::KdTree, ply::*, util::*};
use nalgebra::Matrix2;
use rayon::prelude::*;
use std::collections::{BTreeSet, HashSet};

const POLE: u8 = 5;
const KINDS: [u8; 3] = [POLE, 6, 7];

/// A component of one class in one photograph.
struct Part {
    cam: usize,
    exposure: Exposure,
    kind: u8,
    /// x, y, width, height on the lattice.
    bbox: [usize; 4],
    origin: V3,
    /// Rays through its centre, top and bottom.
    centre: V3,
    top: V3,
    bottom: V3,
    rgb: [f64; 3],
}

/// A photographed point: where it lies on the lattice, and its camera.
struct Sight {
    x: usize,
    y: usize,
    pixel: V2,
    distance: f64,
}

/// Where a photograph shows a world point.
fn sight(w: &Window, c: usize, s: &Shutter, p: V3) -> Option<Sight> {
    let cam = &w.cams[c];
    let h = cam.height as f64;
    let row = cam.project_raw(s[BANDS / 2].apply_inv(p)).map_or(0, |m| (m.y * BANDS as f64 / h).clamp(0., 7.) as usize);
    let q = s[row].apply_inv(p);
    let pixel = cam.project(q).filter(|_| q.z > 0.5)?;
    let grid = |v: f64, size: usize, n: usize| ((v * n as f64 / size as f64) as usize).min(n - 1);
    Some(Sight { x: grid(pixel.x, cam.width, LW), y: grid(pixel.y, cam.height, LH), pixel, distance: q.norm() })
}

fn slope(d: &V3) -> f64 {
    d.z / d.xy().norm()
}

struct Loaded {
    labels: Gray,
    pyramid: LkPyramid,
    corners: Vec<[f32; 2]>,
    parts: Vec<Part>,
}

/// Components of thin classes, and building corners triangulated from pairs of photographs.
fn collect(w: &Window) -> Result<(Vec<Part>, Vec<V3>)> {
    let flow = LkParams { win: 27, levels: 4, ..Default::default() };
    let (mut parts, mut points) = (vec![], vec![]);
    for c in 0..6 {
        let ray = |s: &Shutter, x: f64, y: f64| {
            let cam = &w.cams[c];
            let uv = V2::new((x + 0.5) * cam.width as f64 / LW as f64, (y + 0.5) * cam.height as f64 / LH as f64);
            let pose = &s[((y * BANDS as f64 / LH as f64) as usize).min(BANDS - 1)];
            cam.unproject(uv).map(|r| (pose.p, pose.r * r))
        };
        let load = |e: &Exposure| -> Result<Loaded> {
            let (labels, rgb, shutter) = (w.labels(c, e.key.n)?, w.small(c, e.key.n)?, w.shutter(c, e));
            let mut parts = vec![];
            for kind in KINDS {
                let (ids, blobs) = components(&labels.map(|v| (v == kind) as u8));
                for (i, b) in blobs.iter().enumerate().skip(1) {
                    let (bw, bh) = (b.x1 - b.x0, b.y1 - b.y0);
                    if b.area < 8 || bh < if kind == POLE { 8 } else { 3 } || kind == POLE && (bw as f64 > 1.15 * bh as f64 || bh > 330) {
                        continue;
                    }
                    let inside: Vec<_> = (b.y0..b.y1).flat_map(|y| (b.x0..b.x1).map(move |x| (x, y))).filter(|&(x, y)| ids.at(x, y) == i as u32).collect();
                    let middle = |f: &dyn Fn(usize, usize) -> f64| median(&inside.iter().map(|&(x, y)| f(x, y)).collect::<Vec<_>>());
                    let (x, y) = (middle(&|x, _| x as f64), middle(&|_, y| y as f64));
                    let rays = [y, b.y0 as f64, b.y1 as f64 - 1.].map(|y| ray(&shutter, x, y));
                    let [Some((origin, centre)), Some((_, top)), Some((_, bottom))] = rays else { continue };
                    let rgb = [0, 1, 2].map(|k| middle(&|x, y| rgb.px(x, y)[k] as f64));
                    parts.push(Part { cam: c, exposure: e.clone(), kind, bbox: [b.x0, b.y0, bw, bh], origin, centre, top, bottom, rgb });
                }
            }
            let gray = to_gray(&rgb);
            let corners = good_features(&gray, 1800, 0.003, 3., Some(&labels.map(|v| (v == BUILDING) as u8)), 5);
            Ok(Loaded { labels, pyramid: LkPyramid::new(&gray, flow.levels, flow.win), corners, parts })
        };
        let mut last: Option<(Exposure, Loaded)> = None;
        in_order(w.segmented(c, 1.2), load, |e, mut new| {
            parts.append(&mut new.parts);
            if let Some((old_e, old)) = last.as_ref().filter(|l| (0.7..20.).contains(&(e.key.odo - l.0.key.odo).abs())) {
                let there = lucas_kanade(&new.pyramid, &old.pyramid, &new.corners, None, &flow);
                let found: Vec<_> = new.corners.iter().zip(there).filter_map(|(p, q)| Some((*p, q?))).collect();
                let back = lucas_kanade(&old.pyramid, &new.pyramid, &found.iter().map(|v| v.1).collect::<Vec<_>>(), None, &flow);
                let (s, t) = (w.shutter(c, e), w.shutter(c, old_e));
                for ((p, q), r) in found.into_iter().zip(back) {
                    let near = r.is_some_and(|r| (p[0] - r[0]).hypot(p[1] - r[1]) < 0.6);
                    let at = |v: f32, n: usize| v.round_ties_even().clamp(0., n as f32 - 1.) as usize;
                    if !near || old.labels.at(at(q[0], LW), at(q[1], LH)) != BUILDING {
                        continue;
                    }
                    // Row-timed rays instead of the network's depth, which is vague far away.
                    let (Some((a, u)), Some((b, v))) = (ray(&s, p[0] as f64, p[1] as f64), ray(&t, q[0] as f64, q[1] as f64)) else { continue };
                    let n = u.cross(&v);
                    let ss = n.norm_squared();
                    let (d, f) = ((b - a).cross(&v).dot(&n) / ss.max(1e-9), (b - a).cross(&u).dot(&n) / ss.max(1e-9));
                    let x = a + u * d;
                    if ss > 0.00015 && d > 5. && d < 230. && f > 0. && (x - b - v * f).norm() < 0.08 + 0.004 * d {
                        points.push(x);
                    }
                }
            }
            last = Some((e.clone(), new));
        })?;
    }
    Ok((parts, points))
}

/// A column or sign that several photographs agree on.
struct Column {
    kind: u8,
    xy: V2,
    floor: f64,
    bottom: f64,
    top: f64,
    grounded: bool,
    views: usize,
    time: f64,
    splats: Vec<Splat>,
}

fn columns(w: &Window, parts: &[Part]) -> Result<Vec<Column>> {
    let mut out = vec![];
    for kind in KINDS {
        let mut seen_here: Vec<(V2, f64)> = vec![];
        let parts: Vec<&Part> = parts.iter().filter(|p| p.kind == kind).collect();
        let pole = kind == POLE;
        // Vertical planes through the camera and each component: they meet in the column.
        let u: Vec<V2> = parts.iter().map(|p| p.centre.xy() / p.centre.xy().norm().max(1e-8)).collect();
        let normal: Vec<V2> = u.iter().map(|u| V2::new(-u.y, u.x)).collect();
        let offset: Vec<f64> = normal.iter().zip(&parts).map(|(n, p)| n.dot(&p.origin.xy())).collect();
        let meet = |i: usize| -> Vec<(V2, usize)> {
            let a = parts[i];
            let pair = |j: usize| {
                let b = parts[j];
                if (a.exposure.key.t - b.exposure.key.t).abs() >= 8. || (a.origin - b.origin).xy().norm() <= 1.6 {
                    return None;
                }
                let den = normal[j].dot(&u[i]);
                let r = (offset[j] - normal[j].dot(&a.origin.xy())) / if den.abs() > 0.055 { den } else { 1e-8 };
                let p = a.origin.xy() + u[i] * r;
                let r2 = (p - b.origin.xy()).dot(&u[j]);
                let apart = (a.origin.z + r * slope(&a.centre) - b.origin.z - r2 * slope(&b.centre)).abs();
                let good = r > 2. && r < 100. && r2 > 2. && r2 < 100. && apart < if pole { 2. } else { 0.85 };
                (good && w.aside(p.x, p.y) < 40.).then_some((p, i))
            };
            (i + 1..parts.len()).filter_map(pair).collect()
        };
        let meets: Vec<(V2, usize)> = (0..parts.len()).into_par_iter().map(meet).collect::<Vec<_>>().concat();
        let tree = KdTree::new(meets.iter().map(|m| [m.0.x, m.0.y]).collect());
        let support: Vec<usize> = meets.par_iter().map(|m| tree.within(&[m.0.x, m.0.y], 0.60).len()).collect();
        let mut order: Vec<usize> = (0..meets.len()).filter(|&i| support[i] >= 3).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(support[i]));
        let (mut tried, mut used) = (HashSet::new(), HashSet::<usize>::new());
        for (x, first) in order.into_iter().map(|i| meets[i]) {
            if !tried.insert([x.x, x.y].map(|v| (v / 0.5).floor() as i64)) {
                continue;
            }
            let along = |i: usize| (x - parts[i].origin.xy()).dot(&u[i]);
            let height = |i: usize| parts[i].origin.z + along(i) * slope(&parts[i].centre);
            let distance = |i: usize| (x - parts[i].origin.xy()).norm();
            let miss = |i: usize, x: &V2| (normal[i].dot(x) - offset[i]).abs();
            let level = height(first);
            // The best component of each photograph.
            let mut ids: Vec<usize> = vec![];
            for i in 0..parts.len() {
                let a = along(i);
                if used.contains(&i) || !(a > 2. && a < 95. && miss(i, &x) < 0.14 + 0.004 * distance(i) && (height(i) - level).abs() < if pole { 2.7 } else { 0.75 }) {
                    continue;
                }
                let photo = |i: usize| (parts[i].cam, parts[i].exposure.key.n);
                match ids.iter_mut().find(|j| photo(**j) == photo(i)) {
                    Some(j) if miss(i, &x) < miss(*j, &x) => *j = i,
                    Some(_) => (),
                    None => ids.push(i),
                }
            }
            let span = |k: usize| {
                let v = ids.iter().map(|&i| parts[i].origin[k]);
                v.clone().fold(f64::NEG_INFINITY, f64::max) - v.fold(f64::INFINITY, f64::min)
            };
            if ids.len() < 4 || span(0).max(span(1)) < 2.8 {
                continue;
            }
            let (mut a, mut b) = (Matrix2::zeros(), V2::zeros());
            for &i in &ids {
                a += normal[i] * normal[i].transpose();
                b += normal[i] * offset[i];
            }
            let Some(xy) = a.lu().solve(&b) else { continue };
            ids.retain(|&i| miss(i, &xy) < 0.13 + 0.004 * distance(i));
            if ids.len() < 4 || w.aside(xy.x, xy.y) > 40. || seen_here.iter().any(|(p, top)| (xy - p).norm() < 0.55 && (top - level).abs() < 3.) {
                continue;
            }
            let of = |f: &dyn Fn(&Part, f64) -> f64| -> Vec<f64> { ids.iter().map(|&i| f(parts[i], (xy - parts[i].origin.xy()).norm())).collect() };
            let (high, low) = (of(&|p, d| p.origin.z + d * slope(&p.top)), of(&|p, d| p.origin.z + d * slope(&p.bottom)));
            let (top, bottom, floor) = (median(&high), median(&low), w.space.at(xy.x, xy.y).ground as f64);
            let width = median(&of(&|p, d| p.bbox[2] as f64 * w.cams[p.cam].width as f64 / LW as f64 / w.cams[p.cam].params[0] * d));
            let rgb = [0, 1, 2].map(|k| median(&of(&|p, _| p.rgb[k])));
            let time = median(&of(&|p, _| p.exposure.key.t));
            used.extend(&ids);
            seen_here.push((xy, top));
            let spread = percentile(&high.iter().map(|h| (h - top).abs()).collect::<Vec<_>>(), 60.);
            if !(top > floor + 0.6 && top < floor + 18. && (!pole || top - bottom > 1.) && spread < (0.21 * (top - bottom)).max(0.5)) {
                continue;
            }
            let grounded = pole && bottom < floor + 0.7 && bottom > floor - 0.8;
            let splats = if pole {
                let radius = (width * 0.34).clamp(0.025, 0.135);
                let base = if grounded { floor } else { floor.max(bottom) };
                let n = (((top - base) / (radius * 0.85).max(0.045)) as usize + 1).max(2);
                let at = |i: usize| V3::new(xy.x, xy.y, base + (top - base) * i as f64 / (n - 1) as f64);
                (0..n).map(|i| surfel(at(i), rgb, [radius, radius, radius * 1.35], 0.965, time)).collect()
            } else {
                let closest = ids.iter().copied().min_by(|&i, &j| (xy - parts[i].origin.xy()).norm().total_cmp(&(xy - parts[j].origin.xy()).norm())).unwrap();
                panel(w, parts[closest], xy, top, [width.clamp(0.12, 3.), (top - bottom).clamp(0.15, 3.)], time)?
            };
            out.push(Column { kind, xy, floor, bottom, top, grounded, views: ids.len(), time, splats });
        }
    }
    Ok(out)
}

/// The visible pixels of a sign in its closest photograph, as a board of the measured size facing that camera.
fn panel(w: &Window, p: &Part, xy: V2, top: f64, [width, height]: [f64; 2], time: f64) -> Result<Vec<Splat>> {
    let n = p.exposure.key.n;
    let (image, labels, shutter) = (w.raw(p.cam, n)?, w.labels(p.cam, n)?, w.shutter(p.cam, &p.exposure));
    let d = p.origin.xy() - xy;
    let facing = d.push(0.) / d.norm().max(1e-8);
    let tangent = V3::new(-facing.y, facing.x, 0.);
    let turn = M3::from_columns(&[tangent, V3::z(), facing]);
    let [x0, y0, bw, bh] = p.bbox;
    let (nu, nv) = (((width / 0.045) as usize).max(3), ((height / 0.045) as usize).max(3));
    let mut out = vec![];
    for i in 0..nu * nv {
        let (u, v) = (((i % nu) as f64 + 0.5) / nu as f64, ((i / nu) as f64 + 0.5) / nv as f64);
        if labels.at(x0 + ((u * bw as f64) as usize).min(bw - 1), y0 + ((v * bh as f64) as usize).min(bh - 1)) != p.kind {
            continue;
        }
        let at = xy.push(top - v * height) + tangent * ((u - 0.5) * width);
        let Some(s) = sight(w, p.cam, &shutter, at) else { continue };
        let c = image.px(s.pixel.x as usize, s.pixel.y as usize);
        let mut a = surfel(at, [0, 1, 2].map(|k| c[k] as f64), [width / nu as f64 * 0.68, height / nv as f64 * 0.68, 0.019], 0.95, time);
        orient(&mut a, &turn);
        out.push(a);
    }
    Ok(out)
}

/// Splats of the columns that the semantic maps confirm along their height.
fn confirmed(w: &Window, mut columns: Vec<Column>) -> Result<Vec<Splat>> {
    const BINS: usize = 17;
    let points: Vec<(u8, V3)> = columns
        .iter()
        .flat_map(|r| {
            let base = if r.grounded { r.floor + 0.055 } else { r.floor.max(r.bottom) };
            (0..BINS).map(move |i| (r.kind, r.xy.push(base + (r.top - base) * i as f64 / (BINS - 1) as f64)))
        })
        .collect();
    let mut votes = vec![[0u32; 2]; points.len()];
    for c in 0..6 {
        let load = |e: &Exposure| -> Result<Vec<Option<bool>>> {
            let (labels, ranges, shutter) = (w.labels(c, e.key.n)?, w.ranges(c, e)?, w.shutter(c, e));
            let near = KINDS.map(|k| dilate(&labels.map(|v| (v == k) as u8), &Element::rect(3, 3)));
            let vote = |&(kind, p): &(u8, V3)| {
                let s = sight(w, c, &shutter, p)?;
                let (d, r) = (s.distance, ranges[s.y * LW + s.x] as f64);
                if !(d > 1.5 && d < 80. && (r < 1. || r * 1.26 + 1.6 > d)) {
                    return None;
                }
                let yes = near[(kind - POLE) as usize].at(s.x, s.y) > 0;
                (yes || matches!(labels.at(s.x, s.y), ROAD | SIDEWALK | BUILDING | 5..=7 | TERRAIN | SKY)).then_some(yes)
            };
            Ok(points.iter().map(vote).collect())
        };
        in_order(w.segmented(c, 1.2), load, |_, found| {
            votes.iter_mut().zip(found).for_each(|(v, f)| if let Some(yes) = f { v[!yes as usize] += 1 });
        })?;
    }
    let good: Vec<usize> = votes.chunks(BINS).map(|v| v.iter().filter(|[y, n]| *y >= 3 && *y as f64 / (y + n) as f64 > 0.29).count()).collect();
    let all: Vec<Splat> = columns.iter_mut().flat_map(|r| std::mem::take(&mut r.splats)).collect();
    let mut order: Vec<usize> = (0..columns.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(columns[i].views));
    let (mut done, mut keep) = (Vec::<&Column>::new(), BTreeSet::new());
    for i in order {
        let r = &columns[i];
        let twice = done.iter().any(|s| s.kind == r.kind && (r.xy - s.xy).norm() < 0.43 && s.top.min(r.top) >= s.bottom.max(r.bottom) - 0.3);
        if twice || good[i] < 7 {
            continue;
        }
        done.push(r);
        let reach = if r.kind == POLE { 0.012 } else { 1.6 };
        keep.extend((0..all.len()).filter(|&j| {
            let [x, y, z, t] = [0, 1, 2, 19].map(|k| all[j][k] as f64);
            (x - r.xy.x).hypot(y - r.xy.y) <= reach && (t - r.time).abs() < 0.002 && z > r.bottom.min(r.floor) - 0.12 && z < r.top + 0.12
        }));
    }
    Ok(keep.into_iter().map(|j| all[j]).collect())
}

/// Is a point within `margin` of the convex hull of `points`?
fn hull(points: &[[f64; 2]], margin: f64) -> impl Fn([f64; 2]) -> bool {
    let cross = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    let mut p = points.to_vec();
    p.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    let half = |p: &mut dyn Iterator<Item = &[f64; 2]>| {
        let mut h: Vec<[f64; 2]> = vec![];
        for &q in p {
            while h.len() > 1 && cross(h[h.len() - 2], h[h.len() - 1], q) <= 0. {
                h.pop();
            }
            h.push(q);
        }
        h
    };
    let (lower, upper) = (half(&mut p.iter()), half(&mut p.iter().rev()));
    let edges: Vec<_> = lower.windows(2).chain(upper.windows(2)).map(|e| (e[0], e[1])).collect();
    move |q| edges.iter().all(|&(a, b)| -cross(a, b, q) / (b[0] - a[0]).hypot(b[1] - a[1]) < margin)
}

/// Distance of a point from an upright plane: unit normal and offset.
fn off(l: &(V2, f64), p: &V3) -> f64 {
    (p.xy().dot(&l.0) - l.1).abs()
}

/// Of the upright planes through 130 random pairs of points, the one with the most points near it.
fn line(p: &[V3], random: &mut Random) -> Option<(V2, f64)> {
    let lines: Vec<(V2, f64)> = (0..130)
        .filter_map(|_| {
            let (a, b) = (p[random.below(p.len())].xy(), p[random.below(p.len())].xy());
            // The same place twice has no direction; every point would lie on that plane.
            let u = (b - a).try_normalize(1e-8)?;
            let n = V2::new(-u.y, u.x);
            Some((n, n.dot(&a)))
        })
        .collect();
    let score: Vec<usize> = lines.par_iter().map(|l| p.iter().filter(|p| off(l, p) < 0.35).count()).collect();
    (0..lines.len()).rev().max_by_key(|&i| score[i]).map(|i| lines[i])
}

/// Upright planes through the building corners, as splats by plane with the colours the photographs show.
fn facades(w: &Window, points: Vec<V3>) -> Result<Vec<Vec<Splat>>> {
    const CELL: f64 = 18.;
    let cell = |p: &V3| [p.x, p.y].map(|v| (v / CELL).floor() as i64);
    let points: Vec<V3> = points
        .into_iter()
        .filter(|p| {
            let g = w.space.at(p.x, p.y).ground as f64;
            p.z > g + 0.2 && p.z < g + 38.
        })
        .collect();
    let mut random = Random(51);
    let mut planes: Vec<Vec<Splat>> = vec![];
    for at in points.iter().map(cell).collect::<BTreeSet<_>>() {
        let centre = at.map(|v| (v as f64 + 0.5) * CELL);
        let mut p: Vec<V3> = points.iter().copied().filter(|p| (p.x - centre[0]).abs().max((p.y - centre[1]).abs()) < 12.).collect();
        for _ in 0..2 {
            if p.len() < 28 {
                break;
            }
            let Some(best) = line(&p, &mut random) else { break };
            let (on, rest): (Vec<V3>, Vec<V3>) = p.into_iter().partition(|p| off(&best, p) < 0.45);
            p = rest;
            let span = |k: usize| on.iter().map(|p| p[k]).fold(f64::NEG_INFINITY, f64::max) - on.iter().map(|p| p[k]).fold(f64::INFINITY, f64::min);
            if on.len() < 26 || span(2) < 1.15 || span(0).max(span(1)) < 2.2 {
                continue;
            }
            let middle = V2::new(median(&on.iter().map(|p| p.x).collect::<Vec<_>>()), median(&on.iter().map(|p| p.y).collect::<Vec<_>>()));
            let spread: Matrix2<f64> = on.iter().map(|p| (p.xy() - middle) * (p.xy() - middle).transpose()).sum();
            let eigen = spread.symmetric_eigen();
            let tangent: V2 = eigen.eigenvectors.column(eigen.eigenvalues.imax()).into();
            let normal = V3::new(tangent.y, -tangent.x, 0.);
            let flat: Vec<[f64; 2]> = on.iter().map(|p| [(p.xy() - middle).dot(&tangent), p.z]).collect();
            let step = (w.aside(middle.x, middle.y) * 0.0015).clamp(0.065, 0.18);
            let ticks = |k: usize| {
                let (lo, hi) = flat.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), q| (lo.min(q[k]), hi.max(q[k])));
                (0..((hi - lo + 0.7) / step).ceil() as usize).map(move |i| lo - 0.35 + step * i as f64).collect::<Vec<_>>()
            };
            let (us, zs, inside, tree) = (ticks(0), ticks(1), hull(&flat, 0.35), KdTree::new(flat.clone()));
            let turn = M3::from_columns(&[tangent.push(0.), V3::z(), normal]);
            let wall: Vec<Splat> = zs
                .iter()
                .flat_map(|&z| us.iter().map(move |&u| [u, z]))
                .filter(|&q| cell(&(middle + tangent * q[0]).push(0.)) == at && inside(q) && tree.nearest(&q).0 < 2.3)
                .map(|[u, z]| {
                    let mut a = surfel((middle + tangent * u).push(z), [110.; 3], [step * 0.76, step * 0.76, 0.026], 0.96, w.span[0]);
                    a[3..6].copy_from_slice(&[normal.x, normal.y, 0.].map(|v| v as f32));
                    orient(&mut a, &turn);
                    a
                })
                .collect();
            if wall.len() >= 50 {
                planes.push(wall);
            }
        }
    }
    paint(w, planes)
}

/// Colour each wall splat from its sharpest photograph; drop those that too few photographs show as building.
fn paint(w: &Window, planes: Vec<Vec<Splat>>) -> Result<Vec<Vec<Splat>>> {
    struct Texel {
        votes: u32,
        sky: u32,
        first: f64,
        last: f64,
        score: f64,
        rgb: [f64; 3],
    }
    let new = || Texel { votes: 0, sky: 0, first: f64::INFINITY, last: f64::NEG_INFINITY, score: 0., rgb: [0.; 3] };
    let mut texels: Vec<Vec<Texel>> = planes.iter().map(|p| p.iter().map(|_| new()).collect()).collect();
    let spheres: Vec<_> = planes.iter().map(|p| sphere(p)).collect();
    for c in 0..6 {
        let load = |e: &Exposure| Ok((w.labels(c, e.key.n)?, w.raw(c, e.key.n)?, w.shutter(c, e)));
        in_order(w.segmented(c, 1.2), load, |e, (labels, image, shutter)| {
            planes.par_iter().zip(&mut texels).zip(&spheres).filter(|(_, b)| in_reach(&shutter[BANDS / 2], **b, 201.)).for_each(|((plane, texels), _)| {
                plane.par_iter().zip(texels).with_min_len(1024).for_each(|(a, t)| {
                    let p = V3::new(a[0] as f64, a[1] as f64, a[2] as f64);
                    if (p - shutter[BANDS / 2].p).xy().norm() > 200. {
                        return;
                    }
                    let Some(s) = sight(w, c, &shutter, p) else { return };
                    match labels.at(s.x, s.y) {
                        SKY => t.sky += 1,
                        BUILDING => {
                            t.votes += 1;
                            (t.first, t.last) = (t.first.min(e.key.odo), t.last.max(e.key.odo));
                            let score = w.cams[c].params[0] / s.distance.max(1.);
                            if score > t.score {
                                let m = image.px(s.pixel.x as usize, s.pixel.y as usize);
                                t.score = score;
                                t.rgb = w.photo.sample(c, e.key.n, &[s.pixel], &[[0, 1, 2].map(|k| m[k] as f64)])[0];
                            }
                        }
                        _ => (),
                    }
                })
            })
        })?;
    }
    let finish = |(plane, texels): (Vec<Splat>, Vec<Texel>)| {
        let seen = plane.into_iter().zip(texels).filter(|(_, t)| t.votes >= 4 && t.last - t.first > 3. && (t.sky as f64) < t.votes as f64 * 0.22);
        seen.map(|(mut a, t)| {
            (0..3).for_each(|k| a[6 + k] = ((t.rgb[k] / 255. - 0.5) / C0) as f32);
            a
        })
        .collect::<Vec<_>>()
    };
    Ok(planes.into_iter().zip(texels).map(finish).filter(|p| !p.is_empty()).collect())
}

/// Columns, and walls by plane.
pub fn find(w: &Window) -> Result<(Vec<Splat>, Vec<Vec<Splat>>)> {
    let (parts, points) = collect(w)?;
    Ok((confirmed(w, columns(w, &parts)?)?, facades(w, points)?))
}

/// Remove the splats that fill the same space as a column or wall.
pub fn clear(objects: &mut Objects, columns: &[Splat], walls: &[Vec<Splat>]) {
    let at = |a: &Splat| [a[0] as f64, a[1] as f64, a[2] as f64];
    let walls: Vec<&Splat> = walls.iter().flatten().collect();
    let (near_column, near_wall) = (KdTree::new(columns.iter().map(at).collect()), KdTree::new(walls.iter().map(|a| at(a)).collect()));
    let taken = |a: &Splat| {
        let p = at(a);
        let (d, i) = near_column.nearest(&p);
        if d < 0.18 {
            let b = &columns[i];
            if (p[0] - b[0] as f64).hypot(p[1] - b[1] as f64) < (1.15 * (b[10] as f64).exp()).max(0.055) {
                return true;
            }
        }
        let (d, i) = near_wall.nearest(&p);
        d < 0.40 && {
            let b = walls[i];
            let off: f64 = (0..3).map(|k| (p[k] - b[k] as f64) * b[3 + k] as f64).sum();
            off.abs() < 0.30 && d < (b[10] as f64).exp() * 2.9
        }
    };
    objects.par_iter_mut().for_each(|(_, a)| a.retain(|a| !taken(a)));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hull_with_margin() {
        let inside = hull(&[[0., 0.], [4., 0.], [2., 1.], [4., 2.], [0., 2.], [1., 1.]], 0.5);
        for (q, want) in [([2., 1.], true), ([4.4, 1.], true), ([4.6, 1.], false), ([2., -0.4], true), ([2., -0.6], false)] {
            assert_eq!(inside(q), want, "{q:?}");
        }
    }

    #[test]
    fn both_walls_of_a_corner_are_found() {
        for seed in 0..20 {
            let mut random = Random(seed);
            // Two walls of 10 m that meet at a right angle, 40 and 30 points.
            let mut at = |i: usize| (0.1 * random.share() - 0.05, 10. * random.share(), (i % 5) as f64);
            let mut p: Vec<V3> = (0..70).map(|i| (i, at(i))).map(|(i, (d, s, z))| if i < 40 { V3::new(s, d, z) } else { V3::new(d, s, z) }).collect();
            for along in [V2::x(), V2::y()] {
                let l = line(&p, &mut random).unwrap();
                assert!(l.0.dot(&along).abs() < 0.1, "seed {seed}: {l:?}");
                p.retain(|p| off(&l, p) >= 0.45);
            }
        }
    }

    /// A new column takes the place of old splats around its axis; a new wall only of those close to its plane.
    #[test]
    fn clear_replaces_old_splats() {
        let at = |x: f64, y: f64, z: f64| surfel(V3::new(x, y, z), [128.; 3], [0.1; 3], 0.5, 1.);
        let mut wall = at(10., 0., 2.);
        wall[3..6].copy_from_slice(&[1., 0., 0.]);
        let ids = |o: &Objects| o.iter().flat_map(|v| &v.1).map(|a| a[0]).collect::<Vec<_>>();
        let tile = Tile { file: String::new(), id: String::new(), layer: "objects".into(), count: 0, bbox: vec![], rest: Default::default() };
        let old = vec![at(0.05, 0., 2.), at(0.16, 0., 2.), at(10.1, 0.2, 2.), at(10.32, 0., 2.), at(9.9, 0.3, 2.)];
        let mut objects = vec![(tile, old)];
        clear(&mut objects, &[], &[]);
        assert_eq!(objects[0].1.len(), 5);
        clear(&mut objects, &[at(0., 0., 2.)], &[vec![wall]]);
        assert_eq!(ids(&objects), [0.16, 10.32, 9.9]);
    }
}
