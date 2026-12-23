//! Evidence from the photographs: pixels that move against the road, and an independent classifier.
use crate::{solve::{similarity, transform}, *};
use ds_ai::Request;
use ds_core::{cv::*, img::Gray, npz::Array};
use serde_json::json;
use std::collections::BTreeMap;

/// Labels and prompts of the classifier. Plausible non-targets are included: a forced choice
/// between movers would confirm the false masks this is supposed to reject.
const PROMPTS: [&str; 16] = [
    "a car",
    "an SUV",
    "a van",
    "a truck",
    "a bus",
    "a motorhome",
    "a pedestrian",
    "a bicycle",
    "a motorcycle",
    "a cyclist",
    "a road sign",
    "a building",
    "trees or bushes",
    "an empty road",
    "a fence or guardrail",
    "an indistinct patch of background scenery",
];
pub const SIGN: usize = 10;
/// Network input size.
const CROP: usize = 224;

struct Picture {
    gray: Gray,
    pyramid: LkPyramid,
    ids: Img<u16>,
}

/// Fill `flow_release` of every candidate.
pub fn flow(ws: &Space, cams: &[&Camera; 6], actors: &mut [Actor]) -> Result<()> {
    // Pairs about 0.35 s apart, ordered by frame so that few pictures are in memory at once.
    let mut pairs = vec![];
    for (i, h) in actors.iter().enumerate().filter(|(_, h)| h.confirm.is_some()) {
        let mut last = [-1.; 6];
        for (j, b) in h.rows.iter().enumerate() {
            let gap = |k: &usize| b.rt - h.rows[*k].rt;
            let a = (0..j).filter(|k| h.rows[*k].cam == b.cam && gap(k) < 0.78).min_by(|x, y| (gap(x) - 0.35).abs().total_cmp(&(gap(y) - 0.35).abs()));
            if let Some(a) = a.filter(|a| b.t - last[b.cam] > 0.12 && gap(a) > 0.09) {
                last[b.cam] = b.t;
                pairs.push((b.cam, b.n, i, a, j));
            }
        }
    }
    pairs.sort();
    let mut found: Vec<Vec<(usize, Evidence)>> = actors.iter().map(|_| vec![]).collect();
    for part in pairs.chunks(48) {
        let mut need: Vec<(usize, usize)> = part.iter().flat_map(|&(c, n, i, a, _)| [(c, n), (c, actors[i].rows[a].n)]).collect();
        need.sort();
        need.dedup();
        let pics: BTreeMap<_, _> = need
            .into_par_iter()
            .map(|(c, n)| {
                let gray = gray(ws, c, n)?;
                Ok(((c, n), Picture { pyramid: LkPyramid::new(&gray, 3, 17), gray, ids: ids(ws, c, n)? }))
            })
            .collect::<Result<_>>()?;
        let e: Vec<_> = part
            .par_iter()
            .map(|&(c, n, i, a, j)| {
                let h = &actors[i];
                let (a, b) = (&h.rows[a], &h.rows[j]);
                evidence(a, b, h.confirm.unwrap().1, cams[c], &pics[&(c, a.n)], &pics[&(c, n)])
            })
            .collect();
        for (p, e) in part.iter().zip(e) {
            found[p.2].extend(e.map(|e| (p.4, e)));
        }
    }
    for (h, mut e) in actors.iter_mut().zip(found) {
        e.sort_by_key(|v| v.0);
        h.flow_release = release(e.iter().map(|v| &v.1));
    }
    Ok(())
}

/// How far the corners of an object are from where any stationary point could have gone.
struct Evidence {
    t: f64,
    n: usize,
    p25: f64,
    p50: f64,
    coherent: f64,
    /// Offset from the motion of the picture around it, when that could be measured.
    background: Option<f64>,
}

fn release<'a>(e: impl Iterator<Item = &'a Evidence>) -> Option<f64> {
    let mut strong: Vec<f64> = vec![];
    for e in e.filter(|e| e.background.is_none_or(|b| b >= 2.4) && e.p25 > 1.2 && e.p50 > 2.2 && e.coherent > 1.6) {
        strong.retain(|t| e.t - t < 0.75);
        strong.push(e.t);
        if strong.len() >= 2 || e.n >= 10 && e.p25 > 3. && e.coherent > 5. {
            return Some(e.t);
        }
    }
    None
}

/// Matches that survive the way back and look alike.
fn matches(a: &Picture, b: &Picture, p: &[[f32; 2]], guess: &[[f32; 2]], back: f32) -> Vec<([f32; 2], [f32; 2])> {
    let par = LkParams { win: 17, ..Default::default() };
    let (i, q): (Vec<usize>, Vec<[f32; 2]>) = lucas_kanade(&a.pyramid, &b.pyramid, p, Some(guess), &par).into_iter().enumerate().filter_map(|(i, q)| Some((i, q?))).unzip();
    let p: Vec<[f32; 2]> = i.into_iter().map(|i| p[i]).collect();
    let r = lucas_kanade(&b.pyramid, &a.pyramid, &q, Some(&p), &par);
    p.into_iter().zip(q).zip(r).filter(|((p, q), r)| r.is_some_and(|r| (r[0] - p[0]).hypot(r[1] - p[1]) < back) && lk_error(&a.pyramid, &b.pyramid, *p, *q, 17) < 23.).map(|v| v.0).collect()
}

fn evidence(a: &Obs, b: &Obs, cls: Class, cam: &Camera, pa: &Picture, pb: &Picture) -> Option<Evidence> {
    let mask = erode(&pa.ids.map(|v| (v == a.id) as u8), &Element::rect(3, 3));
    let p = good_features(&pa.gray, 40, 0.012, 3., Some(&mask), 3);
    if p.len() < 5 {
        return None;
    }
    let zoom: [f64; 2] = std::array::from_fn(|k| ((b.bb[k + 2] - b.bb[k]).max(4.) / (a.bb[k + 2] - a.bb[k]).max(4.)).clamp(0.6, 1.6));
    let guess: Vec<[f32; 2]> = p.iter().map(|p| std::array::from_fn(|k| (b.bb[k] + (p[k] as f64 - a.bb[k]) * zoom[k]) as f32)).collect();
    let pairs: Vec<_> = matches(pa, pb, &p, &guess, 1.25)
        .into_iter()
        .filter(|(_, q)| {
            let [x, y] = q.map(|v| v.round_ties_even());
            x >= 0. && x < 724. && y >= 0. && y < 469. && pb.ids.at(x as usize, y as usize) == b.id
        })
        .collect();
    if pairs.len() < 5 {
        return None;
    }
    // A stationary point may lie anywhere on its first sightline between road and roof.
    let s = native(cam);
    let (near, far) = ((a.range * 0.38 - 4.).max(1.), (a.range * 2.1 + 7.).min(220.));
    let v2 = |p: [f32; 2]| V2::new(p[0] as f64, p[1] as f64);
    let moved: Vec<(V2, V2, V2)> = pairs
        .iter()
        .filter_map(|&(p, q)| {
            let ray = a.r * cam.unproject((v2(p) + V2::repeat(0.5)).component_mul(&s))?;
            let mut best = (f64::INFINITY, V2::zeros());
            for i in 0..90 {
                let w = a.o + ray * (near * (far / near).powf(i as f64 / 89.));
                let h = w.z - a.plane.dot(&V3::new(w.x, w.y, 1.));
                if h > -0.4 && h < cls.size()[2] * 1.32 + 0.38 {
                    if let (u, true) = project(cam, b.r.tr_mul(&(w - b.o))) {
                        let d = v2(q) - (u - V2::repeat(0.5));
                        if d.norm() < best.0 {
                            best = (d.norm(), d);
                        }
                    }
                }
            }
            best.0.is_finite().then(|| (v2(p), v2(q), best.1))
        })
        .collect();
    if moved.len() < 5 {
        return None;
    }
    // Calibration error and parallax can make a painted sign appear to move: compare with its surroundings.
    let bb = a.bb.map(|v| v.round_ties_even() as i64);
    let pad = ((bb[2] - bb[0]).max(bb[3] - bb[1]) as f64 * 0.4).clamp(12., 45.) as i64;
    let mut ring = Gray::new(GRID.0, GRID.1, 1);
    for (grow, v) in [(pad, 1), (2, 0)] {
        for y in (bb[1] - grow).max(0)..(bb[3] + grow).min(469) {
            for x in (bb[0] - grow).max(0)..(bb[2] + grow).min(724) {
                ring.px_mut(x as usize, y as usize)[0] = v;
            }
        }
    }
    let mut background = None;
    let bp = good_features(&pa.gray, 66, 0.012, 3., Some(&ring), 3);
    if bp.len() >= 8 {
        let d = median_of(pairs.iter().map(|(p, q)| [q[0] as f64 - p[0] as f64, q[1] as f64 - p[1] as f64]));
        let guess: Vec<[f32; 2]> = bp.iter().map(|p| [p[0] + d[0] as f32, p[1] + d[1] as f32]).collect();
        let (p, q): (Vec<_>, Vec<_>) = matches(pa, pb, &bp, &guess, 1.5).into_iter().unzip();
        if p.len() >= 8 {
            if let Some((m, ok)) = similarity(&p, &q, 2.1) {
                if ok.iter().filter(|v| **v).count() as f64 >= (0.45 * p.len() as f64).max(7.) {
                    background = Some(V2::from(median_of(moved.iter().map(|(p, q, _)| {
                        let e = transform(&m, [p.x, p.y]);
                        [q.x - e[0], q.y - e[1]]
                    }))).norm());
                }
            }
        }
    }
    let mag: Vec<f64> = moved.iter().map(|v| v.2.norm()).collect();
    Some(Evidence {
        t: b.release,
        n: moved.len(),
        p25: percentile(&mag, 25.),
        p50: median(&mag),
        coherent: V2::from(median_of(moved.iter().map(|v| v.2.into()))).norm(),
        background,
    })
}

/// When the classifier first supported a class, given (release, scores) in order.
pub fn category(scores: &[(f64, Vec<f32>)], cls: Class) -> Option<f64> {
    let labels = match cls {
        Class::Person => 6..7,
        Class::Bicycle | Class::Rider | Class::Motorcycle => 7..10,
        _ => 0..6,
    };
    let top = |s: &[f32]| s.iter().copied().fold(0f32, f32::max) as f64;
    scores.iter().find(|(_, s)| {
        let v = top(&s[labels.clone()]);
        v >= 0.045 && v >= 0.42 * top(s) && v > 1.5 * s[SIGN] as f64
    }).map(|s| s.0)
}

/// Fill `scores` of every candidate from crops of its clearest detections.
pub fn semantics(ws: &Space, actors: &mut [Actor], worker: &mut Worker) -> Result<()> {
    let mut todo = vec![];
    for (i, h) in actors.iter().enumerate().filter(|(_, h)| h.confirm.is_some()) {
        let mut last = [-100.; 6];
        for (j, r) in h.rows.iter().enumerate() {
            let spacing = if r.release - h.rows[0].release < 1.3 { 0.21 } else { 0.58 };
            if r.score >= 0.82 && r.t - last[r.cam] >= spacing {
                last[r.cam] = r.t;
                todo.push((r.cam, r.n, i, j));
            }
        }
    }
    if todo.is_empty() {
        return Ok(());
    }
    todo.sort();
    let batches: Vec<_> = todo.chunks(64).collect();
    let mut out = vec![];
    {
        let actors = &*actors;
        let requests = batches.iter().map(|part| {
            let frames: Vec<_> = part.chunk_by(|a, b| (a.0, a.1) == (b.0, b.1)).collect();
            let data = frames.par_iter().map(|g| {
                let m = photo(ws, g[0].0, g[0].1)?;
                Ok(g.iter().flat_map(|k| crop(&m, actors[k.2].rows[k.3].bb).data).collect::<Vec<u8>>())
            }).collect::<Result<Vec<_>>>()?.concat();
            Ok(Request { op: "classify", args: json!({"labels": PROMPTS.map(|p| format!("This is a photo of {p}.")), "size": CROP}), arrays: vec![Array::new(&[part.len(), CROP, CROP, 3], &data)] })
        });
        worker.stream(requests, |i, r| {
            let s = r.arrays.first().context("classifier returned nothing")?;
            ensure!(s.shape == [batches[i].len(), PROMPTS.len()], "classifier returned {:?} scores", s.shape);
            out.extend(s.f32()?.chunks(PROMPTS.len()).map(<[f32]>::to_vec));
            Ok(())
        })?;
    }
    let mut scored: Vec<_> = todo.into_iter().zip(out).map(|((_, _, i, j), s)| (i, j, s)).collect();
    scored.sort_by_key(|v| (v.0, v.1));
    for (i, j, s) in scored {
        let t = actors[i].rows[j].release;
        actors[i].scores.push((t, s));
    }
    Ok(())
}

/// Square crop around a box, letterboxed with its own border colours.
fn crop(m: &Rgb, b: [f64; 4]) -> Rgb {
    let side = |lo: f64, hi: f64, grow: f64, scale: f64, max: usize| {
        let (c, w) = ((lo + hi) / 2., (hi - lo) * grow + 4.);
        let [a, b] = [c - w * 0.5, c + w * 0.5].map(|v| (v * scale).clamp(0., max as f64) as usize);
        (a, b.max(a + 1).min(max) - a)
    };
    let (x, w) = side(b[0], b[2], 1.27, m.w as f64 / GRID.0 as f64, m.w);
    let (y, h) = side(b[1], b[3], 1.3, m.h as f64 / GRID.1 as f64, m.h);
    let k = CROP as f64 / w.max(h) as f64;
    let (nw, nh) = (((w as f64 * k) as usize).max(1), ((h as f64 * k) as usize).max(1));
    let c = resize_area(&m.crop(x, y, w, h), nw, nh);
    let (dx, dy) = ((CROP - nw) / 2, (CROP - nh) / 2);
    let mut o = Rgb::new(CROP, CROP, 3);
    for y in 0..CROP {
        for x in 0..CROP {
            o.px_mut(x, y).copy_from_slice(c.px(x.saturating_sub(dx).min(nw - 1), y.saturating_sub(dy).min(nh - 1)));
        }
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifier_must_support_the_class() {
        let s = |v: &[(usize, f32)]| {
            let mut s = vec![0.01; 16];
            v.iter().for_each(|(i, x)| s[*i] = *x);
            s
        };
        let car = vec![(1., s(&[(0, 0.3), (SIGN, 0.4)])), (2., s(&[(4, 0.5), (SIGN, 0.2)]))];
        assert_eq!(category(&car, Class::Car), Some(2.));
        assert_eq!(category(&car, Class::Person), None);
        assert_eq!(category(&[(1., s(&[(9, 0.2), (0, 0.5)]))], Class::Rider), None);
    }

    #[test]
    fn motion_needs_two_pairs_or_one_clear_one() {
        let e = |t, n, p25, background| Evidence { t, n, p25, p50: 9., coherent: 9., background };
        assert_eq!(release([e(1., 6, 2., None), e(1.5, 6, 2., Some(5.))].iter()), Some(1.5));
        assert_eq!(release([e(1., 6, 2., None), e(2.5, 6, 2., None)].iter()), None);
        assert_eq!(release([e(1., 12, 4., Some(1.)), e(2., 12, 4., None)].iter()), Some(2.));
    }
}
