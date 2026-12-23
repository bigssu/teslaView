//! Landmarks seen by several cameras and from far apart, from RootSIFT matches.
use crate::motion::{Inputs, Schedule};
use anyhow::Result;
use ds_core::{
    cv::{resize_area, resize_nearest},
    drive::{frame_path, Space},
    geom::Camera,
    img::{read_gray, Gray},
};
use ds_features::{extract, join, verified, Features};
use rayon::prelude::*;
use std::collections::BTreeSet;

/// One sighting: instant, camera, native pixels.
pub type Sight = (u32, u8, [f32; 2]);

const MAX: usize = 2048;

/// (camera, later camera, instants between the pictures). Neighbouring views meet a landmark at
/// different times.
const LINKS: [(usize, usize, &[isize]); 10] = [
    (0, 2, &[0, 1, 3, 6, 10, 15]),
    (0, 3, &[0, 1, 3, 6, 10, 15]),
    (0, 4, &[2, 5, 9, 14]),
    (0, 5, &[2, 5, 9, 14]),
    (2, 4, &[-1, 0, 1, 3, 6]),
    (3, 5, &[-1, 0, 1, 3, 6]),
    (4, 1, &[-1, 0, 1, 3, 7]),
    (5, 1, &[-1, 0, 1, 3, 7]),
    (2, 1, &[2, 5, 9]),
    (3, 1, &[2, 5, 9]),
];

pub fn run(ws: &Space, cams: &[&Camera], inp: &Inputs, s: &Schedule) -> Result<Vec<Vec<Sight>>> {
    let mut sel = vec![0];
    for k in 1..s.ix.len() {
        let j = *sel.last().unwrap();
        let d = s.distance[k] - s.distance[j];
        let far = (inp.tl.speed[s.ix[k]].abs() * 0.26).clamp(1.05, 4.2);
        if !s.stop[k] && (d >= far || (d > 0.55 && s.t[k] - s.t[j] > 0.85)) {
            sel.push(k);
        }
    }
    let size = |c: &Camera| (1200, (c.height as f64 * 1200. / c.width as f64).round_ties_even() as usize);
    let masks: Vec<Gray> = cams
        .iter()
        .map(|c| resize_nearest(&Gray::from_vec(c.width, c.height, 1, c.mask.iter().map(|&v| v as u8 * 255).collect()), size(c).0, size(c).1))
        .collect();
    let feats = (0..sel.len() * 6)
        .into_par_iter()
        .map(|i| {
            let (k, c) = (sel[i / 6], i % 6);
            let (w, h) = size(cams[c]);
            let m = resize_area(&read_gray(&frame_path(ws, &cams[c].name, s.ns[k][c]))?, w, h);
            let scale = [cams[c].width as f64 / w as f64, cams[c].height as f64 / h as f64];
            Ok(extract(&m, &masks[c], 1600, scale))
        })
        .collect::<Result<Vec<Features>>>()?;
    let mut pairs = BTreeSet::new();
    let mut add = |i: usize, q: isize, c: usize| {
        if (0..sel.len() as isize).contains(&q) {
            let j = 6 * q as usize + c;
            if i != j && (s.t[sel[i / 6]] - s.t[sel[q as usize]]).abs() < 12. {
                pairs.insert((i.min(j), i.max(j)));
            }
        }
    };
    for q in 0..sel.len() {
        for c in 0..6 {
            [1, 2, 4].iter().for_each(|o| add(6 * q + c, q as isize + o, c));
        }
        for (a, b, offs) in LINKS {
            offs.iter().for_each(|o| add(6 * q + a, q as isize + o, b));
        }
    }
    let pairs: Vec<_> = pairs.into_iter().collect();
    let mut edges: Vec<(usize, usize, Vec<[u32; 2]>)> = pairs
        .par_iter()
        .map(|&(i, j)| (i, j, verified(&feats[i], &feats[j], 0.75, 3., 650)))
        .filter(|e| !e.2.is_empty())
        .collect();
    // Merge the surest links first: same camera, short time, many matches.
    edges.sort_by_key(|(i, j, m)| (i % 6 != j % 6, j / 6 - i / 6, usize::MAX - m.len()));
    let node = |i: usize, k: u32| i * MAX + k as usize;
    let tracks = join(feats.len(), MAX, edges.iter().flat_map(|(i, j, m)| m.iter().map(move |[a, b]| (node(*i, *a), node(*j, *b)))));
    let out: Vec<Vec<Sight>> = tracks
        .into_iter()
        .filter(|t| t.len() >= 4 && t.iter().any(|n| (n / MAX) % 6 != (t[0] / MAX) % 6))
        .map(|t| {
            let mut v: Vec<Sight> = t
                .iter()
                .map(|n| (sel[n / MAX / 6] as u32, (n / MAX % 6) as u8, feats[n / MAX].p[n % MAX]))
                .collect();
            v.sort_by_key(|o| o.0);
            v
        })
        .collect();
    println!("wide: {} pictures, {} links, {} landmarks across cameras", feats.len(), edges.len(), out.len());
    Ok(out)
}
