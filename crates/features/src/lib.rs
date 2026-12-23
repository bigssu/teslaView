//! RootSIFT features and verified matches between pictures.
pub mod epipolar;
mod sift;

use ds_core::img::Gray;
use std::collections::HashSet;

/// Features of one picture. `p` are positions in the pixels of the native picture.
#[derive(Clone, Debug, Default)]
pub struct Features {
    pub p: Vec<[f32; 2]>,
    pub d: Vec<[u8; 128]>,
}

/// Up to `max` features of `m`, a native picture resized by 1 / `scale`, where `mask` is set.
pub fn extract(m: &Gray, mask: &Gray, max: usize, scale: [f64; 2]) -> Features {
    let mut out = Features::default();
    let mut seen = HashSet::new();
    for (pt, d) in sift::detect(m, mask, max, 0.016, 12.) {
        let p = [0, 1].map(|k| (pt[k] as f64 + 0.5) * scale[k]);
        // One feature per half pixel; a second orientation at the same place adds nothing.
        if seen.insert(p.map(|v| (v * 2.).round_ties_even() as i32)) {
            let sum: f32 = d.iter().sum::<f32>().max(1.);
            out.p.push(p.map(|v| v as f32));
            out.d.push(d.map(|v| (255. * (v / sum).sqrt()).round_ties_even() as u8));
        }
    }
    out
}

fn distance(a: &[u8; 128], b: &[u8; 128]) -> i32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| {
            let d = *x as i16 - *y as i16;
            d as i32 * d as i32
        })
        .sum()
}

/// Which entries exceed the descriptor's mean.
fn signature(d: &[u8; 128]) -> u128 {
    let sum: u32 = d.iter().map(|v| *v as u32).sum();
    d.iter().enumerate().fold(0, |s, (i, v)| s | ((*v as u32 * 128 > sum) as u128) << i)
}

/// Pairs (index in a, index in b) whose nearest neighbour is clearly closer than the second one.
/// Full distances are computed only for the entries of b with the most similar signatures.
pub fn matches(a: &Features, b: &Features, ratio: f32) -> Vec<[u32; 2]> {
    const CANDIDATES: usize = 48;
    let mut out = vec![];
    if b.d.len() < 2 {
        return out;
    }
    let codes: Vec<u128> = b.d.iter().map(signature).collect();
    let mut bits = vec![0u8; codes.len()];
    for (i, d) in a.d.iter().enumerate() {
        let code = signature(d);
        let mut count = [0usize; 129];
        for (n, c) in bits.iter_mut().zip(&codes) {
            *n = (c ^ code).count_ones() as u8;
            count[*n as usize] += 1;
        }
        let mut seen = 0;
        let limit = count.iter().position(|n| {
            seen += n;
            seen >= CANDIDATES
        });
        let limit = limit.unwrap_or(128) as u8;
        let (mut best, mut second, mut at) = (i32::MAX, i32::MAX, 0);
        for (j, _) in bits.iter().enumerate().filter(|(_, n)| **n <= limit) {
            let s = distance(d, &b.d[j]);
            if s < best {
                (second, best, at) = (best, s, j);
            } else if s < second {
                second = s;
            }
        }
        if (best as f32) < ratio * ratio * second as f32 {
            out.push([i as u32, at as u32]);
        }
    }
    out
}

/// Ratio-test matches that agree with one epipolar geometry; at least 9, or none.
pub fn verified(a: &Features, b: &Features, ratio: f32, threshold: f64, iterations: usize) -> Vec<[u32; 2]> {
    let m = matches(a, b, ratio);
    let side = |f: &Features, k: usize| -> Vec<[f64; 2]> { m.iter().map(|v| f.p[v[k] as usize].map(|c| c as f64)).collect() };
    let keep = epipolar::inliers(&side(a, 0), &side(b, 1), threshold, iterations);
    let out: Vec<_> = m.iter().zip(keep).filter(|(_, k)| *k).map(|(v, _)| *v).collect();
    if out.len() < 9 {
        vec![]
    } else {
        out
    }
}

/// Tracks of two or more features from matched pairs of feature numbers, the surest pairs first.
/// Picture i holds the numbers i * per..(i + 1) * per. A pair that would give a track two features
/// in one picture is ignored.
pub fn join(pictures: usize, per: usize, pairs: impl Iterator<Item = (usize, usize)>) -> Vec<Vec<usize>> {
    let mut parent: Vec<u32> = (0..(pictures * per) as u32).collect();
    let mut tracks: Vec<Vec<usize>> = vec![vec![]; pictures * per];
    fn root(p: &mut [u32], mut i: usize) -> usize {
        while p[i] as usize != i {
            p[i] = p[p[i] as usize];
            i = p[i] as usize;
        }
        i
    }
    for (u, v) in pairs {
        let (mut x, mut y) = (root(&mut parent, u), root(&mut parent, v));
        if x == y {
            continue;
        }
        for n in [x, y] {
            if tracks[n].is_empty() {
                tracks[n].push(n);
            }
        }
        if tracks[x].iter().any(|p| tracks[y].iter().any(|q| p / per == q / per)) {
            continue;
        }
        if tracks[x].len() < tracks[y].len() {
            (x, y) = (y, x);
        }
        parent[y] = x as u32;
        let moved = std::mem::take(&mut tracks[y]);
        tracks[x].extend(moved);
    }
    tracks.into_iter().filter(|t| t.len() > 1).collect()
}
