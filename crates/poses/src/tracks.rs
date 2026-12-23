//! Corners followed from frame to frame in each camera (Lucas-Kanade).
use crate::motion::{Inputs, Schedule};
use anyhow::Result;
use ds_core::{
    cv::{erode, good_features, lk_error, lucas_kanade, resize_area, resize_nearest, Element, LkParams, LkPyramid},
    drive::{frame_path, Frames, Space},
    geom::Camera,
    img::{read_gray, Gray},
    npz::Npz,
    CAMS,
};
use rayon::prelude::*;

/// Observations of one camera; those of instant k are `ptr[k]..ptr[k + 1]`.
pub struct Tracks {
    pub id: Vec<u32>,
    /// Native pixels.
    pub uv: Vec<[f32; 2]>,
    pub ptr: Vec<usize>,
    pub total: usize,
}

/// Timeline samples half a metre or 0.16 s apart, and both sides of every start and end of a stop and of every
/// gap in the recording: a pose must not wait for the other side of a gap.
fn instants(t: &[f64], stop: &[bool], dist: &[f64]) -> Vec<usize> {
    let mut ix = vec![0];
    for i in 1..t.len() {
        let j = *ix.last().unwrap();
        let cut = |i: usize| stop[i] != stop[i - 1] || t[i] - t[i - 1] > 0.3;
        let border = cut(i) || i + 1 == t.len() || cut(i + 1);
        if border || (!stop[i] && (dist[i] - dist[j] >= 0.5 || t[i] - t[j] >= 0.16)) {
            ix.push(i);
        }
    }
    ix
}

pub fn schedule(ws: &Space, inp: &Inputs) -> Result<Schedule> {
    let (t, stop) = (&inp.tl.t, &inp.stop);
    let v: Vec<f64> = inp.tl.speed.iter().map(|v| v.abs()).collect();
    let mut dist = vec![0.];
    for i in 1..t.len() {
        dist.push(dist[i - 1] + (t[i] - t[i - 1]) * (v[i - 1] + v[i]) * 0.5);
    }
    let ix = instants(t, stop, &dist);
    let frames = CAMS.iter().map(|c| Frames::load(ws, c)).collect::<Result<Vec<_>>>()?;
    let near: Vec<_> = ix.iter().map(|&i| std::array::from_fn::<_, 6, _>(|c| frames[c].nearest(t[i]))).collect();
    let s = Schedule {
        t: ix.iter().map(|&i| t[i]).collect(),
        ns: near.iter().map(|r| r.map(|f| f.n)).collect(),
        tc: near.iter().map(|r| r.map(|f| f.t)).collect(),
        stop: ix.iter().map(|&i| stop[i]).collect(),
        distance: ix.iter().map(|&i| dist[i]).collect(),
        ix,
    };
    s.save(ws)?;
    Ok(s)
}

/// New corners where a 10 x 6 grid cell holds fewer than six points, so that every part of the
/// picture stays represented.
fn detect(m: &Gray, mask: &Gray, p: &[[f32; 2]]) -> Vec<[f32; 2]> {
    const N: [usize; 2] = [10, 6];
    let cell = |v: f32, n: usize, size: usize| ((v * n as f32 / size as f32) as usize).min(n - 1);
    let mut count = [0usize; N[0] * N[1]];
    let mut free = mask.clone();
    for q in p {
        count[cell(q[1], N[1], m.h) * N[0] + cell(q[0], N[0], m.w)] += 1;
        let (x, y) = (q[0] as usize, q[1] as usize);
        for j in y.saturating_sub(8)..(y + 9).min(m.h) {
            for i in x.saturating_sub(8)..(x + 9).min(m.w) {
                if i.abs_diff(x).pow(2) + j.abs_diff(y).pow(2) <= 68 {
                    free.px_mut(i, j)[0] = 0;
                }
            }
        }
    }
    let tiles: Vec<usize> = (0..count.len()).filter(|&t| count[t] < 6).collect();
    tiles
        .par_iter()
        .flat_map_iter(|&t| {
            let (tx, ty) = (t % N[0], t / N[0]);
            let (a, b) = (tx * m.w / N[0], (tx + 1) * m.w / N[0]);
            let (u, v) = (ty * m.h / N[1], (ty + 1) * m.h / N[1]);
            let crop = |g: &Gray| g.crop(a, u, b - a, v - u);
            good_features(&crop(m), 9 - count[t], 0.016, 9., Some(&crop(&free)), 5)
                .into_iter()
                .map(move |q| [q[0] + a as f32, q[1] + u as f32])
        })
        .collect()
}

fn camera(ws: &Space, cam: &Camera, ci: usize, s: &Schedule) -> Result<Tracks> {
    let w = if ci == 0 { 1448 } else { 960 };
    let h = (cam.height as f64 * w as f64 / cam.width as f64).round_ties_even() as usize;
    let scale = [cam.width as f32 / w as f32, cam.height as f32 / h as f32];
    let mask = Gray::from_vec(cam.width, cam.height, 1, cam.mask.iter().map(|&v| v as u8 * 255).collect());
    let mask = erode(&resize_nearest(&mask, w, h), &Element::rect(9, 9));
    let forward = LkParams { win: 21, levels: 3, iters: 20, eps: 0.018 };
    let backward = LkParams { win: 19, levels: 2, iters: 15, eps: 0.03 };
    let mut out = Tracks { id: vec![], uv: vec![], ptr: vec![0], total: 0 };
    let mut prev: Option<LkPyramid> = None;
    let (mut p, mut v, mut id): (Vec<[f32; 2]>, Vec<[f32; 2]>, Vec<u32>) = Default::default();
    for k in 0..s.ns.len() {
        let m = read_gray(&frame_path(ws, &cam.name, s.ns[k][ci]))?;
        let m = if (m.w, m.h) == (w, h) { m } else { resize_area(&m, w, h) };
        let pyr = LkPyramid::new(&m, 3, 21);
        let dt = if k > 0 { s.tc[k][ci] - s.tc[k - 1][ci] } else { 0. };
        let follow = dt > 0. && dt < 0.53 && s.distance[k] - s.distance[k - 1] < 4.;
        let old = (std::mem::take(&mut p), std::mem::take(&mut v), std::mem::take(&mut id));
        if let (true, Some(prev)) = (follow, &prev) {
            let dt = dt as f32;
            let step = dt.min(0.18);
            let guess: Vec<_> = old.0.iter().zip(&old.1).map(|(p, v)| [p[0] + v[0] * step, p[1] + v[1] * step]).collect();
            let end = lucas_kanade(prev, &pyr, &old.0, Some(&guess), &forward);
            let kept: Vec<usize> = (0..end.len()).filter(|&i| end[i].is_some()).collect();
            let (from, to): (Vec<_>, Vec<_>) = kept.iter().map(|&i| (old.0[i], end[i].unwrap())).unzip();
            let back = lucas_kanade(&pyr, prev, &to, Some(&from), &backward);
            let good: Vec<bool> = (0..to.len())
                .into_par_iter()
                .map(|i| {
                    let (a, q) = (from[i], to[i]);
                    let inside = q[0] > 4. && q[0] < w as f32 - 5. && q[1] > 4. && q[1] < h as f32 - 5.;
                    inside
                        && back[i].is_some_and(|b| (b[0] - a[0]).hypot(b[1] - a[1]) < 0.8)
                        && mask.at(q[0] as usize, q[1] as usize) > 0
                        && lk_error(prev, &pyr, a, q, 21) < 26.
                })
                .collect();
            for i in (0..to.len()).filter(|&i| good[i]) {
                p.push(to[i]);
                v.push([(to[i][0] - from[i][0]) / dt, (to[i][1] - from[i][1]) / dt]);
                id.push(old.2[kept[i]]);
            }
        }
        for q in detect(&m, &mask, &p) {
            p.push(q);
            v.push([0.; 2]);
            id.push(out.total as u32);
            out.total += 1;
        }
        out.id.extend(&id);
        out.uv.extend(p.iter().map(|q| [(q[0] + 0.5) * scale[0], (q[1] + 0.5) * scale[1]]));
        out.ptr.push(out.id.len());
        prev = Some(pyr);
    }
    println!("{}: {} tracks, {} observations", cam.name, out.total, out.id.len());
    Ok(out)
}

pub fn run(ws: &Space, cams: &[&Camera], s: &Schedule) -> Result<Vec<Tracks>> {
    cams.par_iter().enumerate().map(|(i, c)| camera(ws, c, i, s)).collect()
}

impl Schedule {
    pub fn save(&self, ws: &Space) -> Result<()> {
        let n = self.ix.len();
        let int = |v: Vec<usize>| -> Vec<i64> { v.into_iter().map(|v| v as i64).collect() };
        let stop: Vec<bool> = self.stop.clone();
        Npz::default()
            .with("ix", &[n], &int(self.ix.clone()))
            .with("t", &[n], &self.t)
            .with("ns", &[n, 6], &int(self.ns.concat()))
            .with("tc", &[n, 6], &self.tc.concat())
            .with("stop", &[n], &stop)
            .with("distance", &[n], &self.distance)
            .save(&ws.at("work/poses/schedule.npz"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_sides_of_a_gap_are_instants() {
        // 4 m/s at 36 Hz; a minute of recording is missing after sample 40.
        let t: Vec<f64> = (0..80).map(|i| i as f64 / 36. + if i > 40 { 60. } else { 0. }).collect();
        let dist: Vec<f64> = t.iter().map(|t| 4. * t).collect();
        let ix = instants(&t, &[false; 80], &dist);
        assert!(ix.contains(&40) && ix.contains(&41) && ix.len() < 30, "{ix:?}");
    }
}
