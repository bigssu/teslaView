//! Exposure and lens shading of the six cameras, from the same road seen at the same time by
//! several cameras or a moment later by one (port of pipeline/photo).
use crate::plane::RoadView;
use anyhow::{ensure, Context, Result};
use ds_core::{
    cv::{dilate, gaussian_n, resize_nearest, Element},
    drive::{frame_path, Frames, Space, Timeline},
    geom::{Camera, Rig, Trajectory, V2},
    img::{read_ids, read_reduced, Gray},
    npz::Npz,
    photo::{basis, Photometry, Shade, BASIS},
    util::{interp, median},
    CAMS,
};
use ds_poses::cameras;
use ds_solve::skyline::Skyline;
use nalgebra::{Matrix6, SMatrix};
use rayon::prelude::*;
use std::path::PathBuf;

/// Moments the ground layers and the exposure model are built from (`work/photo/schedule.npz`).
#[derive(Clone)]
pub struct Packets {
    pub t: Vec<f64>,
    pub ix: Vec<usize>,
    /// Frame number and time of the nearest picture of every camera.
    pub ns: Vec<[usize; 6]>,
    pub tc: Vec<[f64; 6]>,
    /// When the last of these pictures and its causal pose were known.
    pub ready: Vec<f64>,
    pub still: Vec<bool>,
    /// Travelled distance.
    pub ds: Vec<f64>,
}

impl Packets {
    fn new(ws: &Space, cams: &[&Camera]) -> Result<Self> {
        let tl = Timeline::load(ws)?;
        // Negative in reverse.
        let (t, v) = (&tl.t, tl.speed.iter().map(|v| v.abs()).collect::<Vec<_>>());
        let mut ds = vec![0.; t.len()];
        for i in 1..t.len() {
            ds[i] = ds[i - 1] + (v[i] + v[i - 1]) * 0.5 * (t[i] - t[i - 1]);
        }
        let still = |i: usize| v[i] < 0.2;
        let mut ix = vec![0];
        for i in 1..t.len() {
            let j = ix[ix.len() - 1];
            let due = if still(i) { t[i] - t[j] >= 0.25 } else { ds[i] - ds[j] >= (v[i] / 9.).max(0.5) || t[i] - t[j] >= 0.28 };
            if i == t.len() - 1 || still(i) != still(j) || due {
                ix.push(i);
            }
        }
        let (mut ns, mut tc) = (vec![[0; 6]; ix.len()], vec![[0.; 6]; ix.len()]);
        let mut last = vec![-1f64; ix.len()];
        for (c, cam) in cams.iter().enumerate() {
            let f = Frames::load(ws, &cam.name)?.0;
            for (k, &i) in ix.iter().enumerate() {
                let q = f.partition_point(|f| f.t < t[i]).clamp(1.min(f.len() - 1), f.len() - 1);
                let q = q - (q > 0 && (f[q - 1].t - t[i]).abs() < (f[q].t - t[i]).abs()) as usize;
                (ns[k][c], tc[k][c]) = (f[q].n, f[q].t);
                last[k] = last[k].max(f[q].t + cam.time_offset_s + 0.5 * cam.rs_readout_s.abs());
            }
        }
        let lag = ds_core::npz::read_npy(&ws.at("work/road/causal-lag.npy"))?.f64()?;
        ensure!(lag.len() == t.len(), "work/road/causal-lag.npy does not match the timeline");
        let mut ready: Vec<f64> = last
            .iter()
            .map(|&v| {
                let m = t.partition_point(|x| *x < v).min(t.len() - 1);
                let p = m.saturating_sub(1);
                v.max(t[m] + lag[m]).max(t[p] + lag[p])
            })
            .collect();
        (1..ready.len()).for_each(|i| ready[i] = ready[i].max(ready[i - 1]));
        Ok(Self { t: ix.iter().map(|&i| t[i]).collect(), ns, tc, ready, still: ix.iter().map(|&i| still(i)).collect(), ds: ix.iter().map(|&i| ds[i]).collect(), ix })
    }

    pub fn load(ws: &Space) -> Result<Self> {
        let z = Npz::open(&ws.at("work/photo/schedule.npz"))?;
        let int = |k: &str| -> Result<Vec<usize>> { Ok(z.i64(k)?.into_iter().map(|v| v as usize).collect()) };
        Ok(Self {
            t: z.f64("t")?,
            ix: int("ix")?,
            ns: int("ns")?.as_chunks().0.to_vec(),
            tc: z.f64("tc")?.as_chunks().0.to_vec(),
            ready: z.f64("ready")?,
            still: z.i64("still")?.into_iter().map(|v| v != 0).collect(),
            ds: z.f64("ds")?,
        })
    }

    pub fn npz(&self) -> Npz {
        let n = self.t.len();
        let int = |v: &[usize]| v.iter().map(|v| *v as i64).collect::<Vec<_>>();
        Npz::default()
            .with("t", &[n], &self.t)
            .with("ix", &[n], &int(&self.ix))
            .with("ns", &[n, 6], &int(self.ns.as_flattened()))
            .with("tc", &[n, 6], self.tc.as_flattened())
            .with("ready", &[n], &self.ready)
            .with("still", &[n], &self.still)
            .with("ds", &[n], &self.ds)
    }
}

/// `masks/<kind>/<cam>/<n>.png`
pub fn mask_path(ws: &Space, kind: &str, cam: &str, n: usize) -> PathBuf {
    ws.at(format!("masks/{kind}/{cam}/{n:06}.png"))
}

/// Masks of a picture at size `w` x `h`: moving or sky pixels (with a margin), and road pixels.
/// None when that mask was not computed for this picture.
pub fn read_masks(ws: &Space, cam: &str, n: usize, w: usize, h: usize) -> Result<(Option<Gray>, Option<Gray>)> {
    let read = |kind: &str| -> Result<Option<Gray>> {
        let p = mask_path(ws, kind, cam, n);
        Ok(if p.is_file() { Some(read_ids(&p)?.map(|v| (v != 0) as u8)) } else { None })
    };
    let mut bad: Option<Gray> = None;
    for kind in ["dyn", "sky"] {
        if let Some(m) = read(kind)? {
            let m = resize_nearest(&dilate(&m, &Element::rect(5, 5)), w, h);
            match &mut bad {
                Some(b) => b.data.iter_mut().zip(&m.data).for_each(|(a, b)| *a |= b),
                None => bad = Some(m),
            }
        }
    }
    Ok((bad, read("road")?.map(|m| resize_nearest(&m, w, h))))
}

/// Colour of a point of the road (0.8 m grid) in one picture.
#[derive(Clone, Copy)]
struct Sample {
    cell: [i32; 2],
    k: u32,
    c: u8,
    /// Position as a fraction of the picture.
    u: [f32; 2],
    /// Logarithm of the colour.
    rgb: [f64; 3],
}

/// Colours of the road around the car in every picture, for the live and the whole-drive trajectory.
fn collect(ws: &Space, cams: &[&Camera], s: &Packets) -> Result<[Vec<Sample>; 2]> {
    let tr = [Trajectory::load(&ws.at("poses/ego_causal.npz"))?, Trajectory::load(&ws.at("poses/ego.npz"))?];
    let one = |i: usize| -> Result<[Vec<Sample>; 2]> {
        let (k, c) = (i / 6, i % 6);
        let (cam, n, tf) = (cams[c], s.ns[k][c], s.tc[k][c]);
        let im = read_reduced(&frame_path(ws, CAMS[c], n), 4)?;
        let (w, h) = (im.w, im.h);
        let blur = gaussian_n(&im.map(|v| v as f32), 7, 1.4).map(|v| v.round_ties_even() as u8);
        let (bad, road) = read_masks(ws, CAMS[c], n, w, h)?;
        let mut out = [vec![], vec![]];
        for (tr, out) in tr.iter().zip(&mut out) {
            let e = tr.world_ego(cam.row_time(tf, cam.height as f64 / 2.));
            let view = RoadView::new(cam, tr, tf);
            let p = e.p.xy();
            let [x, y] = [p.x, p.y].map(|v| ((v - 12.) / 0.8).floor() as i32..=((v + 12.) / 0.8).ceil() as i32);
            for cell in y.flat_map(|y| x.clone().map(move |x| [x, y])) {
                let pos = V2::new(cell[0] as f64, cell[1] as f64) * 0.8;
                let side = (pos - p).dot(&e.r.fixed_view::<2, 1>(0, 1));
                if side.abs() >= 5.8 || (pos - p).norm() >= 11.7 {
                    continue;
                }
                let (uv, ok, _) = view.project(pos, 12.);
                if !ok {
                    continue;
                }
                let u = [uv.x / cam.width as f64, uv.y / cam.height as f64];
                let ix = (u[0] * w as f64 - 0.5).round_ties_even().clamp(0., w as f64 - 1.) as usize;
                let iy = (u[1] * h as f64 - 0.5).round_ties_even().clamp(0., h as f64 - 1.) as usize;
                let (rgb, raw) = (blur.px(ix, iy), im.px(ix, iy));
                let (lo, hi) = (rgb[0].min(rgb[1]).min(rgb[2]), rgb[0].max(rgb[1]).max(rgb[2]));
                // Even, well exposed and nearly grey.
                let flat = raw.iter().zip(rgb).all(|(a, b)| a.abs_diff(*b) < 15);
                let free = bad.as_ref().is_none_or(|m| m.at(ix, iy) == 0) && road.as_ref().is_none_or(|m| m.at(ix, iy) != 0);
                if lo > 22 && hi < 222 && hi - lo < 65 && flat && free {
                    out.push(Sample { cell, k: k as u32, c: c as u8, u: u.map(|v| v as f32), rgb: std::array::from_fn(|q| (rgb[q] as f64).ln()) });
                }
            }
        }
        Ok(out)
    };
    let parts = (0..6 * s.t.len()).into_par_iter().map(one).collect::<Result<Vec<_>>>()?;
    let mut out = [vec![], vec![]];
    for p in parts {
        p.into_iter().zip(&mut out).for_each(|(p, o)| o.extend(p));
    }
    for o in &mut out {
        o.sort_by_key(|s| (s.cell, s.k, s.c));
    }
    Ok(out)
}

/// Sparse shading basis: the eight polynomials and the few hats around the position.
struct Row {
    n: usize,
    ix: [u8; 13],
    v: [f64; 13],
}

impl Row {
    fn new(u: [f32; 2]) -> Self {
        let b = basis(u.map(|v| v as f64));
        let mut r = Row { n: 0, ix: [0; 13], v: [0.; 13] };
        for i in (0..BASIS).filter(|&i| i < 8 || b[i] != 0.) {
            (r.ix[r.n], r.v[r.n]) = (i as u8, b[i]);
            r.n += 1;
        }
        r
    }
    fn dot(&self, v: &Shade) -> [f64; 3] {
        std::array::from_fn(|c| (0..self.n).map(|i| self.v[i] * v[self.ix[i] as usize][c]).sum())
    }
}

/// Colours of the road and which of them show the same place.
struct Observations {
    m: Vec<Sample>,
    rows: Vec<Row>,
    /// Consecutive sightings of a cell, and every third one with the first. Later sighting first.
    /// An eighth of the cells is left out.
    pairs: Vec<[usize; 2]>,
}

impl Observations {
    fn new(m: Vec<Sample>) -> Self {
        let mut pairs = vec![];
        let mut a = 0;
        for g in m.chunk_by(|a, b| a.cell == b.cell) {
            let [x, y] = g[0].cell.map(|v| v as i64);
            if (x * 31 + y * 97).rem_euclid(8) != 0 {
                pairs.extend((a + 1..a + g.len()).map(|i| [i, i - 1]));
                pairs.extend((a + 2..a + g.len()).step_by(3).map(|i| [i, a]));
            }
            a += g.len();
        }
        let rows = m.par_iter().map(|s| Row::new(s.u)).collect();
        Self { m, rows, pairs }
    }

    /// Robust fit of gains (every 0.65 s, linear between) and one shading profile per camera, over
    /// packets up to `end`. Returns the gain at every packet up to `end` and the shading.
    fn solve(&self, pairs: &[[usize; 2]], t: &[f64], end: usize, prior: f64) -> Result<(Vec<[[f64; 3]; 6]>, [Shade; 6])> {
        let mut knots = vec![t[0]];
        for i in 1.. {
            let v = t[0] + i as f64 * 0.65;
            if v >= t[end] {
                break;
            }
            knots.push(v);
        }
        if t[end] > t[0] {
            knots.push(t[end]);
        }
        let nn = knots.len();
        let ng = 6 * nn;
        let len = ng + 6 * BASIS;
        let at: Vec<(usize, usize, f64)> = t[..=end]
            .iter()
            .map(|&t| {
                let b = (knots.partition_point(|v| *v <= t) - 1).min(nn.saturating_sub(2));
                let u = (b + 1).min(nn - 1);
                (b, u, (t - knots[b]) / (knots[u] - knots[b]).max(1e-8))
            })
            .collect();
        // Non-zeros of an equation: the two sightings with opposite signs.
        let row = |[i, j]: [usize; 2], out: &mut Vec<(usize, f64)>| {
            out.clear();
            for (i, sign) in [(i, 1.), (j, -1.)] {
                let (s, r) = (&self.m[i], &self.rows[i]);
                let (c, (b, up, u)) = (s.c as usize, at[(s.k as usize).min(end)]);
                out.extend([(6 * b + c, sign * (1. - u)), (6 * up + c, sign * u)]);
                out.extend((0..r.n).map(|q| (ng + BASIS * c + r.ix[q] as usize, sign * r.v[q])));
            }
        };
        let mut start: Vec<usize> = (0..ng).map(|i| i.saturating_sub(6)).chain(std::iter::repeat_n(0, 6 * BASIS)).collect();
        let mut buf = vec![];
        for p in pairs {
            row(*p, &mut buf);
            let lo = buf.iter().map(|e| e.0).min().unwrap();
            buf.iter().for_each(|e| start[e.0] = start[e.0].min(lo));
        }
        let shade = [5., 5., 7., 7., 8., 12., 12., 13.];
        let damp = |i: usize| if i == 0 { 1e4 } else if i < ng { 0.68 } else { *shade.get((i - ng) % BASIS).unwrap_or(&prior) };
        let mut x = vec![[0.; 3]; len];
        let mut w = vec![1.; pairs.len()];
        for _ in 0..4 {
            // A fixed split keeps the sums independent of the number of threads.
            let size = pairs.len().div_ceil(8).max(1);
            let parts: Vec<(Skyline, Vec<[f64; 3]>)> = pairs
                .par_chunks(size)
                .zip(w.par_chunks(size))
                .map(|(pairs, w)| {
                    let (mut h, mut g, mut buf) = (Skyline::zeros(start.clone()), vec![[0.; 3]; len], vec![]);
                    for (p, w) in pairs.iter().zip(w) {
                        row(*p, &mut buf);
                        let y: [f64; 3] = std::array::from_fn(|c| self.m[p[1]].rgb[c] - self.m[p[0]].rgb[c]);
                        for &(i, a) in &buf {
                            (0..3).for_each(|c| g[i][c] += w * a * y[c]);
                            let r = &mut h.rows[i];
                            let s = start[i];
                            buf.iter().filter(|(j, _)| *j <= i).for_each(|(j, b)| r[j - s] += w * a * b);
                        }
                    }
                    (h, g)
                })
                .collect();
            let mut h = Skyline::zeros(start.clone());
            let mut g = vec![[0.; 3]; len];
            for i in 0..len {
                *h.at(i, i) += damp(i).powi(2);
                if (6..ng).contains(&i) {
                    // Gains change slowly.
                    *h.at(i, i) += 16.;
                    *h.at(i - 6, i - 6) += 16.;
                    *h.at(i, i - 6) -= 16.;
                }
            }
            for (p, q) in &parts {
                h.rows.iter_mut().zip(&p.rows).for_each(|(a, b)| a.iter_mut().zip(b).for_each(|(a, b)| *a += b));
                g.as_flattened_mut().iter_mut().zip(q.as_flattened()).for_each(|(a, b)| *a += b);
            }
            h.factor().context("exposure fit")?;
            for c in 0..3 {
                let mut b: Vec<f64> = g.iter().map(|g| g[c]).collect();
                h.solve(&mut b);
                x.iter_mut().zip(b).for_each(|(x, b)| x[c] = b);
            }
            for (w, p) in w.iter_mut().zip(pairs) {
                row(*p, &mut buf);
                let e: [f64; 3] = std::array::from_fn(|c| (buf.iter().map(|(i, a)| a * x[*i][c]).sum::<f64>() - self.m[p[1]].rgb[c] + self.m[p[0]].rgb[c]).abs());
                let mid = e[0].max(e[1]).min(e[0].min(e[1]).max(e[2]));
                *w = 1. / (1. + (mid / 0.063).powi(2)).sqrt();
            }
        }
        let mut gain = vec![[[0.; 3]; 6]; end + 1];
        for c in 0..6 {
            for q in 0..3 {
                let v: Vec<f64> = (0..nn).map(|k| x[6 * k + c][q]).collect();
                gain.iter_mut().zip(t).for_each(|(g, t)| g[c][q] = interp(*t, &knots, &v));
            }
        }
        Ok((gain, std::array::from_fn(|c| std::array::from_fn(|i| x[ng + BASIS * c + i]))))
    }
}

fn model(cams: &[&Camera], s: &Packets, gain: Vec<[[f64; 3]; 6]>, shade: Vec<[Shade; 6]>, epoch: Vec<usize>, live: bool) -> Photometry {
    Photometry {
        sizes: std::array::from_fn(|c| [cams[c].width as f64, cams[c].height as f64]),
        ns: s.ns.clone(),
        t: s.t.clone(),
        ready: s.ready.clone(),
        gain,
        shade,
        epoch,
        live,
    }
}

/// Gains and shading known at every packet from past pictures: gains follow from the overlap of
/// each packet, and a fit of everything so far repeatedly restores what overlaps cannot observe.
fn live(cams: &[&Camera], s: &Packets, o: &Observations) -> Result<Photometry> {
    let n = s.t.len();
    let mut pairs = o.pairs.clone();
    pairs.sort_by_key(|p| o.m[p[0]].k);
    let ends: Vec<usize> = (0..=n).map(|k| pairs.partition_point(|p| (o.m[p[0]].k as usize) < k)).collect();
    let mut shade = vec![[[[0.; 3]; BASIS]; 6]];
    let (mut epoch, mut gain) = (vec![0; n], vec![[[0.; 3]; 6]; n]);
    let (mut prior, mut fitted) = ([[0.; 3]; 6], -10.);
    for m in 1..n {
        let mut prev = gain[m - 1];
        let since = s.t[m] - fitted;
        // shortcut: on a route with loops each fit costs more than the last, so long drives refit less often; keep the
        // factorised past instead if drives beyond 10 minutes matter.
        let wait = if s.ds[m] < 160. { 1.25 } else { 3f64.max(0.03 * (s.t[m] - s.t[0])) };
        if ends[m] >= 150 && since > wait && (!s.still[m] || since > 12.) {
            // A long stop repeats the same picture: thin it out.
            let past: Vec<[usize; 2]> = pairs[..ends[m]].iter().copied().filter(|p| !s.still[o.m[p[0]].k as usize] || o.m[p[0]].k.is_multiple_of(8)).collect();
            let used: Vec<[usize; 2]> = past.iter().copied().step_by((past.len() / 38_000).max(1)).collect();
            let (g, v) = o.solve(&used, &s.t, m - 1, if s.ds[m] > 35. { 12. } else { 28. })?;
            prior = g[m - 1];
            prev = prior;
            shade.push(v);
            fitted = s.t[m];
        }
        epoch[m] = shade.len() - 1;
        let new = &pairs[ends[m]..ends[m + 1]];
        let shaded = |i: usize| {
            let (r, d) = (&o.m[i], o.rows[i].dot(&shade[epoch[o.m[i].k as usize]][o.m[i].c as usize]));
            std::array::from_fn::<f64, 3, _>(|q| r.rgb[q] + d[q])
        };
        // Difference each pair leaves for the gains of this packet.
        let eq: Vec<(usize, Option<usize>, [f64; 3])> = new
            .iter()
            .map(|&[a, b]| {
                let (sa, sb) = (&o.m[a], &o.m[b]);
                let (x, y) = (shaded(a), shaded(b));
                let past = (sb.k as usize) < m;
                let g = if past { gain[sb.k as usize][sb.c as usize] } else { [0.; 3] };
                (sa.c as usize, (!past).then_some(sb.c as usize), std::array::from_fn(|q| y[q] - x[q] + g[q]))
            })
            .collect();
        let mut g = prev;
        for _ in 0..if eq.is_empty() { 0 } else { 2 } {
            let mut h = Matrix6::identity() * 10. + Matrix6::repeat(3.);
            let sum: [f64; 3] = std::array::from_fn(|q| prior.iter().map(|p| p[q]).sum());
            let mut r = SMatrix::<f64, 6, 3>::from_fn(|c, q| 2. * prior[c][q] + 8. * prev[c][q] + 3. * sum[q]);
            for (a, b, y) in &eq {
                let e = (0..3).map(|q| (g[*a][q] - b.map_or(0., |b| g[b][q]) - y[q]).abs()).sum::<f64>() / 3.;
                let w = 1. / (1. + (e / 0.065).powi(2)).sqrt();
                h[(*a, *a)] += w;
                (0..3).for_each(|q| r[(*a, q)] += w * y[q]);
                if let Some(b) = *b {
                    h[(b, b)] += w;
                    h[(*a, b)] -= w;
                    h[(b, *a)] -= w;
                    (0..3).for_each(|q| r[(b, q)] -= w * y[q]);
                }
            }
            let x = h.cholesky().context("live exposure")?.solve(&r);
            g = std::array::from_fn(|c| std::array::from_fn(|q| x[(c, q)]));
        }
        gain[m] = g.map(|g| g.map(|v| v.clamp(-0.5, 0.5)));
    }
    println!("photo: {} live shading profiles", shade.len());
    Ok(model(cams, s, gain, shade, epoch, true))
}

/// Gains that also give every camera the same slowly varying road brightness and tint: the median
/// over cameras of the uncorrected road, so no camera with many samples dominates.
fn tone(s: &Packets, o: &Observations, p: &Photometry) -> Vec<[[f64; 3]; 6]> {
    let mid = |v: &[[f64; 3]]| -> [f64; 3] { std::array::from_fn(|q| median(&v.iter().map(|v| v[q]).collect::<Vec<_>>())) };
    let mut seen: Vec<[Vec<usize>; 6]> = vec![Default::default(); s.t.len()];
    o.m.iter().enumerate().for_each(|(i, m)| seen[m.k as usize][m.c as usize].push(i));
    let (mut anchor, mut corr, mut old) = (None, [[0.; 3]; 6], -2.);
    let mut gain = p.gain.clone();
    for (k, &t) in s.t.iter().enumerate() {
        let mut views = vec![];
        for (c, v) in seen[k].iter().enumerate().filter(|(_, v)| v.len() >= 4) {
            let grey: Vec<usize> = v
                .iter()
                .copied()
                .filter(|&i| {
                    let q = o.m[i].rgb;
                    q[1] > 42f64.ln() && q[1] < 184f64.ln() && q[0].max(q[1]).max(q[2]) - q[0].min(q[1]).min(q[2]) < 0.65
                })
                .collect();
            if grey.len() >= 4 {
                let raw: Vec<[f64; 3]> = grey.iter().map(|&i| o.m[i].rgb).collect();
                let fixed: Vec<[f64; 3]> = grey
                    .iter()
                    .map(|&i| {
                        let d = o.rows[i].dot(&p.shade[p.epoch[k]][c]);
                        std::array::from_fn(|q| o.m[i].rgb[q] + p.gain[k][c][q] + d[q])
                    })
                    .collect();
                views.push((c, mid(&raw), mid(&fixed)));
            }
        }
        if views.len() >= 3 {
            let target = mid(&views.iter().map(|v| v.1).collect::<Vec<_>>());
            let dt = (t - old).clamp(0.05, 1.);
            let a: [f64; 3] = anchor.map_or(target, |a: [f64; 3]| std::array::from_fn(|q| a[q] + (1. - (-dt / 1.3f64).exp()) * (target[q] - a[q])));
            for (c, _, v) in views {
                let lum = a[1] - v[1];
                for q in 0..3 {
                    let adjust = (0.88 * (a[q] - v[q] - lum)).clamp(-0.24, 0.24) + (0.78 * lum).clamp(-0.16, 0.16);
                    corr[c][q] += (1. - (-dt / 0.5f64).exp()) * (adjust - corr[c][q]);
                }
            }
            (anchor, old) = (Some(a), t);
        }
        if k > 0 {
            (0..18).for_each(|i| gain[k][i / 3][i % 3] += corr[i / 3][i % 3]);
        }
    }
    gain
}

/// Exposure model for past pictures only (`photo/live-v2.npz`) and for the whole drive
/// (`photo/stitched.npz`), and their gains in the common tone of the ground layers
/// (`photo/ground-v2-tone.npz`).
pub fn photo(ws: &Space) -> Result<()> {
    let rig = Rig::load(&ws.at("calib/rig.json"))?;
    let cams = cameras(&rig)?;
    let s = Packets::new(ws, &cams)?;
    s.npz().save(&ws.at("work/photo/schedule.npz"))?;
    let [past, whole] = collect(ws, &cams, &s)?.map(Observations::new);
    ensure!(!past.pairs.is_empty() && !whole.pairs.is_empty(), "no road was seen twice");
    println!("photo: {} moments, {} road colours, {} pairs", s.t.len(), whole.m.len(), whole.pairs.len());
    let used: Vec<[usize; 2]> = crate::pick(whole.pairs.len(), 340_000).into_iter().map(|i| whole.pairs[i]).collect();
    let (gain, shade) = whole.solve(&used, &s.t, s.t.len() - 1, 6.)?;
    let stitched = model(&cams, &s, gain, vec![shade], vec![0; s.t.len()], false);
    stitched.save(ws, "stitched")?;
    let live = live(&cams, &s, &past)?;
    live.save(ws, "live-v2")?;
    // Both use the colours collected with the live trajectory, which see the same pictures.
    let (a, b) = (tone(&s, &past, &live), tone(&s, &past, &stitched));
    let n = s.t.len();
    let f = |v: &[[[f64; 3]; 6]]| v.as_flattened().as_flattened().iter().map(|v| *v as f32).collect::<Vec<_>>();
    Npz::default()
        .with("live", &[n, 6, 3], &f(&a))
        .with("stitched", &[n, 6, 3], &f(&b))
        .save(&ws.at("photo/ground-v2-tone.npz"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_known_gain_and_shading_are_recovered() {
        // Two cameras see the same cells over 4 s; camera 1 is brighter and falls off sideways.
        let t: Vec<f64> = (0..41).map(|i| i as f64 * 0.1).collect();
        let mut m = vec![];
        let truth = |c: usize, u: [f32; 2]| if c == 0 { 0. } else { -0.2 - 0.1 * (u[0] as f64 - 0.5) * 2. };
        for x in 0..40i32 {
            for y in 1..20i32 {
                let base = 4.5 + 0.3 * ((x * 7 + y * 3) as f64).sin();
                for k in x as u32..(x as u32 + 5).min(41) {
                    for c in 0..2u8 {
                        let h = (x * 31 + y * 17 + k as i32 * 7 + c as i32 * 13) as f32;
                        let u = [(h * 0.37).fract(), (h * 0.71).fract()];
                        m.push(Sample { cell: [x, y], k, c, u, rgb: [base - truth(c as usize, u); 3] });
                    }
                }
            }
        }
        let o = Observations::new(m);
        let (gain, shade) = o.solve(&o.pairs, &t, 40, 6.).unwrap();
        for u in [[0.2f32, 0.5], [0.5, 0.5], [0.8, 0.4]] {
            let v = |c: usize| gain[20][c][1] + Row::new(u).dot(&shade[c])[1];
            let e = v(1) - v(0) - truth(1, u) + truth(0, u);
            assert!(e.abs() < 0.02, "{e}");
        }
    }
}
