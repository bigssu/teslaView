//! Sampling the photographic ground (`ground/ground.json`, pipeline/groundtex/FORMAT.md; port of the `Atlas`
//! of groundtex/proof.py).
use anyhow::{ensure, Context, Result};
use ds_core::{cv, img::{self, Img}, util::read_json};
use rayon::prelude::*;
use serde::Deserialize;
use std::path::Path;

/// Tile edge in metres; a tile's id is floor(world / SIDE).
const SIDE: f64 = 10.24;
/// Mip levels, each half the one before.
const LEVELS: usize = 5;

#[derive(Deserialize)]
struct Manifest {
    tiles: Vec<Entry>,
}
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Entry {
    id: String,
    texel_size: f64,
    gutter: f64,
    texture: String,
    provenance: Option<String>,
    grid: Grid,
}
#[derive(Deserialize)]
struct Grid {
    z: Vec<f32>,
}

struct Tile {
    /// 9 x 9 heights, south to north.
    z: Vec<f32>,
    texel: f64,
    gutter: f64,
    /// Premultiplied RGBA; levels finer than any view of the clip needs are empty.
    mips: Vec<Img<u8>>,
    /// Texels a photograph saw, at the size of the first level that is not empty.
    seen: Img<u8>,
}

/// Tiles in a dense grid around the camera path.
pub struct Atlas {
    x0: i32,
    y0: i32,
    nx: usize,
    tiles: Vec<Option<Tile>>,
}

impl Atlas {
    /// The tiles within `reach` metres of the points `path`, seen with a focal length of `focal` pixels.
    pub fn load(dir: &Path, path: &[[f64; 2]], reach: f64, focal: f64) -> Result<Self> {
        let m: Manifest = read_json(&dir.join("ground.json"))?;
        let mut near = vec![];
        for e in m.tiles {
            let id = || Some(e.id.split_once('_')).flatten().and_then(|(x, y)| Some([x.parse::<i32>().ok()?, y.parse().ok()?]));
            let k = id().with_context(|| format!("ground tile {}", e.id))?;
            let gap = |p: &[f64; 2]| {
                let d = [0, 1].map(|i| (k[i] as f64 * SIDE - p[i]).max(p[i] - (k[i] + 1) as f64 * SIDE).max(0.));
                d[0].hypot(d[1])
            };
            let d = path.iter().map(gap).fold(f64::INFINITY, f64::min);
            if d <= reach {
                near.push((k, d, e));
            }
        }
        ensure!(!near.is_empty(), "{}: no ground texture near the car", dir.display());
        let span = |i: usize| (near.iter().map(|t| t.0[i]).min().unwrap(), near.iter().map(|t| t.0[i]).max().unwrap());
        let ((x0, x1), (y0, y1)) = (span(0), span(1));
        let nx = (x1 - x0 + 1) as usize;
        let mut tiles: Vec<_> = (0..nx * (y1 - y0 + 1) as usize).map(|_| None).collect();
        let read: Vec<_> = near
            .into_par_iter()
            .map(|(k, d, e)| {
                // A pixel covers at least this much ground sideways at the tile's nearest point.
                let first = level(0.7 * d / focal, e.texel_size);
                let t = Tile::load(dir, e, first)?;
                Ok(((k[1] - y0) as usize * nx + (k[0] - x0) as usize, t))
            })
            .collect::<Result<_>>()?;
        for (i, t) in read {
            tiles[i] = Some(t);
        }
        Ok(Self { x0, y0, nx, tiles })
    }

    /// Tile at a world position and the position inside it in metres.
    #[inline]
    fn tile(&self, p: [f64; 2]) -> Option<(&Tile, [f64; 2])> {
        let k = p.map(|v| (v / SIDE).floor());
        let (i, j) = (k[0] - self.x0 as f64, k[1] - self.y0 as f64);
        if !(i >= 0. && j >= 0. && i < self.nx as f64) {
            return None;
        }
        let t = self.tiles.get(j as usize * self.nx + i as usize)?.as_ref()?;
        Some((t, [p[0] - k[0] * SIDE, p[1] - k[1] * SIDE]))
    }

    /// Height of the ground mesh, or `default` where there is none.
    pub fn z(&self, p: [f64; 2], default: f64) -> f64 {
        let Some((t, q)) = self.tile(p) else { return default };
        let g = q.map(|v| v / SIDE * 8.);
        let c = g.map(|v| v.floor().clamp(0., 7.));
        let (u, v) = (g[0] - c[0], g[1] - c[1]);
        let at = |x: usize, y: usize| t.z[(c[1] as usize + y) * 9 + c[0] as usize + x] as f64;
        if u >= v {
            (1. - u) * at(0, 0) + (u - v) * at(1, 0) + v * at(1, 1)
        } else {
            (1. - v) * at(0, 0) + (v - u) * at(0, 1) + u * at(1, 1)
        }
    }

    /// Premultiplied colour (0..255) and coverage (0..1) for a pixel that spans `foot` metres.
    pub fn rgba(&self, p: [f64; 2], foot: f64) -> [f32; 4] {
        let Some((t, q)) = self.tile(p) else { return [0.; 4] };
        let l = level(foot, t.texel).max(t.first());
        let m = &t.mips[l];
        let s = q.map(|v| (v / t.texel + t.gutter) / (1 << l) as f64 - 0.5);
        let f = s.map(f64::floor);
        let (a, b) = ((s[0] - f[0]) as f32, (s[1] - f[1]) as f32);
        // The gutter keeps the four texels inside.
        let (x, y) = ((f[0] as usize).min(m.w - 2), (f[1] as usize).min(m.h - 2));
        let (r0, r1) = (&m.data[(y * m.w + x) * 4..][..8], &m.data[((y + 1) * m.w + x) * 4..][..8]);
        let mut o = std::array::from_fn(|c| {
            (r0[c] as f32 * (1. - a) + r0[c + 4] as f32 * a) * (1. - b) + (r1[c] as f32 * (1. - a) + r1[c + 4] as f32 * a) * b
        });
        o[3] /= 255.;
        o
    }

    pub fn observed(&self, p: [f64; 2]) -> bool {
        self.tile(p).is_some_and(|(t, q)| {
            let [x, y] = q.map(|v| (v / t.texel + t.gutter) as usize >> t.first());
            t.seen.at(x.min(t.seen.w - 1), y.min(t.seen.h - 1)) == 255
        })
    }
}

fn level(foot: f64, texel: f64) -> usize {
    ((foot / texel).max(1.).log2().round_ties_even() as usize).min(LEVELS - 1)
}

impl Tile {
    fn load(dir: &Path, e: Entry, first: usize) -> Result<Self> {
        let p = dir.join(&e.texture);
        let mut m = img::read_webp(&p)?;
        ensure!(m.c == 4 && m.w == m.h && m.w >= 32 && m.w % 16 == 0 && e.grid.z.len() == 81, "{}: unexpected ground tile", p.display());
        let seen = match &e.provenance {
            Some(s) => img::read_gray(&dir.join(s))?,
            // The base atlas holds photographs only.
            None => Img::from_vec(m.w, m.h, 1, m.data.chunks_exact(4).map(|p| if p[3] >= 250 { 255 } else { 0 }).collect()),
        };
        ensure!((seen.w, seen.h) == (m.w, m.h), "{}: provenance differs in size", p.display());
        for p in m.data.chunks_exact_mut(4) {
            let a = p[3] as f32 / 255.;
            p[..3].iter_mut().for_each(|v| *v = (*v as f32 * a + 0.5) as u8);
        }
        let mut mips = vec![m];
        for l in 1..LEVELS {
            mips.push(half(&mips[l - 1]));
        }
        let seen = cv::resize_nearest(&seen, mips[first].w, mips[first].h);
        mips[..first].fill(Img::new(0, 0, 4));
        Ok(Self { z: e.grid.z, texel: e.texel_size, gutter: e.gutter, mips, seen })
    }

    /// Finest level in memory.
    fn first(&self) -> usize {
        self.mips.iter().position(|m| m.w > 0).unwrap_or(0)
    }
}

/// Mean of 2 x 2 pixels, rounded half up (cv2.INTER_AREA).
fn half(m: &Img<u8>) -> Img<u8> {
    let mut o = Img::new(m.w / 2, m.h / 2, m.c);
    for y in 0..o.h {
        let (a, b) = (m.row(2 * y), m.row(2 * y + 1));
        for x in 0..o.w {
            for c in 0..m.c {
                let i = 2 * x * m.c + c;
                o.px_mut(x, y)[c] = ((a[i] as u32 + a[i + m.c] as u32 + b[i] as u32 + b[i + m.c] as u32 + 2) / 4) as u8;
            }
        }
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn heights_and_colours() {
        // One 272 pixel tile west of the origin: red rises to the east, the ground to the north.
        let n = 272;
        let data = (0..n * n).flat_map(|i| [(i % n / 2) as u8, 0, 0, 255]).collect();
        let mut mips = vec![Img::from_vec(n, n, 4, data)];
        for l in 1..LEVELS {
            mips.push(half(&mips[l - 1]));
        }
        let tile = Tile { z: (0..81).map(|i| (i / 9) as f32).collect(), texel: 0.04, gutter: 8., mips, seen: Img::from_vec(n, n, 1, vec![255; n * n]) };
        let mut a = Atlas { x0: -1, y0: 0, nx: 1, tiles: vec![Some(tile)] };
        assert!((a.z([-5., 5.12], 9.) - 4.).abs() < 1e-6);
        assert_eq!((a.z([5., 5.], 9.), a.rgba([5., 5.], 0.), a.observed([-5., -5.])), (9., [0.; 4], false));
        for foot in [0., 0.1, 1.] {
            // 128 texels into the tile plus the gutter, two texels per level of red
            let c = a.rgba([-5.12, 5.], foot);
            assert!((c[0] - 67.75).abs() < 0.8 && c[3] == 1., "{c:?} at {foot}");
        }
        assert!(a.observed([-0.001, 0.]));
        a.tiles[0].as_mut().unwrap().mips[0] = Img::new(0, 0, 4);
        assert!((a.rgba([-5.12, 5.], 0.)[0] - 67.75).abs() < 0.8);
    }
}
