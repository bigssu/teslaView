//! The 4 cm canvas: which photograph owns each cell, in tiles of 256 x 256 cells.
use crate::{align::*, seam::seam, Area, Shot, View, CELL, N};
use ds_core::{cv::*, img::*, util::median};
use std::collections::HashMap;

#[derive(Clone, Copy, Default)]
pub struct Cell {
    pub rgb: [u8; 3],
    /// Road by label or by two agreeing photographs.
    pub ok: bool,
    pub q: f32,
    /// 1-based index of the photograph, 0 = none.
    pub id: u32,
}

/// Part of an area that lies in one tile: corner in the tile, corner in the area, size.
pub struct Span {
    pub tile: [i32; 2],
    pub tx: usize,
    pub ty: usize,
    pub bx: usize,
    pub by: usize,
    pub w: usize,
    pub h: usize,
}

pub fn spans(a: &Area) -> Vec<Span> {
    let (x1, y1) = (a.x + a.w as i32, a.y + a.h as i32);
    let mut out = vec![];
    for j in a.y.div_euclid(N)..=(y1 - 1).div_euclid(N) {
        for i in a.x.div_euclid(N)..=(x1 - 1).div_euclid(N) {
            let (x, y) = (a.x.max(i * N), a.y.max(j * N));
            out.push(Span {
                tile: [i, j],
                tx: (x - i * N) as usize,
                ty: (y - j * N) as usize,
                bx: (x - a.x) as usize,
                by: (y - a.y) as usize,
                w: (x1.min((i + 1) * N) - x) as usize,
                h: (y1.min((j + 1) * N) - y) as usize,
            });
        }
    }
    out
}

/// shortcut: the whole drive's canvas stays in memory, about 0.3 GB per km; move finished tiles to
/// disk if drives grow beyond ten kilometres.
#[derive(Default)]
pub struct Canvas {
    pub tiles: HashMap<[i32; 2], Vec<Cell>>,
}

impl Canvas {
    pub fn get(&self, a: &Area) -> Vec<Cell> {
        let mut out = vec![Cell::default(); a.w * a.h];
        for s in spans(a) {
            let Some(t) = self.tiles.get(&s.tile) else { continue };
            for y in 0..s.h {
                let (i, k) = ((s.by + y) * a.w + s.bx, (s.ty + y) * N as usize + s.tx);
                out[i..i + s.w].copy_from_slice(&t[k..k + s.w]);
            }
        }
        out
    }

    fn put(&mut self, a: &Area, cells: &[Cell]) {
        for s in spans(a) {
            let row = |y: usize| &cells[(s.by + y) * a.w + s.bx..][..s.w];
            if (0..s.h).all(|y| row(y).iter().all(|c| c.id == 0)) {
                continue;
            }
            let t = self.tiles.entry(s.tile).or_insert_with(|| vec![Cell::default(); (N * N) as usize]);
            for y in 0..s.h {
                t[(s.ty + y) * N as usize + s.tx..][..s.w].copy_from_slice(row(y));
            }
        }
    }

    /// Align a photograph with what is there, match its colour, and give it the cells it shows better.
    pub fn add(&mut self, used: &mut Vec<Shot>, mut shot: Shot, view: View) {
        let View { area, mut rgb, mut q, mut road } = view;
        let (w, h) = (area.w, area.h);
        let mut cells = self.get(&area);
        let old = Rgb::from_vec(w, h, 3, cells.iter().flat_map(|c| c.rgb).collect());
        let oq = ImgF::from_vec(w, h, 1, cells.iter().map(|c| c.q).collect());
        let both = |q: &ImgF| Gray::from_vec(w, h, 1, q.data.iter().zip(&oq.data).map(|(a, b)| (*a > 0. && *b > 0.) as u8).collect());

        let centre = [w as f64 / 2., h as f64 / 2.];
        shot.pivot = [(area.x as f64 + centre[0] + 0.5) * CELL, (area.y as f64 + centre[1] + 0.5) * CELL];
        if let Some((m, fit)) = register(&old, &rgb, &both(&q)) {
            let c = apply(&m, centre);
            shot.warp = std::array::from_fn(|k| [m[k][0], m[k][1], (c[k] - centre[k]) * CELL]);
            shot.fit = Some(fit);
            let (mx, my): (Vec<f32>, Vec<f32>) = (0..w * h)
                .map(|i| {
                    let p = apply(&m, [(i % w) as f64, (i / w) as f64]);
                    (p[0] as f32, p[1] as f32)
                })
                .unzip();
            rgb = remap_linear(&rgb, &mx, &my, w, Border::Constant(0));
            q = remap_nearest(&q, &mx, &my, w, 0.);
            road = remap_nearest(&road, &mx, &my, w, 0);
        }

        let both = both(&q);
        let gray = to_gray(&rgb);
        let square = Element::rect(3, 3);
        let (hi, lo) = (dilate(&gray, &square), erode(&gray, &square));
        let plain: Vec<usize> = (0..w * h).filter(|&i| both.data[i] > 0 && gray.data[i] > 35 && gray.data[i] < 190 && hi.data[i] - lo.data[i] < 14).collect();
        if plain.len() > 75 {
            shot.gain = std::array::from_fn(|k| {
                let ratio: Vec<f64> = plain.iter().step_by(4).map(|i| (old.data[3 * i + k] as f64 + 1.) / (rgb.data[3 * i + k] as f64 + 1.)).collect();
                0.82 * median(&ratio).clamp(0.9, 1.1) + 0.18
            });
            rgb.data.iter_mut().enumerate().for_each(|(i, v)| *v = (*v as f64 * shot.gain[i % 3] + 0.5) as u8);
        }

        // Two agreeing photographs show flat ground, whatever its label.
        let agree = (0..w * h).map(|i| (both.data[i] > 0 && (0..3).all(|k| old.data[3 * i + k].abs_diff(rgb.data[3 * i + k]) < 15)) as u8 as f32).collect();
        let agree = box_blur(&ImgF::from_vec(w, h, 1, agree), 5);
        used.push(shot);
        let id = used.len() as u32;
        for (i, better) in seam(&rgb, &old, &q, &oq).into_iter().enumerate() {
            let c = &mut cells[i];
            let agrees = agree.data[i] > 0.72;
            let ok = road.data[i] > 0 || agrees;
            if better && (ok || !c.ok) {
                *c = Cell { rgb: rgb.data[3 * i..3 * i + 3].try_into().unwrap(), ok, q: q.data[i], id };
            } else if agrees {
                c.ok = true;
            }
        }
        self.put(&area, &cells);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn areas_split_and_join_across_tiles() {
        let a = Area { x: -3, y: 250, w: 8, h: 10 };
        let cells: Vec<Cell> = (1..=80).map(|id| Cell { id, ..Default::default() }).collect();
        let mut c = Canvas::default();
        c.put(&a, &cells);
        assert_eq!(c.tiles.len(), 4);
        assert!(c.get(&a).iter().map(|c| c.id).eq(1..=80));
        assert_eq!(c.tiles[&[0, 0]][250 * 256].id, 4);
    }
}
