//! Full-resolution tile textures sampled from the original photographs.
use crate::{canvas::*, webp, *};
use ds_core::img::ImgF;
use std::{
    hash::{DefaultHasher, Hasher},
    sync::Mutex,
};

/// Tiles worked on together; each photograph is decoded once per group, so memory stays bounded.
const GROUP: usize = 32;

struct Texture {
    tile: [i32; 2],
    /// Texels per canvas cell.
    zoom: usize,
    /// Canvas cells around the tile on each side, and the photograph of each cell.
    margin: usize,
    owner: Vec<u32>,
    /// Texels per side with gutters.
    size: usize,
    alpha: Vec<u8>,
    rgba: Mutex<Vec<u8>>,
}

impl Texture {
    fn cells(&self) -> usize {
        N as usize + 2 * self.margin
    }
    /// Texels before the texture's first one, counted from the first cell.
    fn skip(&self) -> usize {
        self.margin * self.zoom - GUTTER
    }

    fn new(canvas: &Canvas, used: &[Shot], tile: [i32; 2]) -> Option<Self> {
        // 1 cm texels only where the narrow front camera supplied a picture.
        let fine = canvas.tiles[&tile].iter().any(|c| c.id > 0 && used[c.id as usize - 1].cam == 0);
        let zoom = if fine { 4 } else { 2 };
        let margin = GUTTER.div_ceil(zoom) + 4;
        let n = N as usize + 2 * margin;
        let cells = canvas.get(&Area { x: tile[0] * N - margin as i32, y: tile[1] * N - margin as i32, w: n, h: n });
        let valid = Gray::from_vec(n, n, 1, cells.iter().map(|c| (c.ok && c.id > 0) as u8).collect());
        if valid.crop(margin, margin, N as usize, N as usize).data.iter().all(|&v| v == 0) {
            return None;
        }
        // Signed distance to the edge of the known ground, softened over two cells.
        let (inside, outside) = (distance(&valid), distance(&valid.map(|v| 1 - v)));
        let soft = inside.data.iter().zip(&outside.data).map(|(a, b)| ((a - b - 0.5) / 2.).clamp(0., 1.)).collect();
        let (size, skip) = (N as usize * zoom + 2 * GUTTER, margin * zoom - GUTTER);
        let soft = resize_linear(&ImgF::from_vec(n, n, 1, soft), n * zoom, n * zoom);
        let owner: Vec<u32> = cells.iter().map(|c| c.id).collect();
        let alpha = (0..size * size)
            .map(|i| {
                let (x, y) = (i % size + skip, i / size + skip);
                if owner[y / zoom * n + x / zoom] == 0 { 0 } else { (255. * soft.at(x, y)) as u8 }
            })
            .collect();
        Some(Self { tile, zoom, margin, owner, size, alpha, rgba: Mutex::new(vec![0; size * size * 4]) })
    }

    /// Texels of this texture owned by photograph `id`, by row.
    fn paint(&self, d: &Drive, id: u32, shot: &Shot, photo: &Photo) {
        let (n, z, skip) = (self.cells(), self.zoom, self.skip());
        let mine: Vec<usize> = (0..n * n).filter(|&i| self.owner[i] == id).collect();
        let bound = |f: &dyn Fn(usize) -> usize| (mine.iter().map(|&i| f(i)).min().unwrap(), mine.iter().map(|&i| f(i)).max().unwrap());
        let ((x0, x1), (y0, y1)) = (bound(&|i| i % n), bound(&|i| i / n));
        let cell = CELL / z as f64;
        let first = [x0, y0];
        let origin = std::array::from_fn(|k| (self.tile[k] * N - self.margin as i32 + first[k] as i32) as f64 * CELL + 0.5 * cell);
        let lattice = Lattice::new(d, shot, origin, cell, z, (x1 - x0 + 1) * z, (y1 - y0 + 1) * z);
        let mut texels = vec![];
        for i in mine {
            for (ty, tx) in (0..z).flat_map(|b| (0..z).map(move |a| (b, a))) {
                let (x, y) = (i % n * z + tx, i / n * z + ty);
                if x < skip || y < skip || x >= skip + self.size || y >= skip + self.size {
                    continue;
                }
                let k = (y - skip) * self.size + x - skip;
                if self.alpha[k] > 0 {
                    texels.push((k, photo.at(lattice.at(x - x0 * z, y - y0 * z))));
                }
            }
        }
        let mut out = self.rgba.lock().unwrap();
        for (k, c) in texels {
            out[4 * k..4 * k + 3].copy_from_slice(&c);
            out[4 * k + 3] = self.alpha[k];
        }
    }

    fn save(self, height: &Height, out: &Path) -> Result<Tile> {
        let data = webp::encode(&Img::from_vec(self.size, self.size, 4, self.rgba.into_inner().unwrap()))?;
        // The name changes with the content because browsers may keep textures for ever.
        let mut hash = DefaultHasher::new();
        hash.write(&data);
        let [i, j] = self.tile;
        let texture = format!("tiles/{i}_{j}_{:012x}.webp", hash.finish() >> 16);
        write_atomic(&out.join(&texture), &data)?;
        let round = |v: f64| (v * 1e5).round() / 1e5;
        let at = |k: i32, v: usize| k as f64 * TILE + v as f64 * TILE / 8.;
        Ok(Tile {
            id: format!("{i}_{j}"),
            bounds: [i, j, i + 1, j + 1].map(|v| round(v as f64 * TILE)),
            pixels: N as usize * self.zoom,
            gutter: GUTTER,
            texel_size: CELL / self.zoom as f64,
            texture,
            bytes: data.len(),
            grid: Grid { rows: 9, cols: 9, z: (0..81).map(|v| round(height.z(at(i, v % 9), at(j, v / 9)))).collect() },
            provenance: None,
        })
    }

    fn opaque_area(&self) -> f64 {
        let inner = GUTTER..self.size - GUTTER;
        let n = (0..self.size * self.size).filter(|i| self.alpha[*i] >= 250 && inner.contains(&(i % self.size)) && inner.contains(&(i / self.size))).count();
        n as f64 * (CELL / self.zoom as f64).powi(2)
    }
}

/// Write every tile's texture; also returns the opaque area in square metres.
pub fn textures(d: &Drive, canvas: &Canvas, used: &[Shot], out: &Path) -> Result<(Vec<Tile>, f64)> {
    let height = Height::new(d);
    // Along the road, so that neighbours in a group share photographs.
    let mut keys: Vec<(u32, [i32; 2])> = canvas.tiles.iter().map(|(k, v)| (v.iter().map(|c| c.id).filter(|&i| i > 0).min().unwrap_or(0), *k)).collect();
    keys.sort_unstable();
    let (mut tiles, mut opaque) = (vec![], 0.);
    for group in keys.chunks(GROUP) {
        let textures: Vec<Texture> = group.par_iter().filter_map(|(_, k)| Texture::new(canvas, used, *k)).collect();
        let mut users: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        for (k, t) in textures.iter().enumerate() {
            let ids: HashSet<u32> = t.owner.iter().copied().filter(|&i| i > 0).collect();
            ids.into_iter().for_each(|i| users.entry(i).or_default().push(k));
        }
        users.into_par_iter().try_for_each(|(id, users)| -> Result<()> {
            let shot = &used[id as usize - 1];
            let photo = Photo::load(d, shot, false)?;
            users.par_iter().for_each(|&k| textures[k].paint(d, id, shot, &photo));
            Ok(())
        })?;
        opaque += textures.iter().map(Texture::opaque_area).sum::<f64>();
        tiles.extend(textures.into_par_iter().map(|t| t.save(&height, out)).collect::<Result<Vec<_>>>()?);
    }
    Ok((tiles, opaque))
}
