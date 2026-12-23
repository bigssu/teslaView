//! Photographic ground texture (port of pipeline/groundtex): the road as 10.24 m tiles of 1-2 cm
//! texels, each taken from the one photograph that shows it best. A coarse 4 cm canvas decides which;
//! the colours are then sampled again from the original JPEGs.
mod align;
mod canvas;
mod export;
mod seam;
mod webp;

use align::{apply, Affine, Fit};
use anyhow::{ensure, Context, Result};
use canvas::Canvas;
use ds_core::{
    cv::*,
    drive::{frame_path, Frames, Space, Windows},
    exposure,
    geom::*,
    img::{read_ids, read_rgb, write_png, Gray, Img, ImgF, Rgb},
    kd::KdTree,
    photo::Photometry,
    ply,
    util::*,
    CAMS,
};
use ds_road::plane::RoadView;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    path::Path,
};

/// Canvas cell in metres, cells per tile edge, tile edge in metres, extra texels around a texture.
const CELL: f64 = 0.04;
const N: i32 = 256;
const TILE: f64 = CELL * N as f64;
const GUTTER: usize = 8;
/// Order in which cameras reach the canvas (indices into `CAMS`): the sharp front view leads.
const ORDER: [usize; 6] = [0, 2, 3, 1, 4, 5];

/// `ground.json`, read by the viewer (pipeline/groundtex/FORMAT.md of the original).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Manifest {
    format: String,
    version: u32,
    colour: String,
    alpha: String,
    mips: String,
    hide_ground_splats: Hide,
    intervals: Vec<[f64; 2]>,
    tiles: Vec<Tile>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Hide {
    layer: String,
    opaque_alpha: f64,
    height_tolerance: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Tile {
    id: String,
    bounds: [f64; 4],
    pixels: usize,
    gutter: usize,
    texel_size: f64,
    texture: String,
    bytes: usize,
    grid: Grid,
    /// Label image: 255 observed, 127 predicted, 0 nothing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    provenance: Option<String>,
}

/// Heights at evenly spaced vertices, south to north, west to east.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct Grid {
    rows: usize,
    cols: usize,
    z: Vec<f64>,
}

/// One photograph used by the atlas.
struct Shot {
    cam: usize,
    n: usize,
    t: f64,
    /// Registration to the pictures before it, about `pivot` in the world, and colour factors.
    warp: Affine,
    pivot: [f64; 2],
    gain: [f64; 3],
    fit: Option<Fit>,
}

/// What every step reads.
struct Drive<'a> {
    ws: &'a Space,
    rig: Rig,
    tr: Trajectory,
    /// Distance travelled at each pose.
    arc: Vec<f64>,
    photo: Photometry,
}

impl Drive<'_> {
    fn camera(&self, s: &Shot) -> &Camera {
        &self.rig[CAMS[s.cam]]
    }
}

/// Build `work/run/atlas` from the drive's photographs, poses and road surface.
pub fn atlas(ws: &Space) -> Result<()> {
    let inv = Windows::load(ws)?;
    let tr = Trajectory::load(&ws.at("poses/ego.npz"))?;
    let mut arc = vec![0.];
    for p in tr.poses.windows(2) {
        arc.push(arc[arc.len() - 1] + (p[1].p - p[0].p).xy().norm());
    }
    let drive = Drive { ws, rig: Rig::load(&ws.at("calib/rig.json"))?, tr, arc, photo: Photometry::load(ws, "stitched-ground-v2")? };
    let prior = support(ws)?;

    let mut canvas = Canvas::default();
    let mut used = vec![];
    let mut wait = vec![];
    let shots = choose(&drive, &inv)?;
    // Pictures are prepared in parallel, one batch ahead of the canvas, which takes them in order.
    for batch in shots.chunks(2 * rayon::current_num_threads()).map(Some).chain([None]) {
        let (_, next) = rayon::join(
            || wait.drain(..).for_each(|(s, view)| canvas.add(&mut used, s, view)),
            || batch.unwrap_or(&[]).par_iter().map(|s| Ok((Shot { ..*s }, coarse(&drive, &prior, s)?))).collect::<Result<Vec<_>>>(),
        );
        wait = next?;
    }

    let out = ws.at("work/run/atlas");
    if out.exists() {
        std::fs::remove_dir_all(&out).with_context(|| format!("remove {}", out.display()))?;
    }
    let (mut tiles, opaque) = export::textures(&drive, &canvas, &used, &out)?;
    ensure!(opaque > 0., "atlas has no observed opaque ground");
    tiles.sort_by(|a, b| a.id.cmp(&b.id));
    let bytes: usize = tiles.iter().map(|t| t.bytes).sum();
    let median_cm = |k: usize| 100. * CELL * median(&used.iter().filter_map(|s| Some(s.fit?[k])).collect::<Vec<_>>());
    println!(
        "atlas: {} tiles, {:.1} MB, {opaque:.0} m2 opaque, {} of {} pictures registered, median {:.1} -> {:.1} cm",
        tiles.len(),
        bytes as f64 / 1e6,
        used.iter().filter(|s| s.fit.is_some()).count(),
        used.len(),
        median_cm(0),
        median_cm(1)
    );
    let manifest = Manifest {
        format: "reality-ground".into(),
        version: 1,
        colour: "camera-rgb-code".into(),
        alpha: "straight-coverage".into(),
        mips: "viewer-generated".into(),
        hide_ground_splats: Hide { layer: "ground".into(), opaque_alpha: 0.98, height_tolerance: 0.2 },
        intervals: inv.moving,
        tiles,
    };
    write_json(&out.join("ground.json"), &manifest)
}

/// Label the texels of a copied atlas that show an actual photograph, for the viewer's "Predicted" overlay.
pub fn observed_atlas(dir: &Path) -> Result<()> {
    let p = dir.join("ground.json");
    let mut m: Manifest = read_json(&p)?;
    m.tiles.par_iter_mut().filter(|t| t.provenance.is_none()).try_for_each(|t| -> Result<()> {
        let label = ds_core::img::read_webp(&dir.join(&t.texture))?.channel(3).map(|a| if a >= 250 { 255 } else { 0 });
        let f = format!("{}.source.png", t.texture);
        write_png(&dir.join(&f), &label)?;
        t.provenance = Some(f);
        Ok(())
    })?;
    write_json(&p, &m)
}

/// The best frame of every 1.5 m (front) or 3.5 m of road, never a held-out one.
fn choose(d: &Drive, inv: &Windows) -> Result<Vec<Shot>> {
    let exposures = exposure::schedule(d.ws, inv.window)?;
    let tables: Vec<Frames> = CAMS.iter().map(|c| Frames::load(d.ws, c)).collect::<Result<_>>()?;
    let mut masked: Vec<HashSet<usize>> = vec![];
    for c in CAMS {
        let p = d.ws.at(format!("masks/road/{c}"));
        let dir = std::fs::read_dir(&p).with_context(|| format!("read {}", p.display()))?;
        masked.push(dir.filter_map(|e| e.ok()?.path().file_stem()?.to_str()?.parse().ok()).collect());
    }
    let mut out = vec![];
    let mut seen = HashSet::new();
    for [t0, t1] in &inv.moving {
        for cam in ORDER {
            let held: HashSet<usize> = exposures[cam].iter().filter(|e| e.hold).map(|e| e.key.n).collect();
            let step = if cam == 0 { 1.5 } else { 3.5 };
            let mut best: BTreeMap<usize, (f64, &ds_core::drive::Frame)> = BTreeMap::new();
            for f in &tables[cam].0 {
                if !(*t0 <= f.t && f.t <= *t1) || held.contains(&f.n) || f.n % 29 == 7 {
                    continue;
                }
                let s = interp(f.t, &d.tr.t, &d.arc) / step;
                let k = s as usize;
                let score = if masked[cam].contains(&f.n) { 3. } else { 0. } - (s - k as f64 - 0.5).abs() - 0.01 * f.sei.ax.unwrap_or(0.).abs();
                if best.get(&k).is_none_or(|b| score > b.0) {
                    best.insert(k, (score, f));
                }
            }
            for (_, f) in best.into_values() {
                if seen.insert((cam, f.n)) {
                    out.push(Shot { cam, n: f.n, t: f.t, warp: align::IDENTITY, pivot: [0.; 2], gain: [1.; 3], fit: None });
                }
            }
        }
    }
    Ok(out)
}

/// Cells near small, level discs of the fitted road, by tile: where the ground is known to be flat.
fn support(ws: &Space) -> Result<HashMap<[i32; 2], Gray>> {
    #[derive(Deserialize)]
    struct Map {
        tiles: Vec<File>,
    }
    #[derive(Deserialize)]
    struct File {
        file: String,
    }
    const PAD: i32 = 5;
    let map: Map = read_json(&ws.at("scene/road-stitched-v2/map.json"))?;
    let side = (N + 2 * PAD) as usize;
    let mut out: HashMap<[i32; 2], Gray> = HashMap::new();
    for f in &map.tiles {
        for s in ply::read(&ws.at(format!("scene/road-stitched-v2/{}", f.file)))? {
            let (level, big) = (s[5] > 0.91, s[10] >= 0.17f32.ln() || s[11] >= 0.2f32.ln());
            if !level || big {
                continue;
            }
            let p = [s[0] as f64, s[1] as f64];
            let [a, b] = [-0.2, 0.2].map(|m| p.map(|v| ((v + m) / TILE).floor() as i32));
            for j in a[1]..=b[1] {
                for i in a[0]..=b[0] {
                    let q: [usize; 2] = std::array::from_fn(|k| (((p[k] - [i, j][k] as f64 * TILE) / CELL).floor() as i32 + PAD).clamp(0, side as i32 - 1) as usize);
                    out.entry([i, j]).or_insert_with(|| Gray::new(side, side, 1)).px_mut(q[0], q[1])[0] = 1;
                }
            }
        }
    }
    let disc = Element::ellipse(7, 7);
    out.par_iter_mut().for_each(|(_, m)| *m = dilate(m, &disc).crop(PAD as usize, PAD as usize, N as usize, N as usize));
    Ok(out)
}

/// Rectangle of canvas cells.
#[derive(Clone, Copy)]
struct Area {
    x: i32,
    y: i32,
    w: usize,
    h: usize,
}

/// One photograph laid on the canvas grid: colour, quality (0 = unusable), road label.
struct View {
    area: Area,
    rgb: Rgb,
    q: ImgF,
    road: Gray,
}

/// Pixel positions of a photograph on a regular world grid, exact at the nodes `step` cells apart.
struct Lattice {
    uv: Vec<[f32; 2]>,
    nx: usize,
    step: usize,
}

impl Lattice {
    /// `w` x `h` cells whose first centre is `origin`; the shot's registration is applied.
    fn new(d: &Drive, s: &Shot, origin: [f64; 2], cell: f64, step: usize, w: usize, h: usize) -> Self {
        let road = RoadView::new(d.camera(s), &d.tr, s.t);
        let (nx, ny) = (w.div_ceil(step) + 1, h.div_ceil(step) + 1);
        let uv = (0..nx * ny)
            .map(|i| {
                let p = [(i % nx) as f64, (i / nx) as f64];
                let p = apply(&s.warp, std::array::from_fn(|k| origin[k] + p[k] * step as f64 * cell - s.pivot[k]));
                let uv = road.project(V2::new(p[0] + s.pivot[0], p[1] + s.pivot[1]), f64::INFINITY).0;
                [uv.x as f32, uv.y as f32]
            })
            .collect();
        Self { uv, nx, step }
    }
    /// NaN where the lens does not reach.
    fn at(&self, x: usize, y: usize) -> [f32; 2] {
        let i = y / self.step * self.nx + x / self.step;
        let (a, b) = ((x % self.step) as f32 / self.step as f32, (y % self.step) as f32 / self.step as f32);
        let (p, q) = (&self.uv[i..i + 2], &self.uv[i + self.nx..]);
        std::array::from_fn(|k| (p[0][k] * (1. - a) + p[1][k] * a) * (1. - b) + (q[0][k] * (1. - a) + q[1][k] * a) * b)
    }
}

/// A photograph with its exposure and shading correction.
struct Photo {
    rgb: Rgb,
    /// Correction on a 65x49 grid.
    gain: ImgF,
    size: [f32; 2],
    extra: [f32; 3],
}

impl Photo {
    fn load(d: &Drive, s: &Shot, half: bool) -> Result<Self> {
        let mut rgb = read_rgb(&frame_path(d.ws, CAMS[s.cam], s.n))?;
        if half {
            rgb = resize_area(&rgb, rgb.w.div_ceil(2), rgb.h.div_ceil(2));
        }
        let cam = d.camera(s);
        Ok(Self { rgb, gain: d.photo.grid(s.cam, s.n), size: [cam.width as f32, cam.height as f32], extra: s.gain.map(|v| v as f32) })
    }
    /// Corrected colour at a pixel of the full-size photograph; black outside it.
    fn at(&self, uv: [f32; 2]) -> [u8; 3] {
        let [u, v] = [uv[0] / self.size[0], uv[1] / self.size[1]];
        if !(u.abs() < 2. && v.abs() < 2.) {
            return [0; 3];
        }
        let (mut c, mut g) = ([0f32; 3], [0f32; 3]);
        sample(&self.rgb, u * self.rgb.w as f32 - 0.5, v * self.rgb.h as f32 - 0.5, Border::Constant(0), &mut c);
        sample(&self.gain, u * 65. - 0.5, v * 49. - 0.5, Border::Replicate, &mut g);
        std::array::from_fn(|k| (c[k] * g[k] * self.extra[k] + 0.5) as u8)
    }
}

/// Lay one photograph on the canvas grid and rate every cell of it.
fn coarse(d: &Drive, prior: &HashMap<[i32; 2], Gray>, s: &Shot) -> Result<View> {
    let cam = d.camera(s);
    let name = CAMS[s.cam];
    let pose = d.tr.world_ego(s.t) * cam.ego_cam;
    let eye = pose.p.xy();
    let ahead = pose.r.column(2).xy().normalize();
    let side = V2::new(-ahead.y, ahead.x);
    let (reach, spread): (f64, f64) = match name {
        "front" => (18., 0.45),
        "back" => (8.5, 1.8),
        _ => (14., 0.9),
    };
    let wide = (reach * spread).min(13.);
    let corners = [(0., -2.), (0., 2.), (reach, -wide), (reach, wide)].map(|(a, b)| eye + side * b + ahead * a);
    let lo: [i32; 2] = std::array::from_fn(|k| (corners.iter().map(|c| c[k]).fold(f64::MAX, f64::min) / 0.16).floor() as i32 * 4 - 4);
    let hi: [i32; 2] = std::array::from_fn(|k| (corners.iter().map(|c| c[k]).fold(f64::MIN, f64::max) / 0.16).ceil() as i32 * 4 + 4);
    let area = Area { x: lo[0], y: lo[1], w: (hi[0] - lo[0]) as usize, h: (hi[1] - lo[1]) as usize };
    let (w, h) = (area.w, area.h);

    let origin = [lo[0], lo[1]].map(|v| (v as f64 + 0.5) * CELL);
    let lattice = Lattice::new(d, s, origin, CELL, 4, w, h);
    let uv: Vec<[f32; 2]> = (0..w * h).map(|i| lattice.at(i % w, i / w)).collect();
    let photo = Photo::load(d, s, true)?;
    let rgb = Rgb::from_vec(w, h, 3, uv.iter().flat_map(|&p| photo.at(p)).collect());

    let mask = |kind: &str| -> Result<Gray> {
        let p = d.ws.at(format!("masks/{kind}/{name}/{:06}.png", s.n));
        if !p.is_file() {
            return Ok(Gray::new(w, h, 1)); // only keyframes have masks
        }
        let m: Img<u16> = read_ids(&p)?;
        let (sx, sy) = (m.w as f32 / cam.width as f32, m.h as f32 / cam.height as f32);
        let (mx, my): (Vec<f32>, Vec<f32>) = uv.iter().map(|p| (p[0] * sx - 0.5, p[1] * sy - 0.5)).unzip();
        Ok(remap_nearest(&m, &mx, &my, w, 0).map(|v| (v > 0) as u8))
    };
    let road = mask("road")?;
    let square = Element::rect(5, 5);
    let (sky, moving) = (dilate(&mask("sky")?, &square), dilate(&mask("dyn")?, &square));

    let mut valid = Gray::new(w, h, 1);
    for sp in canvas::spans(&area) {
        let flat = prior.get(&sp.tile);
        for (y, x) in (0..sp.h).flat_map(|y| (0..sp.w).map(move |x| (y, x))) {
            let i = (sp.by + y) * w + sp.bx + x;
            let p = V2::new(origin[0] + (i % w) as f64 * CELL, origin[1] + (i / w) as f64 * CELL);
            let r = (p - eye).norm();
            let known = road.data[i] > 0 || flat.is_some_and(|m| m.at(sp.tx + x, sp.ty + y) > 0);
            let clear = sky.data[i] == 0 && moving.data[i] == 0;
            valid.data[i] = (known && clear && r > 1.5 && r < reach && cam.mask_at(V2::new(uv[i][0] as f64, uv[i][1] as f64))) as u8;
        }
    }
    let edge = distance(&valid);
    valid.data.iter_mut().zip(&edge.data).for_each(|(v, &e)| *v = (e > 2.) as u8);

    // Detail actually present in the picture.
    let gray = to_gray(&rgb);
    let blur = gaussian_n(&gray.map(|v| v as f32), 5, 1.1);
    let fine: Vec<f64> = (0..w * h).filter(|&i| valid.data[i] > 0).map(|i| (gray.data[i] as f64 - blur.data[i] as f64).abs()).collect();
    let sharp = if fine.is_empty() { 0. } else { percentile(&fine, 85.) as f32 };
    let detail = if name == "front" { 4.8 } else { 1. } * (0.93 + 0.025 * sharp).clamp(0.93, 1.12);

    let mut q = ImgF::new(w, h, 1);
    q.data.par_iter_mut().enumerate().filter(|(i, _)| valid.data[*i] > 0).for_each(|(i, q)| {
        // Pixels per metre in the direction the photograph resolves worst (valid cells are never on the rim).
        let slope = |before: usize, after: usize, stride: usize| {
            let (a, b, m) = (uv[i - before * stride], uv[i + after * stride], (before + after) as f32 * CELL as f32);
            [(b[0] - a[0]) / m, (b[1] - a[1]) / m]
        };
        let (x, y) = (i % w, i / w);
        let dx = slope((x > 0) as usize, (x + 1 < w) as usize, 1);
        let dy = slope((y > 0) as usize, (y + 1 < h) as usize, w);
        let (a, b, c) = (dx[0] * dx[0] + dx[1] * dx[1], dy[0] * dy[0] + dy[1] * dy[1], dx[0] * dy[0] + dx[1] * dy[1]);
        let worst = ((a + b - (a - b).hypot(2. * c)) * 0.5).max(0.).sqrt();
        *q = detail * (worst / 95.).powf(0.55).clamp(0.14, 1.9) * (edge.data[i] / 18.).clamp(0.3, 1.) * (0.88 + 0.12 * road.data[i] as f32);
    });
    Ok(View { area, rgb, q, road })
}

/// Road height from the car's own path.
struct Height {
    tree: KdTree<2>,
    /// Ground point under the car and road normal, every 0.55 m.
    at: Vec<(V3, V3)>,
}

impl Height {
    fn new(d: &Drive) -> Self {
        let steps = (d.arc[d.arc.len() - 1] / 0.55).ceil() as usize;
        let at: Vec<(V3, V3)> = (0..steps)
            .map(|i| {
                let t = interp(i as f64 * 0.55, &d.arc, &d.tr.t);
                let (n, h) = d.tr.ground_plane(t);
                let e = d.tr.world_ego(t);
                let n = e.r * n;
                (e.p - n * h, n)
            })
            .collect();
        Self { tree: KdTree::new(at.iter().map(|(p, _)| [p.x, p.y]).collect()), at }
    }
    fn z(&self, x: f64, y: f64) -> f64 {
        let (mut sum, mut total) = (0., 0.);
        for (d, i) in self.tree.knn(&[x, y], 6, f64::INFINITY) {
            let (p, n) = &self.at[i];
            let w = 1. / (0.15 + d * d);
            sum += w * (p.z - ((x - p.x) * n.x + (y - p.y) * n.y) / n.z);
            total += w;
        }
        sum / total
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn labels_opaque_texels_of_a_published_atlas() {
        let dir = std::env::temp_dir().join(format!("ds-atlas-label-{}", std::process::id()));
        // West half photographed, a soft edge, then nothing.
        let alpha = |x: usize| [255, 249, 0][(x >= 40) as usize + (x >= 44) as usize];
        let m = Img::from_vec(80, 80, 4, (0..80 * 80).flat_map(|i| [200, 100, 50, alpha(i % 80)]).collect());
        write_atomic(&dir.join("tiles/a.webp"), &webp::encode(&m).unwrap()).unwrap();
        let doc = r#"{"format":"reality-ground","version":1,"colour":"","alpha":"","mips":"","intervals":[],
            "hideGroundSplats":{"layer":"ground","opaqueAlpha":0.98,"heightTolerance":0.2},
            "tiles":[{"id":"0_0","bounds":[0,0,10.24,10.24],"pixels":64,"gutter":8,"texelSize":0.16,"texture":"tiles/a.webp",
            "bytes":1,"grid":{"rows":1,"cols":1,"z":[0]}}]}"#;
        write_atomic(&dir.join("ground.json"), doc.as_bytes()).unwrap();
        observed_atlas(&dir).unwrap();
        let m: Manifest = read_json(&dir.join("ground.json")).unwrap();
        let label = ds_core::img::read_gray(&dir.join(m.tiles[0].provenance.as_ref().unwrap())).unwrap();
        assert!((0..80 * 80).all(|i| label.data[i] == if i % 80 < 40 { 255 } else { 0 }));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
