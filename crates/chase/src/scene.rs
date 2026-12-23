//! The finished scene around one clip and its view from the chase camera: sky, photographic ground, splats
//! (port of `render` in genfill/clip.py and `Scene` in genfill/views.py).
use crate::{atlas::Atlas, lab, raster::Layer};
use anyhow::{Context, Result};
use ds_core::{chase::Drive, cv, drive::*, geom::*, img::*, kd::KdTree, ply::{self, Splat, C0}, util::read_json};
use rayon::prelude::*;
use serde::Deserialize;
use std::{collections::HashMap, path::Path};

/// Canvas of all image work. The video is its centre; the network needs multiples of 64.
pub const W: usize = 1472;
pub const H: usize = 960;
/// Splats and ground farther than this from the car are not loaded (metres).
const MARGIN: f64 = 140.;
/// `part` of splats that belong to no object.
const NONE: u32 = u32::MAX;

#[derive(Deserialize)]
struct Map {
    sky: Option<String>,
    tiles: Vec<Tile>,
}
#[derive(Deserialize)]
struct Tile {
    kind: String,
    layer: Option<String>,
    file: String,
    bbox: [f64; 6],
}

/// One rendered frame, with what the repair must know about each pixel.
pub struct View {
    pub t: f64,
    pub pose: Pose,
    pub rgb: Rgb,
    /// Depth along the view axis, 0 where only sky was drawn.
    pub z: ImgF,
    /// Coverage by the photographic ground and by objects.
    pub road: Gray,
    pub object: Gray,
    /// A photograph saw this piece of the photographic ground.
    pub seen: Vec<bool>,
}

pub struct Scene {
    pub drive: Drive,
    /// Focal length in pixels; the principal point is the canvas centre.
    pub f: f64,
    ground: Vec<Splat>,
    objects: Vec<Splat>,
    /// Distance of the nearest photograph that saw each object splat, 0 if none did.
    near: Vec<f32>,
    /// Connected object of each object splat, or NONE.
    part: Vec<u32>,
    sky: ImgF,
    atlas: Atlas,
}

/// World direction through a pixel centre, one metre deep.
pub fn ray(pose: &Pose, f: f64, x: usize, y: usize) -> V3 {
    pose.r * V3::new((x as f64 + 0.5 - W as f64 / 2.) / f, (y as f64 + 0.5 - H as f64 / 2.) / f, 1.)
}

impl Scene {
    /// What a camera along `path` can see of `dir` between the times a and b.
    pub fn load(ws: &Space, dir: &Path, rig: &Rig, traj: &Trajectory, [a, b]: [f64; 2], path: &[V3], f: f64) -> Result<Self> {
        let map: Map = read_json(&dir.join("map.json"))?;
        let drive = Drive::load(dir)?;
        let car: Vec<V3> = (0..).map(|i| a - 5. + i as f64 * 0.5).take_while(|t| *t <= b + 5.).map(|t| traj.world_ego(t).p).collect();
        let close = |t: &&Tile| {
            let gap = |p: &V3, i: usize| (t.bbox[i] - p[i]).max(p[i] - t.bbox[i + 3]).max(0.);
            t.kind == "static" && car.iter().any(|p| gap(p, 0).hypot(gap(p, 1)) <= MARGIN)
        };
        let tiles: Vec<(bool, Vec<Splat>)> = map
            .tiles
            .iter()
            .filter(close)
            .collect::<Vec<_>>()
            .into_par_iter()
            .map(|t| {
                let mut v = ply::read(&dir.join(&t.file))?;
                v.retain(|s| s[17] as f64 <= b + 6. && s[18] as f64 > a - 6.);
                Ok((t.layer.as_deref() == Some("objects"), v))
            })
            .collect::<Result<_>>()?;
        let (mut ground, mut objects) = (vec![], vec![]);
        for (object, v) in tiles {
            if object { &mut objects } else { &mut ground }.extend(v);
        }
        let sky = read_rgb(&dir.join(map.sky.with_context(|| format!("{}: map.json has no sky", dir.display()))?))?;
        // The viewer reads its sky blurred by a coarse mip level.
        let sky = cv::gaussian(&sky.map(|v| v as f32), 3.);
        let xy: Vec<_> = path.iter().map(|p| [p.x, p.y]).collect();
        let atlas = Atlas::load(&dir.join("ground"), &xy, 150., f)?;
        let mut s = Self { drive, f, ground, near: vec![0.; objects.len()], part: vec![NONE; objects.len()], objects, sky, atlas };
        let tally = s.photographed(ws, rig, traj, a, b)?;
        s.clean(&tally, a, b);
        Ok(s)
    }

    /// How the front and pillar photographs around the clip show each object splat.
    fn photographed(&self, ws: &Space, rig: &Rig, traj: &Trajectory, a: f64, b: f64) -> Result<Vec<Tally>> {
        let keys = Keyframes::load(ws)?;
        let mut out = vec![Tally::default(); self.objects.len()];
        for cam in ["front", "left_pillar", "right_pillar"] {
            let lens = &rig[cam];
            for e in keys.frames.get(cam).into_iter().flatten().step_by(3).filter(|e| a - 10. <= e.t && e.t <= b + 10.) {
                let mask = |kind: &str| ws.at(format!("masks/{kind}/{cam}/{:06}.png", e.n));
                let (sky, dynamic) = (mask("sky"), mask("dyn"));
                if !sky.exists() || !dynamic.exists() {
                    continue;
                }
                let (sky, dynamic) = rayon::join(|| read_ids(&sky), || read_ids(&dynamic));
                let (sky, dynamic) = (sky?, dynamic?);
                let pose = traj.world_cam(lens, e.t, None);
                out.par_iter_mut().zip(&self.objects).for_each(|(o, s)| {
                    let x = centre(s);
                    let d = (x - pose.p).norm();
                    if d >= 60. {
                        return;
                    }
                    let v = pose.apply_inv(x);
                    let Some(uv) = (if v.z > 0.5 { lens.project(v) } else { None }) else { return };
                    let hit = |m: &Img<u16>| {
                        let (x, y) = (uv.x * m.w as f64 / lens.width as f64, uv.y * m.h as f64 / lens.height as f64);
                        (m.at((x as usize).min(m.w - 1), (y as usize).min(m.h - 1)) != 0) as u16
                    };
                    o.views += 1;
                    o.sky += hit(&sky);
                    o.vehicle += hit(&dynamic);
                    o.near = o.near.min(d as f32);
                });
            }
        }
        Ok(out)
    }

    /// Hide object splats that the photographs contradict, give crowns with sky in their colour the colour of
    /// the leaves around them, and find the connected objects near the road.
    fn clean(&mut self, tally: &[Tally], a: f64, b: f64) {
        let d = &self.drive;
        let i: Vec<usize> = (0..d.t.len()).filter(|&i| d.t[i] > a - 20. && d.t[i] < b + 20.).collect();
        if i.is_empty() || self.objects.is_empty() {
            return;
        }
        let road = KdTree::new(i.iter().map(|&i| [d.x[i], d.y[i]]).collect());
        // Distance from the driven path and height above it.
        let (off, up): (Vec<f64>, Vec<f64>) = self
            .objects
            .par_iter()
            .map(|s| {
                let (r, k) = road.nearest(&[s[0] as f64, s[1] as f64]);
                (r, s[2] as f64 - d.z[i[k]])
            })
            .unzip();

        let mut drop: Vec<bool> = tally.iter().map(|t| t.views >= 3 && (t.sky as f64 >= 0.6 * t.views as f64 || t.vehicle as f64 >= 0.5 * t.views as f64)).collect();
        // Sky behind a fifth of an upright column removes all of it: a misplaced pole would else break into pieces.
        let column = |s: &Splat| [s[0], s[1]].map(|v| (v as f64 / 0.75).floor() as i32);
        let mut columns: HashMap<[i32; 2], [u32; 3]> = HashMap::new();
        for (k, t) in tally.iter().enumerate().filter(|(k, t)| up[*k] > 1. && t.views >= 3) {
            let c = columns.entry(column(&self.objects[k])).or_default();
            [1, t.views as u32, t.sky as u32].iter().zip(c).for_each(|(v, c)| *c += v);
        }
        columns.retain(|_, [n, views, sky]| *n >= 20 && *sky as f64 >= 0.2 * *views as f64);
        for (k, s) in self.objects.iter().enumerate() {
            drop[k] |= up[k] > 1. && columns.contains_key(&column(s));
        }

        let colour = |s: &Splat| lab::units(lab::pixel(&[6, 7, 8].map(|k| ((0.5 + C0 as f32 * s[k]) * 255.) as u8)));
        let labs: Vec<_> = self.objects.par_iter().map(colour).collect();
        let tree: Vec<usize> = (0..labs.len()).filter(|&k| up[k] > 2. && !drop[k]).collect();
        let leaves = [0, 1, 2].map(|c| ds_core::util::median(&tree.iter().map(|&k| labs[k][c] as f64).collect::<Vec<_>>()) as f32);
        let half = &self.sky.data[..self.sky.h / 2 * self.sky.w * 3];
        let sky = [0, 1, 2].map(|c| (half.iter().skip(c).step_by(3).map(|v| *v as f64).sum::<f64>() / (half.len() / 3) as f64) as u8);
        let sky = lab::units(lab::pixel(&sky));
        let far = |a: [f32; 3], b: [f32; 3]| (0..3).map(|c| (a[c] - b[c]).powi(2)).sum::<f32>();
        // Bright, and nearer to the sky's colour than to that of the leaves.
        let mut pale = vec![false; labs.len()];
        tree.iter().for_each(|&k| pale[k] = far(labs[k], sky) < far(labs[k], leaves) && labs[k][0] > leaves[0] + 8.);
        let good: Vec<usize> = (0..labs.len()).filter(|&k| !pale[k] && !drop[k] && up[k] > 1.).collect();
        if !good.is_empty() {
            let place = |k: usize| [0, 1, 2].map(|c| self.objects[k][c] as f64);
            let near = KdTree::new(good.iter().map(|&k| place(k)).collect());
            let new: Vec<_> = (0..pale.len())
                .into_par_iter()
                .filter(|&k| pale[k])
                .map(|k| {
                    let v = near.knn(&place(k), 16, 6.);
                    let mean = [6, 7, 8].map(|c| v.iter().map(|n| self.objects[good[n.1]][c]).sum::<f32>() / v.len() as f32);
                    (k, (!v.is_empty()).then_some(mean))
                })
                .collect();
            for (k, c) in new {
                match c {
                    Some(c) => self.objects[k][6..9].copy_from_slice(&c),
                    None => drop[k] = true,
                }
            }
        }

        self.near = tally.iter().map(|t| if t.views > 0 { t.near } else { 0. }).collect();
        self.part = parts(&self.objects, |k| up[k] >= 1. && off[k] < 60.);
        // Dropped splats are invisible but still tell which objects are too close.
        self.objects.iter_mut().zip(&drop).filter(|v| *v.1).for_each(|(s, _)| s[9] = -30.);
    }

    /// Object splats no photograph supports from where the chase camera is. Whole objects go: partly faded
    /// ones look like ghosts.
    fn hidden(&self, t: f64, pose: &Pose) -> Vec<bool> {
        let (d, cam) = (&self.drive, pose.p);
        let to_car = V3::new(d.at(&d.x, t), d.at(&d.y, t), d.at(&d.z, t) + 0.8) - cam;
        let rule = |s: &Splat, near: f32| {
            let x = centre(s);
            let v = x - cam;
            let r = v.norm();
            if r > 40. {
                return false; // beyond the reach of every rule below
            }
            let u = v.dot(&to_car) / to_car.norm_squared();
            let c = pose.apply_inv(x);
            let top = c.z > 0.3 && self.f * c.y / c.z < -(H as f64) / 6.;
            r < 7.
                || (u > 0. && u < 0.92 && (v - to_car * u).norm() < 2.2)
                || (r < 15. && (x.z > cam.z - 1. || top))
                || r < 0.6 * near as f64
        };
        let mut hide: Vec<bool> = self.objects.par_iter().zip(&self.near).map(|(s, n)| rule(s, *n)).collect();
        let mut gone = vec![false; self.part.iter().filter(|p| **p != NONE).max().map_or(0, |p| *p as usize + 1)];
        self.part.iter().zip(&hide).filter(|(p, h)| **h && **p != NONE).for_each(|(p, _)| gone[*p as usize] = true);
        hide.par_iter_mut().zip(&self.part).for_each(|(h, p)| *h |= *p != NONE && gone[*p as usize]);
        hide
    }

    /// Colour of the panorama (equirectangular, +x in the middle), never below the horizon.
    fn sky_at(&self, d: V3) -> [f32; 3] {
        let m = &self.sky;
        let u = (0.5 - d.y.atan2(d.x) / std::f64::consts::TAU).rem_euclid(1.);
        let v = (0.5 + (d.z / d.norm()).clamp(-1., 1.).asin() / std::f64::consts::PI).max(0.505);
        let (x, y) = (u * m.w as f64 - 0.5, ((1. - v) * m.h as f64 - 0.5).max(0.));
        let (x0, y0) = (x.floor(), y as usize);
        let (a, b) = ((x - x0) as f32, y.fract() as f32);
        let x0 = (x0 as isize).rem_euclid(m.w as isize) as usize;
        let row = |y: usize, c: usize| m.px(x0, y)[c] * (1. - a) + m.px((x0 + 1) % m.w, y)[c] * a;
        [0, 1, 2].map(|c| row(y0, c) * (1. - b) + row((y0 + 1).min(m.h - 1), c) * b)
    }

    pub fn view(&self, t: f64, pose: Pose) -> View {
        let k = [self.f, self.f, W as f64 / 2., H as f64 / 2.];
        let mut sky = vec![0f32; W * H * 3];
        sky.par_chunks_mut(3).enumerate().with_min_len(W).for_each(|(i, p)| p.copy_from_slice(&self.sky_at(ray(&pose, self.f, i % W, i / W))));
        let mut ground = Layer::new(W, H, Some(&sky));
        ground.draw(&pose, k, t as f32, self.ground.par_iter());
        let mut objects = Layer::new(W, H, None);
        let hidden = self.hidden(t, &pose);
        objects.draw(&pose, k, t as f32, self.objects.par_iter().zip(&hidden).filter(|v| !*v.1).map(|v| v.0));

        // Where each pixel meets the photographic ground: x, y, depth.
        let p = pose.p;
        let z0 = self.atlas.z([p.x, p.y], p.z - 5.5);
        let mut hits = vec![[0f64; 3]; W * H];
        hits.par_iter_mut().enumerate().with_min_len(W).for_each(|(i, o)| {
            let d = ray(&pose, self.f, i % W, i / W);
            let depth = |z: f64| ((z - p.z) / d.z.min(-0.02)).clamp(0., 160.);
            let mut s = depth(z0);
            if d.z < -0.02 {
                (0..3).for_each(|_| s = depth(self.atlas.z([p.x + d.x * s, p.y + d.y * s], z0)));
            }
            *o = [p.x + d.x * s, p.y + d.y * s, s];
        });
        // Metres per pixel between the neighbours a and b.
        let slope = |a: usize, b: usize, n: usize| [0, 1].map(|c| (hits[b][c] - hits[a][c]) / n as f64);

        let mut v = View { t, pose, rgb: Rgb::new(W, H, 3), z: ImgF::new(W, H, 1), road: Gray::new(W, H, 1), object: Gray::new(W, H, 1), seen: vec![false; W * H] };
        let rows = (v.rgb.data.par_chunks_mut(3 * W), v.z.data.par_chunks_mut(W), v.road.data.par_chunks_mut(W), v.object.data.par_chunks_mut(W), v.seen.par_chunks_mut(W));
        rows.into_par_iter().enumerate().for_each(|(y, (rgb, z, road, object, seen))| {
            let (y0, y1) = (y.saturating_sub(1), (y + 1).min(H - 1));
            for x in 0..W {
                let d = ray(&pose, self.f, x, y);
                let norm = d.norm() as f32;
                let [px, py, depth] = hits[y * W + x];
                let mut tex = [0f32; 4];
                if d.z < -0.02 && depth < 150. {
                    let (x0, x1) = (x.saturating_sub(1), (x + 1).min(W - 1));
                    let (dx, dy) = (slope(y * W + x0, y * W + x1, x1 - x0), slope(y0 * W + x, y1 * W + x, y1 - y0));
                    // Four samples along the view direction, where a pixel covers the most ground.
                    let foot = dx[0].hypot(dx[1]).max(dy[0].hypot(dy[1]) / 4.);
                    for k in [-0.375, -0.125, 0.125, 0.375] {
                        let s = self.atlas.rgba([px + dy[0] * k, py + dy[1] * k], foot);
                        (0..4).for_each(|c| tex[c] += s[c] * 0.25);
                    }
                }
                let under = ground.rgb(x, y);
                let zg = if tex[3] > 0.5 { depth as f32 } else if ground.alpha(x, y) > 0.5 { ground.range(x, y) / norm } else { 0. };
                let zo = objects.range(x, y) / norm;
                let (mut front, mut ao) = (objects.rgb(x, y), objects.alpha(x, y));
                if zo > 0. && zg > 0. && zo > zg * 1.03 + 0.3 {
                    (front, ao) = ([0.; 3], 0.);
                }
                for c in 0..3 {
                    rgb[3 * x + c] = (front[c] + (1. - ao) * (tex[c] + (1. - tex[3]) * under[c]) + 0.5) as u8;
                }
                z[x] = if ao >= 0.5 { zo } else { zg };
                road[x] = (tex[3] * 255.) as u8;
                object[x] = (ao * 255.) as u8;
                seen[x] = tex[3] > 0.02 && self.atlas.observed([px, py]);
            }
        });
        v
    }
}

fn centre(s: &Splat) -> V3 {
    V3::new(s[0] as f64, s[1] as f64, s[2] as f64)
}

/// Photographs in which a splat is visible, and what they show at its place.
#[derive(Clone, Copy)]
struct Tally {
    views: u16,
    sky: u16,
    vehicle: u16,
    near: f32,
}
impl Default for Tally {
    fn default() -> Self {
        Self { views: 0, sky: 0, vehicle: 0, near: f32::INFINITY }
    }
}

/// Connected objects among the splats with `keep`: touching half-metre voxels, cut into cells of 8 m so that of
/// a row of touching crowns only the part near the camera is hidden.
fn parts(splats: &[Splat], keep: impl Fn(usize) -> bool) -> Vec<u32> {
    let voxel = |s: &Splat| [0, 1, 2].map(|c| (s[c] as f64 / 0.5).floor() as i32);
    let mut ids: HashMap<[i32; 3], u32> = HashMap::new();
    for (_, s) in splats.iter().enumerate().filter(|v| keep(v.0)) {
        let n = ids.len() as u32;
        ids.entry(voxel(s)).or_insert(n);
    }
    let mut parent: Vec<u32> = (0..ids.len() as u32).collect();
    fn root(parent: &mut [u32], mut i: u32) -> u32 {
        while parent[i as usize] != i {
            parent[i as usize] = parent[parent[i as usize] as usize];
            i = parent[i as usize];
        }
        i
    }
    for (v, &i) in &ids {
        // The 13 of 26 neighbours that come first; the others see this voxel as theirs.
        for n in 0..13 {
            if let Some(&j) = ids.get(&[v[0] + n / 9 - 1, v[1] + n / 3 % 3 - 1, v[2] + n % 3 - 1]) {
                let (a, b) = (root(&mut parent, i), root(&mut parent, j));
                parent[a.max(b) as usize] = a.min(b);
            }
        }
    }
    let mut cells = HashMap::new();
    let mut part = |k: usize, s: &Splat| {
        if !keep(k) {
            return NONE;
        }
        let n = cells.len() as u32;
        *cells.entry((root(&mut parent, ids[&voxel(s)]), [s[0], s[1]].map(|v| (v as f64 / 8.).floor() as i32))).or_insert(n)
    };
    splats.iter().enumerate().map(|(k, s)| part(k, s)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn connects_objects() {
        let at = |x: f32, z: f32| {
            let mut s = [0.; ply::FIELDS.len()];
            (s[0], s[2]) = (x, z);
            s
        };
        // A leaning pole, a crown that crosses the 8 m cell border, a low splat between them.
        let v = [at(0.1, 1.2), at(0.6, 1.7), at(1.1, 2.2), at(3., 0.2), at(7.8, 3.), at(8.2, 3.)];
        let p = parts(&v, |k| v[k][2] >= 1.);
        assert_eq!(p, [0, 0, 0, NONE, 1, 2]);
    }
}
