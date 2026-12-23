//! GPU side of the appearance fit: geometry never moves, so projection, tile binning and depth order are made on
//! the CPU, and `raster.wgsl` composites, differentiates and updates colour and opacity.
use anyhow::{anyhow, ensure, Context, Result};
use bytemuck::{Pod, Zeroable};
use ds_core::{
    geom::{Pose, V3},
    ply::{Splat, C0},
};
use nalgebra::Quaternion;
use rayon::prelude::*;
use std::sync::{Arc, Mutex};
use wgpu::*;

const TILE: usize = 16;
/// The compositor skips splats fainter than this.
const FAINT: f64 = 1. / 255.;
const NEAR: f64 = 0.28;
/// Pixel variance added to every footprint against aliasing.
const BLUR: f64 = 0.25;
/// How far the fit may raise an opacity logit.
const LOGIT_UP: f64 = 0.44;

/// A pinhole image to reproduce, in linear order.
pub struct Crop {
    pub pose: Pose,
    pub k: [f64; 4],
    pub w: usize,
    pub h: usize,
    pub rgb: Vec<[f32; 3]>,
    pub weight: Vec<f32>,
    pub sky: Vec<bool>,
    /// Depth along the axis in metres (0 = unknown) and its weight; empty without depth.
    pub depth: Vec<f32>,
    pub depth_weight: Vec<f32>,
    /// Weight of the whole image.
    pub trust: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Step {
    w: u32,
    h: u32,
    n: u32,
    drawn: u32,
    photo: f32,
    edge: f32,
    sky: f32,
    depth: f32,
    rate: f32,
    colour_range: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Geom {
    u: f32,
    v: f32,
    conic: [f32; 3],
    comp: f32,
    logz: f32,
    id: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Target {
    rgb: [f32; 3],
    weight: f32,
    sky: f32,
    depth_weight: f32,
    logz: f32,
    pad: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Moments {
    anchor: [f32; 4],
    m: [f32; 4],
    v: [f32; 4],
    decay: [f32; 4],
}

/// Everything one update uploads.
pub struct Packet {
    step: Step,
    geom: Vec<Geom>,
    pairs: Vec<u32>,
    tiles: Vec<u32>,
    want: Vec<Target>,
    ids: Vec<u32>,
}

struct Shape {
    p: V3,
    /// Upper triangle of the world covariance.
    cov: [f64; 6],
    /// Culling radius.
    radius: f64,
    /// Highest opacity the fit can reach.
    opacity: f64,
}

/// Fixed geometry of the splats.
pub struct Shapes(Vec<Shape>);

pub fn sigmoid(x: impl Into<f64>) -> f64 {
    1. / (1. + (-x.into()).exp())
}

/// World covariance axes (columns: unit axis times sigma) of a splat.
fn axes(a: &Splat) -> nalgebra::Matrix3<f64> {
    let q = Quaternion::new(a[13] as f64, a[14] as f64, a[15] as f64, a[16] as f64);
    let r = nalgebra::UnitQuaternion::from_quaternion(q).to_rotation_matrix().into_inner();
    r * nalgebra::Matrix3::from_diagonal(&V3::new(a[10] as f64, a[11] as f64, a[12] as f64).map(f64::exp))
}

impl Shapes {
    pub fn new(splats: &[Splat]) -> Self {
        Self(
            splats
                .par_iter()
                .map(|a| {
                    let m = axes(a);
                    let c = m * m.transpose();
                    Shape {
                        p: V3::new(a[0] as f64, a[1] as f64, a[2] as f64),
                        cov: [c.m11, c.m12, c.m13, c.m22, c.m23, c.m33],
                        radius: a[10].max(a[11]).max(a[12]).exp() as f64 * 4.5 + 0.01,
                        opacity: sigmoid(a[9] as f64 + LOGIT_UP),
                    }
                })
                .collect(),
        )
    }

    /// Splats whose sphere touches the frustum between 0.25 m and 225 m.
    fn visible(&self, c: &Crop) -> Vec<u32> {
        let [fx, fy, cx, cy] = c.k;
        let sides = [-cx / fx, (c.w as f64 - cx) / fx, -cy / fy, (c.h as f64 - cy) / fy];
        let slant = sides.map(|f| f.hypot(1.));
        let rt = c.pose.r.transpose();
        self.0
            .par_iter()
            .enumerate()
            .filter(|(_, s)| {
                let (q, r) = (rt * (s.p - c.pose.p), s.radius);
                q.z + r >= 0.25
                    && q.z - r <= 225.
                    && q.x - q.z * sides[0] >= -r * slant[0]
                    && q.x - q.z * sides[1] <= r * slant[1]
                    && q.y - q.z * sides[2] >= -r * slant[2]
                    && q.y - q.z * sides[3] <= r * slant[3]
            })
            .map(|(i, _)| i as u32)
            .collect()
    }

    /// Footprint on the image (local affine approximation of the projection), and its first and last tiles.
    fn project(&self, id: u32, c: &Crop, rt: &nalgebra::Matrix3<f64>) -> Option<(Geom, f32, [usize; 4])> {
        let s = &self.0[id as usize];
        let [fx, fy, cx, cy] = c.k;
        let q = rt * (s.p - c.pose.p);
        if q.z <= NEAR {
            return None;
        }
        // Clamped to just outside the view: the approximation grows without bound off the axis.
        let (lx, ly) = (0.65 * c.w as f64 / fx, 0.65 * c.h as f64 / fy);
        let (tx, ty) = ((q.x / q.z).clamp(-lx, lx), (q.y / q.z).clamp(-ly, ly));
        let row = |f: f64, axis: usize, t: f64| (rt.row(axis) - rt.row(2) * t) * (f / q.z);
        let (jx, jy) = (row(fx, 0, tx), row(fy, 1, ty));
        let [xx, xy, xz, yy, yz, zz] = s.cov;
        let cov = nalgebra::Matrix3::new(xx, xy, xz, xy, yy, yz, xz, yz, zz);
        let (cx_, cy_) = (jx * cov, jy * cov);
        let (sxx, sxy, syy) = (cx_.dot(&jx), cx_.dot(&jy), cy_.dot(&jy));
        let (a, d) = (sxx + BLUR, syy + BLUR);
        let det = a * d - sxy * sxy;
        if !(det > 1e-12) {
            return None;
        }
        let comp = ((sxx * syy - sxy * sxy).max(0.) / det).min(1.).sqrt();
        // The opacity sets where the splat falls below FAINT. Binned for the highest one the fit can reach: the
        // compositor skips what is fainter, so tiles need not follow the fit.
        let ratio = s.opacity * comp / FAINT;
        if !(ratio > 1.) {
            return None;
        }
        let extent = (2. * ratio.ln()).sqrt();
        let (u, v) = (fx * q.x / q.z + cx, fy * q.y / q.z + cy);
        let (hx, hy) = (extent * a.sqrt(), extent * d.sqrt());
        if u + hx < 0. || v + hy < 0. {
            return None;
        }
        let tile = |x: f64| x.max(0.) as usize / TILE;
        let last = [(c.w - 1) / TILE, (c.h - 1) / TILE];
        let range = [tile(u - hx), tile(u + hx).min(last[0]), tile(v - hy), tile(v + hy).min(last[1])];
        if range[0] > range[1] || range[2] > range[3] {
            return None;
        }
        let conic = [d / det, -sxy / det, a / det].map(|x| x as f32);
        let g = Geom { u: u as f32, v: v as f32, conic, comp: comp as f32, logz: q.z.clamp(0.25, 220.).ln() as f32, id };
        Some((g, q.z as f32, range))
    }

    /// Prepare the update towards a crop; None when no splat is in view.
    pub fn plan(&self, c: &Crop, colour_range: f64) -> Option<Packet> {
        let ids = self.visible(c);
        if ids.is_empty() {
            return None;
        }
        let rt = c.pose.r.transpose();
        let found: Vec<_> = ids.par_iter().map(|&i| self.project(i, c, &rt)).collect();
        let across = c.w.div_ceil(TILE);
        let mut bins: Vec<Vec<(f32, u32)>> = vec![vec![]; across * c.h.div_ceil(TILE)];
        let (mut geom, mut order, mut rest) = (vec![], vec![], vec![]);
        for (&id, f) in ids.iter().zip(found) {
            let Some((g, z, [x0, x1, y0, y1])) = f else {
                rest.push(id);
                continue;
            };
            for y in y0..=y1 {
                for x in x0..=x1 {
                    bins[y * across + x].push((z, geom.len() as u32));
                }
            }
            geom.push(g);
            order.push(id);
        }
        bins.par_iter_mut().for_each(|b| b.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1))));
        let mut tiles = vec![0];
        bins.iter().for_each(|b| tiles.push(tiles.last().unwrap() + b.len() as u32));
        let drawn = geom.len() as u32;
        order.extend(rest);

        let area = (c.w * c.h) as f64;
        let share = |sum: f64, floor: f64| c.trust / sum.max(floor * area);
        let total = |v: &[f32]| v.iter().map(|&x| x as f64).sum::<f64>();
        let step = Step {
            w: c.w as u32,
            h: c.h as u32,
            n: ids.len() as u32,
            drawn,
            photo: (share(total(&c.weight), 0.22) / 3.) as f32,
            edge: (c.trust * 0.27 * 0.25 / 3.) as f32,
            sky: (0.21 * share(c.sky.iter().filter(|&&s| s).count() as f64, 0.21)) as f32,
            depth: (0.028 * share(total(&c.depth_weight), 0.22)) as f32,
            rate: c.trust.clamp(0.035, 1.) as f32,
            colour_range: colour_range as f32,
        };
        let want = (0..c.w * c.h)
            .map(|i| {
                let z = c.depth.get(i).copied().unwrap_or(0.);
                Target {
                    rgb: c.rgb[i],
                    weight: c.weight[i],
                    sky: c.sky[i] as u8 as f32,
                    depth_weight: if z > 0. { c.depth_weight[i] } else { 0. },
                    logz: z.max(1.).ln(),
                    pad: 0.,
                }
            })
            .collect();
        let pairs = bins.into_iter().flatten().map(|p| p.1).collect();
        Some(Packet { step, geom, pairs, tiles, want, ids: order })
    }
}

/// Bindings of raster.wgsl.
const PARAMS: usize = 1;
const COUNTS: usize = 7;
const MOMENTS: usize = 10;
const BINDINGS: usize = 12;
/// Entry points of an update in order, and the bindings each one uses.
const PASSES: [(&str, &[usize]); 6] = [
    ("forward", &[0, 1, 2, 3, 4, 6]),
    ("count", &[0, 5, 6, 7]),
    ("loss", &[0, 5, 6, 7, 8]),
    ("backward", &[0, 1, 2, 3, 4, 6, 8, 9]),
    ("adam", &[0, 1, 2, 9, 10, 11]),
    ("dump", &[0, 1, 2, 9, 10, 11]),
];
/// Updates queued on the GPU while the CPU prepares the next one.
const QUEUED: usize = 3;

pub struct Raster {
    device: Device,
    queue: Queue,
    passes: Vec<ComputePipeline>,
    buffers: Vec<Buffer>,
    running: std::collections::VecDeque<SubmissionIndex>,
    error: Arc<Mutex<Option<String>>>,
    pub adapter: String,
}

fn buffer(device: &Device, size: u64, usage: BufferUsages) -> Buffer {
    device.create_buffer(&BufferDescriptor { label: None, size, usage: usage | BufferUsages::COPY_DST, mapped_at_creation: false })
}

impl Raster {
    /// None when this computer has no Vulkan or DirectX 12 adapter.
    pub fn new(splats: &[Splat]) -> Result<Option<Self>> {
        let mut d = InstanceDescriptor::new_without_display_handle();
        d.backends = Backends::VULKAN | Backends::DX12;
        let instance = Instance::new(d);
        let options = RequestAdapterOptions { power_preference: PowerPreference::HighPerformance, ..Default::default() };
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&options)) else { return Ok(None) };
        let limits = adapter.limits();
        let info = adapter.get_info();
        let name = format!("{} ({:?})", info.name, info.backend);
        let largest = (splats.len().max(1) * size_of::<Moments>()) as u64;
        // shortcut: one buffer per array; split it when a window needs more than 2 GB / 64 B = 33 million splats.
        ensure!(largest <= limits.max_buffer_size.min(limits.max_storage_buffer_binding_size as u64), "{} splats are too many for {name}", splats.len());
        let desc = DeviceDescriptor { required_limits: limits, ..Default::default() };
        let (device, queue) = pollster::block_on(adapter.request_device(&desc)).with_context(|| format!("open {name}"))?;
        let error = Arc::new(Mutex::new(None));
        let slot = error.clone();
        device.on_uncaptured_error(Arc::new(move |e: Error| {
            slot.lock().unwrap().get_or_insert(e.to_string());
        }));
        let module = device.create_shader_module(include_wgsl!("raster.wgsl"));
        let passes = PASSES
            .iter()
            .map(|(entry, _)| {
                device.create_compute_pipeline(&ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: None,
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                })
            })
            .collect();
        let buffers = (0..BINDINGS).map(|i| buffer(&device, 64, if i == 0 { BufferUsages::UNIFORM } else { BufferUsages::STORAGE })).collect();
        let mut out = Self { device, queue, passes, buffers, running: Default::default(), error, adapter: name };
        let rgb = |c: f32| (0.5 + C0 * c as f64) as f32;
        let params: Vec<[f32; 4]> = splats.iter().map(|a| [rgb(a[6]), rgb(a[7]), rgb(a[8]), a[9]]).collect();
        let moments: Vec<Moments> = params.iter().map(|&anchor| Moments { anchor, m: [0.; 4], v: [0.; 4], decay: [1.; 4] }).collect();
        out.upload(PARAMS, &params);
        out.upload(MOMENTS, &moments);
        out.check()?;
        Ok(Some(out))
    }

    /// Make a binding at least `size` bytes long. Its content is lost when it grows.
    fn reserve(&mut self, binding: usize, size: usize) {
        if self.buffers[binding].size() < size as u64 {
            let usage = BufferUsages::STORAGE | BufferUsages::COPY_SRC;
            self.buffers[binding] = buffer(&self.device, (size as u64 * 5 / 4).next_multiple_of(64), usage);
        }
    }

    fn upload<T: Pod>(&mut self, binding: usize, data: &[T]) {
        let bytes = bytemuck::cast_slice(data);
        self.reserve(binding, bytes.len());
        self.queue.write_buffer(&self.buffers[binding], 0, bytes);
    }

    fn check(&self) -> Result<()> {
        match self.error.lock().unwrap().take() {
            Some(e) => Err(anyhow!("{}: {e}", self.adapter)),
            None => Ok(()),
        }
    }

    pub fn update(&mut self, p: &Packet, rate: f64) -> Result<()> {
        self.run(p, rate, &[0, 1, 2, 3, 4])
    }

    fn run(&mut self, p: &Packet, rate: f64, passes: &[usize]) -> Result<()> {
        let pixels = p.want.len();
        let step = Step { rate: p.step.rate * rate as f32, ..p.step };
        self.queue.write_buffer(&self.buffers[0], 0, bytemuck::bytes_of(&step));
        self.upload(2, &p.geom);
        self.upload(3, &p.pairs);
        self.upload(4, &p.tiles);
        self.upload(5, &p.want);
        self.reserve(6, pixels * 32);
        self.reserve(8, pixels * 20);
        self.reserve(9, p.geom.len() * 32);
        self.upload(11, &p.ids);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&self.buffers[COUNTS], 0, None);
        for &i in passes {
            let entries: Vec<_> = PASSES[i].1.iter().map(|&b| BindGroupEntry { binding: b as u32, resource: self.buffers[b].as_entire_binding() }).collect();
            let layout = self.passes[i].get_bind_group_layout(0);
            let group = self.device.create_bind_group(&BindGroupDescriptor { label: None, layout: &layout, entries: &entries });
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.passes[i]);
            pass.set_bind_group(0, &group, &[]);
            if i < 4 {
                pass.dispatch_workgroups(p.step.w.div_ceil(16), p.step.h.div_ceil(16), 1);
            } else {
                pass.dispatch_workgroups(p.step.n.div_ceil(256), 1, 1);
            }
        }
        self.running.extend(self.queue.submit([encoder.finish()]));
        if self.running.len() > QUEUED {
            let done = self.running.pop_front();
            self.device.poll(PollType::Wait { submission_index: done, timeout: None }).with_context(|| self.adapter.clone())?;
        }
        self.check()
    }

    /// Colour (0..1) and opacity logit of the first `n` splats.
    pub fn read(&self, n: usize) -> Result<Vec<[f32; 4]>> {
        let size = (n * 16) as u64;
        if n == 0 {
            return Ok(vec![]);
        }
        let out = buffer(&self.device, size, BufferUsages::MAP_READ);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&self.buffers[PARAMS], 0, &out, 0, size);
        self.queue.submit([encoder.finish()]);
        out.map_async(MapMode::Read, .., |_| ());
        self.device.poll(PollType::wait_indefinitely()).with_context(|| self.adapter.clone())?;
        self.check()?;
        let view = out.get_mapped_range(..).map_err(|e| anyhow!("{}: {e}", self.adapter))?;
        Ok(bytemuck::pod_collect_to_vec(&view))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The loss of a packet in f64, straight from its definition.
    fn loss(p: &Packet, c: &Crop, params: &[[f64; 4]], anchor: &[[f64; 4]]) -> f64 {
        let (w, h) = (c.w as i32, c.h as i32);
        let area = (w * h) as f64;
        let mut image = vec![];
        for i in 0..w * h {
            let (x, y) = (i % w, i / w);
            let tile = (y / 16 * ((w + 15) / 16) + x / 16) as usize;
            let (mut t, mut rgb, mut cover, mut logz) = (1., [0.; 3], 0., 0.);
            for &k in &p.pairs[p.tiles[tile] as usize..p.tiles[tile + 1] as usize] {
                let g = &p.geom[k as usize];
                let (dx, dy) = (x as f64 + 0.5 - g.u as f64, y as f64 + 0.5 - g.v as f64);
                let [a, b, d] = g.conic.map(|v| v as f64);
                let v = params[g.id as usize];
                let alpha = (sigmoid(v[3]) * g.comp as f64 * (-0.5 * (a * dx * dx + 2. * b * dx * dy + d * dy * dy)).exp()).min(0.99);
                if alpha < FAINT {
                    continue;
                }
                if t * (1. - alpha) < 1e-4 {
                    break;
                }
                (0..3).for_each(|j| rgb[j] += t * alpha * v[j]);
                cover += t * alpha;
                logz += t * alpha * g.logz as f64;
                t *= 1. - alpha;
            }
            [22., 26., 30.].iter().zip(&mut rgb).for_each(|(b, o)| *o += t * b / 255.);
            image.push((rgb, cover, logz));
        }
        let error = |i: usize| std::array::from_fn::<f64, 3, _>(|j| image[i].0[j] - c.rgb[i][j] as f64);
        let soft = |d: [f64; 3], e: f64| d.iter().map(|v| (v * v + e * e).sqrt()).sum::<f64>() / 3.;
        let (mut photo, mut sky, mut depth) = (0., 0., 0.);
        for i in 0..image.len() {
            let (_, cover, logz) = image[i];
            photo += c.weight[i] as f64 * soft(error(i), 0.006);
            sky += cover * c.sky[i] as u8 as f64;
            if c.depth[i] > 0. && cover > 0.3 {
                depth += c.depth_weight[i] as f64 * (logz / cover - (c.depth[i] as f64).max(1.).ln()).abs().min(0.65);
            }
        }
        let mut edge = 0.;
        for (ox, oy) in [(1, 0), (0, 1), (3, 0), (0, 3)] {
            let (mut sum, mut n) = (0., 0.);
            for i in 0..w * h {
                let (x, y, i) = (i % w + ox, i / w + oy, i as usize);
                let j = (y * w + x) as usize;
                if x < w && y < h && [i, j].iter().all(|&k| c.weight[k] > 0.18 && image[k].1 > 0.24) {
                    sum += soft(std::array::from_fn(|k| error(i)[k] - error(j)[k]), 0.008);
                    n += 1.;
                }
            }
            edge += 0.25 * sum / f64::max(n, 1.);
        }
        let total = |v: &[f32]| v.iter().map(|&x| x as f64).sum::<f64>();
        let count = c.sky.iter().filter(|&&s| s).count() as f64;
        let n = p.ids.len() as f64;
        let moved = |k: usize| p.ids.iter().map(|&i| (params[i as usize][k] - anchor[i as usize][k]).powi(2)).sum::<f64>();
        let data = photo / total(&c.weight).max(0.22 * area) + 0.27 * edge + 0.21 * sky / count.max(0.21 * area)
            + 0.028 * depth / total(&c.depth_weight).max(0.22 * area);
        c.trust * data + 0.0005 * (0..3).map(moved).sum::<f64>() / (3. * n) + 0.0002 * moved(3) / n
    }

    #[test]
    fn gradient_matches_finite_differences() {
        let mut s = 5u64;
        let mut rnd = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 40) as f32 / (1u64 << 24) as f32
        };
        let (w, h) = (48, 32);
        let splats: Vec<Splat> = (0..90)
            .map(|i| {
                let z = 4. + 12. * rnd();
                let mut a = [0.; 24];
                (a[0], a[1], a[2]) = ((rnd() - 0.5) * z, (rnd() - 0.5) * 0.7 * z, z);
                (6..9).for_each(|k| a[k] = 3. * (rnd() - 0.5));
                // Some are opaque enough to reach the 0.99 cap, one is behind the camera.
                a[9] = if i % 9 == 0 { 7. } else { 4. * (rnd() - 0.4) };
                (10..13).for_each(|k| a[k] = -2.5 + 1.8 * rnd());
                (13..17).for_each(|k| a[k] = rnd() - 0.5);
                a[2] = if i == 40 { -3. } else { a[2] };
                a
            })
            .collect();
        let n = w * h;
        let crop = Crop {
            pose: Pose::IDENTITY,
            k: [50., 50., 24., 16.],
            w,
            h,
            rgb: (0..n).map(|_| [rnd(), rnd(), rnd()]).collect(),
            weight: (0..n).map(|_| if rnd() < 0.2 { 0. } else { rnd() }).collect(),
            sky: (0..n).map(|i| i % w > 36).collect(),
            depth: (0..n).map(|_| if rnd() < 0.2 { 0. } else { 3. + 10. * rnd() }).collect(),
            depth_weight: (0..n).map(|_| rnd()).collect(),
            trust: 0.7,
        };
        let shapes = Shapes::new(&splats);
        let Some(mut gpu) = Raster::new(&splats).unwrap() else {
            eprintln!("skipped: no Vulkan or DirectX 12 adapter");
            return;
        };
        let packet = shapes.plan(&crop, 0.11).unwrap();
        let wide = |v: Vec<[f32; 4]>| v.into_iter().map(|p| p.map(|x| x as f64)).collect::<Vec<_>>();
        let anchor = wide(gpu.read(90).unwrap());
        (0..5).for_each(|_| gpu.update(&packet, 0.8).unwrap());
        let params = wide(gpu.read(90).unwrap());
        assert!(loss(&packet, &crop, &params, &anchor) < loss(&packet, &crop, &anchor, &anchor) - 1e-3);
        gpu.run(&packet, 0., &[0, 1, 2, 3, 5]).unwrap();
        let grad = wide(gpu.read(90).unwrap());
        let (mut worst, mut largest) = (0f64, 0f64);
        for &id in &packet.ids {
            for k in 0..4 {
                let at = |d: f64| {
                    let mut p = params.clone();
                    p[id as usize][k] += d;
                    loss(&packet, &crop, &p, &anchor)
                };
                let numeric = (at(1e-6) - at(-1e-6)) / 2e-6;
                worst = worst.max((numeric - grad[id as usize][k]).abs());
                largest = largest.max(numeric.abs());
            }
        }
        eprintln!("{}: worst gradient error {worst:.2e}, largest gradient {largest:.2e}", gpu.adapter);
        assert!(worst < 1e-4 * largest, "{worst:e} of {largest:e}");
    }
}
