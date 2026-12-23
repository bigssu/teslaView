//! Fusion of all pictures into the road splats of one 50 m tile (port of pipeline/road/ground_native.cpp).
//!
//! A cell of about 23 cm becomes road only on evidence: colour, road masks, agreement between
//! displaced exposures, and against the alternative that the pixels lie 32 or 84 cm above ground.
//! The mixed 32/64 bit arithmetic follows the original, whose thresholds sit on it.
use ds_core::{car, img::Rgb, ply::Splat};

/// Cells per side.
pub const M: usize = 220;
/// Side of a cell and of a tile in metres.
const S: f64 = 50. / M as f64;
pub const SIDE: f64 = 50.;
const INF: f32 = 1e9;

/// One picture. Mask bits: 1 usable pixel, 2 road, 4 road mask known.
pub struct Shot {
    pub im: Rgb,
    pub mask: Vec<u8>,
}

/// Geometry of one exposure.
pub struct Exposure {
    pub cam: usize,
    /// Index of the moment.
    pub packet: usize,
    /// Middle of the exposure.
    pub t: f64,
    /// Car position and heading vector.
    pub ego: [f64; 4],
    /// World-to-camera rotation, camera centre, road normal and offset at 17 rows.
    pub rows: [[f64; 16]; 17],
    /// Lens parameters and the largest angle of the lens model.
    pub lens: [f64; 9],
    /// Native width and height.
    pub size: [f32; 2],
    pub readout: f32,
    /// Standing still since the moment before.
    pub still: bool,
    /// Attitude uncertainty near the car and far from it, and road curvature.
    pub sigma: [f64; 2],
    pub curvature: f64,
}

#[derive(Clone, Copy)]
struct Node {
    u: f32,
    v: f32,
    z: f32,
    ok: bool,
}

/// Colours of a sixteenth of a cell.
#[derive(Clone, Copy, Default)]
struct Fine {
    w: f32,
    best: f32,
    sum: [f32; 3],
    /// Colour in the best exposure, and the mean colour of the cell there.
    winner: [u8; 3],
    base: [u8; 3],
}

/// An earlier look at a cell.
#[derive(Clone, Copy)]
struct Look {
    cam: usize,
    x: f32,
    y: f32,
    /// Quadrant brightness relative to the mean colour `col`.
    lum: [f32; 4],
    col: [f32; 3],
    /// Brightness around the cell for three assumed heights.
    sig: [[f32; 5]; 3],
}

/// Shape of the footprint of one exposure on a cell.
#[derive(Clone, Copy, Default)]
struct Footprint {
    /// Radii along and across the view, angle of the long axis.
    major: f32,
    minor: f32,
    axis: f32,
    /// Distance from the car, and sideways from its path.
    range: f32,
    lat: f32,
    /// Height and slope of the road.
    z: f32,
    nx: f32,
    ny: f32,
}

#[derive(Clone)]
struct Cell {
    looks: [Option<Look>; 3],
    next: usize,
    yes: i32,
    no: i32,
    /// Votes for something above the road, for the road plane, against and for the road mask.
    higher: i32,
    plane: i32,
    unroad: i32,
    road: i32,
    /// Subdivision of the emitted splats: 1, 4 or 16.
    level: Option<usize>,
    ids: [u32; 16],
    base: [f32; 3],
    bw: f32,
    best: f32,
    /// Smallest sideways distance of all accepted views.
    lat: f32,
    shape: Footprint,
    winner: usize,
    trusted: bool,
    inferred: bool,
    seen: bool,
    blocked: bool,
    detail: bool,
    polished: u8,
    against: i32,
    independent: i32,
    last: [f32; 2],
    evidence: f32,
    /// Best complete view that was not accepted, to close small holes.
    spare: f32,
    spare_shape: Footprint,
    spare_rgb: [[u8; 3]; 16],
}

const EMPTY: Cell = Cell {
    looks: [None; 3],
    next: 0,
    yes: 0,
    no: 0,
    higher: 0,
    plane: 0,
    unroad: 0,
    road: 0,
    level: None,
    ids: [0; 16],
    base: [0.; 3],
    bw: 0.,
    best: 0.,
    lat: 100.,
    shape: Footprint { major: 100., minor: 100., axis: 0., range: 100., lat: 100., z: 0., nx: 0., ny: 0. },
    winner: usize::MAX,
    trusted: false,
    inferred: false,
    seen: false,
    blocked: false,
    detail: false,
    polished: 0,
    against: 0,
    independent: 0,
    last: [1e8; 2],
    evidence: 1e8,
    spare: 0.,
    spare_shape: Footprint { major: 0., minor: 0., axis: 0., range: 100., lat: 100., z: 0., nx: 0., ny: 0. },
    spare_rgb: [[0; 3]; 16],
};

/// Interval in which a splat is seen without a real gap.
type Run = [f32; 2];

/// Extend the last interval by a sighting at `t`. False if a new interval has to start there.
fn extend(last: Option<&mut Run>, t: f32, skipped: bool) -> bool {
    match last {
        Some(r) if !(t - r[1] >= 0.25 && (skipped || t - r[1] > 0.42)) => {
            *r = [r[0].min(t), r[1].max(t)];
            true
        }
        _ => false,
    }
}

/// Sightings in the whole-drive layer, which stores the first two intervals and the last one.
#[derive(Clone, Copy, Default)]
struct Sight {
    runs: [Run; 3],
    n: u32,
    packet: u32,
}

struct Record {
    pos: [f32; 3],
    nx: f32,
    ny: f32,
    /// Radii and angle in the road plane.
    size: [f32; 2],
    theta: f32,
    alpha: f32,
    rgb: [u8; 3],
    birth: f32,
    death: f32,
    /// Sixteenth of the cell at its centre, and that centre as a fraction of the cell.
    bit: u16,
    at: [f32; 2],
    runs: Vec<Run>,
    /// Moment of the last sighting.
    packet: usize,
}

pub struct Tile {
    x: f64,
    y: f64,
    live: bool,
    cells: Vec<Cell>,
    fine: Vec<[Fine; 16]>,
    records: Vec<Record>,
    /// Live: splats of a cell that can still be seen.
    alive: Vec<Vec<u32>>,
    /// Whole drive: sightings for every possible splat of a cell (1 + 4 + 16), as splats are only
    /// made at the end.
    sights: Vec<[Sight; 21]>,
    changed: Vec<usize>,
    packets: usize,
    /// Memory of `see`.
    nodes: Vec<Option<Node>>,
}

fn project(x: f64, y: f64, raised: f32, e: &Exposure) -> Node {
    let [w, h] = e.size.map(|v| v as f64);
    let (mut u, mut v, mut z, mut ok) = (0., h * 0.5, 0., true);
    for _ in 0..3 {
        let a = &e.rows[((v * 16. / h).round() as i32).clamp(0, 16) as usize];
        z = -(a[12] * x + a[13] * y + a[15]) / a[14] + raised as f64;
        let d = [x - a[9], y - a[10], z - a[11]];
        let c: [f64; 3] = std::array::from_fn(|i| a[3 * i] * d[0] + a[3 * i + 1] * d[1] + a[3 * i + 2] * d[2]);
        // Clearly behind the camera, and below clearly outside the picture: the row does not matter.
        if c[2] < -0.5 {
            return Node { u: 0., v: 0., z: z as f32, ok: false };
        }
        let l = &e.lens;
        let r = (c[0] * c[0] + c[1] * c[1]).sqrt();
        let th = r.atan2(c[2]);
        let q = th * th;
        let k = th * (1. + q * (l[4] + q * (l[5] + q * (l[6] + q * l[7])))) / r.max(1e-12);
        u = l[0] * c[0] * k + l[2];
        v = l[1] * c[1] * k + l[3];
        ok = c[2] > 0. && th < l[8] && d[2] < -0.25;
        if (u / w - 0.5).abs().max((v / h - 0.5).abs()) > 1. {
            break;
        }
    }
    Node { u: u as f32, v: v as f32, z: z as f32, ok }
}

/// Splats per side and spacing of a level.
fn split(level: usize) -> (usize, f32) {
    (1 << level, (S / (1 << level) as f64) as f32)
}

/// Finest level the best footprint supports.
fn level(c: &Cell) -> usize {
    let s = &c.shape;
    if c.lat <= 6.1 && s.minor < 0.039 && ((c.winner == 0 && s.range < 26.) || (s.major < 0.076 && s.range < 20.)) {
        2
    } else if c.lat <= 10. && s.minor < 0.1 && s.major < 0.43 {
        1
    } else {
        0
    }
}

impl Tile {
    pub fn new(ix: i32, iy: i32, live: bool) -> Self {
        Self {
            x: ix as f64 * SIDE,
            y: iy as f64 * SIDE,
            live,
            cells: vec![EMPTY; M * M],
            fine: vec![[Fine::default(); 16]; M * M],
            records: vec![],
            alive: vec![vec![]; if live { M * M } else { 0 }],
            sights: if live { vec![] } else { vec![Default::default(); M * M] },
            changed: vec![],
            packets: 0,
            nodes: vec![],
        }
    }

    fn emit(&mut self, m: usize, level: usize, birth: f32) {
        let (nd, pitch) = split(level);
        let step = 4 / nd;
        let mut support = 0;
        for yy in -1..=1 {
            for xx in -1..=1 {
                let (x, y) = ((m % M) as i32 + xx, (m / M) as i32 + yy);
                let outside = x < 0 || y < 0 || x >= M as i32 || y >= M as i32;
                support += ((xx, yy) != (0, 0) && (outside || { let n = &self.cells[y as usize * M + x as usize]; n.trusted && n.yes > 0 })) as i32;
            }
        }
        let border = ((support + 1) as f32 / 8.).clamp(0.30, 1.);
        let c = &mut self.cells[m];
        if let (Some(old), true) = (c.level, self.live) {
            c.ids[..1 << (2 * old)].iter().for_each(|&i| self.records[i as usize].death = birth + 0.25);
        }
        for i in 0..nd * nd {
            let (x, y) = (i % nd, i / nd);
            let (mut w, mut sum) = (0f32, [0f32; 3]);
            for j in 0..step * step {
                let f = &self.fine[m][(step * y + j / step) * 4 + step * x + j % step];
                if f.w == 0. {
                    continue;
                }
                for (k, sum) in sum.iter_mut().enumerate() {
                    // Mostly the best view; its brightness is nudged towards the mean of all views.
                    let (soft, best) = (f.sum[k] / f.w, f.winner[k] as f32);
                    let mut wb = (0.64 + (best - soft).abs() / 100.).clamp(0.64, 0.94);
                    let mut local = if c.bw != 0. { (c.base[k] / c.bw - f.base[k] as f32).clamp(-23., 23.) } else { 0. };
                    if self.live && c.winner == 0 && c.shape.range < 28. {
                        (wb, local) = (0.98, 0.);
                    }
                    *sum += wb * (best + 0.48 * local) + (1. - wb) * soft;
                }
                w += 1.;
            }
            if w == 0. {
                continue;
            }
            let s = &c.shape;
            let (px, py) = ((x as f32 + 0.5) * pitch, (y as f32 + 0.5) * pitch);
            let kernel = pitch * (0.66 + 0.06 * border);
            let size = [kernel.hypot(s.major), kernel.hypot(s.minor)];
            let cover = -(-4.6 * pitch * pitch / (std::f32::consts::TAU * size[0] * size[1])).exp_m1();
            c.ids[i] = self.records.len() as u32;
            self.records.push(Record {
                pos: [
                    (self.x + S * (m % M) as f64 + px as f64) as f32,
                    (self.y + S * (m / M) as f64 + py as f64) as f32,
                    (s.z as f64 - s.nx as f64 * (px as f64 - S * 0.5) - s.ny as f64 * (py as f64 - S * 0.5)) as f32,
                ],
                nx: s.nx,
                ny: s.ny,
                size,
                theta: s.axis,
                alpha: (if c.inferred { 0.78f32 } else { 0.90 } * (0.44 + 0.56 * border)).min(cover),
                rgb: sum.map(|v| ((v / w) as f64 + 0.5) as f32 as u8),
                birth,
                death: INF,
                bit: 1 << ((y * step + step / 2) * 4 + x * step + step / 2),
                at: [(x as f32 + 0.5) / nd as f32, (y as f32 + 0.5) / nd as f32],
                runs: vec![],
                packet: 0,
            });
            if self.live {
                self.alive[m].push(c.ids[i]);
            }
        }
        c.level = Some(level);
    }

    /// Remember that the parts `seen` of a cell were seen; `t` holds the time at one corner and its
    /// changes along x, y and both.
    fn sight(&mut self, m: usize, seen: u16, t: [f32; 4], packet: usize) {
        let at = |x: f32, y: f32| t[0] + t[1] * x + t[2] * y + t[3] * x * y;
        if self.live {
            let records = &mut self.records;
            self.alive[m].retain(|&i| {
                let r = &mut records[i as usize];
                let t = at(r.at[0], r.at[1]);
                if t >= r.birth && t < r.death && seen & r.bit != 0 {
                    if !extend(r.runs.last_mut(), t, packet > r.packet + 1) {
                        r.runs.push([t, t]);
                    }
                    r.packet = packet;
                }
                t < r.death + 1.
            });
            return;
        }
        for (i, r) in self.sights[m].iter_mut().enumerate() {
            let (level, i) = if i == 0 { (0, 0) } else if i < 5 { (1, i - 1) } else { (2, i - 5) };
            let (nd, step) = (1 << level, 4 >> level);
            let (x, y) = (i % nd, i / nd);
            let t = at((x as f32 + 0.5) / nd as f32, (y as f32 + 0.5) / nd as f32);
            if t >= 0. && seen & 1 << ((y * step + step / 2) * 4 + x * step + step / 2) != 0 {
                if !extend(r.runs[..r.n as usize].last_mut(), t, packet as u32 > r.packet + 1) {
                    r.runs[r.n.min(2) as usize] = [t, t];
                    r.n = (r.n + 1).min(3);
                }
                r.packet = packet as u32;
            }
        }
    }

    /// Fuse one picture. `shade` holds colour factors on a 65x49 grid, `field` the height of raised
    /// ground per cell.
    pub fn see(&mut self, e: &Exposure, shot: &Shot, shade: &[f32], field: Option<&[f32]>) {
        let [ox, oy, cs, sn] = e.ego;
        let (tx, ty) = (self.x, self.y);
        let front = e.cam == 0;
        let side = if front { 20.4f32 } else { 30. } as f64;
        let (mut lo, mut hi) = ([(ox - side) as f32, (oy - side) as f32], [(ox + side) as f32, (oy + side) as f32]);
        if front {
            (lo, hi) = ([1e8; 2], [-1e8; 2]);
            for (l, v) in [(-2., -side), (-2., side), (82., -side), (82., side)] {
                let p = [(ox + l * cs - v * sn) as f32, (oy + l * sn + v * cs) as f32];
                lo = [lo[0].min(p[0]), lo[1].min(p[1])];
                hi = [hi[0].max(p[0]), hi[1].max(p[1])];
            }
        }
        let first = |v: f32, o: f64| ((v as f64 - o) / S).floor().clamp(0., M as f64) as usize;
        let last = |v: f32, o: f64| ((v as f64 - o) / S).ceil().clamp(0., M as f64) as usize;
        let (x0, y0, x1, y1) = (first(lo[0], tx), first(lo[1], ty), last(hi[0], tx), last(hi[1], ty));
        if x0 >= x1 || y0 >= y1 {
            return;
        }
        // Corners of the cells in the picture, for the road and two heights above it, as needed.
        let width = x1 - x0 + 1;
        let count = width * (y1 - y0 + 1);
        let mut nodes = std::mem::take(&mut self.nodes);
        nodes.clear();
        nodes.resize(3 * count, None);
        let mut node = |i: usize, up: usize| {
            *nodes[3 * i + up].get_or_insert_with(|| {
                let (x, y) = (x0 + i % width, y0 + i / width);
                let (px, py) = (tx + x as f64 * S, ty + y as f64 * S);
                let mut high = field.map_or(0., |f| f[y.min(M - 1) * M + x.min(M - 1)]);
                if high != 0. {
                    let lateral = (-sn * (px - ox) + cs * (py - oy)).abs() as f32;
                    high *= ((lateral - 2.8) / 0.8).clamp(0., 1.);
                }
                project(px, py, (high as f64 + [0., 0.32, 0.84][up]) as f32, e)
            })
        };
        let ([iw, ih], (w, h)) = (e.size, (shot.im.w, shot.im.h));
        let (fw, fh) = (w as f32, h as f32);
        let (im, mask) = (&shot.im.data, &shot.mask);
        let factor = |u: f32, v: f32| (((v * 49.) as i32).clamp(0, 48) * 65 + ((u * 65.) as i32).clamp(0, 64)) as usize * 3;
        let (half, rear) = (car::WIDTH / 2. + 0.11, car::REAR_X + 0.01);

        for i in 0..(x1 - x0) * (y1 - y0) {
            let (x, y) = (x0 + i % (x1 - x0), y0 + i / (x1 - x0));
            let m = y * M + x;
            let (wx, wy) = ((tx + (x as f64 + 0.5) * S) as f32, (ty + (y as f64 + 0.5) * S) as f32);
            let (dx, dy) = ((wx as f64 - ox) as f32, (wy as f64 - oy) as f32);
            let dist = dx.hypot(dy);
            let lat = (-sn * dx as f64 + cs * dy as f64).abs() as f32;
            let lon = (dx as f64 * cs + dy as f64 * sn) as f32;
            let body = (lat as f64) < half && lon as f64 > rear && (lon as f64) < car::FRONT_X;
            if lat > 20. || dist > if front { 82. } else { 30. } || (front && lon < 0.) || body || (dist as f64) < 0.9 {
                continue;
            }
            let g = (y - y0) * width + x - x0;
            let [a, b, c, d] = [g, g + 1, g + width, g + width + 1].map(|i| node(i, 0));
            if !(a.ok && b.ok && c.ok && d.ok) {
                continue;
            }
            let (uc, vc) = ((a.u + b.u + c.u + d.u) * 0.25 / iw, (a.v + b.v + c.v + d.v) * 0.25 / ih);
            if !(-0.015..=1.015).contains(&(uc as f64)) || !(-0.015..=1.015).contains(&(vc as f64)) {
                continue;
            }
            let mut seen = 0u16;
            let (mut colors, mut ave) = ([[0f32; 3]; 16], [0f32; 3]);
            let (mut ls, mut lsw) = ([0f32; 4], [0f32; 4]);
            let (mut sem, mut known) = (0f32, 0f32);
            for bit in 0..16 {
                let (u, v) = (((bit % 4) as f32 + 0.5) * 0.25, ((bit / 4) as f32 + 0.5) * 0.25);
                let pu = ((1. - v) * ((1. - u) * a.u + u * b.u) + v * ((1. - u) * c.u + u * d.u)) / iw;
                let pv = ((1. - v) * ((1. - u) * a.v + u * b.v) + v * ((1. - u) * c.v + u * d.v)) / ih;
                let (xx, yy) = (pu * fw - 0.5, pv * fh - 0.5);
                let (ix, iy) = (xx.floor() as i32, yy.floor() as i32);
                if ix < 0 || iy < 0 || ix >= w as i32 - 1 || iy >= h as i32 - 1 {
                    continue;
                }
                let ij = iy as usize * w + ix as usize;
                let ma = mask[ij];
                if ma & 1 == 0 {
                    continue;
                }
                seen |= 1 << bit;
                sem += (ma & 2 != 0) as u8 as f32;
                known += (ma & 4 != 0) as u8 as f32;
                let (fa, fb) = (xx - ix as f32, yy - iy as f32);
                let sh = factor(pu, pv);
                for k in 0..3 {
                    let p = |i: usize| im[3 * i + k] as f32;
                    let q = (1. - fb) * ((1. - fa) * p(ij) + fa * p(ij + 1)) + fb * ((1. - fa) * p(ij + w) + fa * p(ij + w + 1));
                    colors[bit][k] = (q * shade[sh + k]).clamp(0., 255.);
                    ave[k] += colors[bit][k];
                }
                let k = (bit / 8) * 2 + (bit % 4) / 2;
                ls[k] += colors[bit][1];
                lsw[k] += 1.;
            }
            if seen == 0 {
                continue;
            }
            let r = e.readout;
            let times = [e.t as f32 + (a.v / ih - 0.5) * r, (b.v - a.v) * r / ih, (c.v - a.v) * r / ih, (d.v - c.v - b.v + a.v) * r / ih];
            self.sight(m, seen, times, e.packet);
            if self.live && e.still {
                continue;
            }
            if !self.cells[m].seen {
                self.cells[m].seen = true;
                self.changed.push(m);
            }
            let n = seen.count_ones();
            if n < 10 {
                continue;
            }
            // Fractions of n are compared in the precision the original uses.
            let (nf, nd) = (n as f32, n as f64);
            let (semd, knownd) = (sem as f64, known as f64);
            ave.iter_mut().for_each(|v| *v /= nf);
            (0..4).for_each(|z| ls[z] = if lsw[z] != 0. { ls[z] / lsw[z] - ave[1] } else { 0. });
            let [r, gr, bl] = ave;
            let (top, low) = (r.max(bl.max(gr)), r.min(bl.min(gr)));
            let grass = gr - r > 6. && gr as f64 > bl as f64 * 1.04;
            let (bright, neutral) = (top > 42., top - low < 60.);
            let stripe = r as f64 > bl as f64 * 1.17 && gr as f64 > bl as f64 * 1.1 && (r - gr).abs() < 45.;
            let raised = field.is_some_and(|f| f[m] as f64 > 0.045);
            let outer = lat as f64 > 5.4;
            let mid = &e.rows[8];
            let height = (mid[11] - (a.z + b.z + c.z + d.z) as f64 * 0.25).max(0.45) as f32;
            let cd = (wx as f64 - mid[9]).hypot(wy as f64 - mid[10]) as f32;
            // Pixels per metre on the road; the eigenvectors of J^T J are its sharp and blurred
            // directions.
            let slope = |p: f32, n: usize, full: f32| (p as f64 / (2. * S) * n as f64 / full as f64) as f32;
            let (ux, uy) = (slope(b.u + d.u - a.u - c.u, w, iw), slope(c.u + d.u - a.u - b.u, w, iw));
            let (vx, vy) = (slope(b.v + d.v - a.v - c.v, h, ih), slope(c.v + d.v - a.v - b.v, h, ih));
            let (aa, bb, cc) = (ux * ux + vx * vx, ux * uy + vx * vy, uy * uy + vy * vy);
            let eig = 0.5 * (aa + cc + (aa - cc).hypot(2. * bb));
            let jac = (ux * vy - uy * vx).abs();
            let (across, along) = (1. / eig.max(0.001).sqrt(), eig.sqrt() / jac.max(0.001));
            let axis = 0.5 * (2. * bb).atan2(aa - cc) + std::f32::consts::FRAC_PI_2;
            let far = |a: f32, b: f32| ((cd - a) / b).clamp(0., 1.);
            let cell = &self.cells[m];
            let rot = (e.sigma[0] * (0.34 + 0.66 * far(20., 22.)) as f64
                + far(23., 28.) as f64 * e.sigma[1] * 0.55f32 as f64 / (cell.independent.clamp(1, 6) as f64).sqrt()) as f32;
            let sigma = (0.5 * along).hypot(rot * cd * cd / height);
            let short = 0.50 * across;
            let near = {
                let ok = |i: usize| self.cells[i].trusted && self.cells[i].yes >= 2;
                (m >= M && ok(m - M)) as u8 + (m >= 1 && ok(m - 1)) as u8 + (m + 1 < M * M && ok(m + 1)) as u8 + (m + M < M * M && ok(m + M)) as u8
            };
            let mut possible = bright && (neutral || stripe || semd > 0.6 * nd || grass);
            if dist > 31. && knownd > 0.8 * nd && semd < 0.4 * nd {
                possible = false;
            }
            let core = (lat as f64) < 2.25 && !grass && neutral && gr > 53. && dist < 12.;
            let anchor = core || semd > 0.78 * nd;

            // Brightness here and next to here if the surface were at 0, 32 or 84 cm.
            let mut sig = [[-1000f32; 5]; 3];
            for (h0, sig) in sig.iter_mut().enumerate() {
                for (j, sig) in sig.iter_mut().enumerate() {
                    let Some(pos) = (match j {
                        0 => Some(g),
                        1 => g.checked_sub(1),
                        2 => Some(g + 1),
                        3 => g.checked_sub(width),
                        _ => Some(g + width),
                    }) else { continue };
                    if pos + width + 1 >= count {
                        continue;
                    }
                    let (p, q) = (node(pos, h0), node(pos + width + 1, h0));
                    let (u, v) = ((p.u + q.u) * 0.5 / iw, (p.v + q.v) * 0.5 / ih);
                    let (ix, iy) = ((u * fw) as i32, (v * fh) as i32);
                    if !p.ok || !q.ok || ix < 0 || iy < 0 || ix >= w as i32 || iy >= h as i32 {
                        continue;
                    }
                    let i = iy as usize * w + ix as usize;
                    if mask[i] & 1 != 0 {
                        *sig = im[3 * i + 1] as f32 * shade[factor(u, v) + 1];
                    }
                }
            }
            let (mut planar, mut over, mut agree, mut conflict) = (0, 0, 0, 0);
            let (mut strong, mut fresh) = (false, true);
            let cell = &mut self.cells[m];
            for f in cell.looks.iter().flatten() {
                let base = (ox - f.x as f64).hypot(oy - f.y as f64) as f32;
                let other = f.cam != e.cam;
                if !(other || base > if outer { 1.65 } else { 0.85 }) {
                    fresh = false;
                    continue;
                }
                if base as f64 > 1.5 || other {
                    let errs: [f32; 3] = std::array::from_fn(|h| {
                        let (mut e, mut n) = (0f32, 0);
                        for (p, q) in f.sig[h].iter().zip(&sig[h]).filter(|(p, q)| **p >= 0. && **q >= 0.) {
                            e += (p - q).abs();
                            n += 1;
                        }
                        if n >= 3 { e / n as f32 } else { 999. }
                    });
                    let alt = errs[1].min(errs[2]);
                    if alt < 999. && errs[0] < 999. {
                        over += (alt + 4.5 < errs[0] * 0.71) as i32;
                        planar += (errs[0] + 2.5 < alt * 0.88) as i32;
                    }
                }
                let l = (f.col[1] - gr).abs();
                let tint = ((r - gr) - (f.col[0] - f.col[1])).abs().max(((bl - gr) - (f.col[2] - f.col[1])).abs());
                let texture = (0..4).fold(0f32, |s, q| s + (ls[q] - f.lum[q]).abs());
                let limit: [f32; 3] = if outer { [13., 9., 11.] } else { [24., 15., 19.] };
                if l < limit[0] && tint < limit[1] && texture * 0.25 < limit[2] {
                    agree += 1;
                    strong |= base as f64 > 2.2 || other;
                } else {
                    conflict += 1;
                }
            }
            if fresh || self.packets.is_multiple_of(4) {
                cell.looks[cell.next] = Some(Look { cam: e.cam, x: ox as f32, y: oy as f32, lum: ls, col: ave, sig });
                cell.next = (cell.next + 1) % 3;
            }
            if agree > 0 && strong && (cell.last[0] as f64 - ox).hypot(cell.last[1] as f64 - oy) > 2. {
                cell.independent += 1;
                cell.last = [ox as f32, oy as f32];
            }
            // A distant view hits the wrong material in a turn. Its votes must not outweigh a later
            // close look.
            if dist < 0.62 * cell.evidence {
                for v in [&mut cell.higher, &mut cell.plane, &mut cell.unroad, &mut cell.road, &mut cell.no] {
                    *v /= 4;
                }
                cell.evidence = dist;
            }
            let close = dist < 23. && !grass && sem > 0.83 * nf && (agree > 0 || lat < 4.2) && over <= 1;
            if close {
                cell.blocked = false;
                cell.against = 0;
            }
            let range = cell.shape.range;
            if cell.level == Some(0) && range > 28. && dist < 24. && range > 1.35 * dist {
                let unroad = knownd > 0.8 * nd && semd < 0.15 * nd && (over > 0 || agree == 0);
                if unroad || (over >= 2 && agree == 0) {
                    cell.against += 1;
                    cell.blocked |= cell.against >= 3;
                }
            }
            if known >= nf * 0.8 {
                cell.unroad += (sem < 0.15 * nf) as i32;
                cell.road += (sem > 0.72 * nf) as i32;
            }
            cell.higher += over;
            cell.plane += planar;
            let (higher, plane) = (cell.higher, cell.plane);
            let unroad = cell.unroad > 2 * cell.road + 1;
            let mut veto = !raised && ((higher > plane * 2 + 2 && lat as f64 > 2.75) || (unroad && lat as f64 > 2.8));
            if unroad && semd < 0.5 * nd && plane > 2 * higher + 3 && (grass || lat as f64 > 4.5) {
                veto = higher > plane * 2 + 2 && !raised;
            }
            if veto && !close {
                possible = false;
            }
            if !possible || (agree == 0 && conflict > 0) {
                cell.no += 1;
            }
            if !possible {
                continue;
            }
            let painted = (lat as f64) < 3.8 && dist < 17. && (neutral || stripe) && near >= 2 && !(knownd > 0.8 * nd && semd < 0.15 * nd);
            let agrees = agree > 0;
            let mut confirmed = semd > 0.78 * nd
                || (core && (agrees || near >= 2))
                || painted
                || (agrees && (!outer || strong) && ((lat as f64) < 4.5 || raised || semd > 0.6 * nd || planar > 0 || plane > higher + 1));
            let ahead = front && lon >= 4. && (lat as f64) < 4.3;
            let broad = agrees && (strong || plane > higher + 1) && (planar > 0 || plane > higher + 1 || (ahead && (lat as f64) < 2.4 && !grass && over == 0));
            let lane = ahead && dist < 28. && !grass && (neutral || stripe) && (knownd < 0.5 * nd || semd > 0.4 * nd) && (agrees || near >= 2);
            confirmed |= broad || lane;
            confirmed |= front && dist <= 28. && lat < 5.2 && cell.trusted && !grass && (known < 0.5 * nf || sem > 0.35 * nf) && (near >= 2 || agrees) && over <= 1;
            if grass && !raised && semd < 0.6 * nd {
                confirmed = agrees && strong && cell.independent >= 2 && plane > higher + 4;
            }
            if dist > 31. {
                confirmed = (semd > 0.68 * nd && !grass)
                    || (agrees && strong && over == 0 && (planar > 0 || plane >= higher + 2 || (ahead && !grass && conflict == 0)));
            }
            if front && dist > 24. {
                // Far road counts only if the road continues all along the way there.
                let (mut on_road, mut asphalt, mut valid) = (0, 0, 0);
                for f in [0.36, 0.62, 0.82, 1., 1. + (2. * sigma / cd.max(10.)).min(0.10)] {
                    let q = project(ox + (dx * f) as f64, oy + (dy * f) as f64, 0., e);
                    let (xx, yy) = ((q.u * fw / iw) as i32, (q.v * fh / ih) as i32);
                    if !q.ok || xx < 0 || yy < 0 || xx >= w as i32 || yy >= h as i32 {
                        continue;
                    }
                    let i = yy as usize * w + xx as usize;
                    if mask[i] & 1 == 0 {
                        continue;
                    }
                    valid += 1;
                    on_road += (mask[i] & 2 != 0) as i32;
                    let [r, g, b] = [im[3 * i] as f32, im[3 * i + 1] as f32, im[3 * i + 2] as f32];
                    asphalt += (g > 42. && g < 192. && r > g * 0.52 && r < g * 1.24 && b > g * 0.83 && b < g * 1.25) as i32;
                }
                let bend = e.curvature * dist as f64;
                let clear = if known > 0.8 * nf {
                    on_road >= 4 && sem > 0.83 * nf
                } else {
                    asphalt >= 4 && lat < 8. && cell.independent >= 2 && higher <= plane + 1 && bend < 0.62f32 as f64
                };
                let straight = lat < 5.5 && bend < 0.35f32 as f64 && cell.independent >= 3 && higher < plane + 2;
                confirmed &= valid == 5 && clear && sigma < if straight { 5.3 } else { 3.1 };
            }
            if dist > 15. && lat > 6. && (grass || semd < 0.3 * nd) {
                confirmed &= agrees && plane > higher + 3;
            }
            let tilt = |v: f32| (-v as f64 / (2. * S)) as f32;
            let shape = Footprint {
                major: sigma,
                minor: short,
                axis,
                range: dist,
                lat,
                z: (a.z + b.z + c.z + d.z) * 0.25,
                nx: tilt(b.z + d.z - a.z - c.z).clamp(-0.28, 0.28),
                ny: tilt(c.z + d.z - a.z - b.z).clamp(-0.28, 0.28),
            };
            let q = 1. / (0.024 + sigma + short);
            if n == 16 && q > cell.spare && !grass && dist < 30. && (semd > 0.5 * nd || lat < 6. || plane > higher) {
                cell.spare = q;
                cell.spare_shape = shape;
                cell.spare_rgb = colors.map(|c| c.map(|v| (v as f64 + 0.5) as f32 as u8));
            }
            if !confirmed {
                continue;
            }
            if cell.blocked {
                if semd > 0.85 * nd && agrees && over == 0 {
                    cell.against -= 1;
                    cell.blocked = cell.against > 0;
                }
                if cell.blocked {
                    continue;
                }
            }
            if agrees {
                cell.against = 0;
            }
            cell.yes += 1;
            cell.trusted |= anchor || painted || agree >= 2 || strong || (front && near >= 2);
            cell.lat = cell.lat.min(lat);
            if outer && cell.no > cell.yes * 2 + 1 {
                continue;
            }
            let edge = uc.min(1. - uc).min(vc.min(1. - vc));
            let mut qual = (edge * 25.).clamp(0.55, 1.) / (0.03 + sigma + short);
            if front && (6. ..=23.).contains(&dist) {
                qual *= 1.12;
            }
            let weight = qual * qual * qual;
            let mut bw = qual.sqrt().clamp(0.055, 0.15);
            if cell.bw > 0. {
                bw /= 1. + ((gr - cell.base[1] / cell.bw) / 27.).powi(2);
            }
            (0..3).for_each(|k| cell.base[k] += bw * ave[k]);
            cell.bw += bw;
            if qual > cell.best || cell.best == 0. {
                cell.winner = e.cam;
                if front && dist < 30. {
                    // Paint and cracks deserve a second look from closer by.
                    let (mut mi, mut ma) = (255f32, 0f32);
                    let mut put = |v: f32| (mi, ma) = (mi.min(v), ma.max(v));
                    (0..16).filter(|b| seen & 1 << b != 0).for_each(|b| put(colors[b][1]));
                    for (q, dx, dy) in [(-0.65, ux, vx), (-0.65, uy, vy), (0.65, ux, vx), (0.65, uy, vy)] {
                        let (ix, iy) = ((uc * fw + q * dx) as i32, (vc * fh + q * dy) as i32);
                        if ix >= 0 && iy >= 0 && ix < w as i32 && iy < h as i32 {
                            let i = iy as usize * w + ix as usize;
                            if mask[i] & 1 != 0 {
                                put(im[3 * i + 1] as f32 * shade[factor(uc, vc) + 1]);
                            }
                        }
                    }
                    cell.detail |= ma - mi > 17.;
                }
                cell.shape = Footprint { major: sigma.clamp(0.002, 9.), minor: short.clamp(0.001, 0.18), ..shape };
            }
            cell.best = cell.best.max(qual);
            for (bit, f) in self.fine[m].iter_mut().enumerate().filter(|(b, _)| seen & 1 << b != 0) {
                let c = &colors[bit];
                let mut w = weight;
                if f.w > 0. && !anchor && outer && (c[1] - f.sum[1] / f.w).abs() > 25. {
                    w *= 0.14;
                }
                f.w += w;
                (0..3).for_each(|k| f.sum[k] += w * c[k]);
                if qual > f.best {
                    f.best = qual;
                    f.base = ave.map(|v| (v + 0.5) as u8);
                    f.winner = c.map(|v| (v + 0.5) as u8);
                }
            }
        }
        self.nodes = nodes;
    }

    /// Fill a cell enclosed by road on all sides: with its own rejected but complete view, or with
    /// the surface around it if that is flat and even.
    fn close_hole(&mut self, m: usize) -> bool {
        let c = &self.cells[m];
        if c.trusted || c.blocked || c.higher > c.plane + 2 || c.unroad > 2 * c.road + 2 {
            return false;
        }
        let (mut sides, mut diagonals, mut rim) = (0, 0, vec![]);
        for y in -1..=1i32 {
            for x in -1..=1i32 {
                if (x, y) == (0, 0) {
                    continue;
                }
                for j in 1..=4 {
                    let (xx, yy) = ((m % M) as i32 + j * x, (m / M) as i32 + j * y);
                    if xx < 0 || yy < 0 || xx >= M as i32 || yy >= M as i32 {
                        break;
                    }
                    let id = yy as usize * M + xx as usize;
                    let nb = &self.cells[id];
                    if nb.trusted && !nb.inferred && nb.yes > 0 {
                        rim.push(id);
                        if x != 0 && y != 0 {
                            diagonals += 1;
                        } else {
                            sides += 1;
                        }
                        break;
                    }
                }
            }
        }
        if sides < 4 || diagonals < 3 {
            return false;
        }
        if c.spare == 0. {
            let mut s = Footprint { major: 0.13, minor: 0.065, axis: c.spare_shape.axis, range: 18., lat: c.spare_shape.lat, z: 0., nx: 0., ny: 0. };
            let (mut sum, mut col) = (0f32, [0f32; 3]);
            let (mut lo, mut hi, mut low, mut high) = (1e9f32, -1e9f32, 1e9f32, -1e9f32);
            for &id in &rim {
                let r = &self.cells[id];
                let dx = (((m % M) as f64 - (id % M) as f64) * S) as f32;
                let dy = (((m / M) as f64 - (id / M) as f64) * S) as f32;
                let (z, w) = (r.shape.z - dx * r.shape.nx - dy * r.shape.ny, 1. / dx.hypot(dy));
                if r.bw == 0. || r.shape.range > 23. {
                    self.cells[m].spare_shape.lat = s.lat;
                    return false;
                }
                (lo, hi) = (lo.min(z), hi.max(z));
                let y = r.base[1] / r.bw;
                (low, high) = (low.min(y), high.max(y));
                sum += w;
                s.z += w * z;
                s.nx += w * r.shape.nx;
                s.ny += w * r.shape.ny;
                s.lat = s.lat.min(r.lat);
                (0..3).for_each(|k| col[k] += w * r.base[k] / r.bw);
            }
            self.cells[m].spare_shape.lat = s.lat;
            if hi - lo > 0.075 || high - low > 24. {
                return false;
            }
            (s.z, s.nx, s.ny) = (s.z / sum, s.nx / sum, s.ny / sum);
            let c = &mut self.cells[m];
            c.spare = 1.;
            c.spare_shape = s;
            c.spare_rgb = [col.map(|v| (v / sum).clamp(0., 255.) as u8); 16];
        }
        let c = &mut self.cells[m];
        c.yes += 1;
        (c.trusted, c.inferred) = (true, true);
        c.best = c.spare;
        c.lat = c.spare_shape.lat;
        c.shape = c.spare_shape;
        for (f, rgb) in self.fine[m].iter_mut().zip(&c.spare_rgb) {
            *f = Fine { w: 1., best: c.best, sum: rgb.map(|v| v as f32), winner: *rgb, base: *rgb };
        }
        true
    }

    /// Splats may be made only once every sixteenth of the cell has a colour.
    fn full(&self, m: usize) -> bool {
        self.fine[m].iter().all(|f| f.w > 0.)
    }

    /// End of a moment. Live splats appear at `birth`, or never if that is after the drive.
    pub fn packet(&mut self, birth: Option<f64>) {
        let mut rim = vec![];
        for m in std::mem::take(&mut self.changed) {
            if let (true, true, Some(level), Some(birth)) = (self.live, self.cells[m].blocked, self.cells[m].level, birth) {
                let c = &mut self.cells[m];
                for &i in &c.ids[..1 << (2 * level)] {
                    let r = &mut self.records[i as usize];
                    r.death = r.death.min(birth as f32 + 0.25);
                }
                c.level = None;
            }
            if self.live {
                self.close_hole(m);
            }
            self.cells[m].seen = false;
            let c = &self.cells[m];
            let Some(birth) = birth.filter(|_| self.live && c.yes > 0 && c.trusted && !c.blocked).map(|v| v as f32) else { continue };
            if !self.full(m) {
                continue;
            }
            let wanted = level(c);
            let Some(now) = c.level else {
                let own = !c.inferred;
                self.emit(m, wanted, birth);
                if own {
                    rim.push(m);
                }
                continue;
            };
            let old = &self.records[c.ids[0] as usize];
            if wanted > now && (birth - old.birth) as f64 > 0.065 && c.yes >= 2 {
                self.emit(m, wanted, birth);
            } else if now == 0 && c.shape.major > 0.02 && old.size[0] > 2.8 * 0.16f32.hypot(c.shape.major) && c.yes >= 3 {
                self.emit(m, 0, birth);
            } else if now == 2 && c.polished < 2 && c.detail && c.winner == 0 && c.yes >= 2 {
                let drift: i32 = (0..16).map(|j| (self.fine[m][j].winner[1] as i32 - self.records[c.ids[j] as usize].rgb[1] as i32).abs()).sum();
                let sharper = old.size[0] > 1.62 * 0.041f32.hypot(c.shape.major);
                if birth - old.birth > 0.27 && (sharper || (drift as f32 / 16. > 12. && c.shape.range < 18.)) {
                    self.emit(m, 2, birth);
                    self.cells[m].polished += 1;
                }
            }
        }
        if let (true, Some(birth)) = (self.live, birth) {
            for m in rim {
                for dy in -2..=2 {
                    for dx in -2..=2 {
                        let (x, y) = ((m % M) as i32 + dx, (m / M) as i32 + dy);
                        if x < 0 || y < 0 || x >= M as i32 || y >= M as i32 {
                            continue;
                        }
                        let nb = y as usize * M + x as usize;
                        if self.cells[nb].level.is_none() && self.close_hole(nb) {
                            self.emit(nb, level(&self.cells[nb]), birth as f32);
                        }
                    }
                }
            }
        }
        self.packets += 1;
    }

    /// The splats of the tile with the times they are visible.
    pub fn finish(mut self) -> Vec<Splat> {
        if !self.live {
            for m in 0..M * M {
                self.close_hole(m);
                let c = &self.cells[m];
                let doubted = c.yes * 2 < c.no || c.higher > 2 * c.plane + 3 || (c.unroad > 2 * c.road + 1 && c.plane <= 2 * c.higher + 3);
                if !c.trusted || c.yes == 0 || (c.lat as f64 > 3.5 && doubted) || !self.full(m) {
                    continue;
                }
                let (l, from) = (level(c), self.records.len());
                self.emit(m, l, 0.);
                for (r, i) in self.records[from..].iter_mut().zip([0, 1, 5][l]..) {
                    let s = &self.sights[m][i];
                    r.runs = s.runs[..s.n as usize].to_vec();
                }
            }
        }
        let mut out = vec![];
        for r in self.records {
            let mut z = r.runs;
            if z.first().is_none_or(|z| z[0] >= r.birth + 0.25) {
                z.insert(0, [r.birth; 2]);
            } else {
                z[0][0] = r.birth;
            }
            if !self.live && z.len() > 3 {
                z = vec![z[0], z[1], z[z.len() - 1]];
            }
            let nz = 1. / (1. + r.nx * r.nx + r.ny * r.ny).sqrt();
            let (nx, ny, w) = (r.nx * nz, r.ny * nz, ((1. + nz) / 2.).sqrt());
            let (sn, cs) = (r.theta * 0.5).sin_cos();
            let (qx, qy) = (-ny / (2. * w), nx / (2. * w));
            // A splat stores three runs; further ones need copies of it.
            for h in (0..z.len()).step_by(3) {
                let end = z.get(h + 3).map_or(r.death, |v| v[0]);
                let mut s = [
                    r.pos[0], r.pos[1], r.pos[2], nx, ny, nz, 0., 0., 0.,
                    (r.alpha / (1. - r.alpha)).ln(), r.size[0].ln(), r.size[1].ln(), 0.008f32.ln(),
                    w * cs, qx * cs + qy * sn, qy * cs - qx * sn, w * sn,
                    if h > 0 { z[h][0] } else { r.birth }, end, z[h][1], INF, INF, INF, INF,
                ];
                (0..3).for_each(|k| s[6 + k] = (r.rgb[k] as f32 / 255. - 0.5) / 0.282_094_79);
                for (j, v) in z[h + 1..].iter().take(2).enumerate() {
                    s[20 + 2 * j..22 + 2 * j].copy_from_slice(v);
                }
                out.push(s);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A front camera 1.4 m above a flat plane drives 9 m along x over ground of one colour.
    fn drive(live: bool, rgb: [u8; 3], mask: u8) -> Vec<Splat> {
        let mut tile = Tile::new(0, 0, live);
        let shot = Shot { im: Rgb::from_vec(480, 300, 3, rgb.repeat(480 * 300)), mask: vec![mask; 480 * 300] };
        let shade = vec![1f32; 65 * 49 * 3];
        for k in 0..10 {
            let x = 5. + k as f64;
            // Camera axes right, down, forward are -y, -z, x; stored column by column.
            let row = [0., 0., 1., -1., 0., 0., 0., -1., 0., x + 1.9, 25., 1.4, 0., 0., 1., 0.];
            let e = Exposure {
                cam: 0,
                packet: k,
                t: k as f64 * 0.1,
                ego: [x, 25., 1., 0.],
                rows: [row; 17],
                lens: [400., 400., 240., 100., 0., 0., 0., 0., 3.],
                size: [480., 300.],
                readout: 0.02,
                still: false,
                sigma: [0.0002, 0.001],
                curvature: 0.,
            };
            tile.see(&e, &shot, &shade, None);
            tile.packet(Some(k as f64 * 0.1 + 0.05));
        }
        tile.finish()
    }

    #[test]
    fn flat_road_becomes_flat_splats_of_its_colour() {
        for live in [true, false] {
            let v = drive(live, [100, 110, 120], 7);
            assert!(v.len() > 5000, "{}", v.len());
            for s in &v {
                assert!(s[2].abs() < 1e-3 && s[5] > 0.999, "not on the plane: {s:?}");
                let c = [6, 7, 8].map(|k| (s[k] * 0.282_094_79 + 0.5) * 255.);
                assert!(c.iter().zip([100., 110., 120.]).all(|(a, b)| (a - b).abs() < 0.6), "{c:?}");
                // Seen from its birth on, and born only after it was seen if the layer is live.
                assert!(s[17] <= s[19] && s[19] <= 1. && (!live || s[17] >= 0.05));
            }
        }
        // A lawn that the road masks exclude stays empty.
        assert!(drive(false, [90, 130, 70], 5).is_empty());
    }
}
