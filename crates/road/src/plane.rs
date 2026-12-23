//! Pixels to the local road plane and back. Every pixel is taken at the exposure time of its row.
use ds_core::geom::{Camera, Trajectory, V2, V3};

/// World position where the ray of a pixel meets the road, and whether that is a trustworthy road
/// point: in front, seen by the lens, at most `max_range` from the car.
pub fn pixel_to_ground(cam: &Camera, tr: &Trajectory, t_frame: f64, uv: V2, max_range: f64) -> (V3, bool) {
    let t = cam.row_time(t_frame, uv.y);
    let (n, h) = tr.ground_plane(t);
    let ray = cam.ego_cam.r * cam.unproject(uv).unwrap_or(V3::repeat(f64::NAN));
    let den = n.dot(&ray);
    let dist = if den.abs() > 1e-9 { -(n.dot(&cam.ego_cam.p) + h) / den } else { f64::NAN };
    let ego = cam.ego_cam.p + ray * dist;
    (tr.world_ego(t).apply(ego), cam.mask_at(uv) && dist > 0. && den < 0. && ego.xy().norm() <= max_range)
}

struct Row {
    /// Car position, world-to-camera rotation, camera centre.
    ego: V2,
    r: [f64; 9],
    p: V3,
    /// Road plane in the world: n . x + d = 0.
    n: V3,
    d: f64,
}

/// One exposure over the road: the pose is sampled at 33 rows and interpolated between them.
pub struct RoadView<'a> {
    cam: &'a Camera,
    rows: Vec<Row>,
}

impl<'a> RoadView<'a> {
    pub fn new(cam: &'a Camera, tr: &Trajectory, t_frame: f64) -> Self {
        let rows = (0..33)
            .map(|i| {
                let t = cam.row_time(t_frame, cam.height as f64 * i as f64 / 32.);
                let e = tr.world_ego(t);
                let (n, h) = tr.ground_plane(t);
                let (c, n) = (e * cam.ego_cam, e.r * n);
                Row { ego: e.p.xy(), r: std::array::from_fn(|k| c.r[(k % 3, k / 3)]), p: c.p, n, d: h - n.dot(&e.p) }
            })
            .collect();
        Self { cam, rows }
    }

    /// Pixel of a road position (NaN outside the lens model), whether the camera sees it within
    /// `max_range` of the car, and the height of the road there.
    pub fn project(&self, xy: V2, max_range: f64) -> (V2, bool, f64) {
        let h = self.cam.height as f64;
        let (mut r, mut out) = (16f64, (V2::repeat(f64::NAN), false, 0.));
        for _ in 0..4 {
            let j = (r as usize).min(31);
            let w = (r - j as f64).clamp(0., 1.);
            let (a, b) = (&self.rows[j], &self.rows[j + 1]);
            let n = a.n + (b.n - a.n) * w;
            let z = -(xy.x * n.x + xy.y * n.y + a.d + (b.d - a.d) * w) / n.z;
            let v = V3::new(xy.x, xy.y, z) - (a.p + (b.p - a.p) * w);
            let m = |k: usize| a.r[k] + (b.r[k] - a.r[k]) * w;
            let q = V3::from_fn(|i, _| m(3 * i) * v.x + m(3 * i + 1) * v.y + m(3 * i + 2) * v.z);
            let uv = self.cam.project_raw(q);
            let near = (xy - (a.ego + (b.ego - a.ego) * w)).norm() <= max_range;
            out = (uv.unwrap_or(V2::repeat(f64::NAN)), uv.is_some_and(|u| self.cam.mask_at(u)) && n.dot(&v) < 0. && near, z);
            r = (uv.map_or(h / 2., |u| u.y) * 32. / h).clamp(0., 32.);
        }
        out
    }
}
