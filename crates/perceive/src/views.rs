//! Virtual pinhole views of a camera, the network's input, and the way back to the camera's own image
//! (port of pipeline/depth/rscommon.py).
use crate::GRID;
use ds_core::{cv::*, geom::*, img::*};
use rayon::prelude::*;

/// Depth jump, as a difference of logarithms, that marks an occlusion edge.
const EDGE: f32 = 0.06;
/// Rays further off the lens axis carry no depth.
const MAX_RAY_DEG: f64 = 88.;

pub struct View {
    pub size: (usize, usize),
    /// fx, fy, cx, cy.
    pub k: [f64; 4],
    /// Virtual to physical camera.
    pub r: M3,
    /// Size to shrink the photo to before sampling, which avoids aliasing.
    shrunk: (usize, usize),
    x: Vec<f32>,
    y: Vec<f32>,
    valid: Vec<bool>,
    /// Distance along the ray per unit of depth.
    ray_norm: Vec<f32>,
    /// For each grid pixel the view pixel that shows it and the cosine to the view's axis.
    back: Vec<Option<(usize, f64)>>,
}

pub struct Views {
    pub views: Vec<View>,
    /// z of the unit ray of each grid pixel, 0 where the camera sees nothing.
    ray_z: Vec<f32>,
}

/// Ego-from-view rotation of a camera without roll.
fn level_rotation(yaw: f64, pitch: f64) -> M3 {
    let fwd = V3::new(yaw.cos() * pitch.cos(), yaw.sin() * pitch.cos(), pitch.sin());
    let right = fwd.cross(&V3::z()).normalize();
    M3::from_columns(&[right, fwd.cross(&right), fwd])
}

fn multiple_of_14(v: f64) -> usize {
    (v / 14.).round_ties_even() as usize * 14
}

impl Views {
    /// One view with the lens's own centre and the width of its mask; three level views for the
    /// 180-degree rear lens. None if the mask leaves nothing to see on the centre row.
    pub fn new(cam: &Camera, w: usize) -> Option<Self> {
        let mut specs = vec![];
        if cam.name == "back" {
            let (h, f) = (multiple_of_14(w as f64 * 0.75), w as f64 / 2. / 45f64.to_radians().tan());
            let axis = cam.ego_cam.r.column(2);
            let yaw = axis.y.atan2(axis.x);
            for turn in [55f64, 0., -55.] {
                let r = cam.ego_cam.r.transpose() * level_rotation(yaw + turn.to_radians(), -20f64.to_radians());
                specs.push((h, [f, f, w as f64 / 2., h as f64 / 2.], r));
            }
        } else {
            let (wc, hc, [_, _, px, py, ..]) = (cam.width as f64, cam.height as f64, cam.params);
            let h = multiple_of_14(w as f64 * hc / wc);
            let row = cam.mask.chunks_exact(cam.width).nth(py as usize)?;
            let half = |x: usize| cam.unproject(V2::new(x as f64 + 0.5, py)).map(|r| r.x.abs().atan2(r.z).tan());
            let (left, right) = (half(row.iter().position(|&m| m)?)?, half(row.iter().rposition(|&m| m)?)?);
            let (cx, cy) = (px * w as f64 / wc, py * h as f64 / hc);
            let f = (cx / left).min((w as f64 - cx) / right);
            specs.push((h, [f, f, cx, cy], M3::identity()));
        }
        let pixels: Vec<V2> = (0..GRID.0 * GRID.1)
            .map(|i| {
                let (x, y) = ((i % GRID.0) as f64 + 0.5, (i / GRID.0) as f64 + 0.5);
                V2::new(x * (cam.width as f64 / GRID.0 as f64), y * (cam.height as f64 / GRID.1 as f64))
            })
            .collect();
        let rays: Vec<Option<V3>> = pixels.par_iter().map(|&uv| cam.unproject(uv).filter(|_| cam.mask_at(uv))).collect();
        let ray_z = rays.iter().map(|r| r.map_or(0., |r| r.z as f32)).collect();
        Some(Self { views: specs.into_iter().map(|(h, k, r)| View::new(cam, (w, h), k, r, &rays)).collect(), ray_z })
    }

    pub fn rectify(&self, photo: &Rgb) -> Vec<Rgb> {
        self.views.iter().map(|v| v.rectify(photo)).collect()
    }

    /// Merge one depth map per view into z along the camera's axis on the grid, 0 where unknown.
    /// Every pixel takes the view that looks at it most directly.
    pub fn merge(&self, depths: &[&[f32]]) -> Vec<f32> {
        let ranges: Vec<Vec<f32>> = self.views.iter().zip(depths).map(|(v, d)| v.range(d)).collect();
        let min_z = MAX_RAY_DEG.to_radians().cos();
        (0..self.ray_z.len())
            .into_par_iter()
            .map(|i| {
                let (mut best, mut range) = (-2., 0.);
                for (v, r) in self.views.iter().zip(&ranges) {
                    if let Some((at, cos)) = v.back[i] {
                        if cos > best && r[at] > 0. {
                            (best, range) = (cos, r[at]);
                        }
                    }
                }
                if self.ray_z[i] as f64 > min_z { range * self.ray_z[i] } else { 0. }
            })
            .collect()
    }
}

impl View {
    fn new(cam: &Camera, (w, h): (usize, usize), k: [f64; 4], r: M3, rays: &[Option<V3>]) -> Self {
        let [fx, fy, cx, cy] = k;
        let maps = cam.undistort_maps(k, (w, h), Some(r));
        // Shrink so that the sampling reads the photo at 1 to 1.4 times the view's resolution.
        let s = (1.4 * fx / cam.params[0]).min(1.);
        let shrunk = |v: usize| (v as f64 * s).round_ties_even() as usize;
        let scaled = |m: &[f32]| m.iter().zip(&maps.x).map(|(&v, &x)| if x >= 0. { ((v as f64 + 0.5) * s - 0.5) as f32 } else { -1. }).collect();
        let back = |ray: &Option<V3>| {
            let q = r.tr_mul(&(*ray)?);
            let (u, v) = (fx * q.x / q.z + cx, fy * q.y / q.z + cy);
            if !(q.z > 1e-6 && u >= 0. && u < w as f64 && v >= 0. && v < h as f64) {
                return None;
            }
            // Rounding can still leave the view at its right and bottom border.
            let (x, y) = (((u - 0.5) as f32).round_ties_even() as usize, ((v - 0.5) as f32).round_ties_even() as usize);
            (x < w && y < h).then_some((y * w + x, q.z / q.norm()))
        };
        Self {
            size: (w, h),
            k,
            r,
            shrunk: (shrunk(cam.width), shrunk(cam.height)),
            x: scaled(&maps.x),
            y: scaled(&maps.y),
            valid: maps.x.iter().map(|&x| x >= 0.).collect(),
            ray_norm: (0..w * h).map(|i| V3::new(((i % w) as f64 + 0.5 - cx) / fx, ((i / w) as f64 + 0.5 - cy) / fy, 1.).norm() as f32).collect(),
            back: rays.par_iter().map(back).collect(),
        }
    }

    fn rectify(&self, photo: &Rgb) -> Rgb {
        let small = resize_area(photo, self.shrunk.0, self.shrunk.1);
        let mut out = remap_linear(&small, &self.x, &self.y, self.size.0, Border::Constant(0));
        out.data.chunks_exact_mut(3).zip(&self.valid).filter(|(_, &v)| !v).for_each(|(p, _)| p.fill(0));
        out
    }

    /// Distance along the ray, 0 outside the lens and on occlusion edges.
    fn range(&self, depth: &[f32]) -> Vec<f32> {
        let edge = edges(depth, self.size.0);
        (0..depth.len()).map(|i| if self.valid[i] && !edge[i] { depth[i] * self.ray_norm[i] } else { 0. }).collect()
    }
}

/// Pixels where depth jumps within 3x3 pixels and its curvature is large too: occlusion borders and the
/// flying pixels beside them, but not smooth surfaces seen at a grazing angle.
fn edges(depth: &[f32], w: usize) -> Vec<bool> {
    let h = depth.len() / w;
    let log = ImgF::from_vec(w, h, 1, depth.iter().map(|&d| if d > 0. { d.max(1e-3) } else { 1e-3 }.ln()).collect());
    let l = &log.data;
    let bend: Vec<u8> = (0..w * h)
        .map(|i| {
            let (x, y) = (i % w, i / w);
            let second = |step: usize| (l[i + step] - 2. * l[i] + l[i - step]).abs() > 0.5 * EDGE;
            (x > 0 && x + 1 < w && second(1) || y > 0 && y + 1 < h && second(w)) as u8
        })
        .collect();
    let e = Element::rect(3, 3);
    let (hi, lo, bend) = (dilate(&log, &e), erode(&log, &e), dilate(&Gray::from_vec(w, h, 1, bend), &e));
    (0..w * h).map(|i| hi.data[i] - lo.data[i] > EDGE && bend.data[i] > 0).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Everything 10 m from the lens: each view sees it at its own depth, and merging must give back 10 m along
    /// every ray of the camera's image.
    #[test]
    fn views_cover_the_lens_and_return_its_depth() {
        let tilt = [[0., 0., -1., 0.], [1., 0., 0., 0.], [0., -1., 0., 1.]];
        for (name, model, fx) in [("back", Model::Fisheye, 420.), ("front", Model::Brown, 1200.)] {
            let ego_cam = [tilt[0], tilt[1], tilt[2], [0., 0., 0., 1.]];
            let spec = CameraSpec { model, width: 1448, height: 938, params: [fx, fx, 724., 469., 0., 0., 0., 0.], ego_cam, time_offset_s: 0., rs_readout_s: None, mask: String::new() };
            let cam = Camera::new(name, &spec, vec![true; 1448 * 938]).unwrap();
            let v = Views::new(&cam, 518).unwrap();
            let depths: Vec<Vec<f32>> = v.views.iter().map(|v| v.ray_norm.iter().map(|n| 10. / n).collect()).collect();
            let z = v.merge(&depths.iter().map(|d| &d[..]).collect::<Vec<_>>());
            let seen = z.iter().zip(&v.ray_z).filter(|(z, _)| **z > 0.).inspect(|(z, r)| assert!((*z - 10. * *r).abs() < 0.02, "{z} {r}")).count();
            // The rear views look 20 degrees down and leave the top of the image out.
            assert!(seen as f64 > if name == "back" { 0.5 } else { 0.95 } * z.len() as f64, "{name}: {seen}");
        }
    }

    #[test]
    fn edges_are_jumps_not_slopes() {
        let (w, h) = (20, 10);
        let step: Vec<f32> = (0..w * h).map(|i| if i % w < 10 { 5. } else { 8. }).collect();
        let e = edges(&step, w);
        assert!((0..w).all(|x| e[3 * w + x] == (x == 9 || x == 10)));
        // 10 % per pixel, without curvature.
        let slope: Vec<f32> = (0..w * h).map(|i| 1.1f32.powi((i % w) as i32)).collect();
        assert!(!edges(&slope, w).contains(&true));
    }
}
