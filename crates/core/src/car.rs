//! Tesla Model Y body in the ego frame: metres, origin on the ground under the rear axle.
//! Published overall dimensions (4.75-4.79 m by model year); overhangs rounded to the centimetre.

use crate::geom::{exp, rot_z, M3, V3};

pub const WHEELBASE: f64 = 2.89;
/// Rearmost and foremost body planes along x.
pub const REAR_X: f64 = -1.00;
pub const FRONT_X: f64 = 3.77;
/// Without mirrors.
pub const WIDTH: f64 = 1.92;
pub const HEIGHT: f64 = 1.62;

/// Expected camera mounts in `crate::CAMS` order: yaw (left positive) and pitch (up positive) in
/// degrees, position in metres. Starting point and soft prior of the calibration.
pub const MOUNTS: [([f64; 2], [f64; 3]); 6] = [
    ([0., -3.], [1.96, 0., 1.44]),
    ([180., -32.], [-0.90, 0., 0.95]),
    ([64., -5.], [1.12, 0.87, 1.27]),
    ([-64., -5.], [1.12, -0.87, 1.27]),
    ([148., -5.], [2.50, 0.90, 0.90]),
    ([-148., -5.], [2.50, -0.90, 0.90]),
];
/// Expected focal length in pixels per pixel of image width (HW4 lenses).
pub const FOCAL: [f64; 6] = [3639. / 2896., 460. / 1448., 810. / 1448., 810. / 1448., 820. / 1448., 820. / 1448.];

/// Rotation from camera axes (right, down, forward) to the ego frame at a nominal mount.
pub fn mount(cam: usize) -> M3 {
    let [yaw, pitch] = MOUNTS[cam].0.map(f64::to_radians);
    rot_z(yaw) * exp(V3::y() * -pitch) * M3::new(0., 0., 1., -1., 0., 0., 0., -1., 0.)
}
