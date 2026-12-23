//! Shared geometry, file formats and image kernels for every dashsplat stage.
pub mod car;
pub mod chase;
pub mod cv;
pub mod drive;
pub mod exposure;
pub mod geom;
pub mod img;
pub mod kd;
pub mod npz;
pub mod photo;
pub mod ply;
pub mod util;

/// Camera order used by every array in the data contract.
pub const CAMS: [&str; 6] = [
    "front",
    "back",
    "left_pillar",
    "right_pillar",
    "left_repeater",
    "right_repeater",
];
