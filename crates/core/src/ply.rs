//! Time-stamped Gaussian tiles: 24 little-endian floats per splat.
use crate::util::write_atomic;
use anyhow::{ensure, Context, Result};
use std::{fs, path::Path};

pub const FIELDS: [&str; 24] = [
    "x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0",
    "rot_1", "rot_2", "rot_3", "t_birth", "t_death", "e0", "s1", "e1", "s2", "e2",
];
/// Zeroth spherical-harmonic constant: rgb = 0.5 + C0 * f_dc.
pub const C0: f64 = 0.28209479177387814;
pub type Splat = [f32; 24];

pub fn header(n: usize) -> String {
    let mut s = format!("ply\nformat binary_little_endian 1.0\nelement vertex {n}\n");
    FIELDS.iter().for_each(|f| s += &format!("property float {f}\n"));
    s + "end_header\n"
}

pub fn read(p: &Path) -> Result<Vec<Splat>> {
    let b = fs::read(p).with_context(|| format!("read {}", p.display()))?;
    let end = b.windows(11).position(|w| w == b"end_header\n").context("PLY without end_header")? + 11;
    let h = std::str::from_utf8(&b[..end])?;
    let n: usize = h.lines().find_map(|l| l.strip_prefix("element vertex ")).context("PLY without vertices")?.trim().parse()?;
    ensure!(h == header(n), "{}: not a dashsplat tile", p.display());
    ensure!(b.len() == end + n * 96, "{}: truncated tile", p.display());
    Ok(b[end..].chunks_exact(96).map(|r| std::array::from_fn(|i| f32::from_le_bytes(r[4 * i..4 * i + 4].try_into().unwrap()))).collect())
}

pub fn write(p: &Path, v: &[Splat]) -> Result<()> {
    let mut b = header(v.len()).into_bytes();
    b.reserve(v.len() * 96);
    v.iter().flatten().for_each(|x| b.extend_from_slice(&x.to_le_bytes()));
    write_atomic(p, &b)
}
