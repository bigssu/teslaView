//! JSON, atomic writes and the few NumPy statistics the stages share.
use anyhow::{Context, Result};
use serde::{de::DeserializeOwned, Serialize};
use std::{fs, io::Write, path::Path};

pub fn read_json<T: DeserializeOwned>(p: &Path) -> Result<T> {
    let s = fs::read(p).with_context(|| format!("read {}", p.display()))?;
    serde_json::from_slice(&s).with_context(|| format!("parse {}", p.display()))
}

/// Write through a temporary file so readers never see a partial file, and wait until it is on the disk.
pub fn write_atomic(p: &Path, data: &[u8]) -> Result<()> {
    replace(p, data, true)
}

/// The same without waiting for the disk, for the thousands of files between stages. A power failure can lose them
/// although `state.json` calls their stage done; `--from` makes them again.
pub fn write_part(p: &Path, data: &[u8]) -> Result<()> {
    replace(p, data, false)
}

fn replace(p: &Path, data: &[u8], wait: bool) -> Result<()> {
    let dir = p.parent().context("path has no parent")?;
    fs::create_dir_all(dir)?;
    let tmp = dir.join(format!(".{}-{}.tmp", p.file_name().unwrap().to_string_lossy(), std::process::id()));
    let mut f = fs::File::create(&tmp).with_context(|| format!("create {}", tmp.display()))?;
    f.write_all(data)?;
    if wait {
        f.sync_all()?;
    }
    drop(f);
    fs::rename(&tmp, p).with_context(|| format!("replace {}", p.display()))
}

/// Hard link where the file system allows, else a copy. The original must only ever be replaced, not changed in place.
pub fn link(src: &Path, dst: &Path) -> Result<()> {
    fs::hard_link(src, dst).or_else(|_| fs::copy(src, dst).map(drop)).with_context(|| format!("copy {}", src.display()))
}

pub fn write_json<T: Serialize + ?Sized>(p: &Path, v: &T) -> Result<()> {
    write_atomic(p, &serde_json::to_vec(v)?)
}

pub fn write_json_pretty<T: Serialize + ?Sized>(p: &Path, v: &T) -> Result<()> {
    write_atomic(p, &serde_json::to_vec_pretty(v)?)
}

/// numpy.interp: linear, clamped at the ends.
pub fn interp(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    let n = xp.len();
    if x <= xp[0] {
        return fp[0];
    }
    if x >= xp[n - 1] {
        return fp[n - 1];
    }
    let i = xp.partition_point(|&v| v <= x) - 1;
    fp[i] + (fp[i + 1] - fp[i]) * (x - xp[i]) / (xp[i + 1] - xp[i])
}

/// numpy.percentile (linear interpolation). NaN for an empty slice.
pub fn percentile(v: &[f64], q: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let k = q / 100. * (s.len() - 1) as f64;
    let i = (k as usize).min(s.len() - 1);
    let j = (i + 1).min(s.len() - 1);
    s[i] + (s[j] - s[i]) * (k - i as f64)
}

pub fn median(v: &[f64]) -> f64 {
    percentile(v, 50.)
}

/// numpy.unwrap for radians.
pub fn unwrap(a: &[f64]) -> Vec<f64> {
    use std::f64::consts::{PI, TAU};
    let mut out = a.to_vec();
    let mut add = 0.;
    for i in 1..a.len() {
        let d = a[i] - a[i - 1];
        let mut m = (d + PI).rem_euclid(TAU) - PI;
        if m == -PI && d > 0. {
            m = PI
        }
        if d.abs() >= PI {
            add += m - d
        }
        out[i] = a[i] + add;
    }
    out
}

/// Deterministic noise in 0..1.
pub fn noise(i: usize) -> f64 {
    let mut x = (i as u64).wrapping_add(127).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((x ^ (x >> 31)) >> 11) as f64 / (1u64 << 53) as f64
}

/// At most `max` entries, evenly spread from the first to the last.
pub fn thin<T: Copy>(v: &[T], max: usize) -> Vec<T> {
    let n = v.len().min(max);
    (0..n).map(|i| v[((i * (v.len() - 1)) as f64 / (n - 1).max(1) as f64).round_ties_even() as usize]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn numpy_semantics() {
        assert_eq!(percentile(&[1., 2., 3., 4.], 50.), 2.5);
        assert_eq!(interp(1.5, &[1., 2.], &[10., 20.]), 15.);
        let u = unwrap(&[3.0, -3.0, 3.0]);
        assert!((u[1] - 3.283185307).abs() < 1e-8 && (u[2] - 3.).abs() < 1e-12);
    }
}
