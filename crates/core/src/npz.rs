//! NumPy .npy / .npz files, the exchange format with the Python inference workers.
use crate::util::write_atomic;
use anyhow::{bail, ensure, Context, Result};
use half::f16;
use std::{collections::BTreeMap, fs, io::{Cursor, Read, Write}, path::Path};

#[derive(Clone, Debug)]
pub struct Array {
    pub shape: Vec<usize>,
    /// NumPy type code without byte order, e.g. "f8", "u1", "b1".
    pub dtype: String,
    pub bytes: Vec<u8>,
}

pub trait Elem: Copy {
    const DTYPE: &'static str;
    fn put(self, out: &mut Vec<u8>);
}
macro_rules! elem {
    ($($t:ty => $d:literal),*) => {$(impl Elem for $t {
        const DTYPE: &'static str = $d;
        fn put(self, out: &mut Vec<u8>) { out.extend_from_slice(&self.to_le_bytes()) }
    })*};
}
elem!(f64 => "f8", f32 => "f4", f16 => "f2", i64 => "i8", i32 => "i4", i16 => "i2", u16 => "u2", u8 => "u1");
impl Elem for bool {
    const DTYPE: &'static str = "b1";
    fn put(self, out: &mut Vec<u8>) {
        out.push(self as u8)
    }
}

impl Array {
    pub fn new<T: Elem>(shape: &[usize], data: &[T]) -> Self {
        assert_eq!(shape.iter().product::<usize>(), data.len(), "array shape does not match its data");
        let mut bytes = Vec::with_capacity(std::mem::size_of_val(data));
        data.iter().for_each(|v| v.put(&mut bytes));
        Array { shape: shape.to_vec(), dtype: T::DTYPE.into(), bytes }
    }

    pub fn parse(mut b: Vec<u8>) -> Result<Self> {
        ensure!(b.len() > 10 && &b[..6] == b"\x93NUMPY", "not an npy file");
        let (hl, off) = if b[6] == 1 {
            (u16::from_le_bytes([b[8], b[9]]) as usize, 10)
        } else {
            (u32::from_le_bytes([b[8], b[9], b[10], b[11]]) as usize, 12)
        };
        let h = std::str::from_utf8(b.get(off..off + hl).context("truncated npy header")?)?.to_string();
        let field = |k: &str| h.split_once(&format!("'{k}':")).map(|x| x.1.trim_start()).with_context(|| format!("npy header lacks {k}"));
        let descr = field("descr")?.trim_start_matches('\'').split('\'').next().unwrap().to_string();
        ensure!(!descr.starts_with('>'), "big-endian npy is not supported");
        let fortran = field("fortran_order")?.starts_with("True");
        let s = field("shape")?;
        let s = &s[1..s.find(')').context("bad npy shape")?];
        let shape = s.split(',').map(str::trim).filter(|x| !x.is_empty()).map(|x| x.parse().map_err(Into::into)).collect::<Result<Vec<usize>>>()?;
        b.drain(..off + hl);
        let mut a = Array { shape, dtype: descr.trim_start_matches(['<', '|', '=']).into(), bytes: b };
        ensure!(a.bytes.len() == a.len() * a.item(), "truncated npy data");
        if fortran {
            // NumPy saves transposed arrays with the first index running fastest.
            let n = a.item();
            a.bytes = (0..a.len())
                .flat_map(|mut i| {
                    let mut at = 0;
                    for d in (0..a.shape.len()).rev() {
                        at += i % a.shape[d] * a.shape[..d].iter().product::<usize>();
                        i /= a.shape[d];
                    }
                    a.bytes[at * n..(at + 1) * n].iter().copied()
                })
                .collect();
        }
        Ok(a)
    }

    /// Array of ASCII strings, NumPy's fixed-width UTF-32 type.
    pub fn text(v: &[&str]) -> Self {
        let w = v.iter().map(|s| s.len()).max().unwrap_or(0).max(1);
        let bytes = v.iter().flat_map(|s| s.bytes().map(u32::from).chain(std::iter::repeat(0)).take(w)).flat_map(u32::to_le_bytes).collect();
        Array { shape: vec![v.len()], dtype: format!("U{w}"), bytes }
    }

    fn item(&self) -> usize {
        self.dtype[1..].parse().unwrap_or(1) * if self.dtype.starts_with('U') { 4 } else { 1 }
    }
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut shape = self.shape.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(", ");
        if self.shape.len() == 1 {
            shape.push(',')
        }
        let order = if self.item() == 1 { '|' } else { '<' };
        let mut h = format!("{{'descr': '{order}{}', 'fortran_order': False, 'shape': ({shape}), }}", self.dtype);
        while (10 + h.len() + 1) % 64 != 0 {
            h.push(' ')
        }
        h.push('\n');
        let mut out = b"\x93NUMPY\x01\x00".to_vec();
        out.extend((h.len() as u16).to_le_bytes());
        out.extend(h.as_bytes());
        out.extend(&self.bytes);
        out
    }

    /// Any real dtype, widened to f64.
    pub fn f64(&self) -> Result<Vec<f64>> {
        macro_rules! conv {
            ($t:ty) => {
                self.bytes.chunks_exact(size_of::<$t>()).map(|c| <$t>::from_le_bytes(c.try_into().unwrap()) as f64).collect()
            };
        }
        Ok(match self.dtype.as_str() {
            "f8" => conv!(f64),
            "f4" => conv!(f32),
            "f2" => self.bytes.chunks_exact(2).map(|c| f16::from_le_bytes([c[0], c[1]]).to_f64()).collect(),
            "i8" => conv!(i64),
            "i4" => conv!(i32),
            "i2" => conv!(i16),
            "i1" => conv!(i8),
            "u8" => conv!(u64),
            "u4" => conv!(u32),
            "u2" => conv!(u16),
            "u1" | "b1" => self.bytes.iter().map(|&v| v as f64).collect(),
            d => bail!("unsupported dtype {d}"),
        })
    }

    pub fn f32(&self) -> Result<Vec<f32>> {
        Ok(match self.dtype.as_str() {
            "f4" => self.bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            "f2" => self.bytes.chunks_exact(2).map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
            _ => self.f64()?.into_iter().map(|v| v as f32).collect(),
        })
    }

    pub fn i64(&self) -> Result<Vec<i64>> {
        Ok(match self.dtype.as_str() {
            "i8" => self.bytes.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect(),
            _ => self.f64()?.into_iter().map(|v| v as i64).collect(),
        })
    }
}

pub fn read_npy(p: &Path) -> Result<Array> {
    Array::parse(fs::read(p).with_context(|| format!("read {}", p.display()))?).with_context(|| p.display().to_string())
}

pub fn write_npy(p: &Path, a: &Array) -> Result<()> {
    write_atomic(p, &a.encode())
}

/// An .npz archive held in memory.
#[derive(Clone, Debug, Default)]
pub struct Npz(pub BTreeMap<String, Array>);

impl Npz {
    pub fn open(p: &Path) -> Result<Self> {
        let raw = fs::read(p).with_context(|| format!("read {}", p.display()))?;
        let mut z = zip::ZipArchive::new(Cursor::new(raw)).with_context(|| p.display().to_string())?;
        let mut out = BTreeMap::new();
        for i in 0..z.len() {
            let mut f = z.by_index(i)?;
            let name = f.name()?.trim_end_matches(".npy").to_string();
            let mut b = Vec::with_capacity(f.size() as usize);
            f.read_to_end(&mut b)?;
            out.insert(name.clone(), Array::parse(b).with_context(|| format!("{}: {name}", p.display()))?);
        }
        Ok(Npz(out))
    }
    pub fn has(&self, k: &str) -> bool {
        self.0.contains_key(k)
    }
    pub fn get(&self, k: &str) -> Result<&Array> {
        self.0.get(k).with_context(|| format!("npz has no array {k}"))
    }
    pub fn f64(&self, k: &str) -> Result<Vec<f64>> {
        self.get(k)?.f64()
    }
    pub fn i64(&self, k: &str) -> Result<Vec<i64>> {
        self.get(k)?.i64()
    }
    pub fn with<T: Elem>(mut self, k: &str, shape: &[usize], data: &[T]) -> Self {
        self.0.insert(k.into(), Array::new(shape, data));
        self
    }
    pub fn save(&self, p: &Path) -> Result<()> {
        let mut z = zip::ZipWriter::new(Cursor::new(vec![]));
        let opt = zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored).large_file(true);
        for (k, a) in &self.0 {
            z.start_file(format!("{k}.npy"), opt)?;
            z.write_all(&a.encode())?;
        }
        write_atomic(p, z.finish()?.get_ref())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reads_transposed_arrays() {
        let c = Array::new(&[2, 3], &[0i16, 1, 2, 3, 4, 5]);
        assert_eq!(Array::parse(c.encode()).unwrap().i64().unwrap(), [0, 1, 2, 3, 4, 5]);
        let f = Array::new(&[2, 3], &[0i16, 3, 1, 4, 2, 5]).encode();
        let i = f.windows(5).position(|w| w == b"False").unwrap();
        let f = [&f[..i], b"True ", &f[i + 5..]].concat();
        assert_eq!(Array::parse(f).unwrap().i64().unwrap(), [0, 1, 2, 3, 4, 5]);
    }
}
