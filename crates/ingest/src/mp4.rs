//! Minimal MP4 demultiplexer: sample positions and timestamps of the first video track.
use anyhow::{bail, ensure, Context, Result};
use std::{fs::File, io::{Read, Seek, SeekFrom}, path::Path};

#[derive(Clone, Copy, Debug)]
pub struct Sample {
    pub offset: u64,
    pub size: u32,
    /// Presentation time in `timescale` units with the edit list applied, as FFmpeg reports it.
    pub pts: i64,
}

#[derive(Debug)]
pub struct Track {
    pub width: usize,
    pub height: usize,
    pub timescale: u32,
    pub hevc: bool,
    pub samples: Vec<Sample>,
}

/// Bounds-checked big-endian reader over a box payload.
struct Rd<'a>(&'a [u8]);
impl<'a> Rd<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        ensure!(self.0.len() >= n, "truncated MP4 box");
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Ok(a)
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_be_bytes(self.take(2)?.try_into()?))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_be_bytes(self.take(4)?.try_into()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_be_bytes(self.take(8)?.try_into()?))
    }
}

fn boxes(mut b: &[u8]) -> Result<Vec<([u8; 4], &[u8])>> {
    let mut out = vec![];
    while b.len() >= 8 {
        let mut r = Rd(b);
        let mut n = r.u32()? as u64;
        let kind: [u8; 4] = r.take(4)?.try_into()?;
        let mut head = 8;
        if n == 1 {
            n = r.u64()?;
            head = 16;
        } else if n == 0 {
            n = b.len() as u64;
        }
        ensure!(n >= head && n <= b.len() as u64, "corrupt MP4 box {}", String::from_utf8_lossy(&kind));
        out.push((kind, &b[head as usize..n as usize]));
        b = &b[n as usize..];
    }
    Ok(out)
}

fn find<'a>(b: &'a [u8], path: &[&[u8; 4]]) -> Result<Option<&'a [u8]>> {
    let mut cur = b;
    for p in path {
        match boxes(cur)?.into_iter().find(|(k, _)| k == *p) {
            Some((_, v)) => cur = v,
            None => return Ok(None),
        }
    }
    Ok(Some(cur))
}

/// A table box: version, flags and entry count, then `f` per entry.
fn table<T>(b: &[u8], mut f: impl FnMut(&mut Rd) -> Result<T>) -> Result<Vec<T>> {
    let mut r = Rd(b);
    r.u32()?;
    let n = r.u32()?;
    (0..n).map(|_| f(&mut r)).collect()
}

pub fn open(p: &Path) -> Result<(File, Track)> {
    let mut f = File::open(p).with_context(|| format!("open {}", p.display()))?;
    let t = read(&mut f).with_context(|| format!("{}: not a complete MP4 clip", p.display()))?;
    Ok((f, t))
}

fn read(f: &mut File) -> Result<Track> {
    let end = f.metadata()?.len();
    let mut pos = 0;
    let mut moov = None;
    while pos + 8 <= end {
        f.seek(SeekFrom::Start(pos))?;
        let mut h = [0; 16];
        let got = f.read(&mut h)?;
        ensure!(got >= 8, "truncated file");
        let mut n = u32::from_be_bytes(h[..4].try_into()?) as u64;
        let mut head = 8;
        if n == 1 && got == 16 {
            n = u64::from_be_bytes(h[8..].try_into()?);
            head = 16;
        } else if n == 0 {
            n = end - pos;
        }
        match &h[4..8] {
            b"moov" => {
                ensure!(n >= head && pos + n <= end && n < 1 << 28, "truncated index");
                f.seek(SeekFrom::Start(pos + head))?;
                let mut b = vec![0; (n - head) as usize];
                f.read_exact(&mut b)?;
                moov = Some(b);
            }
            b"moof" => bail!("fragmented MP4 is not supported"),
            _ => {}
        }
        ensure!(n >= head, "corrupt box size");
        pos += n;
    }
    let moov = moov.context("no index (recording was cut off, or the clip is encrypted)")?;
    let movie_scale = {
        let mut r = Rd(find(&moov, &[b"mvhd"])?.context("no mvhd")?);
        let v = r.u32()? >> 24;
        r.take(if v == 1 { 16 } else { 8 })?;
        r.u32()?
    };
    for (k, trak) in boxes(&moov)? {
        if &k != b"trak" {
            continue;
        }
        let mdia = find(trak, &[b"mdia"])?.context("no mdia")?;
        if find(mdia, &[b"hdlr"])?.is_none_or(|h| h.get(8..12) != Some(b"vide")) {
            continue;
        }
        return track(trak, mdia, movie_scale);
    }
    bail!("no video track")
}

fn track(trak: &[u8], mdia: &[u8], movie_scale: u32) -> Result<Track> {
    let mut r = Rd(find(mdia, &[b"mdhd"])?.context("no mdhd")?);
    let v = r.u32()? >> 24;
    r.take(if v == 1 { 16 } else { 8 })?;
    let timescale = r.u32()?;
    ensure!(timescale > 0 && movie_scale > 0, "zero timescale");
    let stbl = find(mdia, &[b"minf", b"stbl"])?.context("no sample table")?;
    let get = |k: &[u8; 4]| find(stbl, &[k]);
    let need = |k: &'static [u8; 4]| -> Result<&[u8]> { get(k)?.with_context(|| format!("no {}", String::from_utf8_lossy(k))) };

    let (codec, entry) = *boxes(need(b"stsd")?.get(8..).context("short stsd")?)?.first().context("empty stsd")?;
    let hevc = match &codec {
        b"avc1" | b"avc3" => false,
        b"hvc1" | b"hev1" => true,
        b"encv" => bail!("clip is encrypted: turn off dashcam encryption in the car or decrypt it at dashcam.tesla.com"),
        c => bail!("unsupported codec {}", String::from_utf8_lossy(c)),
    };
    let mut e = Rd(entry);
    e.take(24)?;
    let (width, height) = (e.u16()? as usize, e.u16()? as usize);

    let sizes: Vec<u32> = {
        let mut r = Rd(need(b"stsz")?);
        r.u32()?;
        let (fixed, n) = (r.u32()?, r.u32()?);
        if fixed > 0 { vec![fixed; n as usize] } else { (0..n).map(|_| r.u32()).collect::<Result<_>>()? }
    };
    let chunks: Vec<u64> = match get(b"stco")? {
        Some(b) => table(b, |r| Ok(r.u32()? as u64))?,
        None => table(need(b"co64")?, |r| r.u64())?,
    };
    let runs = table(need(b"stsc")?, |r| {
        let v = (r.u32()?, r.u32()?);
        r.u32()?;
        Ok(v)
    })?;
    let durations = table(need(b"stts")?, |r| Ok((r.u32()?, r.u32()?)))?;
    // Version 0 offsets are unsigned on paper, but FFmpeg reads both versions as signed.
    let shifts = get(b"ctts")?.map(|b| table(b, |r| Ok((r.u32()?, r.u32()? as i32)))).transpose()?.unwrap_or_default();

    // Edit list: an initial empty edit delays the track; the first media edit removes a prefix.
    let mut start = 0i64;
    if let Some(b) = find(trak, &[b"edts", b"elst"])? {
        let v1 = b.first() == Some(&1);
        for (dur, media) in table(b, |r| {
            let v = if v1 { (r.u64()?, r.u64()? as i64) } else { (r.u32()? as u64, r.u32()? as i32 as i64) };
            r.u32()?;
            Ok(v)
        })? {
            if media >= 0 {
                start -= media;
                break;
            }
            start += (dur as i128 * timescale as i128 / movie_scale as i128) as i64;
        }
    }

    let mut samples = Vec::with_capacity(sizes.len());
    let mut dts = durations.iter().flat_map(|&(n, d)| std::iter::repeat_n(d, n as usize)).scan(start, |t, d| {
        let v = *t;
        *t += d as i64;
        Some(v)
    });
    let mut cts = shifts.iter().flat_map(|&(n, d)| std::iter::repeat_n(d as i64, n as usize));
    let mut run = 0;
    for (i, &base) in chunks.iter().enumerate() {
        while run + 1 < runs.len() && runs[run + 1].0 as usize <= i + 1 {
            run += 1;
        }
        let mut offset = base;
        for _ in 0..runs.get(run).context("empty stsc")?.1 {
            let Some(&size) = sizes.get(samples.len()) else { break };
            let pts = dts.next().context("stts shorter than stsz")? + cts.next().unwrap_or(0);
            samples.push(Sample { offset, size, pts });
            offset += size as u64;
        }
    }
    ensure!(samples.len() == sizes.len(), "sample table is inconsistent");
    Ok(Track { width, height, timescale, hevc, samples })
}
