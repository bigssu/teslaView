//! Tesla telemetry inside one length-prefixed H.264/H.265 access unit.
use crate::mp4::Sample;
use anyhow::Result;
use ds_core::drive::Sei;
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
};

fn unescape(b: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(b.len());
    let mut zeros = 0;
    for &x in b {
        if zeros >= 2 && x == 3 {
            zeros = 0;
            continue;
        }
        out.push(x);
        zeros = if x == 0 { zeros + 1 } else { 0 };
    }
    out
}

fn varint(b: &[u8], i: &mut usize) -> Option<u64> {
    let mut v = 0u64;
    for s in (0..70).step_by(7) {
        let x = *b.get(*i)?;
        *i += 1;
        v |= ((x & 0x7f) as u64).checked_shl(s).unwrap_or(0);
        if x & 0x80 == 0 {
            return Some(v);
        }
    }
    None
}

/// Decode fields until the first malformed one. None without a sequence number.
fn proto(b: &[u8]) -> Option<Sei> {
    let mut s = Sei::default();
    let mut seq = None;
    let mut i = 0;
    while i < b.len() {
        let Some(k) = varint(b, &mut i) else { break };
        let v = match k & 7 {
            0 => varint(b, &mut i).map(|v| v as f64),
            5 => b.get(i..i + 4).map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64).inspect(|_| i += 4),
            1 => b.get(i..i + 8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).inspect(|_| i += 8),
            2 => match varint(b, &mut i).and_then(|l| i.checked_add(l as usize)) {
                Some(j) => {
                    i = j;
                    continue;
                }
                None => None,
            },
            _ => None,
        };
        let Some(v) = v.filter(|v| v.is_finite()) else { break };
        match k >> 3 {
            2 => s.gear = Some(v),
            3 => seq = Some(v as i64),
            4 => s.speed = Some(v),
            5 => s.accel_pedal = Some(v),
            6 => s.steer = Some(v),
            7 => s.blink_l = Some(v),
            8 => s.blink_r = Some(v),
            9 => s.brake = Some(v),
            10 => s.ap = Some(v),
            11 => s.lat = Some(v),
            12 => s.lon = Some(v),
            13 => s.heading = Some(v),
            14 => s.ax = Some(v),
            15 => s.ay = Some(v),
            16 => s.az = Some(v),
            _ => {}
        }
    }
    s.seq = seq?;
    Some(s)
}

/// (telemetry, whether the unit contains a picture). Reads NAL headers and telemetry only,
/// skipping over the compressed picture.
pub fn read_sample(f: &mut File, s: &Sample, hevc: bool) -> Result<(Option<Sei>, bool)> {
    const HEAD: usize = 1024;
    let (mut p, mut sei, mut picture) = (0u64, None, false);
    let mut buf = [0u8; HEAD];
    let (mut base, mut have) = (0u64, 0usize);
    while p + 5 <= s.size as u64 && !(picture && sei.is_some()) {
        // Refill when the NAL header or a whole telemetry message would cross the buffer end.
        let left = (s.size as u64 - p).min(HEAD as u64) as usize;
        if p < base || p + 5 > base + have as u64 || (p + left as u64 > base + have as u64 && p != base) {
            f.seek(SeekFrom::Start(s.offset + p))?;
            f.read_exact(&mut buf[..left])?;
            (base, have) = (p, left);
        }
        let b = &buf[(p - base) as usize..have];
        let n = u32::from_be_bytes(b[..4].try_into()?) as u64;
        if n == 0 || p + 4 + n > s.size as u64 {
            break;
        }
        let nal = &b[4..b.len().min(4 + n as usize)];
        let (kind, head) = if hevc { ((nal[0] >> 1) & 0x3f, 2) } else { (nal[0] & 0x1f, 1) };
        if if hevc { kind < 32 } else { matches!(kind, 1 | 5) } {
            picture = true;
        } else if kind == if hevc { 39 } else { 6 } && sei.is_none() && nal.len() as u64 == n {
            // user_data_unregistered: type, size, 0x42 padding, 0x69, protobuf, trailing bits.
            let b = unescape(nal);
            let start = head + 2;
            let mut k = start;
            while b.get(k) == Some(&0x42) {
                k += 1;
            }
            if k > start && b.get(k) == Some(&0x69) {
                sei = proto(&b[k + 1..b.len() - 1]);
            }
        }
        p += 4 + n;
    }
    Ok((sei, picture))
}
