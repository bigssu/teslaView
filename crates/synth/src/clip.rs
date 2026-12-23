//! H.264 clips laid out like Tesla's: one access unit per sample, telemetry in an SEI message.
use anyhow::{ensure, Context, Result};
use ds_core::drive::Sei;
use std::{
    io::{Read, Write},
    path::PathBuf,
    process::{Child, ChildStdin, Command, Stdio},
    thread::JoinHandle,
};

const SCALE: u32 = 90000;

pub struct Encoder {
    child: Child,
    stdin: ChildStdin,
    out: JoinHandle<std::io::Result<Vec<u8>>>,
    size: (usize, usize),
    fps: f64,
    path: PathBuf,
    sei: Vec<Sei>,
}

impl Encoder {
    pub fn new(path: PathBuf, w: usize, h: usize, fps: f64) -> Result<Self> {
        let mut child = Command::new("ffmpeg")
            .args(["-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &format!("{w}x{h}"), "-r", &fps.to_string(), "-i", "pipe:0"])
            .args(["-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-bf", "0", "-g", "36"])
            .args(["-x264-params", "slices=1:sliced-threads=0", "-f", "h264", "pipe:1"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .context("start ffmpeg")?;
        let mut o = child.stdout.take().unwrap();
        let out = std::thread::spawn(move || {
            let mut b = vec![];
            o.read_to_end(&mut b).map(|_| b)
        });
        Ok(Self { stdin: child.stdin.take().unwrap(), child, out, size: (w, h), fps, path, sei: vec![] })
    }

    pub fn push(&mut self, rgb: &[u8], sei: Sei) -> Result<()> {
        self.stdin.write_all(rgb)?;
        self.sei.push(sei);
        Ok(())
    }

    pub fn finish(mut self) -> Result<()> {
        drop(self.stdin);
        let raw = self.out.join().unwrap()?;
        ensure!(self.child.wait()?.success(), "ffmpeg failed to encode");
        let (mut sps, mut pps, mut samples) = (vec![], vec![], vec![]);
        for nal in annexb(&raw) {
            match nal[0] & 31 {
                7 => sps = nal.to_vec(),
                8 => pps = nal.to_vec(),
                k @ (1 | 5) => {
                    let mut s = vec![];
                    let sei = message(&self.sei[samples.len()]);
                    for n in [&sei[..], nal] {
                        s.extend((n.len() as u32).to_be_bytes());
                        s.extend(n);
                    }
                    samples.push((s, k == 5));
                }
                _ => {}
            }
        }
        ensure!(samples.len() == self.sei.len(), "encoder produced {} pictures for {}", samples.len(), self.sei.len());
        std::fs::write(&self.path, mux(&samples, &sps, &pps, self.size, (SCALE as f64 / self.fps).round() as u32))?;
        Ok(())
    }
}

fn annexb(b: &[u8]) -> Vec<&[u8]> {
    let starts: Vec<usize> = b.windows(3).enumerate().filter(|(_, w)| w == &[0, 0, 1]).map(|(i, _)| i + 3).collect();
    starts
        .iter()
        .enumerate()
        .map(|(i, &s)| {
            let mut e = starts.get(i + 1).map_or(b.len(), |e| e - 3);
            while e > s && b[e - 1] == 0 {
                e -= 1;
            }
            &b[s..e]
        })
        .collect()
}

fn message(s: &Sei) -> Vec<u8> {
    let mut p = vec![];
    let varint = |mut v: u64, p: &mut Vec<u8>| {
        while v > 127 {
            p.push(v as u8 | 128);
            v >>= 7;
        }
        p.push(v as u8);
    };
    let mut int = |k: u8, v: Option<f64>| {
        if let Some(v) = v.filter(|v| *v != 0.) {
            p.push(k << 3);
            varint(v as u64, &mut p);
        }
    };
    int(1, Some(1.));
    int(2, s.gear);
    int(3, Some(s.seq as f64));
    for (k, v) in [(4, s.speed), (5, s.accel_pedal), (6, s.steer)] {
        if let Some(v) = v.filter(|v| *v != 0.) {
            p.push(k << 3 | 5);
            p.extend((v as f32).to_le_bytes());
        }
    }
    for (k, v) in [(11, s.lat), (12, s.lon), (13, s.heading), (14, s.ax), (15, s.ay), (16, s.az)] {
        if let Some(v) = v.filter(|v| *v != 0.) {
            varint((k as u64) << 3 | 1, &mut p);
            p.extend(v.to_le_bytes());
        }
    }
    let mut body = vec![0x42, 0x42, 0x42, 0x69];
    body.extend(p);
    let mut raw = vec![5, body.len() as u8];
    raw.extend(body);
    raw.push(0x80);
    // Emulation prevention.
    let (mut out, mut zeros) = (vec![6], 0);
    for x in raw {
        if zeros >= 2 && x <= 3 {
            out.push(3);
            zeros = 0;
        }
        out.push(x);
        zeros = if x == 0 { zeros + 1 } else { 0 };
    }
    out
}

fn bx(kind: &[u8; 4], parts: &[&[u8]]) -> Vec<u8> {
    let n: usize = parts.iter().map(|p| p.len()).sum();
    let mut v = ((n + 8) as u32).to_be_bytes().to_vec();
    v.extend(kind);
    parts.iter().for_each(|p| v.extend(*p));
    v
}

fn be(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_be_bytes()).collect()
}

fn mux(samples: &[(Vec<u8>, bool)], sps: &[u8], pps: &[u8], (w, h): (usize, usize), delta: u32) -> Vec<u8> {
    let n = samples.len() as u32;
    let dur = n * delta;
    let ftyp = bx(b"ftyp", &[b"isom", &be(&[512]), b"isomavc1"]);
    let mut mdat: Vec<u8> = vec![];
    let mut at = vec![];
    for (s, _) in samples {
        at.push((ftyp.len() + 8 + mdat.len()) as u32);
        mdat.extend(s);
    }
    let matrix = be(&[0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x40000000]);
    let mvhd = bx(b"mvhd", &[&be(&[0, 0, 0, SCALE, dur, 0x10000, 0x01000000, 0, 0]), &matrix, &be(&[0, 0, 0, 0, 0, 0, 2])]);
    let tkhd = bx(b"tkhd", &[&be(&[3, 0, 0, 1, 0, dur, 0, 0, 0, 0]), &matrix, &be(&[(w as u32) << 16, (h as u32) << 16])]);
    let mdhd = bx(b"mdhd", &[&be(&[0, 0, 0, SCALE, dur, 0x55c40000])]);
    let hdlr = bx(b"hdlr", &[&be(&[0, 0]), b"vide", &be(&[0, 0, 0]), b"synthetic\0"]);
    let mut avcc = vec![1, sps[1], sps[2], sps[3], 0xff, 0xe1];
    for (i, s) in [sps, pps].into_iter().enumerate() {
        if i == 1 {
            avcc.push(1);
        }
        avcc.extend((s.len() as u16).to_be_bytes());
        avcc.extend(s);
    }
    let mut entry = vec![0u8; 78];
    entry[7] = 1;
    entry[24..26].copy_from_slice(&(w as u16).to_be_bytes());
    entry[26..28].copy_from_slice(&(h as u16).to_be_bytes());
    entry[28..36].copy_from_slice(&be(&[0x480000, 0x480000]));
    entry[41] = 1;
    entry[74..78].copy_from_slice(&[0, 24, 255, 255]);
    let stsd = bx(b"stsd", &[&be(&[0, 1]), &bx(b"avc1", &[&entry, &bx(b"avcC", &[&avcc])])]);
    let stts = bx(b"stts", &[&be(&[0, 1, n, delta])]);
    let key: Vec<u32> = samples.iter().enumerate().filter(|(_, s)| s.1).map(|(i, _)| i as u32 + 1).collect();
    let stss = bx(b"stss", &[&be(&[0, key.len() as u32]), &be(&key)]);
    let stsc = bx(b"stsc", &[&be(&[0, 1, 1, 1, 1])]);
    let stsz = bx(b"stsz", &[&be(&[0, 0, n]), &be(&samples.iter().map(|s| s.0.len() as u32).collect::<Vec<_>>())]);
    let stco = bx(b"stco", &[&be(&[0, n]), &be(&at)]);
    let stbl = bx(b"stbl", &[&stsd, &stts, &stss, &stsc, &stsz, &stco]);
    let dinf = bx(b"dinf", &[&bx(b"dref", &[&be(&[0, 1]), &bx(b"url ", &[&be(&[1])])])]);
    let minf = bx(b"minf", &[&bx(b"vmhd", &[&be(&[1, 0, 0])]), &dinf, &stbl]);
    let trak = bx(b"trak", &[&tkhd, &bx(b"mdia", &[&mdhd, &hdlr, &minf])]);
    [ftyp, bx(b"mdat", &[&mdat]), bx(b"moov", &[&mvhd, &trak])].concat()
}
