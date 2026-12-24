//! Tesla dashcam clips to frames and telemetry on one clock (port of pipeline/ingest and run/raw.py).
//!
//! World: ENU metres, origin at the first front frame; yaw counter-clockwise from east.
mod mp4;
mod sei;

use anyhow::{bail, ensure, Context, Result};
use ds_core::{drive::*, img, npz::Npz, util::*, CAMS};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, HashMap},
    fs,
    io::{BufRead, BufReader, Read},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{atomic::{AtomicUsize, Ordering}, mpsc, Mutex},
};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Clip {
    pub name: String,
    pub paths: BTreeMap<String, PathBuf>,
    /// Running frame index of each camera's first picture.
    pub starts: BTreeMap<String, usize>,
    pub seq: [i64; 2],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Inventory {
    pub clips: Vec<Clip>,
    pub seq0: i64,
    pub fps: f64,
    pub sizes: BTreeMap<String, [usize; 2]>,
    pub duration_s: f64,
    pub moving: Vec<[f64; 2]>,
    /// Overlapping processing windows of at most 24 s.
    pub windows: Vec<[f64; 2]>,
    pub window: [f64; 2],
}

#[derive(Clone, Debug)]
pub struct Tools {
    pub ffmpeg: PathBuf,
    /// Decode on the GPU (NVDEC); falls back to the CPU per file.
    pub cuda: bool,
}

fn mp4s(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    for e in fs::read_dir(dir).with_context(|| format!("read {}", dir.display()))? {
        let p = e?.path();
        if p.is_dir() {
            mp4s(&p, out)?;
        } else if p.extension().is_some_and(|e| e.eq_ignore_ascii_case("mp4")) {
            out.push(p);
        }
    }
    Ok(())
}

/// Clip name and camera of a dashcam file.
fn camera(p: &Path) -> Option<(&str, &str)> {
    p.file_stem()?.to_str()?.rsplit_once('-').filter(|(_, c)| CAMS.contains(c))
}

/// The camera files below a folder.
pub fn footage(source: &Path) -> Result<Vec<PathBuf>> {
    let mut files = vec![];
    mp4s(source, &mut files)?;
    files.sort();
    let (files, other): (Vec<_>, Vec<_>) = files.into_iter().partition(|p| camera(p).is_some());
    if !other.is_empty() {
        eprintln!("ignoring {} other video files, e.g. {}", other.len(), other[0].display());
    }
    ensure!(!files.is_empty(), "no Tesla <timestamp>-<camera>.mp4 clips in {}", source.display());
    Ok(files)
}

/// A folder that holds dashcam files.
#[derive(Clone, Debug, Serialize)]
pub struct Found {
    pub path: PathBuf,
    /// First and last clip name.
    pub first: String,
    pub last: String,
    pub clips: usize,
    /// Cameras that lack a file in some clip.
    pub missing: Vec<&'static str>,
    pub bytes: u64,
}

/// Folders with dashcam files in and below `dir`, by name. What cannot be read is passed over: a whole drive may be
/// searched, with folders of the system on it.
pub fn find(dir: &Path) -> Vec<Found> {
    let (mut found, mut todo) = (vec![], vec![dir.to_path_buf()]);
    while let Some(path) = todo.pop() {
        let mut clips: BTreeMap<String, Vec<&str>> = BTreeMap::new();
        let mut bytes = 0;
        for e in fs::read_dir(&path).into_iter().flatten().flatten() {
            // Not `path().is_dir()`: links could lead in circles.
            if e.file_type().is_ok_and(|t| t.is_dir()) {
                todo.push(e.path());
            } else if e.path().extension().is_some_and(|x| x.eq_ignore_ascii_case("mp4")) {
                if let Some((name, cam)) = camera(&e.path()) {
                    let cam = CAMS.iter().find(|c| **c == cam).unwrap();
                    clips.entry(name.into()).or_default().push(cam);
                    bytes += e.metadata().map_or(0, |m| m.len());
                }
            }
        }
        if let (Some(first), Some(last)) = (clips.keys().next().cloned(), clips.keys().next_back().cloned()) {
            let missing = CAMS.into_iter().filter(|c| clips.values().any(|v| !v.contains(c))).collect();
            found.push(Found { path, first, last, clips: clips.len(), missing, bytes });
        }
    }
    found.sort_by(|a, b| a.path.cmp(&b.path));
    found
}

/// Speed along the car's heading: negative in reverse, whichever sign the car reports.
/// Telemetry leaves out zeros, so a car without a speed stands still.
fn speed(s: &Sei) -> f64 {
    let v = s.speed.unwrap_or(0.);
    if s.gear == Some(2.) { -v.abs() } else { v }
}

/// Moving parts of `clock` (time, speed) within [a, b], and the windows they are processed in.
/// Breaks at missing telemetry and at stops; short halts stay in.
fn split(clock: &[(f64, f64)], [a, b]: [f64; 2]) -> (Vec<[f64; 2]>, Vec<[f64; 2]>) {
    let (mut spans, mut windows) = (vec![], vec![]);
    let go: Vec<f64> = clock.iter().filter(|r| r.1.abs() >= 0.1).map(|r| r.0).collect();
    for run in go.chunk_by(|p, q| q - p <= 0.5) {
        let (lo, hi) = (run[0].max(a), run[run.len() - 1].min(b));
        if hi - lo < 0.3 {
            continue;
        }
        spans.push([lo, hi]);
        let mut s = lo;
        while s < hi {
            let e = (s + 24.).min(hi);
            windows.push([s, e]);
            if e >= hi {
                break;
            }
            s = e - 3.;
        }
    }
    (spans, windows)
}

struct Packet {
    pts: i64,
    sei: Option<Sei>,
}

/// Pictures of one clip in presentation order.
fn packets(p: &Path) -> Result<(mp4::Track, Vec<Packet>)> {
    let (mut f, t) = mp4::open(p)?;
    let mut v = vec![];
    for s in t.samples.iter().filter(|s| s.size > 0) {
        let (sei, picture) = sei::read_sample(&mut f, s, t.hevc).with_context(|| format!("read {}", p.display()))?;
        if picture {
            v.push(Packet { pts: s.pts, sei });
        }
    }
    v.sort_by_key(|p| p.pts);
    Ok((t, v))
}

/// Validate the `footage` and split its moving parts into windows.
pub fn inventory(files: &[PathBuf], bounds: Option<[f64; 2]>) -> Result<Inventory> {
    let mut groups: BTreeMap<String, BTreeMap<String, PathBuf>> = BTreeMap::new();
    for p in files {
        let (name, cam) = camera(p).context("not a dashcam file")?;
        if let Some(old) = groups.entry(name.into()).or_default().insert(cam.into(), dunce(p)?) {
            bail!("the same exposures appear twice: {} and {}", p.display(), old.display());
        }
    }

    let mut sizes = BTreeMap::new();
    let mut counts: BTreeMap<String, usize> = CAMS.iter().map(|c| (c.to_string(), 0)).collect();
    let (mut clips, mut clock) = (vec![], vec![]);
    let (mut span, mut seconds) = (0., 0.);
    for (name, paths) in groups {
        let missing: Vec<_> = CAMS.iter().filter(|c| !paths.contains_key(**c)).collect();
        ensure!(missing.is_empty(), "clip {name} lacks cameras {missing:?}; remove its files or add the missing ones");
        let starts = counts.clone();
        let read: Vec<_> = std::thread::scope(|s| {
            let h: Vec<_> = paths.iter().map(|(c, p)| (c, s.spawn(move || packets(p)))).collect();
            h.into_iter().map(|(c, h)| (c.clone(), h.join().unwrap())).collect()
        });
        let mut seq = None;
        for (c, r) in read {
            let (t, v) = r?;
            let size = *sizes.entry(c.clone()).or_insert([t.width, t.height]);
            ensure!(size == [t.width, t.height], "{name} {c}: {}x{} does not match {}x{}", t.width, t.height, size[0], size[1]);
            *counts.get_mut(&c).unwrap() += v.len();
            if c != "front" {
                continue;
            }
            let rec: Vec<(i64, f64, f64)> = v
                .iter()
                .filter_map(|p| p.sei.filter(|s| s.lat.is_some()).map(|s| (s.seq, p.pts as f64 / t.timescale as f64, speed(&s))))
                .collect();
            let [a, .., b] = rec[..] else { continue };
            ensure!(b.1 > a.1, "clip {name}: unusable telemetry clock");
            span += (b.0 - a.0) as f64;
            seconds += b.1 - a.1;
            seq = Some([a.0, b.0]);
            clock.extend(rec.iter().map(|r| (r.0, r.2)));
        }
        match seq {
            Some(seq) => clips.push(Clip { name, paths, starts, seq }),
            None => eprintln!("clip {name} has no telemetry and is left out"),
        }
    }
    ensure!(!clips.is_empty(), "no clip has Tesla telemetry (needs vehicle firmware 2025.44.25 or later, and clips that are not encrypted)");
    let fps = span / seconds;
    clock.sort_by_key(|r| r.0);
    ensure!(
        (10. ..=70.).contains(&fps)
            && clock.windows(2).all(|w| w[1].0 > w[0].0)
            && clips.windows(2).all(|w| w[0].seq[1] < w[1].seq[0]),
        "the telemetry clock restarts or repeats: process each drive separately"
    );
    let zero = clock[0].0;
    let clock: Vec<(f64, f64)> = clock.iter().map(|r| ((r.0 - zero) as f64 / fps, r.1)).collect();
    let last = clock[clock.len() - 1].0;
    let [a, b] = bounds.unwrap_or([0., last]);
    ensure!(0. <= a && a < b && b <= last + 1. / fps, "window {a}..{b} s is outside the recording 0..{last:.3} s");

    let (moving, windows) = split(&clock, [a, b]);
    ensure!(!windows.is_empty(), "the car does not move in the requested window");
    // Minutes of parking before and after the drive are not decoded.
    let window = [a.max(moving[0][0] - 1.), b.min(moving[moving.len() - 1][1] + 1.)];
    Ok(Inventory { clips, seq0: zero, fps, sizes, duration_s: last, moving, windows, window })
}

/// Absolute path without the Windows \\?\ prefix, which FFmpeg does not accept everywhere.
fn dunce(p: &Path) -> Result<PathBuf> {
    std::path::absolute(p).with_context(|| p.display().to_string())
}

/// One raw row before the master clock is applied.
struct Raw {
    n: usize,
    idx: usize,
    pts: f64,
    clip: String,
    sei: Sei,
}

struct Job<'a> {
    clip: &'a Clip,
    cam: &'a str,
    size: [usize; 2],
}

/// Decode the pictures `want` (sorted by pts) of one clip and store them as JPEGs.
/// Returns the pts of the pictures FFmpeg produced.
fn decode(tools: &Tools, cuda: bool, path: &Path, scale: u32, size: [usize; 2], want: &[(i64, PathBuf)], seek: bool) -> Result<Vec<i64>> {
    let mut cmd = Command::new(&tools.ffmpeg);
    cmd.args(["-hide_banner", "-nostdin", "-nostats", "-loglevel", "info", "-copyts"]);
    if cuda {
        cmd.args(["-hwaccel", "cuda"]);
    }
    if seek {
        // Half a millisecond early: `-ss` drops pictures before it, decoding from the prior keyframe.
        cmd.args(["-ss", &format!("{:.6}", want[0].0 as f64 / scale as f64 - 5e-4)]);
    }
    // JPEG stores full-range BT.601; let FFmpeg convert from whatever the stream declares.
    cmd.arg("-i").arg(path).args(["-map", "0:v:0", "-fps_mode", "passthrough", "-vf"]);
    cmd.arg("showinfo=checksum=0,scale=out_range=pc:out_color_matrix=bt601,format=yuvj420p");
    cmd.args(["-f", "rawvideo", "pipe:1"]).stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = cmd.spawn().with_context(|| format!("start {}", tools.ffmpeg.display()))?;
    let (mut out, err) = (child.stdout.take().unwrap(), child.stderr.take().unwrap());
    let (tx, rx) = mpsc::channel::<i64>();
    let log = std::thread::spawn(move || {
        let mut tail = vec![];
        for l in BufReader::new(err).split(b'\n').map_while(Result::ok) {
            let l = String::from_utf8_lossy(&l).into_owned();
            if l.contains("showinfo") {
                if let Some(v) = l.split_once(" pts:").and_then(|x| x.1.split_whitespace().next()?.parse().ok()) {
                    let _ = tx.send(v);
                }
            } else {
                tail.push(l);
                if tail.len() > 12 {
                    tail.remove(0);
                }
            }
        }
        tail
    });
    let bytes = size[0] * size[1] + 2 * size[0].div_ceil(2) * size[1].div_ceil(2);
    let mut made = vec![];
    let workers = std::thread::available_parallelism().map_or(4, |n| n.get()).div_ceil(2).clamp(2, 8);
    let failed = Mutex::new(None);
    let mut next = 0;
    std::thread::scope(|s| -> Result<()> {
        let (jobs, take) = mpsc::sync_channel::<(Vec<u8>, &Path)>(workers);
        let take = std::sync::Arc::new(Mutex::new(take));
        for _ in 0..workers {
            let (take, failed) = (take.clone(), &failed);
            s.spawn(move || loop {
                let Ok((b, p)) = take.lock().unwrap().recv() else { break };
                let r = img::encode_jpeg_yuv(img::Yuv420 { w: size[0], h: size[1], data: &b }, 95)
                    .and_then(|j| fs::write(p, j).with_context(|| format!("write {}", p.display())));
                if let Err(e) = r {
                    failed.lock().unwrap().get_or_insert(e);
                }
            });
        }
        while next < want.len() && failed.lock().unwrap().is_none() {
            let mut b = vec![0; bytes];
            if out.read_exact(&mut b).is_err() {
                break;
            }
            let pts = rx.recv().context("FFmpeg reported no timestamp")?;
            while next < want.len() && want[next].0 < pts {
                next += 1; // never decoded
            }
            if next < want.len() && want[next].0 == pts {
                made.push(pts);
                ensure!(jobs.send((b, &want[next].1)).is_ok(), "JPEG writers stopped");
                next += 1;
            }
        }
        Ok(())
    })?;
    // Pictures beyond the window are not needed.
    drop(out);
    let _ = child.kill();
    child.wait()?;
    let tail = log.join().unwrap();
    if let Some(e) = failed.into_inner().unwrap() {
        return Err(e);
    }
    ensure!(!made.is_empty(), "FFmpeg decoded nothing from {}:\n{}", path.display(), tail.join("\n"));
    Ok(made)
}

fn run_job(tools: &Tools, inv: &Inventory, j: &Job, frames: &Path) -> Result<Vec<Raw>> {
    let path = &j.clip.paths[j.cam];
    let (track, v) = packets(path)?;
    let mut rows: Vec<(i64, Raw)> = vec![];
    for (idx, p) in v.iter().enumerate() {
        let Some(sei) = p.sei else { continue };
        let t = (sei.seq - inv.seq0) as f64 / inv.fps;
        if t >= inv.window[0] - 0.25 && t <= inv.window[1] + 0.25 {
            rows.push((p.pts, Raw { n: j.clip.starts[j.cam] + idx, idx, pts: p.pts as f64 / track.timescale as f64, clip: j.clip.name.clone(), sei }));
        }
    }
    if rows.is_empty() {
        return Ok(vec![]);
    }
    let dir = frames.join(j.cam);
    fs::create_dir_all(&dir)?;
    let want: Vec<_> = rows.iter().map(|(p, r)| (*p, dir.join(format!("{:06}.jpg", r.n)))).collect();
    let seek = v[0].pts == 0 && rows[0].1.idx > 0;
    let go = |cuda| decode(tools, cuda, path, track.timescale, j.size, &want, seek);
    let made = match tools.cuda {
        true => go(true).or_else(|e| {
            eprintln!("GPU decoding failed, using the CPU: {e:#}");
            go(false)
        }),
        false => go(false),
    }?;
    if made.len() < rows.len() {
        eprintln!("{} {}: {} pictures could not be decoded", j.clip.name, j.cam, rows.len() - made.len());
    }
    Ok(rows.into_iter().filter(|(p, _)| made.binary_search(p).is_ok()).map(|r| r.1).collect())
}

/// Write `data/drive` for the inventory's window.
pub fn ingest(root: &Path, inv: &Inventory, tools: &Tools) -> Result<()> {
    let dest = root.join("data/drive");
    let near = |c: &&Clip| {
        let [a, b] = c.seq.map(|s| (s - inv.seq0) as f64 / inv.fps);
        b >= inv.window[0] - 0.5 && a <= inv.window[1] + 0.5
    };
    let jobs: Vec<Job> = inv.clips.iter().filter(near).flat_map(|clip| CAMS.map(|cam| Job { clip, cam, size: inv.sizes[cam] })).collect();
    let next = AtomicUsize::new(0);
    let done = Mutex::new(vec![]);
    let parallel = std::thread::available_parallelism().map_or(4, |n| n.get()).div_ceil(3).clamp(2, 6);
    std::thread::scope(|s| {
        for _ in 0..parallel {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(j) = jobs.get(i) else { break };
                let r = run_job(tools, inv, j, &dest.join("frames"));
                if r.is_err() {
                    next.store(jobs.len(), Ordering::Relaxed);
                }
                done.lock().unwrap().push((i, r));
            });
        }
    });
    let mut raw: BTreeMap<&str, Vec<Raw>> = BTreeMap::new();
    let mut done = done.into_inner().unwrap();
    done.sort_by_key(|d| d.0);
    for (i, r) in done {
        raw.entry(jobs[i].cam).or_default().extend(r?);
    }
    for c in CAMS {
        ensure!(raw.get(c).is_some_and(|v| v.len() >= 2), "too few synchronised {c} pictures in the window");
    }

    let front: Vec<&Raw> = raw["front"].iter().filter(|r| r.sei.lat.is_some() && r.sei.lon.is_some()).collect();
    ensure!(front.len() >= 2, "too little front telemetry in the window");
    let g = |f: fn(&Sei) -> Option<f64>| -> Vec<f64> { front.iter().map(|r| f(&r.sei).unwrap_or(0.)).collect() };
    let seq: Vec<i64> = front.iter().map(|r| r.sei.seq).collect();
    let t: Vec<f64> = seq.iter().map(|s| (s - inv.seq0) as f64 / inv.fps).collect();
    let (speed, lat, lon) = (g(|s| Some(speed(s))), g(|s| s.lat), g(|s| s.lon));
    let heading = unwrap(&g(|s| s.heading).iter().map(|v| v.to_radians()).collect::<Vec<_>>());
    let n = t.len();
    let (mut x, mut y, mut distance) = (vec![0.; n], vec![0.; n], 0.);
    for i in 1..n {
        let d = (speed[i] + speed[i - 1]) / 2. * (t[i] - t[i - 1]);
        let h = (heading[i] + heading[i - 1]) / 2.;
        x[i] = x[i - 1] + d * h.sin();
        y[i] = y[i - 1] + d * h.cos();
        distance += d.abs();
    }
    let yaw: Vec<f64> = heading.iter().map(|h| std::f64::consts::FRAC_PI_2 - h).collect();
    let r = 6378137.0;
    let gx: Vec<f64> = lon.iter().map(|v| (v - lon[0]).to_radians() * r * lat[0].to_radians().cos()).collect();
    let gy: Vec<f64> = lat.iter().map(|v| (v - lat[0]).to_radians() * r).collect();
    let mut z = Npz::default().with("seq", &[n], &seq);
    for (k, v) in [
        ("t", &t), ("x", &x), ("y", &y), ("yaw", &yaw), ("speed", &speed), ("heading", &heading), ("gps_x", &gx), ("gps_y", &gy),
        ("lat", &lat), ("lon", &lon), ("steer", &g(|s| s.steer)), ("ax", &g(|s| s.ax)), ("ay", &g(|s| s.ay)), ("az", &g(|s| s.az)),
        ("ap", &g(|s| s.ap)), ("brake", &g(|s| s.brake)), ("blink_l", &g(|s| s.blink_l)), ("blink_r", &g(|s| s.blink_r)),
        ("accel_pedal", &g(|s| s.accel_pedal)), ("gear", &g(|s| s.gear)),
    ] {
        z = z.with(k, &[n], v);
    }
    z.save(&dest.join("timeline.npz"))?;

    let offsets = seq_offsets(&front, &raw)?;
    let mut clips: Vec<String> = front.iter().map(|r| r.clip.clone()).collect();
    clips.dedup();
    for c in CAMS {
        let rows: Vec<Frame> = raw.remove(c).unwrap().into_iter().map(|r| {
            let tc = (r.sei.seq as f64 - offsets[c] - inv.seq0 as f64) / inv.fps;
            Frame { n: r.n, idx: r.idx, pts: r.pts, clip: r.clip, sei: r.sei, t: tc, ego_x: interp(tc, &t, &x), ego_y: interp(tc, &t, &y), ego_yaw: interp(tc, &t, &yaw), ego_speed: interp(tc, &t, &speed) }
        }).collect();
        println!("{c}: {} frames, {:.3}..{:.3} s, clock offset {:.3} frames", rows.len(), rows[0].t, rows[rows.len() - 1].t, offsets[c]);
        write_json(&dest.join(format!("cams/{c}.json")), &rows)?;
    }
    // meta.json last: its presence marks a complete ingest.
    write_json_pretty(&dest.join("meta.json"), &Meta {
        fps: inv.fps, seq0: inv.seq0, origin_lat: lat[0], origin_lon: lon[0], seq_offsets: offsets, sizes: inv.sizes.clone(),
        cams: CAMS.map(String::from).to_vec(), clips, duration_s: t[n - 1], distance_m: distance, absolute_window: inv.window,
    })
}

/// Sequence offset of every camera relative to the front one, voted by identical telemetry.
fn seq_offsets(front: &[&Raw], raw: &BTreeMap<&str, Vec<Raw>>) -> Result<BTreeMap<String, f64>> {
    let key = |s: &Sei| [s.lat, s.lon, s.speed, s.heading, s.ax].map(|v| v.map(f64::to_bits));
    let mut seen: HashMap<_, Vec<i64>> = HashMap::new();
    for r in front.iter().filter(|r| r.sei.speed.unwrap_or(0.).abs() > 1.) {
        seen.entry(key(&r.sei)).or_default().push(r.sei.seq);
    }
    let mut out = BTreeMap::from([("front".to_string(), 0.)]);
    for c in &CAMS[1..] {
        let mut votes: BTreeMap<i64, usize> = BTreeMap::new();
        for r in &raw[c] {
            for s in seen.get(&key(&r.sei)).into_iter().flatten() {
                *votes.entry(r.sei.seq - s).or_default() += 1;
            }
        }
        let mode = *votes.iter().max_by_key(|(k, v)| (**v, -k.abs())).with_context(|| format!("cannot synchronise {c}: no shared telemetry above 1 m/s"))?.0;
        let near = votes.range(mode - 2..=mode + 2);
        let (sum, n) = near.fold((0., 0.), |(a, b), (k, v)| (a + *k as f64 * *v as f64, b + *v as f64));
        out.insert(c.to_string(), sum / n);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_drives_and_missing_cameras() {
        let dir = std::env::temp_dir().join(format!("dashsplat-find-{}", std::process::id()));
        let (whole, part) = (dir.join("SavedClips/a"), dir.join("SavedClips/b"));
        [&whole, &part].iter().for_each(|d| fs::create_dir_all(d).unwrap());
        for c in CAMS {
            fs::write(whole.join(format!("2026-12-01_07-20-11-{c}.mp4")), "12").unwrap();
            fs::write(whole.join(format!("2026-12-01_07-21-11-{c}.mp4")), "12").unwrap();
        }
        fs::write(whole.join("event.mp4"), "").unwrap();
        fs::write(part.join("2026-12-02_08-00-00-front.mp4"), "").unwrap();
        let found = find(&dir);
        fs::remove_dir_all(&dir).unwrap();
        assert_eq!(found.iter().map(|f| (&f.path, f.clips, f.missing.len(), f.bytes)).collect::<Vec<_>>(), [(&whole, 2, 0, 24), (&part, 1, 5, 0)]);
        assert_eq!((&found[0].first[..], &found[0].last[..]), ("2026-12-01_07-20-11", "2026-12-01_07-21-11"));
    }

    #[test]
    fn splits_at_stops_and_gaps() {
        let mut clock = vec![];
        let mut add = |from: f64, to: f64, v: f64| (0..((to - from) * 36.) as usize).for_each(|i| clock.push((from + i as f64 / 36., v)));
        add(0., 60., 0.); // parked
        add(60., 64., -1.5); // backs out
        add(64., 64.4, 0.); // changes gear
        add(64.4, 100., 9.);
        add(100., 190., 0.); // red light
        add(190., 200., 9.);
        add(203., 210., 9.); // after a gap in the recording
        let near = |a: &[[f64; 2]], b: &[[f64; 2]]| a.len() == b.len() && a.as_flattened().iter().zip(b.as_flattened()).all(|(a, b)| (a - b).abs() < 0.05);
        let (moving, windows) = split(&clock, [0., 210.]);
        assert!(near(&moving, &[[60., 100.], [190., 200.], [203., 210.]]), "{moving:?}");
        assert!(near(&windows, &[[60., 84.], [81., 100.], [190., 200.], [203., 210.]]), "{windows:?}");
        assert!(near(&split(&clock, [70., 195.]).0, &[[70., 100.], [190., 195.]]));
        assert!(split(&clock, [0., 59.]).0.is_empty());
    }

    #[test]
    fn reverse_is_negative_and_silence_is_a_stop() {
        let s = |gear, speed| super::speed(&Sei { gear, speed, ..Default::default() });
        assert_eq!([s(Some(2.), Some(1.5)), s(Some(2.), Some(-1.5)), s(Some(1.), Some(1.5)), s(None, None)], [-1.5, -1.5, 1.5, 0.]);
    }
}
