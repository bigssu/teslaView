//! Runs the stages of a drive in order and remembers which ones are done.
use crate::{cache, publish, Quality, RunArgs};
use anyhow::{bail, ensure, Context, Result};
use ds_ai::{Request, Worker};
use ds_chase::{schedule, Selection};
use ds_core::{
    drive::{Space, Windows},
    util::{read_json, write_json, write_json_pretty},
};
use ds_ingest::{Inventory, Tools};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    fs,
    hash::{DefaultHasher, Hash, Hasher},
    path::{Path, PathBuf},
    process::Command,
    time::Instant,
};

/// All stages in the order in which they run. Those from `production` run once per window.
pub const STAGES: [&str; 19] = [
    "inventory", "ingest", "calibration", "poses", "road", "keyframes", "masks", "photo", "ground", "atlas", "movers",
    "publish", "production", "removal", "teacher", "optimize", "attach", "merge", "clip",
];

#[derive(Serialize, Deserialize)]
pub struct Done {
    /// Hash of the stage's inputs.
    key: u64,
    pub seconds: f64,
}

/// `state.json` of a drive.
#[derive(Default, Serialize, Deserialize)]
pub struct State {
    pub footage: PathBuf,
    /// Finished stages: "poses", "w003/teacher", "w003/clip-1234".
    pub done: BTreeMap<String, Done>,
}

struct Runner {
    home: PathBuf,
    dir: PathBuf,
    state: State,
}

fn hash(v: impl Hash) -> u64 {
    let mut h = DefaultHasher::new();
    v.hash(&mut h);
    h.finish()
}

/// Identifies a stage's results. A new version of the program does everything again.
fn stage_key(label: &str, inputs: impl Hash) -> u64 {
    hash((env!("CARGO_PKG_VERSION"), label, inputs))
}

fn bits(v: &[[f64; 2]]) -> Vec<u64> {
    v.as_flattened().iter().map(|v| v.to_bits()).collect()
}

/// Workspace and stage of a label: "poses" is ("", 3), "w003/clip-1234" is ("w003", 18).
fn place(label: &str) -> (&str, usize) {
    let (scope, stage) = label.rsplit_once('/').unwrap_or(("", label));
    (scope, STAGES.iter().position(|s| stage.split('-').next() == Some(s)).unwrap_or(0))
}

impl Runner {
    fn is_done(&self, label: &str, key: u64) -> bool {
        self.state.done.get(label).is_some_and(|d| d.key == key)
    }

    /// Run a stage unless it is done with the same inputs. Its key identifies its results to the
    /// stages that use them.
    fn step(&mut self, label: &str, inputs: impl Hash, f: impl FnOnce(&Path) -> Result<()>) -> Result<u64> {
        let key = stage_key(label, inputs);
        if !self.is_done(label, key) {
            println!("== {label}");
            // Later stages of the same workspace refine files of this one, so they are no longer done
            // either. Clips only read.
            let (scope, first) = place(label);
            self.state.done.retain(|l, _| {
                let (s, stage) = place(l);
                s != scope || stage < first || l != label && STAGES[stage] == "clip"
            });
            self.save()?;
            let t = Instant::now();
            f(&self.home).with_context(|| format!("stage {label}"))?;
            let seconds = t.elapsed().as_secs_f64();
            println!("== {label}: {seconds:.1} s");
            self.state.done.insert(label.into(), Done { key, seconds });
            self.save()?;
        }
        Ok(key)
    }

    fn save(&self) -> Result<()> {
        write_json_pretty(&self.dir.join("state.json"), &self.state)
    }
}

/// Make a scene ready for the viewer: time of day and compact tiles.
fn finish(scene: &Path, inv: &Inventory) -> Result<()> {
    let file = scene.join("drive.json");
    let mut drive: serde_json::Value = read_json(&file)?;
    // Clips are named 2026-12-01_07-15-40.
    if let Some((day, time)) = inv.clips[0].name.split_once('_').filter(|n| n.0.len() == 10 && n.1.len() >= 8 && n.1.is_ascii()) {
        drive["recorded"] = format!("{day}T{}", time[..8].replace('-', ":")).into();
    }
    write_json(&file, &drive)?;
    cache::build(scene)
}

/// Time a window's fit may look at. A short crawl after a stop cannot calibrate depth alone, so
/// it borrows the beginning of the next window.
fn support(windows: &[[f64; 2]], i: usize) -> Vec<[f64; 2]> {
    let [a, b] = windows[i];
    let next = windows.get(i + 1).filter(|n| b - a < 10. && n[0] > b);
    std::iter::once([a, b]).chain(next.map(|&[c, d]| [c, d.min(c + 18.)])).collect()
}

pub fn run(home: &Path, a: RunArgs) -> Result<()> {
    let source = std::path::absolute(&a.footage)?;
    let name = match &a.name {
        Some(n) => n.clone(),
        None => source.file_name().context("the footage folder has no name; use --name")?.to_string_lossy().into_owned(),
    };
    let plain = |c: char| c.is_ascii_alphanumeric() || c == '-' || c == '_';
    ensure!(!name.is_empty() && name.chars().all(plain), "use --name with letters, digits, - and _ only; {name:?} is not possible");
    let clips = Selection::parse(&a.clip)?;
    let files = ds_ingest::footage(&source)?;
    // A changed file starts the drive again.
    let state_of = |p: &PathBuf| fs::metadata(p).and_then(|m| Ok((m.len(), m.modified()?)));
    let on_disk = files.iter().map(state_of).collect::<Result<Vec<_>, _>>().context("read the footage")?;

    let dir = home.join("drives").join(&name);
    fs::create_dir_all(&dir)?;
    let lock = fs::File::create(dir.join("lock"))?;
    ensure!(lock.try_lock().is_ok(), "{name} is already being processed");
    let file = dir.join("state.json");
    let mut state: State = if file.exists() { read_json(&file)? } else { State::default() };
    ensure!(
        state.footage.as_os_str().is_empty() || state.footage == source,
        "{name} already holds the drive in {}; choose another --name",
        state.footage.display()
    );
    state.footage = source.clone();
    let mut r = Runner { home: home.into(), dir: dir.clone(), state };
    let again = STAGES.iter().position(|s| a.from.as_deref() == Some(s)).into_iter().chain(a.recalibrate.then(|| place("calibration").1)).min();
    if let Some(first) = again {
        r.state.done.retain(|label, _| place(label).1 < first);
        r.save()?;
        // Masks and depth continue where they stopped; asked for again, they start from nothing.
        if first <= place("masks").1 {
            publish::remove(&dir.join("drive/masks"))?;
        }
        for e in fs::read_dir(&dir)?.filter(|_| first <= place("production").1) {
            let window = e?.path();
            if window.file_name().is_some_and(|n| n != "drive") {
                publish::remove(&window.join("masks"))?;
                publish::remove(&window.join("depth"))?;
            }
        }
    }
    let rig = home.join("rig");
    if a.recalibrate && rig.join("rig.json").exists() {
        fs::rename(rig.join("rig.json"), rig.join("rig-previous.json"))?;
    }
    let bounds = a.window.as_deref().map(|w| [w[0], w[1]]);
    ensure!(bounds.is_none_or(|w| 0. <= w[0] && w[0] < w[1]), "--window needs two times, the first one smaller");
    let tools = Tools { ffmpeg: a.ffmpeg, cuda: !a.no_cuda };
    // Say now, not in an hour, that something is not installed.
    let ffmpeg = Command::new(&tools.ffmpeg).arg("-version").output();
    ensure!(ffmpeg.is_ok_and(|o| o.status.success()), "{} does not start; install it with: winget install Gyan.FFmpeg", tools.ffmpeg.display());
    let check = Request { op: "check", args: serde_json::Value::Null, arrays: vec![] };
    Worker::start(home)?.call(check).context("the AI part does not work; run ai\\setup.ps1 again")?;

    let start = Instant::now();

    let ws = Space::new(dir.join("drive"));
    let mut key = r.step("inventory", (&files, on_disk, bounds.map(|w| bits(&[w]))), |_| {
        let inv = ds_ingest::inventory(&files, bounds)?;
        write_json(&ws.at("inventory.json"), &inv)
    })?;
    let inv: Inventory = read_json(&ws.at("inventory.json"))?;
    println!("{name}: {:.0} s, {} windows", inv.duration_s, inv.windows.len());
    key = r.step("ingest", key, |_| ds_ingest::ingest(&ws.root, &inv, &tools))?;
    key = r.step("calibration", key, |_| ds_calib::calibrate(&ws, &rig))?;
    key = r.step("poses", key, |_| ds_poses::run(&ws))?;
    key = r.step("road", key, |_| ds_road::road(&ws))?;
    key = r.step("keyframes", key, |_| ds_perceive::keyframes(&ws, 1.75))?;
    key = r.step("masks", key, |h| ds_perceive::masks(&ws, &mut Worker::start(h)?))?;
    key = r.step("photo", key, |_| ds_road::photo(&ws))?;
    key = r.step("ground", key, |_| ds_road::ground(&ws))?;
    key = r.step("atlas", key, |_| ds_atlas::atlas(&ws))?;
    key = r.step("movers", key, |h| {
        ds_movers::track(&ws, &mut Worker::start(h)?)?;
        ds_movers::bake(&ws)
    })?;
    r.step("publish", key, |h| {
        let scene = dir.join("preview");
        publish::remove(&scene)?;
        publish::link(&ws.at("scene/road-live-v2"), &scene)?;
        publish::link(&ws.at("work/run/atlas"), &scene.join("ground"))?;
        publish::link(&ws.at("work/run/objects"), &scene.join("objects"))?;
        publish::link(&ws.at("work/run/objects.json"), &scene.join("objects.json"))?;
        finish(&scene, &inv)?;
        publish::publish(h, &name, &scene, &[])?;
        println!("the preview is ready: dashsplat serve");
        Ok(())
    })?;
    if a.quality == Quality::Full {
        full(&mut r, &ws, &name, &inv, clips, key, &tools)?;
    }
    println!("{name}: finished in {:.0} min. See it with: dashsplat serve", start.elapsed().as_secs_f64() / 60.);
    Ok(())
}

/// A piece of the chase video.
struct Clip {
    label: String,
    /// Window, times and the clip it continues.
    inputs: (u64, u64, u64, Option<u64>),
    from: f64,
    to: f64,
    dir: PathBuf,
    before: Option<PathBuf>,
}

impl Clip {
    /// A clip whose predecessor failed starts afresh, and is made again once the predecessor exists.
    fn settle(&mut self) {
        if !self.before.as_ref().is_some_and(|b| b.join("clip.json").exists()) {
            (self.before, self.inputs.3) = (None, None);
        }
    }
}

/// The standing scene and the video, window by window. Every finished part is published at once.
/// A part that fails is left out and reported at the end.
fn full(r: &mut Runner, base: &Space, name: &str, inv: &Inventory, clips: Selection, preview: u64, tools: &Tools) -> Result<()> {
    let rows = schedule(&inv.windows, clips);
    if rows.is_empty() && clips != Selection::None {
        println!("the car does not move in the time asked for with --clip: no video is made");
    }
    let mut failed = vec![];
    let mut windows: Vec<(Space, [f64; 2])> = vec![];
    let mut videos: Vec<PathBuf> = vec![];
    let mut merged = preview;
    let mut previous: Option<(f64, u64, PathBuf)> = None;
    let mut latest = None;
    for (i, &window) in inv.windows.iter().enumerate() {
        println!("window {} of {}: {:.1} to {:.1} s", i + 1, inv.windows.len(), window[0], window[1]);
        let label = |s: &str| format!("w{i:03}/{s}");
        let ws = Space { root: r.dir.join(format!("w{i:03}")), base: Some(base.root.clone()) };
        let key = match reconstruct(r, &ws, &format!("w{i:03}"), &support(&inv.windows, i), preview) {
            Ok(key) => key,
            Err(e) => {
                eprintln!("left out: {e:#}");
                failed.push(format!("{e:#}"));
                continue;
            }
        };
        windows.push((ws.clone(), window));

        let mut parts = vec![];
        for row in rows.iter().filter(|c| c.window == i) {
            let tag = format!("clip-{:.0}", row.start * 1e4);
            // Neighbouring clips share a picture, so that the video does not jump.
            let before = previous.take().filter(|p| (p.0 - row.start).abs() < 0.00011);
            let c = Clip {
                label: label(&tag),
                inputs: (key, row.start.to_bits(), row.end.to_bits(), before.as_ref().map(|b| b.1)),
                from: row.start,
                to: row.end,
                dir: ws.root.join(tag),
                before: before.map(|b| b.2),
            };
            previous = Some((c.to, stage_key(&c.label, c.inputs), c.dir.clone()));
            parts.push(c);
        }
        let done = |r: &Runner, c: &Clip| r.is_done(&c.label, stage_key(&c.label, c.inputs));
        let out = r.dir.join(format!("scene-{i:03}"));
        let inputs = (merged, key);
        merged = stage_key(&label("merge"), inputs);
        if !out.exists() {
            // Replaced by the scene of a later window, which is fine once this window's video is done.
            if i + 1 < inv.windows.len() && r.is_done(&label("merge"), merged) && parts.iter().all(|c| done(r, c)) {
                videos.extend(parts.into_iter().map(|c| c.dir));
                continue;
            }
            r.state.done.remove(&label("merge"));
        }
        r.step(&label("merge"), inputs, |h| {
            publish::remove(&out)?;
            ds_stitch::merge(base, &windows, &out)?;
            finish(&out, inv)?;
            publish::publish(h, name, &out, &videos)
        })?;
        for old in 0..i {
            publish::remove(&r.dir.join(format!("scene-{old:03}")))?;
        }
        // Loaded once for all clips of the window; the next window needs the video memory for other networks.
        let mut worker = None;
        for mut c in parts {
            c.settle();
            let made = r.step(&c.label, c.inputs, |h| {
                publish::remove(&c.dir)?;
                let mut w = worker.take().map_or_else(|| Worker::start(h), Ok)?;
                ds_chase::render(&ws, &out, c.from, c.to, c.before.as_deref(), &c.dir, &mut w, tools)?;
                worker = Some(w);
                Ok(())
            });
            match made {
                Ok(_) => videos.push(c.dir),
                Err(e) => {
                    eprintln!("left out: {e:#}");
                    failed.push(format!("{e:#}"));
                    publish::remove(&c.dir)?;
                }
            }
            publish::publish(&r.home, name, &out, &videos)?;
        }
        latest = Some(out);
    }
    if let Some(scene) = latest {
        // Another choice of clips may need no new work.
        publish::publish(&r.home, name, &scene, &videos)?;
    }
    if !failed.is_empty() {
        bail!("some parts are missing; run it again without --from and --recalibrate to try only them:\n{}", failed.join("\n"));
    }
    Ok(())
}

/// The standing scene of one window, from the stretches of the drive in `moving`.
fn reconstruct(r: &mut Runner, ws: &Space, label: &str, moving: &[[f64; 2]], preview: u64) -> Result<u64> {
    let hull = [moving[0][0], moving[moving.len() - 1][1]];
    let mut key = r.step(&format!("{label}/production"), (preview, bits(moving)), |h| {
        write_json(&ws.at("inventory.json"), &Windows { moving: moving.to_vec(), windows: vec![hull], window: hull })?;
        ds_perceive::keyframes(ws, 0.5)?;
        let mut worker = Worker::start(h)?;
        ds_perceive::masks(ws, &mut worker)?;
        ds_perceive::depth(ws, &mut worker)
    })?;
    key = r.step(&format!("{label}/removal"), key, |h| {
        ds_movers::track(ws, &mut Worker::start(h)?)?;
        ds_movers::removal(ws)
    })?;
    key = r.step(&format!("{label}/teacher"), key, |_| {
        ds_livemap::audit(ws)?;
        ds_livemap::sky(ws)?;
        ds_livemap::teacher(ws)
    })?;
    key = r.step(&format!("{label}/optimize"), key, |_| ds_stitch::fit(ws))?;
    r.step(&format!("{label}/attach"), key, |_| ds_movers::bake(ws))
}

/// Name and state of every drive. One that cannot be read does not hide the others.
pub fn drives(home: &Path) -> Result<Vec<(String, State)>> {
    let dir = home.join("drives");
    let mut all = vec![];
    if dir.is_dir() {
        for e in fs::read_dir(dir)? {
            let e = e?;
            let p = e.path().join("state.json");
            if p.exists() {
                match read_json(&p) {
                    Ok(state) => all.push((e.file_name().to_string_lossy().into_owned(), state)),
                    Err(e) => eprintln!("{e:#}"),
                }
            }
        }
    }
    Ok(all)
}

pub fn status(home: &Path) -> Result<()> {
    let all = drives(home)?;
    ensure!(!all.is_empty(), "no drives yet");
    for (name, s) in all {
        println!("{name}  ({})", s.footage.display());
        s.done.iter().for_each(|(k, d)| println!("  {k:<24}{:>9.1} s", d.seconds));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stage_that_runs_again_takes_the_later_ones_with_it() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("dashsplat-run-{}", std::process::id()));
        fs::create_dir_all(&dir)?;
        let mut r = Runner { home: dir.clone(), dir: dir.clone(), state: State::default() };
        let count = std::cell::Cell::new(0);
        let mut pass = |window: u32| -> Result<()> {
            let ran = |_: &Path| {
                count.set(count.get() + 1);
                Ok(())
            };
            let a = r.step("poses", window, ran)?;
            if window == 1 {
                let b = r.step("road", a, ran)?;
                r.step("w000/attach", b, ran)?;
                r.step("w000/clip-0", b, ran)?;
            }
            Ok(())
        };
        pass(1)?;
        pass(1)?;
        assert_eq!(count.replace(0), 4);
        // Another part of the drive writes over the poses; back again, road must refine them again.
        pass(2)?;
        pass(1)?;
        assert_eq!(count.get(), 3);
        publish::remove(&dir)
    }

    #[test]
    fn a_clip_does_not_wait_for_a_failed_one() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("dashsplat-clip-{}", std::process::id()));
        let clip = || Clip { label: "w000/clip-4".into(), inputs: (1, 2, 3, Some(4)), from: 0., to: 4., dir: PathBuf::new(), before: Some(dir.clone()) };
        let (mut alone, mut joined) = (clip(), clip());
        alone.settle();
        assert!(alone.before.is_none());
        fs::create_dir_all(&dir)?;
        fs::write(dir.join("clip.json"), "{}")?;
        joined.settle();
        assert_eq!(joined.before.as_ref(), Some(&dir));
        assert_ne!(stage_key("", alone.inputs), stage_key("", joined.inputs));
        publish::remove(&dir)
    }

    #[test]
    fn a_crawl_borrows_from_the_next_window() {
        let w = [[0., 6.], [8., 32.], [32., 40.]];
        assert_eq!(support(&w, 0), [[0., 6.], [8., 26.]]);
        assert_eq!(support(&w, 1), [[8., 32.]]);
        assert_eq!(support(&w, 2), [[32., 40.]]);
    }
}
