//! The window. Its page (`gui/index.html`) sends commands as JSON over the web view's own channel and gets events
//! back. Long work runs as a child process, the same commands as in a terminal, so stopping it is safe: finished
//! stages stay finished. The viewer is shown in a frame from the read-only server, which cannot send commands.
use crate::{run, serve};
use anyhow::{anyhow, bail, ensure, Context, Result};
use ds_core::CAMS;
use ds_ingest::Inventory;
use serde_json::{json, Value};
use std::{
    collections::HashMap,
    io::{BufReader, Read},
    os::windows::{ffi::OsStrExt, process::CommandExt},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{Arc, Mutex, MutexGuard},
};
use tao::{
    dpi::LogicalSize,
    event::{Event, WindowEvent},
    event_loop::{ControlFlow, EventLoopBuilder, EventLoopProxy},
    window::WindowBuilder,
};
use wry::{
    http::{Request, Response, Uri},
    RequestAsyncResponder, WebContext, WebViewBuilder,
};

const PAGE: &str = include_str!("gui/index.html");
/// Host under which Windows shows the custom protocol `app`.
const HOST: &str = "app.localhost";
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[link(name = "kernel32")]
extern "system" {
    fn GetConsoleProcessList(list: *mut u32, count: u32) -> u32;
    fn FreeConsole() -> i32;
    fn SetThreadExecutionState(flags: u32) -> u32;
    fn GetDiskFreeSpaceExW(dir: *const u16, free: *mut u64, total: *mut u64, all_free: *mut u64) -> i32;
}

/// What only the window's own thread may do.
enum Ask {
    Script(String),
    PickFolder,
}

struct Job {
    pid: u32,
    stopped: bool,
}

#[derive(Default)]
struct Jobs {
    now: Option<Job>,
    /// The window is going away: nothing may start any more.
    closing: bool,
}

struct App {
    home: PathBuf,
    port: u16,
    ffmpeg: PathBuf,
    window: EventLoopProxy<Ask>,
    jobs: Mutex<Jobs>,
    /// The drives looked at, by the folder's name as the page gave it, for their pictures.
    seen: Mutex<HashMap<String, Inventory>>,
}

/// A panic elsewhere does not make the data unusable.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// A program without a console window of its own.
fn quiet(program: impl AsRef<std::ffi::OsStr>) -> Command {
    let mut c = Command::new(program);
    c.creation_flags(CREATE_NO_WINDOW).stdin(Stdio::null());
    c
}

fn free_bytes(dir: &Path) -> Option<u64> {
    let dir: Vec<u16> = dir.as_os_str().encode_wide().chain([0]).collect();
    let mut free = 0;
    // SAFETY: `dir` ends with a zero; the numbers not wanted may be null.
    let ok = unsafe { GetDiskFreeSpaceExW(dir.as_ptr(), &mut free, std::ptr::null_mut(), std::ptr::null_mut()) };
    (ok != 0).then_some(free)
}

fn text<'a>(v: &'a Value, key: &str) -> Result<&'a str> {
    v[key].as_str().with_context(|| format!("{key} is missing"))
}

/// Two times in seconds, as arguments.
fn span(v: &Value) -> Result<[String; 2]> {
    let (a, b) = (v[0].as_f64(), v[1].as_f64());
    let (a, b) = a.zip(b).filter(|(a, b)| 0. <= *a && a < b).context("two times are needed, the first one smaller")?;
    Ok([a.to_string(), b.to_string()])
}

/// Arguments of `dashsplat run` for the choices in the page. The values are checked there.
fn run_arguments(v: &Value) -> Result<Vec<String>> {
    let mut a: Vec<String> = vec!["run".into()];
    for key in ["name", "quality", "from", "ffmpeg"] {
        if let Some(value) = v[key].as_str().filter(|s| !s.is_empty()) {
            // In one word, so that no value is taken for an option.
            a.push(format!("--{key}={value}"));
        }
    }
    if !v["window"].is_null() {
        a.push("--window".into());
        a.extend(span(&v["window"])?);
    }
    match &v["clip"] {
        Value::String(s) => a.push(format!("--clip={s}")),
        Value::Null => {}
        range => {
            a.push("--clip".into());
            a.extend(span(range)?);
        }
    }
    for (key, option) in [("recalibrate", "--recalibrate"), ("no_cuda", "--no-cuda")] {
        if v[key] == true {
            a.push(option.into());
        }
    }
    a.extend(["--".into(), text(v, "footage")?.into()]);
    Ok(a)
}

/// Whether a message comes from the window's own page. A port matters: `app.localhost:80xx` is any server on this
/// computer, the one that shows the viewer included.
fn ours(from: &Uri) -> bool {
    from.scheme_str() == Some("http") && from.authority().is_some_and(|a| a.as_str() == HOST)
}

/// Hand on a program's output line by line. A line that ends with a bare carriage return is replaced by the next.
fn lines(from: impl Read, mut to: impl FnMut(String, bool)) {
    let mut line = vec![];
    let mut returned = false;
    for b in BufReader::new(from).bytes().map_while(Result::ok) {
        if returned && b != b'\n' {
            to(String::from_utf8_lossy(&std::mem::take(&mut line)).into_owned(), true);
        }
        returned = b == b'\r';
        match b {
            b'\r' => {}
            b'\n' => to(String::from_utf8_lossy(&std::mem::take(&mut line)).into_owned(), false),
            b => line.push(b),
        }
    }
    if !line.is_empty() {
        to(String::from_utf8_lossy(&line).into_owned(), false);
    }
}

impl App {
    /// Tell the page something: its function `on` gets the kind and the data.
    fn tell(&self, kind: &str, data: Value) {
        // Fails only when the window is gone.
        let _ = self.window.send_event(Ask::Script(format!("on({}, {data})", json!(kind))));
    }

    /// What is installed and how much room there is.
    fn state(&self) -> Value {
        let gpu = quiet("nvidia-smi").args(["--query-gpu=name,memory.used,memory.total", "--format=csv,noheader,nounits"]).output();
        let gpu = gpu.ok().filter(|o| o.status.success()).map(|o| String::from_utf8_lossy(&o.stdout).lines().next().unwrap_or("").to_string());
        json!({
            "home": self.home, "port": self.port, "stages": run::STAGES, "cameras": CAMS, "gpu": gpu,
            "ffmpeg": quiet(&self.ffmpeg).arg("-version").output().is_ok_and(|o| o.status.success()),
            "python": ds_ai::python(&self.home).is_file(),
            "weights": self.home.join("third_party/weights.json").is_file(),
            "viewer": self.home.join("viewer/dist/index.html").is_file(),
            "rig": self.home.join("rig/rig.json").is_file(),
            "free": free_bytes(&self.home),
        })
    }

    fn results(&self) -> Result<Value> {
        let drives: Vec<Value> = run::drives(&self.home)?
            .into_iter()
            .map(|(name, s)| json!({"name": name, "footage": s.footage, "done": s.done.keys().collect::<Vec<_>>(), "seconds": s.done.values().map(|d| d.seconds).sum::<f64>()}))
            .collect();
        Ok(json!({"drives": drives, "scenes": serve::scenes(&self.home)["scenes"]}))
    }

    fn inspect(&self, footage: &str) -> Result<Value> {
        let inv = ds_ingest::inventory(&ds_ingest::footage(footage.as_ref())?, None)?;
        let at = |n: i64| (n - inv.seq0) as f64 / inv.fps;
        let clips: Vec<_> = inv.clips.iter().map(|c| json!({"name": c.name, "from": at(c.seq[0]), "to": at(c.seq[1])})).collect();
        let v = json!({"footage": footage, "seconds": inv.duration_s, "moving": inv.moving, "clips": clips});
        lock(&self.seen).insert(footage.into(), inv);
        Ok(v)
    }

    /// One picture of a drive looked at before, as a JPEG. The page names a clip by number, never a file.
    fn picture(&self, query: &str) -> Result<Vec<u8>> {
        let field = |k: &str| query.split('&').find_map(|p| p.split_once('=').filter(|p| p.0 == k)).map(|p| p.1).with_context(|| format!("{k}?"));
        let at: f64 = field("at")?.parse()?;
        let path = {
            let seen = lock(&self.seen);
            let clip = seen.get(&serve::decode(field("for")?).context("which drive?")?).context("no such drive")?.clips.get(field("clip")?.parse::<usize>()?).context("no such clip")?;
            clip.paths.get(field("camera")?).context("no such camera")?.clone()
        };
        let made = quiet(&self.ffmpeg)
            .args(["-hide_banner", "-nostdin", "-loglevel", "error", "-ss", &format!("{:.3}", at.max(0.)), "-i"])
            .arg(path)
            .args(["-frames:v", "1", "-vf", "scale=960:-2", "-q:v", "4", "-f", "image2pipe", "-c:v", "mjpeg", "pipe:1"])
            .output()
            .context("start FFmpeg")?;
        ensure!(!made.stdout.is_empty(), "no picture: {}", String::from_utf8_lossy(&made.stderr));
        Ok(made.stdout)
    }

    /// Run a program in the background, one at a time.
    fn start(self: &Arc<Self>, kind: &'static str, mut c: Command) -> Result<()> {
        let mut jobs = lock(&self.jobs);
        ensure!(jobs.now.is_none() && !jobs.closing, "something is still running");
        c.current_dir(&self.home).stdout(Stdio::piped()).stderr(Stdio::piped());
        c.env("PYTHONUTF8", "1").env("PYTHONUNBUFFERED", "1");
        let mut child = c.spawn().with_context(|| format!("start {}", c.get_program().display()))?;
        jobs.now = Some(Job { pid: child.id(), stopped: false });
        drop(jobs);
        self.tell("start", json!(kind));
        let app = self.clone();
        std::thread::spawn(move || {
            // SAFETY: plain flags. Keeps the computer awake; ends with this thread.
            unsafe { SetThreadExecutionState(0x8000_0001) };
            let (out, err) = (child.stdout.take().unwrap(), child.stderr.take().unwrap());
            std::thread::scope(|s| {
                s.spawn(|| lines(err, |t, over| app.tell("line", json!({"text": t, "over": over}))));
                lines(out, |t, over| app.tell("line", json!({"text": t, "over": over})));
            });
            let ok = child.wait().is_ok_and(|s| s.success());
            let stopped = lock(&app.jobs).now.take().is_some_and(|j| j.stopped);
            app.tell("end", json!({"kind": kind, "ok": ok, "stopped": stopped}));
        });
        Ok(())
    }

    /// End the running program and everything it started.
    fn stop(&self) {
        let pid = lock(&self.jobs).now.as_mut().map(|job| {
            job.stopped = true;
            job.pid
        });
        // The process is not waited for before its output ends, so the number still means it.
        if let Some(pid) = pid {
            let _ = quiet("taskkill").args(["/T", "/F", "/PID", &pid.to_string()]).output();
        }
    }

    fn command(self: &Arc<Self>, v: &Value) -> Result<()> {
        match text(v, "do")? {
            "state" => self.tell("state", self.state()),
            "results" => self.tell("results", self.results()?),
            "pick" => drop(self.window.send_event(Ask::PickFolder)),
            "find" => {
                let dir = text(v, "dir")?;
                self.tell("found", json!({"dir": dir, "drives": ds_ingest::find(dir.as_ref())}));
            }
            "inspect" => {
                let footage = text(v, "footage")?;
                // The answer names the footage: another one may have been chosen meanwhile.
                let seen = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.inspect(footage)));
                let seen = seen.unwrap_or_else(|_| Err(anyhow!("the files cannot be read")));
                self.tell("inspected", seen.unwrap_or_else(|e| json!({"footage": footage, "error": format!("{e:#}")})));
            }
            "run" => {
                let mut c = quiet(std::env::current_exe()?);
                c.arg("--home").arg(&self.home).args(run_arguments(v)?);
                self.start("run", c)?;
            }
            "setup" => {
                let script = self.home.join("ai/setup.ps1").display().to_string().replace('\'', "''");
                let mut c = quiet("powershell");
                // As a command, so that messages in the language of Windows arrive as UTF-8.
                c.args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-Command"]);
                c.arg(format!("[Console]::OutputEncoding = [Text.Encoding]::UTF8; & '{script}'"));
                self.start("setup", c)?;
            }
            "check" => {
                let mut c = quiet(ds_ai::python(&self.home));
                c.arg(self.home.join("ai/check.py"));
                self.start("check", c)?;
            }
            "stop" => self.stop(),
            "browse" => {
                let scene = text(v, "scene")?;
                ensure!(scene.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_'), "no such scene");
                serve::browse(&format!("http://127.0.0.1:{}/?scene={scene}", self.port));
            }
            other => bail!("unknown command {other}"),
        }
        Ok(())
    }

    fn answer(&self, r: &Request<Vec<u8>>) -> Response<Vec<u8>> {
        let made = match r.uri().path() {
            "/" => Ok(("text/html; charset=utf-8", PAGE.into())),
            "/picture" => self.picture(r.uri().query().unwrap_or("")).map(|p| ("image/jpeg", p)),
            _ => Err(anyhow!("not found")),
        };
        let (code, kind, body) = match made {
            Ok((kind, body)) => (200, kind, body),
            Err(e) => (404, "text/plain; charset=utf-8", format!("{e:#}").into_bytes()),
        };
        let policy = format!("default-src 'none'; img-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; frame-src http://127.0.0.1:{}", self.port);
        let r = Response::builder().status(code).header("Content-Type", kind).header("Cache-Control", "no-store").header("Content-Security-Policy", policy);
        r.body(body).unwrap()
    }
}

/// Open the window; returns only with an error.
pub fn open(home: PathBuf) -> Result<()> {
    // SAFETY: the list has room for the count given.
    unsafe {
        // Started by a double click the console is ours alone, and only in the way.
        if GetConsoleProcessList([0; 2].as_mut_ptr(), 2) == 1 {
            FreeConsole();
        }
    }
    let server = serve::bind(0)?;
    let port = server.server_addr().to_ip().context("no address")?.port();
    let events = EventLoopBuilder::<Ask>::with_user_event().build();
    let ffmpeg = std::env::var_os("DASHSPLAT_FFMPEG").map_or("ffmpeg".into(), PathBuf::from);
    let app = Arc::new(App { home: home.clone(), port, ffmpeg, window: events.create_proxy(), jobs: Mutex::default(), seen: Mutex::default() });
    std::thread::spawn(move || serve::work(&home, &server));

    let window = WindowBuilder::new().with_title("dashsplat").with_inner_size(LogicalSize::new(1240., 820.)).with_min_inner_size(LogicalSize::new(900., 600.)).build(&events)?;
    let data = std::env::var_os("LOCALAPPDATA").map(|d| PathBuf::from(d).join("dashsplat"));
    let mut context = WebContext::new(data);
    let (pages, commands) = (app.clone(), app.clone());
    let view = WebViewBuilder::new_with_web_context(&mut context)
        .with_asynchronous_custom_protocol("app".into(), move |_, r, to: RequestAsyncResponder| {
            let app = pages.clone();
            std::thread::spawn(move || to.respond(app.answer(&r)));
        })
        .with_ipc_handler(move |r: Request<String>| {
            if !ours(r.uri()) {
                return;
            }
            let app = commands.clone();
            // Never here: this is the window's own thread.
            std::thread::spawn(move || {
                let done = serde_json::from_str(r.body()).map_err(Into::into).and_then(|v: Value| app.command(&v));
                if let Err(e) = done {
                    app.tell("error", json!(format!("{e:#}")));
                }
            });
        })
        .with_navigation_handler(|url| url.starts_with(&format!("http://{HOST}/")) || url.starts_with("app://localhost/"))
        .with_url("app://localhost/")
        .build(&window)
        .context("the window needs the Microsoft Edge WebView2 Runtime: https://go.microsoft.com/fwlink/p/?LinkId=2124703")?;

    events.run(move |event, _, flow| {
        let _ = &context; // lives as long as the view
        *flow = ControlFlow::Wait;
        match event {
            Event::UserEvent(Ask::Script(s)) => drop(view.evaluate_script(&s)),
            Event::UserEvent(Ask::PickFolder) => {
                if let Some(dir) = rfd::FileDialog::new().set_parent(&window).set_title("대시캠 영상 폴더").pick_folder() {
                    app.tell("picked", json!(dir));
                }
            }
            Event::WindowEvent { event: WindowEvent::CloseRequested, .. } => {
                let busy = lock(&app.jobs).now.as_ref().is_some_and(|j| !j.stopped);
                let ask = || {
                    let d = rfd::MessageDialog::new().set_parent(&window).set_title("dashsplat").set_buttons(rfd::MessageButtons::YesNo);
                    d.set_description("작업이 진행 중입니다. 중지하고 닫을까요?\n끝난 단계는 남아 있어 나중에 이어서 할 수 있습니다.").show() == rfd::MessageDialogResult::Yes
                };
                if !busy || ask() {
                    lock(&app.jobs).closing = true;
                    app.stop();
                    *flow = ControlFlow::Exit;
                }
            }
            _ => {}
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn choices_become_arguments_the_program_takes() {
        let v = json!({"footage": "D:\\-odd name", "name": "a", "quality": "preview", "window": [60, 120.5], "clip": [70, 90], "from": "masks", "recalibrate": true, "no_cuda": true, "ffmpeg": ""});
        let a = run_arguments(&v).unwrap();
        assert_eq!(a.join(" "), "run --name=a --quality=preview --from=masks --window 60 120.5 --clip 70 90 --recalibrate --no-cuda -- D:\\-odd name");
        assert!(crate::Cli::try_parse_from(["dashsplat".to_string()].into_iter().chain(a)).is_ok());
        let plain = run_arguments(&json!({"footage": "x", "clip": "none"})).unwrap();
        assert_eq!(plain, ["run", "--clip=none", "--", "x"]);
        assert!(run_arguments(&json!({"footage": "x", "window": [5, 5]})).is_err());
        assert!(run_arguments(&json!({"name": "x"})).is_err());
    }

    #[test]
    fn only_the_page_itself_may_command() {
        assert!(ours(&"http://app.localhost/".parse().unwrap()));
        for other in ["http://app.localhost:4908/", "https://app.localhost/", "http://127.0.0.1:4908/", "http://a@app.localhost/", "about:blank"] {
            assert!(!other.parse().is_ok_and(|u| ours(&u)), "{other}");
        }
    }

    #[test]
    fn output_is_cut_into_lines() {
        let mut got = vec![];
        lines(&b"one\r\n 10%\r 20%\r\n\nend"[..], |t, over| got.push((t, over)));
        let want = [("one", false), (" 10%", true), (" 20%", false), ("", false), ("end", false)];
        assert_eq!(got, want.map(|(t, o)| (t.to_string(), o)));
    }
}
