//! Client for `ai/worker.py`, the only Python in the pipeline: neural network inference.
//!
//! Both directions carry one JSON line followed by the raw bytes of the arrays it lists.
use anyhow::{bail, ensure, Context, Result};
use ds_core::npz::Array;
use serde_json::{json, Value};
use std::{
    io::{BufRead, BufReader, BufWriter, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
    time::{Duration, Instant},
};

pub struct Request {
    pub op: &'static str,
    pub args: Value,
    pub arrays: Vec<Array>,
}

pub struct Response {
    pub result: Value,
    pub arrays: Vec<Array>,
}

pub struct Worker {
    child: Child,
    input: Option<BufWriter<ChildStdin>>,
    output: BufReader<ChildStdout>,
}

/// The installation's Python: `DASHSPLAT_PYTHON`, else `<install>/.venv`.
pub fn python(install: &Path) -> PathBuf {
    std::env::var_os("DASHSPLAT_PYTHON").map(PathBuf::from).unwrap_or_else(|| {
        install.join(if cfg!(windows) { ".venv/Scripts/python.exe" } else { ".venv/bin/python" })
    })
}

fn send(w: &mut impl Write, r: &Request) -> Result<()> {
    let heads: Vec<_> = r.arrays.iter().map(|a| json!([a.dtype, a.shape])).collect();
    writeln!(w, "{}", json!({"op": r.op, "args": r.args, "arrays": heads}))?;
    r.arrays.iter().try_for_each(|a| w.write_all(&a.bytes))?;
    Ok(w.flush()?)
}

fn receive(r: &mut impl BufRead) -> Result<Response> {
    let mut line = String::new();
    ensure!(r.read_line(&mut line)? > 0, "the AI worker stopped; its message is above");
    let v: Value = serde_json::from_str(&line).context("AI worker reply")?;
    if let Some(e) = v["error"].as_str() {
        bail!("AI worker: {e}");
    }
    let mut arrays = vec![];
    for h in v["arrays"].as_array().context("AI worker reply lacks arrays")? {
        let dtype = h[0].as_str().context("array type")?.to_string();
        let shape: Vec<usize> = serde_json::from_value(h[1].clone())?;
        let item: usize = dtype[1..].parse()?;
        let mut bytes = vec![0; shape.iter().product::<usize>() * item];
        r.read_exact(&mut bytes)?;
        arrays.push(Array { shape, dtype, bytes });
    }
    Ok(Response { result: v["result"].clone(), arrays })
}

impl Worker {
    pub fn start(install: &Path) -> Result<Self> {
        let py = python(install);
        let mut child = Command::new(&py)
            .arg("-u")
            .arg(install.join("ai/worker.py"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .with_context(|| format!("start {} (run the setup script first)", py.display()))?;
        Ok(Self { input: Some(BufWriter::new(child.stdin.take().unwrap())), output: BufReader::new(child.stdout.take().unwrap()), child })
    }

    pub fn call(&mut self, r: Request) -> Result<Response> {
        send(self.input.as_mut().unwrap(), &r)?;
        receive(&mut self.output)
    }

    /// Run many requests, preparing the next one while the GPU works on the current one.
    /// `done` receives (index, response) in order.
    pub fn stream(&mut self, requests: impl Iterator<Item = Result<Request>> + Send, mut done: impl FnMut(usize, Response) -> Result<()>) -> Result<()> {
        let (tx, rx) = std::sync::mpsc::channel();
        let (begun, mut first, mut waited, mut used) = (Instant::now(), Duration::ZERO, Duration::ZERO, Duration::ZERO);
        let (input, output) = (self.input.as_mut().unwrap(), &mut self.output);
        std::thread::scope(|s| {
            let writer = s.spawn(move || -> Result<Duration> {
                let (mut requests, mut prepared) = (requests, Duration::ZERO);
                loop {
                    let t = Instant::now();
                    let Some(r) = requests.next() else { break };
                    prepared += t.elapsed();
                    let r = r?;
                    // Announce first: the reader must drain replies while a large request is written.
                    if tx.send(()).is_err() {
                        break;
                    }
                    send(input, &r)?;
                }
                Ok(prepared)
            });
            let mut i = 0;
            let mut result = Ok(());
            while rx.recv().is_ok() {
                let t = Instant::now();
                let r = receive(output);
                *(if i == 0 { &mut first } else { &mut waited }) += t.elapsed();
                let t = Instant::now();
                result = r.and_then(|r| done(i, r));
                used += t.elapsed();
                if result.is_err() {
                    break;
                }
                i += 1;
            }
            drop(rx);
            if result.is_err() {
                // The writer may be blocked on a full pipe.
                let _ = self.child.kill();
            }
            let prepared = writer.join().unwrap();
            result?;
            // Preparing runs beside the rest. Where the network is the slowest part, the wait for it is nearly all.
            println!(
                "network: {i} requests in {:.1} s: first answer {:.1} s, waiting for others {:.1} s, using answers {:.1} s; beside it, preparing {:.1} s",
                begun.elapsed().as_secs_f64(), first.as_secs_f64(), waited.as_secs_f64(), used.as_secs_f64(), prepared?.as_secs_f64()
            );
            Ok(())
        })
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        drop(self.input.take()); // end of input: the worker exits
        let _ = self.child.wait();
    }
}
