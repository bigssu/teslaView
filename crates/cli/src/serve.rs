//! The viewer and the finished scenes on http://127.0.0.1.
use crate::publish;
use anyhow::{anyhow, Result};
use ds_core::util::read_json;
use serde_json::{json, Value};
use std::{
    fs::File,
    io::{Cursor, Read, Seek, SeekFrom},
    path::{Component, Path, PathBuf},
};
use tiny_http::{Header, Request, Response, ResponseBox, Server};

pub fn scenes(home: &Path) -> Value {
    let names = std::fs::read_dir(home.join("scenes")).into_iter().flatten().filter_map(|e| e.ok()?.file_name().into_string().ok());
    let one = |name: String| {
        let map: Value = read_json(&publish::current(home, &name)?.join("map.json")).ok()?;
        let tiles = map["tiles"].as_array()?;
        let splats: u64 = tiles.iter().filter_map(|t| t["count"].as_u64()).sum();
        Some(json!({"name": name, "url": format!("/scenes/{name}/"), "hasMap": !tiles.is_empty(), "tiles": tiles.len(), "splats": splats}))
    };
    let mut v: Vec<Value> = names.filter_map(one).collect();
    v.sort_by_key(|s| s["name"].to_string());
    json!({ "scenes": v })
}

pub fn decode(url: &str) -> Option<String> {
    let mut out = vec![];
    let mut b = url.split(['?', '#']).next()?.bytes();
    while let Some(c) = b.next() {
        out.push(match c {
            b'%' => u8::from_str_radix(std::str::from_utf8(&[b.next()?, b.next()?]).ok()?, 16).ok()?,
            c => c,
        });
    }
    String::from_utf8(out).ok()
}

/// File behind a path of the web address.
fn locate(home: &Path, url: &str) -> Option<PathBuf> {
    let rel = PathBuf::from(url.trim_start_matches('/'));
    // Nothing outside the two folders: no "..", no drive letters.
    if url.contains(['\\', ':']) || !rel.components().all(|c| matches!(c, Component::Normal(_))) {
        return None;
    }
    let file = if let Ok(rest) = rel.strip_prefix("scenes") {
        let mut parts = rest.components();
        let name = parts.next()?.as_os_str().to_str()?;
        publish::current(home, name)?.join(parts.as_path())
    } else if url == "/" {
        home.join("viewer/dist/index.html")
    } else {
        home.join("viewer/dist").join(rel)
    };
    file.is_file().then_some(file)
}

fn kind(p: &Path) -> &'static str {
    match p.extension().and_then(|e| e.to_str()).unwrap_or("") {
        "html" => "text/html; charset=utf-8",
        "js" => "text/javascript",
        "css" => "text/css",
        "json" => "application/json",
        "wasm" => "application/wasm",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "jpg" => "image/jpeg",
        "webp" => "image/webp",
        "woff2" => "font/woff2",
        "mp4" => "video/mp4",
        _ => "application/octet-stream",
    }
}

/// First and last byte of a `Range` header.
fn range(value: &str, size: u64) -> Option<(u64, u64)> {
    let (a, b) = value.strip_prefix("bytes=")?.split_once('-')?;
    let (a, b) = match (a.parse().ok(), b.parse().ok()) {
        (Some(a), b) => (a, b.unwrap_or(u64::MAX).min(size.checked_sub(1)?)),
        (None, Some(n)) => (size.saturating_sub(n), size.checked_sub(1)?),
        _ => return None,
    };
    (a <= b).then_some((a, b))
}

fn answer(home: &Path, r: &Request) -> Result<ResponseBox> {
    let header = |k: &str, v: &str| Header::from_bytes(k, v).unwrap();
    let field = |k: &'static str| r.headers().iter().find(|h| h.field.equiv(k)).map(|h| h.value.as_str());
    let refuse = |code: u16| Ok(Response::empty(code).boxed());
    // The scenes show where the car has been. Do not answer pages that point their own name here.
    let host = field("Host").unwrap_or("");
    let host = host.rsplit_once(':').map_or(host, |h| h.0);
    if !["127.0.0.1", "localhost"].contains(&host) {
        return refuse(403);
    }
    let Some(url) = decode(r.url()) else { return refuse(400) };
    if url.trim_end_matches('/') == "/scenes" || url == "/scenes/index.json" {
        let data = scenes(home).to_string();
        return Ok(Response::from_string(data).with_header(header("Content-Type", "application/json")).with_header(header("Cache-Control", "no-cache")).boxed());
    }
    let Some(path) = locate(home, &url) else { return refuse(404) };
    let mut file = File::open(&path)?;
    let meta = file.metadata()?;
    // Changes with every release, although most of its files stay the same.
    let time = meta.modified()?.duration_since(std::time::UNIX_EPOCH)?.as_nanos();
    let tag = format!("\"{time:x}-{:x}\"", meta.len());
    let headers = vec![header("Content-Type", kind(&path)), header("Cache-Control", "no-cache"), header("Accept-Ranges", "bytes"), header("ETag", &tag)];
    if field("If-None-Match") == Some(tag.as_str()) {
        return Ok(Response::new(304.into(), headers, Cursor::new(vec![]), Some(0), None).boxed());
    }
    if let Some((a, b)) = field("Range").and_then(|v| range(v, meta.len())) {
        file.seek(SeekFrom::Start(a))?;
        let n = b - a + 1;
        let part = Response::new(206.into(), headers, file.take(n), Some(n as usize), None);
        return Ok(part.with_header(header("Content-Range", &format!("bytes {a}-{b}/{}", meta.len()))).boxed());
    }
    Ok(Response::new(200.into(), headers, file, Some(meta.len() as usize), None).with_chunked_threshold(usize::MAX).boxed())
}

/// A server on this computer only; port 0 takes a free one.
pub fn bind(port: u16) -> Result<Server> {
    Server::http(("127.0.0.1", port)).map_err(|e| anyhow!("port {port}: {e}"))
}

/// Answer requests until the program ends.
pub fn work(home: &Path, server: &Server) {
    std::thread::scope(|s| {
        for _ in 0..8 {
            s.spawn(|| {
                for r in server.incoming_requests() {
                    let a = answer(home, &r).unwrap_or_else(|e| {
                        eprintln!("{}: {e:#}", r.url());
                        Response::empty(500).boxed()
                    });
                    // The browser may have gone away.
                    let _ = r.respond(a);
                }
            });
        }
    });
}

/// Show an address in the default browser.
pub fn browse(url: &str) {
    let _ = match std::env::consts::OS {
        "windows" => std::process::Command::new("rundll32").args(["url.dll,FileProtocolHandler", url]).spawn(),
        "macos" => std::process::Command::new("open").arg(url).spawn(),
        _ => std::process::Command::new("xdg-open").arg(url).spawn(),
    };
}

pub fn serve(home: &Path, port: u16, open: bool) -> Result<()> {
    let server = bind(port)?;
    let url = format!("http://127.0.0.1:{port}/");
    println!("{url}  (Ctrl+C ends it)");
    if open {
        browse(&url);
    }
    work(home, &server);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn paths_and_ranges() {
        for bad in ["/../rig/rig.json", "/scenes/../../rig/rig.json", "/scenes/x/../../../a", "/c:/windows/win.ini", "/a\\..\\b"] {
            assert_eq!(locate(Path::new("/nowhere"), bad), None, "{bad}");
        }
        assert_eq!(decode("/a%20b?x=1").as_deref(), Some("/a b"));
        assert_eq!(range("bytes=2-", 10), Some((2, 9)));
        assert_eq!(range("bytes=-3", 10), Some((7, 9)));
        assert_eq!(range("bytes=0-99", 10), Some((0, 9)));
        assert_eq!(range("bytes=12-", 10), None);
    }
}
