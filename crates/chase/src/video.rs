//! H.264 through ffmpeg: the picture with its provenance codes below it (port of `encode` in genfill/clip.py).
use crate::{scene, FPS, SIZE};
use anyhow::{bail, ensure, Context, Result};
use ds_core::img::*;
use std::{
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, Command, Stdio},
    sync::OnceLock,
};

pub struct Writer {
    ffmpeg: PathBuf,
    out: PathBuf,
    child: Child,
    /// None once the file is complete.
    input: Option<BufWriter<ChildStdin>>,
    frames: usize,
}

/// Whether this computer can encode our format on the GPU.
fn nvenc(ffmpeg: &Path) -> bool {
    static FOUND: OnceLock<bool> = OnceLock::new();
    *FOUND.get_or_init(|| {
        let mut c = Command::new(ffmpeg);
        c.args(["-v", "quiet", "-f", "lavfi", "-i", &format!("color=s={}x{}:r={FPS}", SIZE.0, 2 * SIZE.1), "-frames:v", "5"]);
        c.args(NVENC).args(["-f", "null", "-"]).stdin(Stdio::null()).status().is_ok_and(|s| s.success())
    })
}

const NVENC: [&str; 14] = ["-c:v", "h264_nvenc", "-preset", "p7", "-tune", "hq", "-rc", "vbr", "-cq", "19", "-b:v", "0", "-pix_fmt", "yuv420p"];
const X264: [&str; 8] = ["-c:v", "libx264", "-crf", "18", "-preset", "slow", "-pix_fmt", "yuv420p"];

impl Writer {
    pub fn new(ffmpeg: &Path, out: &Path) -> Result<Self> {
        let (w, h) = SIZE;
        let mut c = Command::new(ffmpeg);
        c.args(["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &format!("{w}x{}", 2 * h), "-r", &FPS.to_string(), "-i", "-"]);
        // Converted apart, so that no colour of the picture leaks into the codes.
        let half = |y: usize, name: &str| format!("crop={w}:{h}:0:{y},scale=out_color_matrix=bt709,format=yuv420p[{name}]");
        c.args(["-filter_complex", &format!("[0:v]split[a][b];[a]{};[b]{};[p][m]vstack[v]", half(0, "p"), half(h, "m")), "-map", "[v]"]);
        c.args(if nvenc(ffmpeg) { &NVENC[..] } else { &X264[..] });
        // Browsers take video of this size for BT.709 (the original left BT.601 without a tag).
        c.args(["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]);
        // A key frame every half second, for seeking.
        c.args(["-g", &(FPS as usize / 2).to_string(), "-movflags", "+faststart"]).arg(out);
        let mut child = c.stdin(Stdio::piped()).stdout(Stdio::null()).spawn().with_context(|| format!("start {}", ffmpeg.display()))?;
        let input = Some(BufWriter::with_capacity(1 << 20, child.stdin.take().unwrap()));
        Ok(Self { ffmpeg: ffmpeg.into(), out: out.into(), child, input, frames: 0 })
    }

    /// Add the centre of a canvas.
    pub fn push(&mut self, rgb: &Rgb, codes: &Gray) -> Result<()> {
        let (w, h) = SIZE;
        let cut = |m: &Img<u8>| m.crop((scene::W - w) / 2, (scene::H - h) / 2, w, h).data;
        let codes: Vec<u8> = cut(codes).into_iter().flat_map(|v| [v; 3]).collect();
        let input = self.input.as_mut().context("the video is closed")?;
        input.write_all(&cut(rgb)).and_then(|_| input.write_all(&codes)).context("ffmpeg stopped while encoding; its message is above")?;
        self.frames += 1;
        Ok(())
    }

    /// Close the file and decode it once to see that all of it is there.
    pub fn finish(mut self) -> Result<()> {
        // Dropping the input ends it.
        self.input.take().context("the video is closed")?.flush().context("ffmpeg stopped while encoding; its message is above")?;
        ensure!(self.child.wait()?.success(), "ffmpeg could not write {}", self.out.display());
        let r = Command::new(&self.ffmpeg).args(["-v", "error", "-xerror", "-i"]).arg(&self.out).args(["-map", "0:v", "-fps_mode", "passthrough", "-f", "framecrc", "-"]).stdin(Stdio::null()).output()?;
        let text = String::from_utf8_lossy(&r.stdout);
        let frames = text.lines().filter(|l| !l.starts_with('#')).count();
        let size = format!("#dimensions 0: {}x{}", SIZE.0, 2 * SIZE.1);
        if !r.status.success() || frames != self.frames || !text.lines().any(|l| l == size) {
            bail!("{}: {frames} of {} frames decode: {}", self.out.display(), self.frames, String::from_utf8_lossy(&r.stderr));
        }
        Ok(())
    }
}

impl Drop for Writer {
    /// A clip that failed must not leave ffmpeg behind: Windows deletes no file that is still open.
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_abandoned_clip_ends_ffmpeg() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("ds-chase-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        // Skipped where ffmpeg is not installed.
        if let Ok(mut w) = Writer::new(Path::new("ffmpeg"), &dir.join("a.mp4")) {
            w.push(&Img::new(scene::W, scene::H, 3), &Img::new(scene::W, scene::H, 1))?;
            drop(w);
        }
        Ok(std::fs::remove_dir_all(&dir)?)
    }
}
