//! Finished scenes for the viewer: `scenes/<name>/<release>/…`, and `scenes/<name>/current` with
//! the name of the release to show. Switching that file replaces a scene in one step, also while
//! the viewer has the old one open.
use anyhow::{Context, Result};
use ds_core::util::{read_json, write_atomic, write_json};
use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
};

/// Copy a file or folder by hard links, or for real across drives.
pub fn link(src: &Path, dst: &Path) -> Result<()> {
    if src.is_dir() {
        fs::create_dir_all(dst)?;
        for e in fs::read_dir(src)? {
            let e = e?;
            link(&e.path(), &dst.join(e.file_name()))?;
        }
        return Ok(());
    }
    fs::hard_link(src, dst).or_else(|_| fs::copy(src, dst).map(drop)).with_context(|| format!("copy {}", src.display()))
}

/// Delete a folder made by an earlier run.
pub fn remove(dir: &Path) -> Result<()> {
    if dir.exists() {
        fs::remove_dir_all(dir).with_context(|| format!("remove {}", dir.display()))?;
    }
    Ok(())
}

pub fn current(home: &Path, name: &str) -> Option<PathBuf> {
    let dir = home.join("scenes").join(name);
    let release = fs::read_to_string(dir.join("current")).ok()?;
    Some(dir.join(release.trim()))
}

/// Show `scene` with the video parts in `videos` under `name`.
pub fn publish(home: &Path, name: &str, scene: &Path, videos: &[PathBuf]) -> Result<()> {
    let dir = home.join("scenes").join(name);
    fs::create_dir_all(&dir)?;
    let number = |p: &Path| p.file_name()?.to_str()?.strip_prefix('r')?.parse::<u64>().ok();
    let mut old: Vec<(u64, PathBuf)> = fs::read_dir(&dir)?.filter_map(|e| e.ok().and_then(|e| Some((number(&e.path())?, e.path())))).collect();
    old.sort();
    let release = format!("r{}", old.last().map_or(1, |o| o.0 + 1));
    let out = dir.join(&release);
    link(scene, &out)?;
    if !videos.is_empty() {
        fs::create_dir_all(out.join("generated"))?;
        let mut clips = vec![];
        for v in videos {
            let entry = read_json::<Value>(&v.join("clip.json"))?["entry"].take();
            let file = entry["file"].as_str().context("clip.json names no file")?;
            link(&v.join("bundle").join(file), &out.join(file))?;
            clips.push(entry);
        }
        write_json(&out.join("generated.json"), &json!({ "clips": clips }))?;
        let mut index: Value = read_json(&out.join("rsb/index.json"))?;
        index["generated"] = true.into();
        write_json(&out.join("rsb/index.json"), &index)?;
    }
    write_atomic(&dir.join("current"), release.as_bytes())?;
    // An open viewer may still read the release before this one. Whatever is locked goes next time.
    old.pop();
    old.iter().for_each(|o| drop(fs::remove_dir_all(&o.1)));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn replaces_a_release() -> Result<()> {
        let home = std::env::temp_dir().join(format!("dashsplat-publish-{}", std::process::id()));
        let scene = home.join("scene");
        fs::create_dir_all(scene.join("rsb"))?;
        fs::write(scene.join("rsb/index.json"), r#"{"generated":false}"#)?;
        let clip = home.join("clip");
        fs::create_dir_all(clip.join("bundle/generated"))?;
        fs::write(clip.join("clip.json"), r#"{"entry":{"file":"generated/a.mp4"}}"#)?;
        fs::write(clip.join("bundle/generated/a.mp4"), "video")?;
        publish(&home, "x", &scene, &[])?;
        publish(&home, "x", &scene, std::slice::from_ref(&clip))?;
        publish(&home, "x", &scene, &[clip])?;
        let now = current(&home, "x").unwrap();
        assert!(now.ends_with("r3") && now.join("generated/a.mp4").is_file());
        assert!(!home.join("scenes/x/r1").exists() && home.join("scenes/x/r2").exists());
        // The source keeps its own index although the release links to its files.
        assert_eq!(fs::read_to_string(scene.join("rsb/index.json"))?, r#"{"generated":false}"#);
        remove(&home)
    }
}
