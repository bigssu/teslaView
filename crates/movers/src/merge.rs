//! `objects.json`, and joining the objects of several workspaces into one scene.
use crate::{fit::Motion, *};
use anyhow::{bail, Context};
use ds_core::ply::{self, Splat, C0};
use std::{fs, path::Path as FsPath};

/// Pose of the ground contact under the body centre, sampled at 36 Hz.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Track {
    pub t: Vec<f64>,
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub z: Vec<f64>,
    pub yaw: Vec<f64>,
    /// 1 where the pose is predicted, not observed.
    pub state: Vec<u8>,
}

impl Track {
    pub(crate) fn push(&mut self, t: f64, p: V3, yaw: f64, state: u8) {
        self.t.push(t);
        self.x.push(p.x);
        self.y.push(p.y);
        self.z.push(p.z);
        self.yaw.push(yaw);
        self.state.push(state);
    }
    /// Position and heading, held beyond the ends.
    pub fn pose(&self, t: f64) -> (V3, f64) {
        let i = self.t.partition_point(|v| *v <= t).clamp(1, self.t.len().max(2) - 1);
        let (a, b) = (i - 1, i.min(self.t.len() - 1));
        let k = ((t - self.t[a]) / (self.t[b] - self.t[a]).max(1e-12)).clamp(0., 1.);
        let mix = |v: &[f64]| v[a] + (v[b] - v[a]) * k;
        (V3::new(mix(&self.x), mix(&self.y), mix(&self.z)), self.yaw[a] + wrap(self.yaw[b] - self.yaw[a]) * k)
    }
    pub(crate) fn motion(&self, t: f64, dt: f64) -> Motion {
        let (a, b) = (self.pose(t - dt).0, self.pose(t).0);
        Motion { p: b.xy(), v: (b - a).xy() / dt }
    }
    fn select(&self, lo: f64, hi: f64) -> Self {
        let (a, b) = (self.t.partition_point(|t| *t < lo), self.t.partition_point(|t| *t < hi));
        let b = b.max(a);
        let f = |v: &[f64]| v[a..b].to_vec();
        Self { t: f(&self.t), x: f(&self.x), y: f(&self.y), z: f(&self.z), yaw: f(&self.yaw), state: self.state[a..b].to_vec() }
    }
    fn valid(&self) -> bool {
        let n = self.t.len();
        n > 0 && [self.x.len(), self.y.len(), self.z.len(), self.yaw.len(), self.state.len()] == [n; 5]
    }
}

/// Soft shadow the viewer draws on the road.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Shadow {
    pub shape: String,
    pub offset_xyz: [f64; 3],
    pub sigma_xy_m: [f64; 2],
    pub peak_opacity: f64,
}

/// One entry of `objects.json`. Files are relative to it.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Object {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub class: Class,
    /// Length, width, height.
    pub size: [f64; 3],
    pub t_first: f64,
    pub t_last: f64,
    pub file: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub predicted_file: Option<String>,
    pub track: Track,
    pub contact_shadow: Shadow,
    #[serde(default)]
    pub paint_samples: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub paint_rgb: Option<[f64; 3]>,
}

#[derive(Serialize, Deserialize)]
pub struct Objects {
    pub objects: Vec<Object>,
}

/// Objects of `src/objects.json` seen in [lo, hi), renamed `<tag>-<id>` and named by their paint.
/// Their models are linked (or copied) into `dst/objects`.
pub fn models(src: &FsPath, lo: f64, hi: f64, tag: &str, dst: &FsPath) -> Result<Vec<Object>> {
    fs::create_dir_all(dst.join("objects"))?;
    let mut bag = vec![];
    for mut o in read_json::<Objects>(&src.join("objects.json"))?.objects {
        if !o.track.valid() {
            bail!("object {}: broken track", o.id);
        }
        o.track = o.track.select(lo, hi);
        if o.track.t.len() < 2 {
            continue;
        }
        let [l, w, h] = o.size;
        let small = matches!(o.class, Class::Person | Class::Bicycle | Class::Motorcycle);
        if !(l > if small { 0.2 } else { 0.8 } && l < 25. && w > 0.35 && w < 4. && h > 0.4 && h < 5.) {
            bail!("object {}: invalid physical box {:?}", o.id, o.size);
        }
        let pts = ply::read(&src.join(&o.file))?;
        let floor = pts.iter().map(|p| p[2]).fold(f32::INFINITY, f32::min);
        let side: Vec<&Splat> = pts
            .iter()
            .filter(|p| {
                let z = (p[2] - floor) as f64;
                z >= 0.35 * h && z <= 0.62 * h && p[1].abs() as f64 >= 0.3 * w && p[9] as f64 >= (0.4f64 / 0.6).ln()
            })
            .collect();
        o.paint_samples = side.len();
        if side.len() >= 50 && !matches!(o.class, Class::Person | Class::Bicycle) {
            let rgb = median_of(side.iter().map(|p| [p[6] as f64, p[7] as f64, p[8] as f64])).map(|v| (0.5 + C0 * v).clamp(0., 1.));
            o.paint_rgb = Some(rgb);
            if let Some(c) = paint(rgb) {
                o.name = Some(format!("{c} {}", serde_json::to_value(o.class)?.as_str().unwrap_or_default()));
            }
        }
        o.id = format!("{tag}-{}", o.id);
        (o.t_first, o.t_last) = (o.track.t[0], o.track.t[o.track.t.len() - 1]);
        for f in std::iter::once(&mut o.file).chain(o.predicted_file.as_mut()) {
            let (from, name) = (src.join(&*f), format!("objects/{tag}-{}", f.rsplit('/').next().unwrap()));
            let to = dst.join(&name);
            if !to.exists() && fs::hard_link(&from, &to).is_err() {
                fs::copy(&from, &to).with_context(|| format!("copy {}", from.display()))?;
            }
            *f = name;
        }
        bag.push(o);
    }
    Ok(bag)
}

/// Colour name, only when unambiguous; the viewer grades the measured colour itself.
fn paint(rgb: [f64; 3]) -> Option<&'static str> {
    let mut i = [0, 1, 2];
    i.sort_by(|a, b| rgb[*b].total_cmp(&rgb[*a]));
    if rgb[i[0]] - rgb[i[2]] < 0.12 {
        let lum = rgb.iter().sum::<f64>() / 3.;
        return Some(if lum > 0.76 { "white" } else if lum < 0.19 { "black" } else if lum > 0.53 { "silver" } else { "grey" });
    }
    (rgb[i[0]] - rgb[i[1]] > 0.16).then(|| ["red", "green", "blue"][i[0]])
}

/// For every splat whether it stays in the static scene: false inside a moving object at the time it
/// was photographed (field 19). The road below 0.15 m stays.
pub fn box_clear(data: &[Splat], objects: &[Object]) -> Vec<bool> {
    let mut alive = vec![true; data.len()];
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for p in data {
        for k in 0..3 {
            (lo[k], hi[k]) = (lo[k].min(p[k] as f64), hi[k].max(p[k] as f64));
        }
    }
    for o in objects.iter().filter(|o| o.track.valid()) {
        let (tr, [l, w, h]) = (&o.track, o.size);
        let pad = [l.max(w), l.max(w), h];
        let far = [&tr.x, &tr.y, &tr.z].iter().enumerate().any(|(k, v)| {
            let (a, b) = v.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), x| (a.min(*x), b.max(*x)));
            b + pad[k] < lo[k] || a - pad[k] > hi[k]
        });
        if far {
            continue;
        }
        let (first, last) = (tr.t[0], tr.t[tr.t.len() - 1]);
        alive.par_iter_mut().zip(data).with_min_len(4096).for_each(|(alive, s)| {
            let t = s[19] as f64;
            if *alive && t >= first && t <= last {
                let (p, yaw) = tr.pose(t);
                let d = V3::new(s[0] as f64, s[1] as f64, s[2] as f64) - p;
                let (c, s) = (yaw.cos(), yaw.sin());
                *alive = !((c * d.x + s * d.y).abs() < l / 2. && (c * d.y - s * d.x).abs() < w / 2. && d.z > 0.15 && d.z < h);
            }
        });
    }
    alive
}

#[cfg(test)]
mod tests {
    use super::*;

    fn object() -> Object {
        let mut track = Track::default();
        for i in 0..=10 {
            // Turns through +-pi while driving at 10 m/s.
            track.push(i as f64 * 0.1, V3::new(i as f64, 0., 0.), wrap(3. + 0.03 * i as f64), 0);
        }
        let contact_shadow = Shadow { shape: String::new(), offset_xyz: [0.; 3], sigma_xy_m: [1.; 2], peak_opacity: 0.3 };
        Object { id: "7".into(), name: None, class: Class::Car, size: [4.6, 1.9, 1.6], t_first: 0., t_last: 1., file: "objects/7.ply".into(), predicted_file: None, track, contact_shadow, paint_samples: 0, paint_rgb: None }
    }

    fn splat(p: [f32; 3], t: f32, rgb: f64) -> Splat {
        let mut s = [0.; 24];
        s[..3].copy_from_slice(&p);
        s[6..9].fill(((rgb - 0.5) / C0) as f32);
        (s[9], s[19]) = (2., t);
        s
    }

    #[test]
    fn clears_only_the_box_at_the_capture_time() {
        let v = [splat([5., 0.5, 1.], 0.5, 0.), splat([5., 0.5, 1.], 0., 0.), splat([5., 0.5, 0.1], 0.5, 0.), splat([5., 1.2, 1.], 0.5, 0.), splat([5., 0., 1.], 2., 0.)];
        assert_eq!(box_clear(&v, &[object()]), [false, true, true, true, true]);
        assert!(box_clear(&[], &[object()]).is_empty());
    }

    #[test]
    fn objects_are_cut_renamed_and_named() {
        let root = std::env::temp_dir().join(format!("ds-movers-{}", std::process::id()));
        let (src, dst) = (root.join("a"), root.join("b"));
        fs::create_dir_all(src.join("objects")).unwrap();
        let mut pts: Vec<Splat> = (0..60).map(|i| splat([0.01 * i as f32, 0.9, 0.8], 0., 0.9)).collect();
        pts.push(splat([0.; 3], 0., 0.1));
        ply::write(&src.join("objects/7.ply"), &pts).unwrap();
        write_json(&src.join("objects.json"), &Objects { objects: vec![object()] }).unwrap();
        let v = models(&src, 0.25, 0.65, "w1", &dst).unwrap();
        let o = &v[0];
        assert_eq!((o.id.as_str(), o.name.as_deref(), o.paint_samples, o.track.t.len(), o.file.as_str()), ("w1-7", Some("white car"), 60, 4, "objects/w1-7.ply"));
        assert!(dst.join(&o.file).exists() && (o.t_first - 0.3).abs() < 1e-9);
        assert!(models(&src, 1.0, 9., "p", &dst).unwrap().is_empty());
        fs::remove_dir_all(root).unwrap();
        assert_eq!((paint([0.8, 0.3, 0.2]), paint([0.6, 0.5, 0.4])), (Some("red"), None));
    }
}
