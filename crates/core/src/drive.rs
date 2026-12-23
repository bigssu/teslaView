//! `data/drive`: per-camera frame tables and the telemetry timeline written by ingest.
use crate::{npz::Npz, util::*};
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, path::PathBuf};

/// Stage outputs of the whole drive that every full-quality window reads.
const SHARED: [&str; 9] = [
    "data",
    "calib",
    "poses",
    "photo",
    "work/poses",
    "work/road",
    "work/run/atlas",
    "maps/ground-work",
    "scene/road-",
];

/// Workspace of a stage. A full-quality window has its own root and reads the drive's shared
/// outputs from `base` (the original pipeline linked them in; Windows restricts symlinks).
#[derive(Clone, Debug)]
pub struct Space {
    pub root: PathBuf,
    pub base: Option<PathBuf>,
}

impl Space {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into(), base: None }
    }
    /// Location of a workspace-relative path ('/' separated), for reading or writing.
    pub fn at(&self, rel: impl AsRef<str>) -> PathBuf {
        let rel = rel.as_ref();
        match &self.base {
            Some(b) if SHARED.iter().any(|s| rel.starts_with(s)) => b.join(rel),
            _ => self.root.join(rel),
        }
    }
}

/// `inventory.json`, the part the reconstruction stages use.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Windows {
    /// Intervals in which the car moves.
    pub moving: Vec<[f64; 2]>,
    /// Overlapping processing windows. A full-quality workspace has exactly one.
    pub windows: Vec<[f64; 2]>,
    /// Hull of the processed time.
    pub window: [f64; 2],
}

impl Windows {
    pub fn load(ws: &Space) -> Result<Self> {
        read_json(&ws.at("inventory.json"))
    }
}

/// Telemetry carried by one exposure's SEI message. Protobuf omits zero-valued fields.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Sei {
    pub seq: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gear: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speed: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub accel_pedal: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub steer: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blink_l: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blink_r: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub brake: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ap: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lat: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lon: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub heading: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ax: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ay: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub az: Option<f64>,
}

/// One row of `cams/<cam>.json`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Frame {
    /// Running index of the exposure in the raw footage; names the JPEG.
    pub n: usize,
    /// Index within its clip.
    pub idx: usize,
    pub pts: f64,
    pub clip: String,
    #[serde(flatten)]
    pub sei: Sei,
    /// Seconds on the master (front) clock.
    pub t: f64,
    pub ego_x: f64,
    pub ego_y: f64,
    pub ego_yaw: f64,
    pub ego_speed: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Meta {
    pub fps: f64,
    pub seq0: i64,
    pub origin_lat: f64,
    pub origin_lon: f64,
    pub seq_offsets: BTreeMap<String, f64>,
    pub sizes: BTreeMap<String, [usize; 2]>,
    pub cams: Vec<String>,
    pub clips: Vec<String>,
    pub duration_s: f64,
    pub distance_m: f64,
    pub absolute_window: [f64; 2],
}

/// Dead-reckoned ego motion on the front clock (planar, ENU metres).
#[derive(Clone, Debug)]
pub struct Timeline {
    pub t: Vec<f64>,
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub yaw: Vec<f64>,
    pub speed: Vec<f64>,
    /// Distance travelled since the first sample.
    pub odo: Vec<f64>,
}

impl Timeline {
    pub fn load(ws: &Space) -> Result<Self> {
        let z = Npz::open(&ws.at("data/drive/timeline.npz"))?;
        let (x, y) = (z.f64("x")?, z.f64("y")?);
        let mut odo = vec![0.];
        for i in 1..x.len() {
            odo.push(odo[i - 1] + (x[i] - x[i - 1]).hypot(y[i] - y[i - 1]));
        }
        Ok(Self { t: z.f64("t")?, x, y, yaw: z.f64("yaw")?, speed: z.f64("speed")?, odo })
    }
    pub fn odo_at(&self, t: f64) -> f64 {
        interp(t, &self.t, &self.odo)
    }
    pub fn speed_at(&self, t: f64) -> f64 {
        interp(t, &self.t, &self.speed)
    }
}

/// Frame table of one camera, ordered by time and frame number.
#[derive(Clone, Debug)]
pub struct Frames(pub Vec<Frame>);

impl Frames {
    pub fn load(ws: &Space, cam: &str) -> Result<Self> {
        let v: Vec<Frame> = read_json(&ws.at(format!("data/drive/cams/{cam}.json")))?;
        ensure!(!v.is_empty(), "camera {cam} has no frames");
        Ok(Self(v))
    }
    pub fn by_n(&self, n: usize) -> Result<&Frame> {
        self.0.binary_search_by_key(&n, |f| f.n).map(|i| &self.0[i]).ok().with_context(|| format!("no frame {n}"))
    }
    /// Frame closest in time to t.
    pub fn nearest(&self, t: f64) -> &Frame {
        let i = self.0.partition_point(|f| f.t < t);
        let j = i.saturating_sub(1);
        if i >= self.0.len() || (t - self.0[j].t).abs() <= (self.0[i].t - t).abs() {
            &self.0[j]
        } else {
            &self.0[i]
        }
    }
}

pub fn frame_path(ws: &Space, cam: &str, n: usize) -> PathBuf {
    ws.at(format!("data/drive/frames/{cam}/{n:06}.jpg"))
}

/// One entry of `depth/keyframes.json`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Keyframe {
    pub n: usize,
    pub t: f64,
    /// Front-camera time that selected this entry.
    pub t_key: f64,
    pub odo: f64,
    pub speed: f64,
    /// "distance" or "time" (added while slow or stopped; static maps skip these).
    pub kind: String,
}

/// `depth/keyframes.json`, by camera.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Keyframes {
    pub frames: BTreeMap<String, Vec<Keyframe>>,
}

impl Keyframes {
    pub fn load(ws: &Space) -> Result<Self> {
        read_json(&ws.at("depth/keyframes.json"))
    }
}

/// Instance record of `masks/dyn/<cam>/<n>.json`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Instance {
    pub id: u16,
    pub label: u8,
    pub class: String,
    pub score: f64,
    pub area: usize,
    /// x0, y0, x1, y1 (exclusive) on the mask grid.
    pub bbox: [usize; 4],
    pub moving: Option<bool>,
    pub speed_mps: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub object_id: Option<u32>,
}
