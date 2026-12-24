# 이식 규칙 (Porting rules)

dashsplat-rs is a Rust port of the Python/C++/CUDA pipeline of https://github.com/R44VC0RP/dashsplat, for the
owner's own Tesla Model Y (HW4), one Windows PC with a 12 GB RTX 30/40 GPU. Python remains only for neural
network inference.

## Scope

* Port only what the default run executes: `pipeline/run/drive.py run <footage> --quality full --clip all`, and
  what it calls. Follow `drive.py` → `stages.py` / `full.py` / `clips.py`, with the environment variables set
  there turned into constants. Leave out experiments, demos, reports, contact sheets, selfchecks, other settings.
* Keep the numbers: thresholds, orders of operations, rounding and defaults come from the original.
* Replace what belongs to the author's car or drive (hard-coded times, scene names, Model 3 body measurements)
  with values derived from the data or from `ds_core::car` (Model Y).

Where this port leaves the original on purpose, for speed:

* Full-quality windows use the drive's keyframes (1.75 m apart, at most 0.3 s) with their masks, not their own at
  0.5 m. Most readers of the depth take a map every 1.65 to 4.5 m anyway.
* No keyframe is held back for measuring. The original dropped every eighth, and all depth computed with its help.
* Files between stages are not forced to the disk one by one (`write_part`).

## Data contract

Same relative paths, array names, types and JSON keys as the original where another stage or the viewer reads
them, so any stage can be swapped for the Python one and compared. `.pickle` files become JSON or npz. A
stage-private cache may be dropped when recomputing is cheap.

Coordinates: world ENU metres; ego x forward, y left, z up, origin on the ground under the rear axle; camera x
right, y down, z forward; pixel centres (0.5, 0.5) (COLMAP). See `ds_core::geom`.

## Stages

| Stage | Function (crate `ds-…`) | Original |
|---|---|---|
| calibration | `ds_calib::calibrate(ws, store)`: `store` is the car's rig between drives | calib/, run/calibration.py |
| poses | `ds_poses::run(ws)` | poses/{tracks,wide,causal,offline} |
| road | `ds_road::road(ws)` | stages.py `road`, road/{pairs,fit,poses,field} |
| keyframes | `ds_perceive::keyframes(ws, step)`, `window(ws)` | depth/keyframes.py, 1.75 m; windows take the drive's |
| masks | `ds_perceive::masks(ws, worker)` | masks/ |
| photo | `ds_road::photo(ws)` | photo/{sample,fit,live_v2} |
| ground | `ds_road::ground(ws)` | road/scene.py `live stitched`, GROUND_VERSION=2 |
| atlas | `ds_atlas::atlas(ws)` | stitch/v2data `schedule`, groundtex/{atlas,verify} |
| movers | `ds_movers::track(ws, worker)`, `ds_movers::bake(ws)` | stages.py `tracking`, `bake_movers` |
| window: production | `ds_perceive::{keyframes, masks, depth(ws, worker)}` | full.py `production` |
| window: removal | `ds_movers::track`, `ds_movers::removal(ws)` | movers/{landmarks,removal} |
| window: teacher | `ds_livemap::audit(ws)`, `sky(ws)`, `teacher(ws)` | full.py `teacher`, livemap/, ibr/ |
| window: optimize | `ds_stitch::fit(ws)`: result in `work/run/fit` | parity.py, stitch/ |
| window: attach | `ds_movers::bake(ws)` | full.py `attach` |
| merge | `ds_stitch::merge(base, windows, out)`: each window with the time it covers | growing.py `merge` |
| video | `ds_chase::render(ws, scene, a, b, previous, out, worker, tools)` | clips.py `render`, genfill/clip.py |

`crates/cli` runs the stages (`run.rs`), publishes scenes (`publish.rs`), writes the viewer's compact tiles
(`cache.rs`, from viewer/tools/build-tile-cache.ts) and serves both (`serve.rs`). A drive lives in `drives/<name>`:
`drive/` (whole drive), `w000/`… (windows), `state.json` (finished stages with the hash of their inputs).

In a window workspace the original's `full/work/run/chunk-0000/<x>` is `work/run/<x>`, and `full/<x>` is `<x>`.
`worker` is `&mut ds_ai::Worker`: Rust prepares inputs and post-processes, `ai/ops_*.py` only runs the network.

## Code

* Stage entry points: `pub fn <stage>(ws: &Space, …) -> Result<()>`, called by `crates/cli`. Every path goes through
  `ws.at("relative/path")`; never use the current directory or environment variables for data.
* Preview stages run once on the drive's workspace. Full-quality stages run once per window (at most 24 s) on a
  window workspace: its `inventory.json` has one entry in `windows`, it reads shared outputs of the drive through
  `Space`, and there is no `full/` or `chunk-0000/` level. The full-quality path is the original's *progressive* one
  (`progressive.py`, `growing.py`, `parity.py`, i.e. the stitch v5 recipe).
* Reuse `ds_core` (geom, cv, img, npz, ply, kd, drive, util). Add a kernel there only if two crates need it.
* `rayon` for parallel loops; results must not depend on the thread count.
* Windows native: no symlinks, no shell tools, no compiling at run time, no C libraries. `std::path` only.
* Errors: `anyhow` with the file or camera in the message. No panics on bad input data.
* Smallest code that does the whole job: standard library first, no traits/configs/abstractions with one user,
  no commented-out code. Comments say why, in simple English. Mark deliberate limits:
  `// shortcut: <limit>, <when to upgrade>`.
* No model identifiers, no personal data, no footage in the repository.

## Checking

* `ds-synth clips` renders a drive with exact ground truth; `ds-synth ai` writes the masks and depth the networks
  would produce, so CPU stages run here without a GPU.
* Run the original Python stage and the Rust stage on copies of the same workspace; compare the outputs
  numerically and state the differences. Where the original cannot run, compare with the ground truth.
* One small `cargo test` per non-trivial piece of logic. Larger comparisons go in `tests/golden/`.
