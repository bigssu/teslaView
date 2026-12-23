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

## Data contract

Same relative paths, array names, types and JSON keys as the original where another stage or the viewer reads
them, so any stage can be swapped for the Python one and compared. `.pickle` files become JSON or npz. A
stage-private cache may be dropped when recomputing is cheap.

Coordinates: world ENU metres; ego x forward, y left, z up, origin on the ground under the rear axle; camera x
right, y down, z forward; pixel centres (0.5, 0.5) (COLMAP). See `ds_core::geom`.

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
