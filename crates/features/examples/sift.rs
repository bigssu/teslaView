//! sift <picture> <mask.png> <max> <out.npz>: features of one picture, to compare with OpenCV.
use ds_core::{img, npz::Npz};
fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (m, mask) = (img::read_gray(a[0].as_ref())?, img::read_gray(a[1].as_ref())?);
    let t = std::time::Instant::now();
    let f = ds_features::extract(&m, &mask, a[2].parse()?, [1., 1.]);
    println!("{} features in {:.0} ms", f.p.len(), t.elapsed().as_secs_f64() * 1e3);
    Npz::default().with("p", &[f.p.len(), 2], f.p.as_flattened()).with("d", &[f.d.len(), 128], f.d.as_flattened()).save(a[3].as_ref())
}
