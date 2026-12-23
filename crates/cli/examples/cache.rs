//! cache <scene folder>: the tile cache without the runner.
#[path = "../src/cache.rs"]
mod cache;
fn main() -> anyhow::Result<()> {
    cache::build(std::env::args().nth(1).unwrap().as_ref())
}
