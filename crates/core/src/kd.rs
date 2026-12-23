//! Static k-d tree with Euclidean queries (stands in for scipy.spatial.cKDTree).
use std::{cmp::Ordering, collections::BinaryHeap};

pub struct KdTree<const D: usize> {
    pts: Vec<[f64; D]>,
    /// Point ids in tree order: the median of each range is its node.
    idx: Vec<u32>,
}

#[derive(PartialEq)]
struct Far(f64, u32);
impl Eq for Far {}
impl PartialOrd for Far {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Far {
    fn cmp(&self, o: &Self) -> Ordering {
        self.0.total_cmp(&o.0).then(self.1.cmp(&o.1))
    }
}

impl<const D: usize> KdTree<D> {
    pub fn new(pts: Vec<[f64; D]>) -> Self {
        fn build<const D: usize>(pts: &[[f64; D]], idx: &mut [u32], axis: usize) {
            if idx.len() < 2 {
                return;
            }
            let m = idx.len() / 2;
            idx.select_nth_unstable_by(m, |&a, &b| pts[a as usize][axis].total_cmp(&pts[b as usize][axis]));
            let (l, r) = idx.split_at_mut(m);
            let next = (axis + 1) % D;
            if l.len() > 4096 {
                rayon::join(|| build(pts, l, next), || build(pts, &mut r[1..], next));
            } else {
                build(pts, l, next);
                build(pts, &mut r[1..], next);
            }
        }
        let mut idx: Vec<u32> = (0..pts.len() as u32).collect();
        build(&pts, &mut idx, 0);
        Self { pts, idx }
    }
    pub fn len(&self) -> usize {
        self.pts.len()
    }
    pub fn is_empty(&self) -> bool {
        self.pts.is_empty()
    }

    fn visit(&self, q: &[f64; D], lo: usize, hi: usize, axis: usize, bound: &mut f64, f: &mut impl FnMut(f64, u32) -> f64) {
        if lo >= hi {
            return;
        }
        let m = (lo + hi) / 2;
        let id = self.idx[m];
        let p = &self.pts[id as usize];
        let d2: f64 = (0..D).map(|k| (p[k] - q[k]).powi(2)).sum();
        if d2 <= *bound {
            *bound = f(d2, id);
        }
        let d = q[axis] - p[axis];
        let next = (axis + 1) % D;
        let (near, far) = if d < 0. { ((lo, m), (m + 1, hi)) } else { ((m + 1, hi), (lo, m)) };
        self.visit(q, near.0, near.1, next, bound, f);
        if d * d <= *bound {
            self.visit(q, far.0, far.1, next, bound, f);
        }
    }

    /// Nearest point as (distance, index); (inf, len) for an empty tree, as SciPy returns.
    pub fn nearest(&self, q: &[f64; D]) -> (f64, usize) {
        let (mut best, mut bound) = ((f64::INFINITY, self.len() as u32), f64::INFINITY);
        self.visit(q, 0, self.len(), 0, &mut bound, &mut |d, i| {
            if d < best.0 || (d == best.0 && i < best.1) {
                best = (d, i)
            }
            best.0
        });
        (best.0.sqrt(), best.1 as usize)
    }

    /// Up to k points within `max` metres, nearest first.
    pub fn knn(&self, q: &[f64; D], k: usize, max: f64) -> Vec<(f64, usize)> {
        let mut heap = BinaryHeap::with_capacity(k + 1);
        let cap = max * max;
        let mut bound = cap;
        self.visit(q, 0, self.len(), 0, &mut bound, &mut |d, i| {
            heap.push(Far(d, i));
            if heap.len() > k {
                heap.pop();
            }
            if heap.len() == k {
                heap.peek().unwrap().0
            } else {
                cap
            }
        });
        heap.into_sorted_vec().into_iter().map(|Far(d, i)| (d.sqrt(), i as usize)).collect()
    }

    pub fn within(&self, q: &[f64; D], r: f64) -> Vec<usize> {
        let mut out = vec![];
        let mut bound = r * r;
        self.visit(q, 0, self.len(), 0, &mut bound, &mut |_, i| {
            out.push(i as usize);
            r * r
        });
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn matches_brute_force() {
        let mut s = 7u64;
        let mut rnd = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 40) as f64 / (1u64 << 24) as f64
        };
        let pts: Vec<[f64; 3]> = (0..3000).map(|_| [rnd(), rnd(), rnd()]).collect();
        let t = KdTree::new(pts.clone());
        for _ in 0..100 {
            let q = [rnd(), rnd(), rnd()];
            let mut d: Vec<f64> = pts.iter().map(|p| (0..3).map(|k| (p[k] - q[k]).powi(2)).sum::<f64>().sqrt()).collect();
            let inside = d.iter().filter(|&&v| v <= 0.1).count();
            d.sort_by(f64::total_cmp);
            assert_eq!(t.nearest(&q).0, d[0]);
            assert_eq!(t.knn(&q, 8, 9.).iter().map(|v| v.0).collect::<Vec<_>>(), d[..8]);
            assert_eq!(t.within(&q, 0.1).len(), inside);
        }
    }
}
