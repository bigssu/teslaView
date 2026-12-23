//! Least visible cut between the picture already on the canvas and a new one (graph cut at 8 cm).
use ds_core::{
    cv::{dilate, erode, resize_area, Element},
    img::{ImgF, Rgb},
};

/// true where the new picture replaces the old one. `q` and `oq` are their qualities, 0 = unseen.
pub fn seam(rgb: &Rgb, old: &Rgb, q: &ImgF, oq: &ImgF) -> Vec<bool> {
    let (w, h) = (q.w / 2, q.h / 2);
    let (qn, qo) = (resize_area(q, w, h), resize_area(oq, w, h));
    let mut new: Vec<bool> = qn.data.iter().zip(&qo.data).map(|(a, b)| a > b).collect();
    if qn.data.iter().zip(&qo.data).any(|(a, b)| *a > 0. && *b > 0.) {
        let ratio = |i: usize| (qn.data[i] + 0.0001) / (qo.data[i] + 0.0001);
        let band: Vec<usize> = (0..w * h).filter(|&i| qn.data[i] > 0. && qo.data[i] > 0. && ratio(i) > 0.4 && ratio(i) < 2.55).collect();
        let (a, b) = (resize_area(rgb, w, h), resize_area(old, w, h));
        // A cut costs more over paint, kerbs and disagreement than over plain asphalt.
        let gradient = |m: &Rgb| -> Vec<f32> {
            let g = ImgF::from_vec(w, h, 1, m.data.chunks_exact(3).map(|p| 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32).collect());
            let e = Element::rect(3, 3);
            dilate(&g, &e).data.iter().zip(&erode(&g, &e).data).map(|(a, b)| a - b).collect()
        };
        let (ga, gb) = (gradient(&a), gradient(&b));
        let penalty: Vec<f32> = (0..w * h)
            .map(|i| {
                let d: f32 = (0..3).map(|k| (a.data[3 * i + k] as f32 - b.data[3 * i + k] as f32).abs()).sum();
                25. + 2.2 * ga[i].max(gb[i]) + d
            })
            .collect();
        let mut id = vec![u32::MAX; w * h];
        band.iter().enumerate().for_each(|(k, &i)| id[i] = k as u32);
        let mut g = Graph::new(band.len());
        for (k, &i) in band.iter().enumerate() {
            let unary = 55. * ratio(i).ln();
            let (mut source, mut sink) = (unary.max(0.), (-unary).max(0.));
            let (x, y) = (i % w, i / w);
            for (d, inside, j) in [(0, x + 1 < w, i + 1), (1, x > 0, i.wrapping_sub(1)), (2, y + 1 < h, i + w), (3, y > 0, i.wrapping_sub(w))] {
                if !inside {
                    continue;
                }
                let v = (penalty[i] + penalty[j]) * 0.5;
                if id[j] != u32::MAX {
                    g.next[k][d] = id[j];
                    g.cap[k][d] = v as i32;
                } else if new[j] {
                    source += v;
                } else if qo.data[j] > 0. {
                    sink += v;
                }
            }
            g.excess[k] = source as i32 - sink as i32;
        }
        band.iter().zip(g.source_side()).for_each(|(&i, s)| new[i] = s);
    }
    (0..q.w * q.h).map(|i| q.data[i] > 0. && (oq.data[i] == 0. || new[(i / q.w / 2).min(h - 1) * w + (i % q.w / 2).min(w - 1)])).collect()
}

/// 4-neighbour graph; edge directions 0..4 are +x, -x, +y, -y, so `d ^ 1` is the reverse of `d`.
struct Graph {
    next: Vec<[u32; 4]>,
    cap: Vec<[i32; 4]>,
    /// Capacity from the source (> 0) or to the sink (< 0).
    excess: Vec<i32>,
}

impl Graph {
    fn new(n: usize) -> Self {
        Self { next: vec![[u32::MAX; 4]; n], cap: vec![[0; 4]; n], excess: vec![0; n] }
    }

    /// Nodes on the source's side of the minimum cut (Dinic's algorithm).
    fn source_side(mut self) -> Vec<bool> {
        let n = self.excess.len();
        loop {
            let mut level = vec![u32::MAX; n];
            let mut queue: Vec<u32> = (0..n as u32).filter(|&i| self.excess[i as usize] > 0).collect();
            let sources = queue.clone();
            queue.iter().for_each(|&i| level[i as usize] = 0);
            let (mut head, mut last) = (0, u32::MAX);
            while head < queue.len() {
                let u = queue[head] as usize;
                head += 1;
                if self.excess[u] < 0 {
                    last = last.min(level[u]);
                }
                if level[u] >= last {
                    continue;
                }
                for d in 0..4 {
                    let v = self.next[u][d];
                    if self.cap[u][d] > 0 && level[v as usize] == u32::MAX {
                        level[v as usize] = level[u] + 1;
                        queue.push(v);
                    }
                }
            }
            if last == u32::MAX {
                return level.iter().map(|&l| l != u32::MAX).collect();
            }
            let mut tried = vec![0u8; n];
            let mut path: Vec<(usize, usize)> = vec![]; // (node, direction taken)
            for s in sources {
                let s = s as usize;
                let mut u = s;
                path.clear();
                while self.excess[s] > 0 {
                    if self.excess[u] < 0 {
                        let f = path.iter().map(|&(a, d)| self.cap[a][d]).fold(self.excess[s].min(-self.excess[u]), i32::min);
                        self.excess[s] -= f;
                        self.excess[u] += f;
                        let mut keep = path.len();
                        for (k, &(a, d)) in path.iter().enumerate() {
                            self.cap[a][d] -= f;
                            self.cap[self.next[a][d] as usize][d ^ 1] += f;
                            if self.cap[a][d] == 0 {
                                keep = keep.min(k);
                            }
                        }
                        if keep < path.len() {
                            u = path[keep].0;
                            path.truncate(keep);
                        }
                        continue;
                    }
                    let d = tried[u] as usize;
                    if d < 4 {
                        let v = self.next[u][d];
                        if self.cap[u][d] > 0 && level[v as usize] == level[u] + 1 {
                            path.push((u, d));
                            u = v as usize;
                        } else {
                            tried[u] += 1;
                        }
                    } else if let Some((p, _)) = path.pop() {
                        tried[p] += 1;
                        u = p;
                    } else {
                        break;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cut_matches_brute_force() {
        // 3x3 grid, pseudo-random capacities: compare the cut value with all 512 labelings.
        let mut s = 5u64;
        let mut rnd = |n: u64| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) % n) as i32
        };
        for _ in 0..200 {
            let mut g = Graph::new(9);
            for i in 0..9 {
                g.excess[i] = rnd(41) - 20;
                for (d, ok, j) in [(0, i % 3 < 2, i + 1), (2, i < 6, i + 3)] {
                    if ok {
                        let c = rnd(12);
                        (g.next[i][d], g.next[j][d + 1]) = (j as u32, i as u32);
                        (g.cap[i][d], g.cap[j][d + 1]) = (c, c);
                    }
                }
            }
            let (next, cap, excess) = (g.next.clone(), g.cap.clone(), g.excess.clone());
            let cost = |side: &dyn Fn(usize) -> bool| -> i32 {
                (0..9)
                    .map(|i| {
                        let edges: i32 = (0..4).filter(|&d| next[i][d] != u32::MAX && side(i) && !side(next[i][d] as usize)).map(|d| cap[i][d]).sum();
                        edges + if side(i) { (-excess[i]).max(0) } else { excess[i].max(0) }
                    })
                    .sum()
            };
            let cut = g.source_side();
            let best = (0..512usize).map(|m| cost(&|i| m >> i & 1 == 1)).min().unwrap();
            assert_eq!(cost(&|i| cut[i]), best);
        }
    }

    #[test]
    fn better_picture_wins_and_holes_are_filled() {
        let m = Rgb::from_vec(8, 4, 3, vec![100; 96]);
        let mut oq = ImgF::from_vec(8, 4, 1, vec![1.; 32]);
        let mut q = ImgF::from_vec(8, 4, 1, vec![4.; 32]);
        assert!(seam(&m, &m, &q, &oq).iter().all(|&v| v));
        assert!(!seam(&m, &m, &oq, &q).iter().any(|&v| v));
        oq.data[5] = 0.;
        q.data.fill(0.1);
        q.data[6] = 0.;
        let s = seam(&m, &m, &q, &oq);
        assert!(s[5] && !s[6] && !s[0]);
    }
}
