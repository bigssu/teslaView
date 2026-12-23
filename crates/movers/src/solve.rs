//! The numerical routines of SciPy and OpenCV this stage was tuned on.
use nalgebra::{DMatrix, DVector};

pub type V = DVector<f64>;

/// numpy.linalg.lstsq.
pub fn lstsq(a: DMatrix<f64>, b: &DMatrix<f64>) -> DMatrix<f64> {
    let eps = f64::EPSILON * a.nrows().max(a.ncols()) as f64;
    let s = a.svd(true, true);
    let top = s.singular_values.iter().fold(0f64, |m, v| m.max(*v));
    s.solve(b, eps * top).unwrap()
}

const LOSS: f64 = 1.2; // f_scale

/// Half the soft-L1 cost.
fn cost(f: &V) -> f64 {
    LOSS * LOSS * f.iter().map(|v| (1. + (v / LOSS).powi(2)).sqrt() - 1.).sum::<f64>()
}

/// Scaled residual and Jacobian whose Gauss-Newton step accounts for the loss.
fn robust(f: &V, j: &mut DMatrix<f64>) -> V {
    let mut out = f.clone();
    for (i, v) in f.iter().enumerate() {
        let t = 1. + (v / LOSS).powi(2);
        let (r1, r2) = (t.powf(-0.5), -0.5 * t.powf(-1.5) / (LOSS * LOSS));
        let s = (r1 + 2. * r2 * v * v).max(f64::EPSILON).sqrt();
        out[i] = v * r1 / s;
        j.row_mut(i).scale_mut(s);
    }
    out
}

/// Distance along `s` to the box, and which sides it hits.
fn to_bound(x: &V, s: &V, lb: &V, ub: &V) -> (f64, Vec<bool>) {
    let d: Vec<f64> = (0..x.len()).map(|i| if s[i] == 0. { f64::INFINITY } else { ((lb[i] - x[i]) / s[i]).max((ub[i] - x[i]) / s[i]) }).collect();
    let m = d.iter().copied().fold(f64::INFINITY, f64::min);
    (m, (0..x.len()).map(|i| d[i] == m && s[i] != 0.).collect())
}

/// Minimum of a t^2 + b t + c on [lo, hi].
fn parabola(a: f64, b: f64, c: f64, lo: f64, hi: f64) -> (f64, f64) {
    let e = -0.5 * b / a;
    let mut best = (lo, f64::INFINITY);
    for t in [Some(lo), Some(hi), (a != 0. && lo < e && e < hi).then_some(e)].into_iter().flatten() {
        let y = t * (a * t + b) + c;
        if y < best.1 {
            best = (t, y);
        }
    }
    best
}

/// scipy.optimize.least_squares(method="trf", loss="soft_l1", f_scale=1.2, max_nfev=35) with a
/// forward-difference Jacobian; infinite bounds are allowed. None if the start is not finite.
pub fn least_squares(fun: impl Fn(&V) -> V, x0: V, lb: &V, ub: &V) -> Option<V> {
    let n = x0.len();
    let inside = |x: &V| (0..n).all(|i| x[i] >= lb[i] && x[i] <= ub[i]);
    let jacobian = |x: &V, f: &V| {
        let mut j = DMatrix::zeros(f.len(), n);
        for i in 0..n {
            let mut h = f64::EPSILON.sqrt() * if x[i] >= 0. { 1. } else { -1. } * x[i].abs().max(1.);
            if x[i] + h < lb[i] || x[i] + h > ub[i] {
                h = -h;
            }
            let mut y = x.clone();
            y[i] += h;
            j.set_column(i, &((fun(&y) - f) / (y[i] - x[i])));
        }
        j
    };
    let mut x = x0;
    let f0 = fun(&x);
    if !f0.iter().all(|v| v.is_finite()) {
        return None;
    }
    let mut c = cost(&f0);
    let mut j = jacobian(&x, &f0);
    let mut f = robust(&f0, &mut j);
    let m = f.len();
    let mut g = j.tr_mul(&f);
    // Coleman-Li scaling: distance to the bound the gradient pushes against.
    let scaling = |x: &V, g: &V| {
        let (mut v, mut dv) = (V::repeat(n, 1.), V::zeros(n));
        for i in 0..n {
            if g[i] < 0. && ub[i].is_finite() {
                (v[i], dv[i]) = (ub[i] - x[i], -1.);
            } else if g[i] > 0. && lb[i].is_finite() {
                (v[i], dv[i]) = (x[i] - lb[i], 1.);
            }
        }
        (v, dv)
    };
    let mut radius = x.component_div(&scaling(&x, &g).0.map(f64::sqrt)).norm();
    if radius == 0. {
        radius = 1.;
    }
    let mut alpha = 0.;
    let mut evals = 1;
    let mut done = false;
    loop {
        let (v, dv) = scaling(&x, &g);
        let gnorm = g.component_mul(&v).amax();
        if done || gnorm < 1e-8 || evals >= 35 {
            return Some(x);
        }
        let d = v.map(f64::sqrt);
        let diag = g.component_mul(&dv);
        let gh = d.component_mul(&g);
        let mut aug = DMatrix::zeros(m + n, n);
        for i in 0..n {
            aug.view_mut((0, i), (m, 1)).copy_from(&(j.column(i) * d[i]));
            aug[(m + i, i)] = diag[i].sqrt();
        }
        let jh = aug.rows(0, m).into_owned();
        let mut fa = V::zeros(m + n);
        fa.rows_mut(0, m).copy_from(&f);
        let svd = aug.svd(true, true);
        let (s, vt) = (&svd.singular_values, svd.v_t.as_ref().unwrap());
        let uf = svd.u.as_ref().unwrap().tr_mul(&fa);
        let quad = |s: &V| 0.5 * ((&jh * s).norm_squared() + s.component_mul(&diag).dot(s)) + s.dot(&gh);
        let line = |s: &V, s0: Option<&V>| {
            let w = &jh * s;
            let a = 0.5 * (w.norm_squared() + s.component_mul(&diag).dot(s));
            match s0 {
                None => (a, gh.dot(s), 0.),
                Some(z) => {
                    let u = &jh * z;
                    let zd = z.component_mul(&diag);
                    (a, gh.dot(s) + u.dot(&w) + zd.dot(s), 0.5 * (u.norm_squared() + zd.dot(z)) + gh.dot(z))
                }
            }
        };
        let theta = (1. - gnorm).max(0.995);
        let mut gain = -1.;
        while gain <= 0. && evals < 35 {
            let mut ph = trust_region(m, &uf, s, vt, radius, &mut alpha);
            // Choose between the plain, the reflected and the steepest-descent step.
            let mut p = d.component_mul(&ph);
            let (step, sh, predicted) = if inside(&(&x + &p)) {
                let q = quad(&ph);
                (p, ph, -q)
            } else {
                let (stride, hits) = to_bound(&x, &p, lb, ub);
                let mut rh = V::from_fn(n, |i, _| if hits[i] { -ph[i] } else { ph[i] });
                p *= stride;
                ph *= stride;
                let r = d.component_mul(&rh);
                let (a, b, e) = (rh.norm_squared(), ph.dot(&rh), (ph.norm_squared() - radius * radius).min(0.));
                let tr = (-b + (b * b - a * e).sqrt()) / a;
                let (tb, _) = to_bound(&(&x + &p), &r, lb, ub);
                let rs = tb.min(tr);
                let (lo, hi) = if rs > 0. { ((1. - theta) * stride / rs, if rs == tb { theta * tb } else { tr }) } else { (0., -1.) };
                let mut rv = f64::INFINITY;
                if lo <= hi {
                    let (a, b, e) = line(&rh, Some(&ph));
                    let (t, y) = parabola(a, b, e, lo, hi);
                    rh = rh * t + &ph;
                    rv = y;
                }
                p *= theta;
                ph *= theta;
                let pv = quad(&ph);
                let ag = -&gh;
                let tr = radius / ag.norm();
                let (tb, _) = to_bound(&x, &d.component_mul(&ag), lb, ub);
                let (a, b, _) = line(&ag, None);
                let (t, av) = parabola(a, b, 0., 0., if tb < tr { theta * tb } else { tr });
                if pv < rv && pv < av {
                    (p, ph, -pv)
                } else if rv < pv && rv < av {
                    (d.component_mul(&rh), rh, -rv)
                } else {
                    (d.component_mul(&ag) * t, ag * t, -av)
                }
            };
            let next = V::from_fn(n, |i, _| {
                let q = x[i] + step[i];
                if q <= lb[i] { lb[i].next_up() } else if q >= ub[i] { ub[i].next_down() } else { q }
            });
            let f_new = fun(&next);
            evals += 1;
            let len = sh.norm();
            if !f_new.iter().all(|v| v.is_finite()) {
                radius = 0.25 * len;
                continue;
            }
            let c_new = cost(&f_new);
            gain = c - c_new;
            let ratio = if predicted > 0. { gain / predicted } else if predicted == 0. && gain == 0. { 1. } else { 0. };
            done = gain < 1e-8 * c && ratio > 0.25 || step.norm() < 1e-8 * (1e-8 + x.norm());
            if !done {
                let new = if ratio < 0.25 { 0.25 * len } else if ratio > 0.75 && len > 0.95 * radius { 2. * radius } else { radius };
                alpha *= radius / new;
                radius = new;
            }
            if gain > 0. {
                j = jacobian(&next, &f_new);
                f = robust(&f_new, &mut j);
                g = j.tr_mul(&f);
                (x, c) = (next, c_new);
                break;
            }
            if done {
                break;
            }
        }
    }
}

/// Levenberg-Marquardt step of length at most `radius` (More's iteration on the damping).
fn trust_region(m: usize, uf: &V, s: &V, vt: &DMatrix<f64>, radius: f64, alpha: &mut f64) -> V {
    let suf = s.component_mul(uf);
    let phi = |a: f64| {
        let den = s.map(|v| v * v + a);
        let norm = suf.component_div(&den).norm();
        (norm - radius, -suf.zip_fold(&den, 0., |t, u, d| t + u * u / d.powi(3)) / norm)
    };
    let full = s.min() > f64::EPSILON * m as f64 * s.max();
    if full {
        let p = -vt.tr_mul(&uf.component_div(s));
        if p.norm() <= radius {
            *alpha = 0.;
            return p;
        }
    }
    let mut hi = suf.norm() / radius;
    let mut lo = if full { let (f, d) = phi(0.); -f / d } else { 0. };
    let guess = |lo: f64, hi: f64| (0.001 * hi).max((lo * hi).sqrt());
    let mut a = if !full && *alpha == 0. { guess(lo, hi) } else { *alpha };
    for _ in 0..10 {
        if a < lo || a > hi {
            a = guess(lo, hi);
        }
        let (f, d) = phi(a);
        if f < 0. {
            hi = a;
        }
        lo = lo.max(a - f / d);
        a -= (f + radius) * f / d / radius;
        if f.abs() < 0.01 * radius {
            break;
        }
    }
    *alpha = a;
    let p = -vt.tr_mul(&suf.component_div(&s.map(|v| v * v + a)));
    let k = radius / p.norm();
    p * k
}

/// scipy.optimize.linear_sum_assignment: (row, column) pairs of the cheapest matching, by row.
pub fn assignment(rows: usize, cols: usize, cost: &dyn Fn(usize, usize) -> f64) -> Vec<(usize, usize)> {
    if cols < rows {
        let mut v: Vec<_> = assignment(cols, rows, &|i, j| cost(j, i)).into_iter().map(|(a, b)| (b, a)).collect();
        v.sort();
        return v;
    }
    let (mut u, mut v) = (vec![0.; rows], vec![0.; cols]);
    let (mut row4col, mut col4row) = (vec![usize::MAX; cols], vec![usize::MAX; rows]);
    for start in 0..rows {
        // Shortest augmenting path from this row.
        let mut dist = vec![f64::INFINITY; cols];
        let mut path = vec![0; cols];
        let (mut seen_r, mut seen_c) = (vec![false; rows], vec![false; cols]);
        // SciPy's scan order, so that ties fall the same way.
        let mut open: Vec<usize> = (0..cols).rev().collect();
        let (mut i, mut low) = (start, 0.);
        let sink = loop {
            seen_r[i] = true;
            let mut best = (f64::INFINITY, 0);
            for (k, &j) in open.iter().enumerate() {
                let r = low + cost(i, j) - u[i] - v[j];
                if r < dist[j] {
                    dist[j] = r;
                    path[j] = i;
                }
                if dist[j] < best.0 || dist[j] == best.0 && row4col[j] == usize::MAX {
                    best = (dist[j], k);
                }
            }
            low = best.0;
            let j = open.swap_remove(best.1);
            seen_c[j] = true;
            if row4col[j] == usize::MAX {
                break j;
            }
            i = row4col[j];
        };
        u[start] += low;
        for r in (0..rows).filter(|r| seen_r[*r] && *r != start) {
            u[r] += low - dist[col4row[r]];
        }
        for j in (0..cols).filter(|j| seen_c[*j]) {
            v[j] -= low - dist[j];
        }
        let mut j = sink;
        loop {
            let i = path[j];
            row4col[j] = i;
            std::mem::swap(&mut col4row[i], &mut j);
            if i == start {
                break;
            }
        }
    }
    col4row.into_iter().enumerate().collect()
}

/// q = [a, -b; b, a] p + t, as (a, b, tx, ty).
pub type Similarity = [f64; 4];

pub fn transform(m: &Similarity, p: [f64; 2]) -> [f64; 2] {
    [m[0] * p[0] - m[1] * p[1] + m[2], m[1] * p[0] + m[0] * p[1] + m[3]]
}

/// Least-squares similarity between point pairs. None if all `p` coincide.
fn similarity_fit<'a>(pairs: impl Iterator<Item = (&'a [f32; 2], &'a [f32; 2])> + Clone) -> Option<Similarity> {
    let n = pairs.clone().count() as f64;
    let mut c = [0f64; 4];
    pairs.clone().for_each(|(p, q)| [p[0], p[1], q[0], q[1]].iter().zip(&mut c).for_each(|(v, c)| *c += *v as f64 / n));
    let (mut a, mut b, mut s) = (0., 0., 0.);
    for (p, q) in pairs {
        let (x, y, u, v) = (p[0] as f64 - c[0], p[1] as f64 - c[1], q[0] as f64 - c[2], q[1] as f64 - c[3]);
        a += x * u + y * v;
        b += x * v - y * u;
        s += x * x + y * y;
    }
    (s > 0.).then(|| [a / s, b / s, c[2] - (a * c[0] - b * c[1]) / s, c[3] - (b * c[0] + a * c[1]) / s])
}

/// cv2.estimateAffinePartial2D (RANSAC, same random sequence): model and inliers.
pub fn similarity(p: &[[f32; 2]], q: &[[f32; 2]], threshold: f64) -> Option<(Similarity, Vec<bool>)> {
    let n = p.len();
    if n < 2 {
        return None;
    }
    let mut state = u64::MAX;
    let mut uniform = || {
        state = (state as u32 as u64).wrapping_mul(4164903690).wrapping_add(state >> 32);
        (state as u32 % n as u32) as usize
    };
    let mut best: (usize, Vec<bool>) = (1, vec![]);
    let (mut iter, mut limit) = (0, 2000);
    while iter < limit {
        iter += 1;
        let i = if n == 2 { 0 } else { uniform() };
        let mut j = if n == 2 { 1 } else { uniform() };
        while j == i {
            j = uniform();
        }
        let Some(m) = similarity_fit([i, j].iter().map(|&k| (&p[k], &q[k]))) else { continue };
        let ok: Vec<bool> = p.iter().zip(q).map(|(p, q)| {
            let e = transform(&m, p.map(f64::from));
            ((e[0] - q[0] as f64).powi(2) + (e[1] - q[1] as f64).powi(2)) as f32 <= (threshold * threshold) as f32
        }).collect();
        let good = ok.iter().filter(|v| **v).count();
        if good > best.0 {
            best = (good, ok);
            let miss = 1. - (good as f64 / n as f64).powi(2);
            if miss < f64::MIN_POSITIVE {
                break;
            }
            let (num, den) = (0.01f64.ln(), miss.ln());
            limit = if den >= 0. || -num >= limit as f64 * -den { limit } else { (num / den).round_ties_even() as usize };
        }
    }
    let ok = best.1;
    let m = similarity_fit(p.iter().zip(q).zip(&ok).filter(|v| *v.1).map(|v| v.0))?;
    Some((m, ok))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn robust_fit_ignores_outliers_and_respects_bounds() {
        // y = 2 x + 1 with gross errors; reference: scipy 1.18 with the same arguments.
        let x: Vec<f64> = (0..20).map(|i| i as f64 / 4.).collect();
        let y: Vec<f64> = x.iter().enumerate().map(|(i, x)| 2. * x + 1. + if i % 7 == 3 { 40. } else { 0. }).collect();
        let f = |p: &V| V::from_fn(20, |i, _| (p[0] * x[i] + p[1] - y[i]) / 0.1);
        let inf = V::repeat(2, f64::INFINITY);
        let r = least_squares(f, V::zeros(2), &-&inf, &inf).unwrap();
        assert!((r[0] - 2.).abs() < 0.05 && (r[1] - 1.).abs() < 0.1, "{r}");
        let r = least_squares(f, V::zeros(2), &V::repeat(2, -1.), &V::from_vec(vec![1.5, 9.])).unwrap();
        assert!(r[0] > 1.49 && r[0] < 1.5 && r[1] > 1.5, "{r}");
    }

    #[test]
    fn assignment_matches_brute_force() {
        let mut s = 1u32;
        let mut c = [[0.; 5]; 4];
        for _ in 0..200 {
            c.iter_mut().flatten().for_each(|v| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                *v = (s >> 16) as f64 % 50.;
            });
            let total = |m: &[(usize, usize)]| m.iter().map(|&(i, j)| c[i][j]).sum::<f64>();
            let mut best = f64::INFINITY;
            for k in 0..625usize {
                let q = [k % 5, k / 5 % 5, k / 25 % 5, k / 125];
                if (0..4).all(|a| (0..a).all(|b| q[a] != q[b])) {
                    best = best.min((0..4).map(|i| c[i][q[i]]).sum());
                }
            }
            assert_eq!(total(&assignment(4, 5, &|i, j| c[i][j])), best);
            let t: Vec<_> = assignment(5, 4, &|i, j| c[j][i]).into_iter().map(|(a, b)| (b, a)).collect();
            assert_eq!((t.len(), total(&t)), (4, best));
        }
    }

    #[test]
    fn similarity_survives_outliers() {
        let m = [1.1, 0.2, 5., -3.];
        let p: Vec<[f32; 2]> = (0..30).map(|i| [(i * 37 % 100) as f32, (i * 61 % 90) as f32]).collect();
        let q: Vec<[f32; 2]> = p.iter().enumerate().map(|(i, p)| if i % 3 == 0 { [i as f32, 200.] } else { transform(&m, p.map(f64::from)).map(|v| v as f32) }).collect();
        let (r, ok) = similarity(&p, &q, 1.).unwrap();
        assert!(r.iter().zip(m).all(|(a, b)| (a - b).abs() < 1e-3), "{r:?}");
        assert_eq!(ok.iter().filter(|v| **v).count(), 20);
    }
}
