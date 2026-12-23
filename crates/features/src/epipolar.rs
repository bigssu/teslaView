//! Robust fundamental matrix between two sets of matched pixels.
use nalgebra::{Matrix3, SMatrix, SymmetricEigen, Vector3};

/// Move the points to their centre and scale them to a mean distance of sqrt 2.
fn normalise(p: &[[f64; 2]]) -> Matrix3<f64> {
    let n = p.len() as f64;
    let c = [0, 1].map(|k| p.iter().map(|v| v[k]).sum::<f64>() / n);
    let d = p.iter().map(|v| (v[0] - c[0]).hypot(v[1] - c[1])).sum::<f64>() / n;
    let s = 2f64.sqrt() / d.max(1e-9);
    Matrix3::new(s, 0., -s * c[0], 0., s, -s * c[1], 0., 0., 1.)
}

/// Eight-point estimate from the chosen pairs (b^T F a = 0).
fn fit(a: &[[f64; 2]], b: &[[f64; 2]], pick: impl Iterator<Item = usize>) -> Matrix3<f64> {
    let mut m = SMatrix::<f64, 9, 9>::zeros();
    for i in pick {
        let ([x, y], [u, v]) = (a[i], b[i]);
        let r = SMatrix::<f64, 9, 1>::from([u * x, u * y, u, v * x, v * y, v, x, y, 1.]);
        m += r * r.transpose();
    }
    let e = SymmetricEigen::new(m);
    let f = e.eigenvectors.column(e.eigenvalues.imin()).into_owned();
    let mut svd = Matrix3::from_fn(|i, j| f[3 * i + j]).svd(true, true);
    let k = svd.singular_values.imin();
    svd.singular_values[k] = 0.;
    svd.recompose().unwrap()
}

/// Squared Sampson distance.
fn error(f: &Matrix3<f64>, a: [f64; 2], b: [f64; 2]) -> f64 {
    let (p, q) = (Vector3::new(a[0], a[1], 1.), Vector3::new(b[0], b[1], 1.));
    let (l, r) = (f * p, f.tr_mul(&q));
    q.dot(&l).powi(2) / (l.x * l.x + l.y * l.y + r.x * r.x + r.y * r.y)
}

/// Which pairs lie within `threshold` pixels of the best epipolar geometry found.
pub fn inliers(a: &[[f64; 2]], b: &[[f64; 2]], threshold: f64, iterations: usize) -> Vec<bool> {
    let n = a.len();
    if n < 9 {
        return vec![false; n];
    }
    let (ta, tb) = (normalise(a), normalise(b));
    let map = |t: &Matrix3<f64>, p: &[[f64; 2]]| -> Vec<[f64; 2]> { p.iter().map(|v| [t.m11 * v[0] + t.m13, t.m22 * v[1] + t.m23]).collect() };
    let (na, nb) = (map(&ta, a), map(&tb, b));
    let t2 = threshold * threshold;
    // Truncated squared error, so that among equal inlier counts the tighter model wins.
    let score = |f: &Matrix3<f64>| -> (f64, usize) {
        a.iter().zip(b).fold((0., 0), |(s, k), (p, q)| {
            let e = error(f, *p, *q);
            if e < t2 { (s + e, k + 1) } else { (s + t2, k) }
        })
    };
    let pixels = |f: Matrix3<f64>| tb.transpose() * f * ta;
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut random = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 32) as usize % n
    };
    let (mut best, mut cost, mut need) = (Matrix3::zeros(), f64::INFINITY, iterations);
    let mut i = 0;
    while i < need {
        i += 1;
        let mut pick = [usize::MAX; 8];
        for k in 0..8 {
            pick[k] = random();
            while pick[..k].contains(&pick[k]) {
                pick[k] = random();
            }
        }
        let mut f = pixels(fit(&na, &nb, pick.into_iter()));
        let mut s = score(&f);
        if s.0 >= cost {
            continue;
        }
        // Refit on the inliers: a minimal sample is noisy.
        for _ in 0..3 {
            if s.1 < 9 {
                break;
            }
            let g = pixels(fit(&na, &nb, (0..n).filter(|&i| error(&f, a[i], b[i]) < t2)));
            let r = score(&g);
            if r.0 >= s.0 {
                break;
            }
            (f, s) = (g, r);
        }
        (best, cost) = (f, s.0);
        let w = (s.1 as f64 / n as f64).powi(8);
        // ln_1p keeps a tiny w from rounding to zero, which would end the search.
        need = need.min((0.003f64.ln() / (-w).ln_1p()).ceil().max(8.) as usize);
    }
    a.iter().zip(b).map(|(p, q)| error(&best, *p, *q) < t2).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_the_true_pairs() {
        // Two pinhole views of a point cloud, 120 pairs, 40 of them wrong.
        let mut a = vec![];
        let mut b = vec![];
        for i in 0..120 {
            let r = |k: usize| ds_core::util::noise(10 * i + k);
            let x = Vector3::new(r(1) * 8. - 4., r(2) * 4. - 2., 5. + 20. * r(3));
            let y = nalgebra::Rotation3::from_euler_angles(0.01, 0.05, -0.02) * x + Vector3::new(0.8, 0.02, 0.1);
            a.push([500. * x.x / x.z + 320., 500. * x.y / x.z + 240.]);
            b.push(if i % 3 == 0 { [640. * r(5), 480. * r(6)] } else { [500. * y.x / y.z + 320., 500. * y.y / y.z + 240.] });
        }
        let keep = inliers(&a, &b, 1., 600);
        let count = |wrong: bool| (0..120).filter(|i| (i % 3 == 0) == wrong && keep[*i]).count();
        assert!(count(false) == 80 && count(true) <= 2, "true {} wrong {}", count(false), count(true));
    }
}
