//! Registration of two ortho pictures of the road: tracked corners, then a robust similarity.
use ds_core::{
    cv::*,
    img::{Gray, Rgb},
    util::median,
};

/// 2x3 matrix: position in the old picture to position in the new one (zero-centred pixels).
pub type Affine = [[f64; 3]; 2];
pub const IDENTITY: Affine = [[1., 0., 0.], [0., 1., 0.]];

pub fn apply(a: &Affine, p: [f64; 2]) -> [f64; 2] {
    std::array::from_fn(|i| a[i][0] * p[0] + a[i][1] * p[1] + a[i][2])
}

fn dist(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

/// Median misalignment in pixels before and after.
pub type Fit = [f64; 2];

/// Motion from `old` to `new` where both are `valid`; None when it cannot be trusted.
pub fn register(old: &Rgb, new: &Rgb, valid: &Gray) -> Option<(Affine, Fit)> {
    let mask = erode(valid, &Element::rect(11, 11));
    if mask.data.iter().filter(|&&v| v > 0).count() < 160 {
        return None;
    }
    let (a, b) = (to_gray(old), to_gray(new));
    let p = good_features(&a, 190, 0.012, 8., Some(&mask), 5);
    if p.len() < 5 {
        return None;
    }
    let lk = LkParams { win: 19, levels: 2, iters: 18, eps: 0.03 };
    let (a, b) = (LkPyramid::new(&a, lk.levels, lk.win), LkPyramid::new(&b, lk.levels, lk.win));
    let (p, q): (Vec<_>, Vec<_>) = p.iter().zip(lucas_kanade(&a, &b, &p, None, &lk)).filter_map(|(p, q)| Some((*p, q?))).unzip();
    let back = lucas_kanade(&b, &a, &q, None, &lk);
    let wide = |v: [f32; 2]| v.map(|x| x as f64);
    let (p, q): (Vec<_>, Vec<_>) = (0..p.len())
        .filter_map(|i| {
            let r = back[i]?;
            (dist(wide(r), wide(p[i])) < 0.85 && dist(wide(q[i]), wide(p[i])) < 11.).then_some((p[i], q[i]))
        })
        .unzip();
    if p.len() < 5 {
        return None;
    }
    let ([a, b, x, y], ok) = similarity(&p, &q, 1.2, 300)?;
    let mut m = [[a, -b, x], [b, a, y]];
    let inliers: Vec<usize> = (0..p.len()).filter(|&i| ok[i]).collect();
    let (p, q): (Vec<_>, Vec<_>) = (p.into_iter().map(wide).collect(), q.into_iter().map(wide).collect());
    if inliers.len() < 5 || (inliers.len() as f64) < 0.32 * p.len() as f64 {
        return None;
    }
    let of = |f: &dyn Fn(usize) -> f64| inliers.iter().map(|&i| f(i)).collect::<Vec<_>>();
    let extent = |k: usize| {
        let v = of(&|i| p[i][k]);
        v.iter().copied().fold(f64::MIN, f64::max) - v.iter().copied().fold(f64::MAX, f64::min)
    };
    // The calibrated camera cannot turn or stretch the road this much; that is noise, so keep the shift only.
    if (2. * ((m[0][0] - 1.).powi(2) + m[1][0].powi(2))).sqrt() > 0.032 || extent(0).min(extent(1)) < 12. {
        m = IDENTITY;
        for k in 0..2 {
            m[k][2] = median(&of(&|i| q[i][k] - p[i][k]));
        }
    }
    let centre = [new.w as f64 / 2., new.h as f64 / 2.];
    if dist(apply(&m, centre), centre) > 10. {
        return None;
    }
    let fit = [median(&of(&|i| dist(p[i], q[i]))), median(&of(&|i| dist(apply(&m, p[i]), q[i])))];
    Some((m, fit))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recovers_a_small_motion_and_refuses_blank_road() {
        // Smooth random texture, shifted by (2.4, -1.3) pixels and slightly rotated.
        let tex = |x: f64, y: f64| {
            let v: f64 = [(0.31, 0.17, 1.), (0.12, -0.41, 2.), (-0.27, 0.33, 3.), (0.05, 0.52, 4.), (0.61, 0.08, 5.)].iter().map(|(a, b, c)| (a * x + b * y + c).sin()).sum();
            (127. + 22. * v) as u8
        };
        let truth = [[0.9998, -0.01, 2.4], [0.01, 0.9998, -1.3]];
        let mut old = Rgb::new(120, 90, 3);
        let mut new = Rgb::new(120, 90, 3);
        for i in 0..120 * 90 {
            let p = [(i % 120) as f64, (i / 120) as f64];
            // new(truth(p)) = old(p), so old samples the texture at truth(p).
            let t = apply(&truth, p);
            old.data[3 * i..3 * i + 3].fill(tex(t[0], t[1]));
            new.data[3 * i..3 * i + 3].fill(tex(p[0], p[1]));
        }
        // Seen ground ends before the picture does, as in the views of the road.
        let inner = |i: usize| (12..108).contains(&(i % 120)) && (12..78).contains(&(i / 120));
        let all = Gray::from_vec(120, 90, 1, (0..120 * 90).map(|i| inner(i) as u8).collect());
        let (m, fit) = register(&old, &new, &all).unwrap();
        for p in [[10., 10.], [110., 80.]] {
            assert!(dist(apply(&m, p), apply(&truth, p)) < 0.1, "{m:?}");
        }
        assert!(fit[0] > 2. && fit[1] < 0.15);
        let blank = Rgb::from_vec(120, 90, 3, vec![90; 120 * 90 * 3]);
        assert!(register(&blank, &blank, &all).is_none());
    }
}
