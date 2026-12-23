//! Exposure and sensor shading in the original JPEG RGB code values (port of pipeline/photo/model.py).
use crate::{
    cv::resize_linear,
    drive::Space,
    geom::V2,
    img::{ImgF, Rgb},
    npz::{Array, Npz},
    CAMS,
};
use anyhow::{ensure, Result};
use rayon::prelude::*;

/// Low-order polynomial and a 5x5 grid of hats, all zero at the image centre.
pub const BASIS: usize = 33;
/// Coefficients of one camera, by basis function and colour.
pub type Shade = [[f64; 3]; BASIS];

/// Shading basis at a position given as a fraction of width and height.
pub fn basis(u: [f64; 2]) -> [f64; BASIS] {
    let [x, y] = u.map(|v| (v - 0.5) * 2.);
    let mut b = [0.; BASIS];
    b[..8].copy_from_slice(&[x, y, x * x, y * y, x * y, x * x * y, x * y * y, (x * x + y * y).powi(2)]);
    let hat = |v: f64, k: usize| (1. - (v - (k as f64 / 2. - 1.)).abs() * 2.).max(0.);
    for k in 0..25 {
        b[8 + k] = hat(y, k / 5) * hat(x, k % 5);
    }
    b[8 + 12] -= 1.;
    b
}

/// `photo/<variant>.npz`. Cameras are indices into `CAMS`; colours are RGB.
#[derive(Clone, Debug)]
pub struct Photometry {
    /// Width and height of each camera.
    pub sizes: [[f64; 2]; 6],
    /// Frame number of each camera at every knot.
    pub ns: Vec<[usize; 6]>,
    pub t: Vec<f64>,
    /// When everything a knot depends on had been observed.
    pub ready: Vec<f64>,
    /// Log gain by knot, camera and colour.
    pub gain: Vec<[[f64; 3]; 6]>,
    pub shade: Vec<[Shade; 6]>,
    /// Shading profile valid at each knot.
    pub epoch: Vec<usize>,
    /// Causal variants hold a knot until the next one instead of interpolating.
    pub live: bool,
}

fn blocks<const N: usize>(v: &[f64]) -> Vec<[[f64; 3]; N]> {
    v.chunks_exact(3 * N).map(|r| std::array::from_fn(|i| std::array::from_fn(|c| r[3 * i + c]))).collect()
}

impl Photometry {
    pub fn load(ws: &Space, variant: &str) -> Result<Self> {
        let p = ws.at(format!("photo/{variant}.npz"));
        let z = Npz::open(&p)?;
        let int = |k: &str| -> Result<Vec<usize>> { Ok(z.i64(k)?.into_iter().map(|v| v as usize).collect()) };
        let s = Self {
            sizes: z.f64("sizes")?.as_chunks().0.try_into()?,
            ns: int("ns")?.as_chunks().0.to_vec(),
            t: z.f64("t")?,
            ready: z.f64("ready")?,
            gain: blocks(&z.f64("gain")?),
            shade: blocks::<BASIS>(&z.f64("shade")?).as_chunks().0.to_vec(),
            epoch: int("epoch")?,
            live: variant.starts_with("live"),
        };
        let n = s.ns.len();
        ensure!(
            n > 0 && [s.t.len(), s.ready.len(), s.gain.len(), s.epoch.len()] == [n; 4] && s.epoch.iter().all(|e| *e < s.shade.len()),
            "{}: inconsistent arrays",
            p.display()
        );
        Ok(s)
    }

    pub fn save(&self, ws: &Space, variant: &str) -> Result<()> {
        let n = self.ns.len();
        let f = |v: &[[f64; 3]]| -> Vec<f32> { v.iter().flatten().map(|x| *x as f32).collect() };
        let mut z = Npz::default()
            .with("gain", &[n, 6, 3], &f(self.gain.as_flattened()))
            .with("shade", &[self.shade.len(), 6, BASIS, 3], &f(self.shade.as_flattened().as_flattened()))
            .with("epoch", &[n], &self.epoch.iter().map(|v| *v as i64).collect::<Vec<_>>())
            .with("ns", &[n, 6], &self.ns.iter().flatten().map(|v| *v as i64).collect::<Vec<_>>())
            .with("t", &[n], &self.t)
            .with("ready", &[n], &self.ready)
            .with("sizes", &[6, 2], &self.sizes.as_flattened().iter().map(|v| *v as i64).collect::<Vec<_>>());
        z.0.insert("names".into(), Array::text(&CAMS));
        z.save(&ws.at(format!("photo/{variant}.npz")))
    }

    /// Last knot at or before frame `n`.
    pub fn knot(&self, cam: usize, n: usize) -> usize {
        self.ns.partition_point(|r| r[cam] <= n).saturating_sub(1)
    }

    /// Log gain and shading profile of a frame.
    pub fn params(&self, cam: usize, n: usize) -> ([f64; 3], &Shade) {
        let k = self.knot(cam, n);
        let mut g = self.gain[k][cam];
        if let Some(next) = self.ns.get(k + 1).filter(|r| !self.live && r[cam] != self.ns[k][cam]) {
            let (a, b) = (self.ns[k][cam] as f64, next[cam] as f64);
            let w = ((n as f64 - a) / (b - a)).clamp(0., 1.);
            g = std::array::from_fn(|c| g[c] + (self.gain[k + 1][cam][c] - g[c]) * w);
        }
        (g, &self.shade[self.epoch[k]][cam])
    }

    /// Earliest time at which the correction of a frame was known (causal variants).
    pub fn available_at(&self, cam: usize, n: usize) -> f64 {
        self.ready[self.knot(cam, n)]
    }

    /// Colour factors on a 65x49 grid over the whole image.
    pub fn grid(&self, cam: usize, n: usize) -> ImgF {
        let (g, v) = self.params(cam, n);
        grid(g, v)
    }

    /// Correct colours (0..255) at original pixel positions of one frame.
    pub fn sample(&self, cam: usize, n: usize, uv: &[V2], rgb: &[[f64; 3]]) -> Vec<[f64; 3]> {
        let (g, v) = self.params(cam, n);
        let [w, h] = self.sizes[cam];
        uv.iter()
            .zip(rgb)
            .map(|(q, c)| {
                let f = factor(g, v, [q.x / w, q.y / h]);
                std::array::from_fn(|k| (c[k] * f[k]).clamp(0., 255.))
            })
            .collect()
    }

    /// Correct a full frame or a proportionally resized one.
    pub fn apply(&self, cam: usize, n: usize, m: &Rgb) -> Rgb {
        let f = resize_linear(&self.grid(cam, n), m.w, m.h);
        let mut o = Rgb::new(m.w, m.h, 3);
        o.data.par_iter_mut().zip(&m.data).zip(&f.data).with_min_len(1 << 14).for_each(|((o, p), f)| *o = (*p as f32 * f + 0.5) as u8);
        o
    }
}

/// exp(gain + shading), limited to a factor of about two.
pub fn factor(gain: [f64; 3], v: &Shade, u: [f64; 2]) -> [f64; 3] {
    let b = basis(u);
    std::array::from_fn(|c| (gain[c] + (0..BASIS).map(|i| b[i] * v[i][c]).sum::<f64>()).clamp(-0.65, 0.65).exp())
}

pub fn grid(gain: [f64; 3], v: &Shade) -> ImgF {
    let mut o = ImgF::new(65, 49, 3);
    for (i, p) in o.data.chunks_exact_mut(3).enumerate() {
        let f = factor(gain, v, [((i % 65) as f64 + 0.5) / 65., ((i / 65) as f64 + 0.5) / 49.]);
        p.copy_from_slice(&f.map(|x| x as f32));
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn corrections_interpolate_vanish_at_the_centre_and_survive_a_file() {
        assert!(basis([0.5, 0.5]).iter().all(|v| v.abs() < 1e-15));
        let mut p = Photometry {
            sizes: [[100., 50.]; 6],
            ns: vec![[0; 6], [10; 6]],
            t: vec![0., 1.],
            ready: vec![0.5, 1.5],
            gain: vec![[[0.; 3]; 6], [[0.2, 0.1, 0.]; 6]],
            shade: vec![[[[0.1; 3]; BASIS]; 6]],
            epoch: vec![0, 0],
            live: false,
        };
        let c = p.sample(2, 5, &[V2::new(50., 25.)], &[[100.; 3]])[0];
        assert!((c[0] - 100. * 0.1f64.exp()).abs() < 1e-9 && (c[2] - 100.).abs() < 1e-9);
        let m = Rgb::from_vec(100, 50, 3, vec![100; 15000]);
        assert_eq!(p.apply(2, 5, &m).px(50, 25)[0], 111);
        p.live = true;
        assert_eq!(p.params(2, 5).0, [0.; 3]);
        assert_eq!((p.available_at(2, 9), p.available_at(2, 10)), (0.5, 1.5));
        let ws = Space::new(std::env::temp_dir().join(format!("ds-photo-{}", std::process::id())));
        p.save(&ws, "live").unwrap();
        let q = Photometry::load(&ws, "live").unwrap();
        std::fs::remove_dir_all(&ws.root).unwrap();
        assert!(q.live && q.ns == p.ns && q.sizes == p.sizes && (q.gain[1][3][0] - 0.2).abs() < 1e-7 && (q.shade[0][5][32][2] - 0.1).abs() < 1e-7);
    }
}
