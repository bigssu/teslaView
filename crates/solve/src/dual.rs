//! Forward-mode automatic differentiation.
use std::ops::{Add, Div, Mul, Neg, Sub};

pub trait Real:
    Copy
    + Neg<Output = Self>
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Add<f64, Output = Self>
    + Sub<f64, Output = Self>
    + Mul<f64, Output = Self>
    + Div<f64, Output = Self>
{
    fn c(v: f64) -> Self;
    fn value(self) -> f64;
    fn sin_cos(self) -> (Self, Self);
    fn sqrt(self) -> Self;
    fn atan2(self, x: Self) -> Self;
}

impl Real for f64 {
    fn c(v: f64) -> f64 {
        v
    }
    fn value(self) -> f64 {
        self
    }
    fn sin_cos(self) -> (f64, f64) {
        f64::sin_cos(self)
    }
    fn sqrt(self) -> f64 {
        f64::sqrt(self)
    }
    fn atan2(self, x: f64) -> f64 {
        f64::atan2(self, x)
    }
}

/// Value and derivatives with respect to N parameters.
#[derive(Clone, Copy, Debug)]
pub struct Dual<const N: usize> {
    pub v: f64,
    pub d: [f64; N],
}

impl<const N: usize> Dual<N> {
    pub fn var(v: f64, i: usize) -> Self {
        let mut d = [0.; N];
        d[i] = 1.;
        Self { v, d }
    }
    /// f(self) given f and f' at self.
    #[inline(always)]
    fn chain(self, v: f64, k: f64) -> Self {
        Self { v, d: self.d.map(|a| a * k) }
    }
    /// v with gradient a self' + b o'.
    #[inline(always)]
    fn mix(self, o: Self, v: f64, a: f64, b: f64) -> Self {
        Self { v, d: std::array::from_fn(|i| self.d[i] * a + o.d[i] * b) }
    }
}

macro_rules! ops {
    ($t:ident, $f:ident, |$a:ident, $b:ident| $dual:expr, |$c:ident, $s:ident| $scalar:expr) => {
        impl<const N: usize> $t for Dual<N> {
            type Output = Self;
            #[inline(always)]
            fn $f(self, o: Self) -> Self {
                let ($a, $b) = (self, o);
                $dual
            }
        }
        impl<const N: usize> $t<f64> for Dual<N> {
            type Output = Self;
            #[inline(always)]
            fn $f(self, o: f64) -> Self {
                let ($c, $s) = (self, o);
                $scalar
            }
        }
    };
}
ops!(Add, add, |a, b| a.mix(b, a.v + b.v, 1., 1.), |a, s| Dual { v: a.v + s, d: a.d });
ops!(Sub, sub, |a, b| a.mix(b, a.v - b.v, 1., -1.), |a, s| Dual { v: a.v - s, d: a.d });
ops!(Mul, mul, |a, b| a.mix(b, a.v * b.v, b.v, a.v), |a, s| a.chain(a.v * s, s));
ops!(Div, div, |a, b| a.mix(b, a.v / b.v, 1. / b.v, -a.v / (b.v * b.v)), |a, s| a.chain(a.v / s, 1. / s));

impl<const N: usize> Neg for Dual<N> {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        self.chain(-self.v, -1.)
    }
}

impl<const N: usize> Real for Dual<N> {
    fn c(v: f64) -> Self {
        Self { v, d: [0.; N] }
    }
    fn value(self) -> f64 {
        self.v
    }
    fn sin_cos(self) -> (Self, Self) {
        let (s, c) = self.v.sin_cos();
        (self.chain(s, c), self.chain(c, -s))
    }
    fn sqrt(self) -> Self {
        let r = self.v.sqrt();
        self.chain(r, 0.5 / r)
    }
    fn atan2(self, x: Self) -> Self {
        let n = self.v * self.v + x.v * x.v;
        self.mix(x, self.v.atan2(x.v), x.v / n, -self.v / n)
    }
}

/// Rotate `p` by the axis-angle vector `w`.
pub fn rotate<T: Real>(w: [T; 3], p: [T; 3]) -> [T; 3] {
    let cross = |a: [T; 3], b: [T; 3]| {
        [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
    };
    let t2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
    if t2.value() > f64::EPSILON {
        let t = t2.sqrt();
        let (s, c) = t.sin_cos();
        let k = [w[0] / t, w[1] / t, w[2] / t];
        let kp = cross(k, p);
        let m = (k[0] * p[0] + k[1] * p[1] + k[2] * p[2]) * (-c + 1.);
        std::array::from_fn(|i| p[i] * c + kp[i] * s + k[i] * m)
    } else {
        // Series, so that the derivative at zero rotation is right.
        let wp = cross(w, p);
        std::array::from_fn(|i| p[i] + wp[i])
    }
}
