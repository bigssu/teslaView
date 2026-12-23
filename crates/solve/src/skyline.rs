//! Cholesky factorisation of a symmetric positive definite matrix stored by rows from the first
//! non-zero to the diagonal. Time-ordered knots give a narrow band, and dense parameters placed
//! last give full rows only at the end, so no fill-reducing ordering is needed.
use anyhow::{ensure, Result};

pub struct Skyline {
    pub start: Vec<usize>,
    /// Row i holds columns start[i]..=i.
    pub rows: Vec<Vec<f64>>,
}

/// Eight independent sums, which the compiler turns into two AVX registers.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut s = [0.; 8];
    let (x, y) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: f64 = x.remainder().iter().zip(y.remainder()).map(|(p, q)| p * q).sum();
    for (p, q) in x.zip(y) {
        for i in 0..8 {
            s[i] += p[i] * q[i];
        }
    }
    s.iter().sum::<f64>() + tail
}

impl Skyline {
    pub fn zeros(start: Vec<usize>) -> Self {
        let rows = start.iter().enumerate().map(|(i, &s)| vec![0.; i + 1 - s]).collect();
        Self { start, rows }
    }

    /// Entry (i, j), j <= i, inside the profile.
    pub fn at(&mut self, i: usize, j: usize) -> &mut f64 {
        &mut self.rows[i][j - self.start[i]]
    }

    /// In-place factorisation A = L L^T.
    pub fn factor(&mut self) -> Result<()> {
        for i in 0..self.rows.len() {
            let (done, rest) = self.rows.split_at_mut(i);
            let row = &mut rest[0];
            let s = self.start[i];
            for j in s..i {
                let sj = self.start[j];
                let k = s.max(sj);
                let sum = dot(&row[k - s..j - s], &done[j][k - sj..j - sj]);
                row[j - s] = (row[j - s] - sum) / done[j][j - sj];
            }
            let d = row[i - s] - dot(&row[..i - s], &row[..i - s]);
            ensure!(d > 0. && d.is_finite(), "matrix is not positive definite at row {i}");
            row[i - s] = d.sqrt();
        }
        Ok(())
    }

    /// Solve A x = b with the factorised matrix.
    pub fn solve(&self, b: &mut [f64]) {
        for (i, row) in self.rows.iter().enumerate() {
            let n = row.len() - 1;
            b[i] = (b[i] - dot(&row[..n], &b[self.start[i]..i])) / row[n];
        }
        for (i, row) in self.rows.iter().enumerate().rev() {
            let n = row.len() - 1;
            b[i] /= row[n];
            let v = b[i];
            for (x, l) in b[self.start[i]..i].iter_mut().zip(row) {
                *x -= l * v;
            }
        }
    }
}
