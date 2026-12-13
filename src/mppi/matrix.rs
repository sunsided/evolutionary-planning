//! Lower-triangular factors of covariance matrices: the few dense operations the samplers need.

use alloc::vec::Vec;

/// A lower-triangular row-major matrix `L` with a positive diagonal.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Lower {
    /// The number of rows and columns.
    n: usize,
    /// The entries, row-major; those above the diagonal are zero.
    entries: Vec<f64>,
}

impl Lower {
    /// The Cholesky factor `L` of the symmetric row-major matrix `L Lᵀ` (only its lower triangle
    /// is read), or `None` if the matrix is not positive definite.
    pub(crate) fn cholesky(matrix: &[f64], n: usize) -> Option<Self> {
        debug_assert_eq!(matrix.len(), n * n);
        let mut l = alloc::vec![0.0; n * n];
        for i in 0..n {
            for j in 0..=i {
                let known: f64 = (0..j).map(|k| l[i * n + k] * l[j * n + k]).sum();
                let rest = matrix[i * n + j] - known;
                if i != j {
                    l[i * n + j] = rest / l[j * n + j];
                } else if rest > 0.0 && rest.is_finite() {
                    l[i * n + i] = libm::sqrt(rest);
                } else {
                    return None;
                }
            }
        }

        Some(Self { n, entries: l })
    }

    /// An upper bound of the largest eigenvalue of `L Lᵀ`: its largest sum of absolute values in a
    /// row. `1` for the identity.
    pub(crate) fn gain(&self) -> f64 {
        let entry = |i: usize, j: usize| -> f64 {
            let row = |at: usize| &self.entries[at * self.n..=at * self.n + i.min(j)];
            row(i).iter().zip(row(j)).map(|(a, b)| a * b).sum()
        };

        (0..self.n)
            .map(|i| (0..self.n).map(|j| entry(i, j).abs()).sum())
            .fold(0.0, f64::max)
    }

    /// Replaces `x` by `L x`, where `x` is the sub-vector of `values` at `offset + k * stride`.
    pub(crate) fn multiply(&self, values: &mut [f64], offset: usize, stride: usize) {
        for i in (0..self.n).rev() {
            let row = &self.entries[i * self.n..=i * self.n + i];
            values[offset + i * stride] = row
                .iter()
                .enumerate()
                .map(|(k, l)| l * values[offset + k * stride])
                .sum();
        }
    }

    /// Replaces `x` by `Lᵀ x`, addressed as in [`Lower::multiply`].
    pub(crate) fn multiply_transposed(&self, values: &mut [f64], offset: usize, stride: usize) {
        for i in 0..self.n {
            values[offset + i * stride] = (i..self.n)
                .map(|k| self.entries[k * self.n + i] * values[offset + k * stride])
                .sum();
        }
    }

    /// Replaces `x` by `L⁻¹ x`, addressed as in [`Lower::multiply`].
    pub(crate) fn solve(&self, values: &mut [f64], offset: usize, stride: usize) {
        for i in 0..self.n {
            let known: f64 = (0..i)
                .map(|k| self.entries[i * self.n + k] * values[offset + k * stride])
                .sum();
            let at = offset + i * stride;
            values[at] = (values[at] - known) / self.entries[i * self.n + i];
        }
    }

    /// Replaces `x` by `L⁻ᵀ x`, addressed as in [`Lower::multiply`].
    pub(crate) fn solve_transposed(&self, values: &mut [f64], offset: usize, stride: usize) {
        for i in (0..self.n).rev() {
            let known: f64 = (i + 1..self.n)
                .map(|k| self.entries[k * self.n + i] * values[offset + k * stride])
                .sum();
            let at = offset + i * stride;
            values[at] = (values[at] - known) / self.entries[i * self.n + i];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A hand-computed factor, its products and solves on a strided sub-vector, and the refusal
    /// of an indefinite matrix.
    #[test]
    fn factor_multiply_and_solve() {
        let l = Lower::cholesky(&[4.0, 2.0, 2.0, 5.0], 2).expect("positive definite");
        assert_eq!(l.entries, [2.0, 0.0, 1.0, 2.0]);
        assert!((l.gain() - 7.0).abs() < 1e-12);

        let mut x = [9.0, 1.0, 9.0, 3.0];
        l.multiply(&mut x, 1, 2);
        assert_eq!(x, [9.0, 2.0, 9.0, 7.0]);
        l.solve(&mut x, 1, 2);
        assert_eq!(x, [9.0, 1.0, 9.0, 3.0]);
        l.solve_transposed(&mut x, 1, 2);
        assert_eq!(x, [9.0, -0.25, 9.0, 1.5]);

        l.multiply_transposed(&mut x, 1, 2);
        assert_eq!(x, [9.0, 1.0, 9.0, 3.0]);

        assert_eq!(Lower::cholesky(&[1.0, 2.0, 2.0, 1.0], 2), None);
    }
}
