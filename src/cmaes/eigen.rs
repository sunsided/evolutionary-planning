//! The symmetric eigendecomposition behind CMA-ES: Householder reduction to tridiagonal form,
//! then QL iterations with implicit shifts (the EISPACK routines `tred2` and `tql2`, after
//! Bowdler, Martin, Reinsch and Wilkinson 1968).
//!
//! With up to about 200 variables CMA-ES decomposes in every generation, see
//! [`super::Parameters::eigen_interval`], which is most of its running time there.
//! Both steps need `O(n³)` operations, a fraction of those of the simpler Jacobi method. The work
//! matrix holds the vectors as rows, so that all inner loops run over adjacent numbers.

use alloc::vec::Vec;

/// The result of decomposing a symmetric matrix `C = B diag(values) Bᵀ`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Eigen {
    /// The eigenvalues, unsorted, in the order of the columns of `vectors`.
    pub(crate) values: Vec<f64>,
    /// The orthonormal eigenvectors as the columns of a row-major `n × n` matrix.
    pub(crate) vectors: Vec<f64>,
}

/// Decomposes the symmetric row-major `n × n` matrix `matrix` (only its upper triangle is
/// read). If it has an entry that is not finite, the values are `NaN` and the vectors those of the
/// identity.
pub(crate) fn decompose(matrix: &[f64], n: usize) -> Eigen {
    if matrix.iter().any(|value| !value.is_finite()) {
        return Eigen {
            values: alloc::vec![f64::NAN; n],
            vectors: identity(n),
        };
    }

    let mut work = Tridiagonal::reduce(matrix, n);
    work.accumulate();
    work.diagonalise();

    Eigen {
        values: work.diagonal,
        vectors: transpose(&work.rows, n),
    }
}

/// A symmetric matrix on its way to diagonal form.
struct Tridiagonal {
    /// The dimension.
    n: usize,
    /// The transformation so far, one basis vector per row. During the reduction its first rows
    /// hold the part of the matrix that is not reduced yet, the others the reflections.
    rows: Vec<f64>,
    /// The diagonal, in the end the eigenvalues.
    diagonal: Vec<f64>,
    /// The elements next to the diagonal; `off[i]` is between `i - 1` and `i` after the
    /// reduction, between `i` and `i + 1` during the iterations.
    off: Vec<f64>,
}

impl Tridiagonal {
    /// Reduces `matrix` to tridiagonal form by one reflection per row, from the last one up.
    fn reduce(matrix: &[f64], n: usize) -> Self {
        let mut this = Self {
            n,
            rows: matrix.to_vec(),
            diagonal: (0..n).map(|j| matrix[j * n + n - 1]).collect(),
            off: alloc::vec![0.0; n],
        };
        for i in (1..n).rev() {
            let scale: f64 = this.diagonal[..i].iter().map(|value| value.abs()).sum();
            let length = if scale == 0.0 {
                this.skip(i);
                0.0
            } else {
                this.reflect(i, scale)
            };
            this.diagonal[i] = length;
        }

        this
    }

    /// Row `i` is reduced already: moves on to the next one.
    fn skip(&mut self, i: usize) {
        let n = self.n;
        self.off[i] = self.diagonal[i - 1];
        for j in 0..i {
            self.diagonal[j] = self.rows[j * n + i - 1];
            self.rows[j * n + i] = 0.0;
            self.rows[i * n + j] = 0.0;
        }
    }

    /// Eliminates row `i`, which is in `diagonal[..i]` and whose absolute values sum to `scale`,
    /// and applies the reflection to the rest of the matrix. Returns half the squared length of
    /// the reflection vector.
    #[expect(
        clippy::many_single_char_names,
        reason = "the names of the published routine"
    )]
    fn reflect(&mut self, i: usize, scale: f64) -> f64 {
        let n = self.n;
        let (vector, _) = self.diagonal.split_at_mut(i);
        let mut h = 0.0;
        for value in &mut *vector {
            *value /= scale;
            h += *value * *value;
        }

        let last = vector[i - 1];
        let pivot = -libm::copysign(libm::sqrt(h), last);
        self.off[i] = scale * pivot;
        h -= last * pivot;
        vector[i - 1] = last - pivot;

        // `off[..i]` becomes the matrix times the vector, of which only a triangle is stored.
        let (product, _) = self.off.split_at_mut(i);
        product.fill(0.0);
        for j in 0..i {
            let row = &self.rows[j * n..j * n + i];
            let factor = vector[j];
            let mut sum = product[j] + row[j] * factor;
            for k in j + 1..i {
                sum += row[k] * vector[k];
                product[k] += row[k] * factor;
            }
            product[j] = sum;
        }

        self.rows[i * n..i * n + i].copy_from_slice(vector);
        let along: f64 = product.iter().zip(&*vector).map(|(p, v)| p / h * v).sum();
        for (p, v) in product.iter_mut().zip(&*vector) {
            *p = *p / h - along / (h + h) * v;
        }
        for j in 0..i {
            let (v, p) = (vector[j], product[j]);
            let row = &mut self.rows[j * n..=j * n + i];
            for k in j..i {
                row[k] -= v * product[k] + p * vector[k];
            }
            vector[j] = row[i - 1];
            row[i] = 0.0;
        }

        h
    }

    /// Multiplies the reflections, so that `rows` becomes the basis of the tridiagonal form.
    fn accumulate(&mut self) {
        let n = self.n;
        for i in 0..n - 1 {
            self.rows[i * n + n - 1] = self.rows[i * n + i];
            self.rows[i * n + i] = 1.0;
            let h = self.diagonal[i + 1];
            let (done, rest) = self.rows.split_at_mut((i + 1) * n);
            let reflection = &mut rest[..=i];
            if h != 0.0 {
                for row in done.chunks_exact_mut(n) {
                    let row = &mut row[..=i];
                    let along = dot(reflection, row) / h;
                    for (value, v) in row.iter_mut().zip(&*reflection) {
                        *value -= along * v;
                    }
                }
            }
            reflection.fill(0.0);
        }

        for j in 0..n {
            self.diagonal[j] = self.rows[j * n + n - 1];
            self.rows[j * n + n - 1] = 0.0;
        }
        self.rows[n * n - 1] = 1.0;
    }

    /// Finds the eigenvalues one by one and rotates the basis along.
    fn diagonalise(&mut self) {
        let n = self.n;
        self.off.rotate_left(1);
        self.off[n - 1] = 0.0;
        let mut shift = 0.0;
        let mut size: f64 = 0.0;
        for l in 0..n {
            size = size.max(self.diagonal[l].abs() + self.off[l].abs());
            let negligible = f64::EPSILON * size;
            // Two or three iterations are usual; the limit only guards against rounding.
            for _ in 0..50 {
                if self.off[l].abs() <= negligible {
                    break;
                }
                let end = (l..n - 1)
                    .find(|&m| self.off[m].abs() <= negligible)
                    .unwrap_or(n - 1);
                shift += self.shift(l);
                self.sweep(l, end);
            }
            self.diagonal[l] += shift;
            self.off[l] = 0.0;
        }
    }

    /// Subtracts an estimate of the eigenvalue `l` from the diagonal and returns it.
    fn shift(&mut self, l: usize) -> f64 {
        let (first, off) = (self.diagonal[l], self.off[l]);
        let p = (self.diagonal[l + 1] - first) / (2.0 * off);
        let r = p + libm::copysign(libm::hypot(p, 1.0), p);
        self.diagonal[l] = off / r;
        self.diagonal[l + 1] = off * r;
        let shift = first - self.diagonal[l];
        for value in &mut self.diagonal[l + 2..] {
            *value -= shift;
        }

        shift
    }

    /// One QL iteration on the block from `l` to `end`, as plane rotations from its end up.
    #[expect(
        clippy::many_single_char_names,
        reason = "the names of the published routine"
    )]
    fn sweep(&mut self, l: usize, end: usize) {
        let n = self.n;
        let (next_diagonal, next_off) = (self.diagonal[l + 1], self.off[l + 1]);
        let mut p = self.diagonal[end];
        let (mut c, mut c2, mut c3) = (1.0, 1.0, 1.0);
        let (mut s, mut s2) = (0.0, 0.0);
        for i in (l..end).rev() {
            (c3, c2, s2) = (c2, c, s);
            let g = c * self.off[i];
            let h = c * p;
            let r = libm::hypot(p, self.off[i]);
            self.off[i + 1] = s * r;
            s = self.off[i] / r;
            c = p / r;
            p = c * self.diagonal[i] - s * g;
            self.diagonal[i + 1] = h + s * (c * g + s * self.diagonal[i]);

            let (upper, lower) = self.rows[i * n..(i + 2) * n].split_at_mut(n);
            for (a, b) in upper.iter_mut().zip(lower) {
                (*a, *b) = (c * *a - s * *b, s * *a + c * *b);
            }
        }

        p = -s * s2 * c3 * next_off * self.off[l] / next_diagonal;
        self.off[l] = s * p;
        self.diagonal[l] = c * p;
    }
}

/// The inner product of two vectors.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// The transpose of a row-major `n × n` matrix.
fn transpose(a: &[f64], n: usize) -> Vec<f64> {
    let mut out = alloc::vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            out[j * n + i] = a[i * n + j];
        }
    }

    out
}

/// The `n × n` identity, row-major.
pub(crate) fn identity(n: usize) -> Vec<f64> {
    let mut m = alloc::vec![0.0; n * n];
    for i in 0..n {
        m[i * n + i] = 1.0;
    }

    m
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    /// Asserts `C b_i = λ_i b_i` and `Bᵀ B = I` up to rounding, relative to the largest
    /// eigenvalue.
    fn assert_decomposes(matrix: &[f64], n: usize) {
        let eigen = decompose(matrix, n);
        let size = eigen.values.iter().fold(1e-300, |a: f64, b| a.max(b.abs()));
        let columns = transpose(&eigen.vectors, n);
        for i in 0..n {
            let b = &columns[i * n..(i + 1) * n];
            for row in 0..n {
                let cb: f64 = (0..n)
                    .map(|k| matrix[row.min(k) * n + row.max(k)] * b[k])
                    .sum();
                let error = (cb - eigen.values[i] * b[row]).abs();
                assert!(error < 1e-13 * size, "n = {n}, pair {i}: {error}");
            }
            for j in 0..n {
                let expected = if i == j { 1.0 } else { 0.0 };
                let product = dot(b, &columns[j * n..(j + 1) * n]);
                assert!((product - expected).abs() < 1e-13, "n = {n}: {product}");
            }
        }
    }

    proptest! {
        /// Random symmetric matrices; what is below the diagonal does not matter.
        #[test]
        fn decomposes_symmetric_matrices(
            n in 1usize..9,
            entries in proptest::collection::vec(-10.0f64..10.0, 64),
        ) {
            assert_decomposes(&entries[..n * n], n);
        }

        /// Entries of very different size and many zeros, which make matrices that are reduced
        /// already, singular or with repeated eigenvalues.
        #[test]
        fn decomposes_badly_scaled_matrices(
            n in 1usize..9,
            entries in proptest::collection::vec(
                prop_oneof![Just(0.0), Just(1.0), (-1.0f64..1.0), (-1e-9f64..1e-9), (-1e9f64..1e9)],
                64,
            ),
        ) {
            assert_decomposes(&entries[..n * n], n);
        }
    }

    /// The second-difference matrix has the eigenvalues `2 - 2 cos(π k / (n + 1))`.
    #[test]
    fn many_variables() {
        let n: u32 = 100;
        let size = n as usize;
        let mut matrix = alloc::vec![0.0; size * size];
        for i in 0..size {
            matrix[i * size + i] = 2.0;
            if i + 1 < size {
                matrix[i * size + i + 1] = -1.0;
            }
        }
        assert_decomposes(&matrix, size);

        let mut values = decompose(&matrix, size).values;
        values.sort_by(f64::total_cmp);
        for (k, value) in (1..=n).zip(values) {
            let angle = core::f64::consts::PI * f64::from(k) / f64::from(n + 1);
            assert!((value - (2.0 - 2.0 * libm::cos(angle))).abs() < 1e-13);
        }
    }

    /// A diagonal matrix is its own decomposition.
    #[test]
    fn diagonal_is_trivial() {
        let eigen = decompose(&[3.0, 0.0, 0.0, 5.0], 2);

        assert_eq!(eigen.values, [3.0, 5.0]);
        assert_eq!(eigen.vectors, identity(2));
    }

    /// A matrix that overflowed ends the search instead of looping or panicking.
    #[test]
    fn not_finite() {
        for bad in [f64::NAN, f64::INFINITY] {
            let eigen = decompose(&[1.0, bad, bad, 1.0], 2);

            assert!(eigen.values.iter().all(|value| value.is_nan()));
            assert_eq!(eigen.vectors, identity(2));
        }
    }
}
