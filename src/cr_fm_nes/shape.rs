//! The restricted covariance `D (I + v vᵀ) D` and its natural gradient (Section III-B).

use alloc::vec::Vec;

use rand_core::Rng;

use super::params::real;
use crate::rng::standard_normal;

/// The covariance `D (I + v vᵀ) D` up to the step size.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Shape {
    /// The diagonal of `D`, positive.
    pub(super) scales: Vec<f64>,
    /// The vector `v`, zero until a direction is drawn.
    direction: Vec<f64>,
}

impl Shape {
    /// The identity, without a direction.
    pub(super) fn round(d: usize) -> Self {
        Self {
            scales: alloc::vec![1.0; d],
            direction: alloc::vec![0.0; d],
        }
    }

    /// Whether `v` is zero, where its gradient is not defined.
    pub(super) fn is_undirected(&self) -> bool {
        self.direction.iter().all(|&value| value == 0.0)
    }

    /// Draws `v` from a normal distribution with an expected squared length of one.
    pub(super) fn draw_direction<R: Rng + ?Sized>(&mut self, rng: &mut R) {
        let scale = 1.0 / libm::sqrt(real(self.direction.len()));
        for value in &mut self.direction {
            *value = scale * standard_normal(rng);
        }
    }

    /// The standard deviation of every variable.
    pub(super) fn deviations(&self) -> impl Iterator<Item = f64> + '_ {
        self.scales
            .iter()
            .zip(&self.direction)
            .map(|(scale, v)| scale * libm::sqrt(1.0 + v * v))
    }

    /// `‖v‖²` and `v / ‖v‖`.
    fn split_direction(&self) -> (f64, Vec<f64>) {
        let squared = dot(&self.direction, &self.direction);
        let length = libm::sqrt(squared);

        (squared, self.direction.iter().map(|v| v / length).collect())
    }

    /// Writes `(I + v vᵀ)^½ z` to `y`.
    pub(super) fn stretch(&self, z: &[f64], y: &mut [f64]) {
        let squared = dot(&self.direction, &self.direction);
        // (√(1 + ‖v‖²) - 1) / ‖v‖², which stays exact for a short v.
        let factor = dot(&self.direction, z) / (libm::sqrt(1.0 + squared) + 1.0);
        for ((y, z), v) in y.iter_mut().zip(z).zip(&self.direction) {
            *y = z + factor * v;
        }
    }

    /// Adds `direction` to `v`, multiplies every scale by one plus its entry in `scales`, and
    /// rescales `D` so that the determinant of the covariance is one.
    ///
    /// Does nothing if a scale would not stay positive: the step is too long to be trusted.
    pub(super) fn advance(&mut self, direction: &[f64], scales: &[f64]) {
        if !scales.iter().all(|change| 1.0 + change > 0.0) {
            return;
        }

        for (value, change) in self.direction.iter_mut().zip(direction) {
            *value += change;
        }
        for (value, change) in self.scales.iter_mut().zip(scales) {
            *value *= 1.0 + change;
        }

        let squared = dot(&self.direction, &self.direction);
        let logarithm = self
            .scales
            .iter()
            .map(|&scale| libm::log(scale))
            .sum::<f64>()
            + 0.5 * libm::log(1.0 + squared);
        let root = libm::exp(logarithm / real(self.scales.len()));
        for scale in &mut self.scales {
            *scale /= root;
        }
    }
}

/// The weighted sum of the natural gradients of the log density at several samples.
///
/// The paper computes `s` and `t` for every sample in five steps. The last three are linear in
/// both, so here the first two are summed over the samples and the rest is applied once.
pub(super) struct Gradient {
    /// `‖v‖²`.
    squared: f64,
    /// `v / ‖v‖`.
    unit: Vec<f64>,
    /// The sum of `s` after step 1.
    s: Vec<f64>,
    /// The sum of `t` after step 2.
    t: Vec<f64>,
}

impl Gradient {
    /// An empty sum for the distribution `shape`.
    pub(super) fn new(shape: &Shape) -> Self {
        let (squared, unit) = shape.split_direction();
        let d = unit.len();

        Self {
            squared,
            unit,
            s: alloc::vec![0.0; d],
            t: alloc::vec![0.0; d],
        }
    }

    /// Adds the sample `y = D⁻¹ (x - m) / σ` with a weight (steps 1 and 2).
    pub(super) fn add(&mut self, y: &[f64], weight: f64) {
        let gamma = 1.0 + self.squared;
        let along = dot(y, &self.unit);
        let cross = self.squared * along / gamma;
        let half = f64::midpoint(along * along, gamma);
        for (i, (y, u)) in y.iter().zip(&self.unit).enumerate() {
            self.s[i] += weight * (y * y - cross * y * u - 1.0);
            self.t[i] += weight * (along * y - half * u);
        }
    }

    /// The change of `v` and the relative change of `D` (steps 3 to 5, (25) and (26)).
    pub(super) fn natural(self) -> (Vec<f64>, Vec<f64>) {
        let Self {
            squared,
            unit,
            mut s,
            mut t,
        } = self;
        let gamma = 1.0 + squared;
        let fourth = squared * squared;
        let squares: Vec<f64> = unit.iter().map(|u| u * u).collect();
        let largest = squares.iter().copied().fold(0.0, f64::max);
        // How much of the dependence between v and D the metric keeps; less than all of it where
        // the exact one is close to singular.
        let alpha = (libm::sqrt(fourth + (2.0 * gamma - libm::sqrt(gamma)) / largest)
            / (2.0 + squared))
            .min(1.0);

        let along = dot(&unit, &t);
        for i in 0..s.len() {
            s[i] -=
                alpha / gamma * ((2.0 + squared) * unit[i] * t[i] - squared * along * squares[i]);
        }

        let b = 2.0 * alpha * alpha - (1.0 - alpha * alpha) * fourth / gamma;
        let h: Vec<f64> = squares
            .iter()
            .map(|square| 2.0 - (b + 2.0 * alpha * alpha) * square)
            .collect();
        let solved: Vec<f64> = squares
            .iter()
            .zip(&h)
            .map(|(square, h)| square / h)
            .collect();
        let correction = b * dot(&s, &solved) / (1.0 + b * dot(&squares, &solved));
        for i in 0..s.len() {
            s[i] = s[i] / h[i] - correction * solved[i];
        }

        let along = dot(&s, &squares);
        let length = libm::sqrt(squared);
        for i in 0..t.len() {
            t[i] -= alpha * ((2.0 + squared) * unit[i] * s[i] - along * unit[i]);
            t[i] /= length;
        }

        (t, s)
    }
}

/// The inner product of two vectors.
pub(super) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}
