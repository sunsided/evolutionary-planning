//! Quadratic models of the rollout cost around a plan, and what the sampler can learn from
//! them.

use alloc::vec::Vec;

use rand_core::Rng;

use super::matrix::Lower;
use super::{add, dot, real};
use crate::cmaes::eigen;
use crate::{Objective, sanitize, standard_normal};

/// A second-order model `g · (u - c) + ½ (u - c)ᵀ H (u - c)` of the rollout cost, up to a
/// constant.
///
/// It can come from the derivatives of a differentiable simulation, from a simplified model of
/// the task, or from rollouts ([`Model::estimate`]). Samples are corrected for what the model gets
/// wrong, so a poor model costs efficiency, not correctness.
#[derive(Debug, Clone, PartialEq)]
pub struct Model {
    /// The plan `c` that the model is built around.
    pub center: Vec<f64>,
    /// The gradient `g` of the cost at the centre.
    pub gradient: Vec<f64>,
    /// The symmetric Hessian `H` of the cost, row-major. It may be indefinite.
    pub hessian: Vec<f64>,
}

impl Model {
    /// Fits the model to `2 × pairs` evaluations of `objective`, at Gaussian noise of the given
    /// `deviations` (one per value of the plan) around `center`, without any gradients.
    ///
    /// The samples are drawn in pairs `±z`: the difference of a pair depends only on the
    /// gradient, its mean only on the Hessian, and both are fitted by least squares with the
    /// smallest derivatives that explain the costs. For a quadratic cost of `n` values the
    /// gradient is exact from `n` pairs on and the Hessian from `n (n + 1) / 2 + 1`; with fewer
    /// pairs both are too small rather than random. Pairs with a failed rollout are skipped.
    ///
    /// # Panics
    ///
    /// Panics if `pairs < 2`, the lengths differ, or a deviation is not positive.
    pub fn estimate<O, R>(
        objective: &mut O,
        center: &[f64],
        deviations: &[f64],
        pairs: usize,
        rng: &mut R,
    ) -> Self
    where
        O: Objective<Vec<f64>> + ?Sized,
        R: Rng + ?Sized,
    {
        assert!(pairs >= 2, "an estimate needs at least two pairs");
        assert_eq!(center.len(), deviations.len(), "one deviation per value");
        assert!(
            deviations.iter().all(|d| d.is_finite() && *d > 0.0),
            "deviations must be finite and positive"
        );

        let evaluated: Vec<Pair> = (0..pairs)
            .map(|_| Pair::evaluate(objective, center, deviations, rng))
            .filter(|pair| pair.plus.is_finite() && pair.minus.is_finite())
            .collect();

        Self::fit(&evaluated, center, deviations)
    }

    /// The estimate of [`Model::estimate`] from evaluated pairs; flat without any.
    ///
    /// With as many unknowns as `n²` and few pairs, the least squares are solved for one
    /// multiplier per pair: the derivatives are `Σ aᵢ zᵢ` and `2 Σ bᵢ zᵢ zᵢᵀ`.
    fn fit(pairs: &[Pair], center: &[f64], deviations: &[f64]) -> Self {
        let n = center.len();
        let mean = pairs.iter().map(Pair::mean).sum::<f64>() / real(pairs.len().max(1));
        let slopes = pairs.iter().map(|pair| 0.5 * (pair.plus - pair.minus));
        let bends = pairs.iter().map(|pair| pair.mean() - mean);
        let slopes = multipliers(pairs, slopes.collect(), |product| product);
        // The constant stands for the unknown cost at the centre.
        let constant = real(n * n);
        let bends = multipliers(pairs, bends.collect(), |product| {
            product * product + constant
        });

        let mut gradient = alloc::vec![0.0; n];
        let mut hessian = alloc::vec![0.0; n * n];
        for ((pair, slope), bend) in pairs.iter().zip(slopes).zip(bends) {
            let scaled: Vec<f64> = pair
                .noise
                .iter()
                .zip(deviations)
                .map(|(z, d)| z / d)
                .collect();
            for i in 0..n {
                gradient[i] += slope * scaled[i];
                for j in 0..=i {
                    hessian[i * n + j] += 2.0 * bend * scaled[i] * scaled[j];
                }
            }
        }
        // Large multipliers cancel in the sums; mirroring keeps the rounding symmetric.
        for i in 0..n {
            for j in 0..i {
                hessian[j * n + i] = hessian[i * n + j];
            }
        }

        Self {
            center: center.to_vec(),
            gradient,
            hessian,
        }
    }

    /// The gradient of the model at `plan`.
    pub(super) fn gradient_at(&self, plan: &[f64]) -> Vec<f64> {
        let n = plan.len();
        let offset: Vec<f64> = plan.iter().zip(&self.center).map(|(u, c)| u - c).collect();

        (0..n)
            .map(|i| self.gradient[i] + dot(&self.hessian[i * n..(i + 1) * n], &offset))
            .collect()
    }
}

/// Solves `(K + ε I) a = targets` for the matrix `K` of `kernel(zᵢ · zⱼ)` over the noise of the
/// pairs: the multipliers of a ridge regression on the features that `kernel` stands for.
fn multipliers(pairs: &[Pair], targets: Vec<f64>, kernel: impl Fn(f64) -> f64) -> Vec<f64> {
    /// The ridge `ε` as a fraction of the mean diagonal entry: enough to factorise a matrix of
    /// low rank, too little to bias the solution.
    const RIDGE: f64 = 1e-8;

    let n = pairs.len();
    let mut matrix: Vec<f64> = (0..n * n)
        .map(|at| kernel(dot(&pairs[at / n].noise, &pairs[at % n].noise)))
        .collect();
    let trace: f64 = (0..n).map(|i| matrix[i * n + i]).sum();
    for i in 0..n {
        matrix[i * n + i] += RIDGE * trace / real(n);
    }

    let mut solution = targets;
    if let Some(factor) = Lower::cholesky(&matrix, n) {
        factor.solve(&mut solution, 0, 1);
        factor.solve_transposed(&mut solution, 0, 1);
    }

    solution
}

/// The costs of two plans mirrored at the centre.
struct Pair {
    /// The standard normal noise of the first plan; the second one has its negative.
    noise: Vec<f64>,
    /// The cost of `center + σ z`.
    plus: f64,
    /// The cost of `center - σ z`.
    minus: f64,
}

impl Pair {
    /// Draws and evaluates one pair around `center`.
    fn evaluate<O, R>(objective: &mut O, center: &[f64], deviations: &[f64], rng: &mut R) -> Self
    where
        O: Objective<Vec<f64>> + ?Sized,
        R: Rng + ?Sized,
    {
        let noise: Vec<f64> = center.iter().map(|_| standard_normal(rng)).collect();
        let mut cost = |sign: f64| {
            let mut plan: Vec<f64> = noise
                .iter()
                .zip(deviations)
                .map(|(z, d)| sign * z * d)
                .collect();
            add(&mut plan, center);
            sanitize(objective.evaluate(&plan))
        };
        let (plus, minus) = (cost(1.0), cost(-1.0));

        Self { noise, plus, minus }
    }

    /// The mean cost of the pair.
    fn mean(&self) -> f64 {
        f64::midpoint(self.plus, self.minus)
    }
}

/// How [`Mppi::replan`](super::Mppi::replan) uses an estimated [`Model`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelUse {
    /// Shape the noise with [`optimal_covariance`], as in CoVO-MPC (Yi et al., 2024).
    ///
    /// The estimate can cost more rollouts than the better noise saves. If the Hessian is known
    /// or changes little between periods, compute the covariance from it instead.
    Covariance,
    /// Solve the model exactly and sample only what it misses, as in variance-reduced MPPI
    /// (Schramm et al., 2026): see [`Mppi::ask_with_model`](super::Mppi::ask_with_model).
    Proposal,
}

/// Estimating a [`Model`] from rollouts before every update.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Curvature {
    /// What to do with the model.
    pub usage: ModelUse,
    /// Mirrored pairs of rollouts per estimate, at least `2`. They come on top of
    /// [`Config::samples`](super::Config::samples).
    pub pairs: usize,
    /// The deviation of those rollouts as a multiple of [`Config::sigma`](super::Config::sigma),
    /// positive. Deviations that a guide or the variance momentum fitted do not change it: the
    /// fit is in units of the controls, so the model is valid for any sampler.
    pub spread: f64,
    /// The weight in `[0, 1)` of the previous Hessian in the new one, which averages the noise of
    /// the estimates over several updates. It moves forward with the plan.
    pub smoothing: f64,
}

impl Default for Curvature {
    /// [`ModelUse::Proposal`], 128 pairs with the deviations of the sampler, smoothing `0.8`.
    fn default() -> Self {
        Self {
            usage: ModelUse::Proposal,
            pairs: 128,
            spread: 1.0,
            smoothing: 0.8,
        }
    }
}

impl Curvature {
    /// Checks every documented range.
    ///
    /// # Panics
    ///
    /// Panics if a parameter is out of range.
    pub(super) fn validate(&self) {
        assert!(self.pairs >= 2, "an estimate needs at least two pairs");
        assert!(
            self.spread.is_finite() && self.spread > 0.0,
            "the spread must be finite and positive"
        );
        assert!(
            (0.0..1.0).contains(&self.smoothing),
            "the smoothing must be in [0, 1)"
        );
    }
}

/// The sampling covariance `(α √det D)^(1/n) D^(-1/2)` that contracts MPPI fastest onto the
/// optimum of a cost with the row-major Hessian `D`, among all covariances of determinant `α`
/// (CoVO-MPC, Yi et al., 2024): wide where the cost is flat, narrow where it is steep. The
/// determinant is that of independent noise with the given `deviation`, `α = deviation²ⁿ`.
///
/// Eigenvalues below a millionth of the largest one, negative ones included, are raised to it;
/// a Hessian without positive curvature gives independent noise.
///
/// To compute the covariance once for a whole task, pass it to
/// [`Mppi::set_covariance`](super::Mppi::set_covariance) every period; to estimate it from
/// rollouts, use [`ModelUse::Covariance`].
///
/// # Panics
///
/// Panics if `hessian` is not a finite square matrix, or `deviation` is not positive.
#[must_use]
pub fn optimal_covariance(hessian: &[f64], deviation: f64) -> Vec<f64> {
    let n = hessian.len().isqrt();
    assert_eq!(n * n, hessian.len(), "the Hessian must be square");
    assert!(
        hessian.iter().all(|h| h.is_finite()) && deviation.is_finite() && deviation > 0.0,
        "the Hessian and the deviation must be finite, the deviation positive"
    );

    let eigen = eigen::decompose(hessian, n);
    let largest = eigen.values.iter().copied().fold(0.0, f64::max);
    let curvatures: Vec<f64> = eigen
        .values
        .iter()
        .map(|&value| {
            if largest > 0.0 {
                value.max(1e-6 * largest)
            } else {
                1.0
            }
        })
        .collect();
    let mean_log = curvatures.iter().map(|&d| libm::log(d)).sum::<f64>() / real(n);
    let variances: Vec<f64> = curvatures
        .iter()
        .map(|&d| deviation * deviation * libm::exp(0.5 * (mean_log - libm::log(d))))
        .collect();

    (0..n * n)
        .map(|at| {
            let (i, j) = (at / n, at % n);
            (0..n)
                .map(|k| eigen.vectors[i * n + k] * variances[k] * eigen.vectors[j * n + k])
                .sum()
        })
        .collect()
}

/// The Hessian of the plan one step later: every step takes the curvature of the next one, and
/// the repeated last step that of the last.
pub(super) fn shift_hessian(hessian: &[f64], n: usize, per_step: usize) -> Vec<f64> {
    let from = |i: usize| if i + per_step < n { i + per_step } else { i };

    (0..n * n)
        .map(|at| hessian[from(at / n) * n + from(at % n)])
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SplitMix64;

    /// The closed form for a diagonal Hessian, `√(16 · 1) = 4`: variances `σ² · 2 / √d`, with the
    /// determinant of independent noise.
    #[test]
    fn optimal_covariance_by_hand() {
        let covariance = optimal_covariance(&[16.0, 0.0, 0.0, 1.0], 0.5);
        for (actual, expected) in covariance.iter().zip([0.125, 0.0, 0.0, 0.5]) {
            assert!((actual - expected).abs() < 1e-12, "{covariance:?}");
        }

        let flat = optimal_covariance(&[-1.0, 0.0, 0.0, -2.0], 0.5);
        assert!((flat[0] - 0.25).abs() < 1e-12 && (flat[3] - 0.25).abs() < 1e-12);
    }

    /// Five pairs determine the derivatives of a quadratic cost of two values, and a failed
    /// rollout only costs its pair.
    #[test]
    fn estimate_matches_the_derivatives() {
        let (a, b, c) = (3.0, -1.0, 0.5);
        let mut evaluations = 0;
        let mut cost = |u: &Vec<f64>| {
            evaluations += 1;
            if evaluations == 5 {
                return f64::NAN;
            }
            7.0 + 2.0 * u[0] + 0.5 * a * u[0] * u[0] + b * u[0] * u[1] + 0.5 * c * u[1] * u[1]
        };
        let mut rng = SplitMix64::new(5);
        let model = Model::estimate(&mut cost, &[0.2, 0.4], &[0.5, 0.8], 6, &mut rng);

        let expected = [2.0 + 0.2 * a + 0.4 * b, 0.2 * b + 0.4 * c, a, b, b, c];
        let actual = [model.gradient, model.hessian].concat();
        for (x, y) in actual.iter().zip(expected) {
            assert!((x - y).abs() < 1e-3, "{actual:?} vs {expected:?}");
        }
        assert_eq!(evaluations, 12);
    }

    /// Shifting moves the curvature with its step.
    #[test]
    fn shifted_hessian() {
        let hessian = [1.0, 2.0, 3.0, 2.0, 4.0, 5.0, 3.0, 5.0, 6.0];
        assert_eq!(
            shift_hessian(&hessian, 3, 1),
            [4.0, 5.0, 5.0, 5.0, 6.0, 6.0, 5.0, 6.0, 6.0]
        );
    }
}
