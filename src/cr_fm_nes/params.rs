//! The constants of CR-FM-NES: weights, learning rates and cumulation factors, from the paper and,
//! where it refers to them, from FM-NES (Nomura and Ono 2021) and DX-NES-IC (Fukushima et al.
//! 2011).

use alloc::vec::Vec;

/// The constants for `d` variables and `λ` samples.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Parameters {
    /// The number of variables `d`.
    pub(super) d: usize,
    /// The population size `λ`, even.
    pub(super) lambda: usize,
    /// The weights by rank (3), best first; they sum to zero.
    pub(super) rank_weights: Vec<f64>,
    /// The variance effective selection mass `μ_eff` (5).
    pub(super) mu_eff: f64,
    /// The cumulation factor of the step-size path, `c_σ` (2).
    pub(super) c_sigma: f64,
    /// The cumulation factor of the rank-one path, `c_c`, as in CMA-ES.
    pub(super) c_c: f64,
    /// The learning rate of the rank-one update, `c_1` (29). The formula is negative below five
    /// variables; it is `0` there.
    pub(super) c_1: f64,
    /// The learning rate of `v` and `D`, `η_B` (31).
    pub(super) eta_b: f64,
    /// The expected length of a standard normal vector, `Υ`.
    pub(super) chi: f64,
    /// The exponent `α` of the distance weights (7).
    alpha: f64,
}

impl Parameters {
    /// The default population size (32): `4 + ⌊3 ln d⌋`, one more if that is odd.
    pub(super) fn default_lambda(d: usize) -> usize {
        crate::cmaes::Parameters::default_lambda(d).next_multiple_of(2)
    }

    /// Computes the constants.
    pub(super) fn new(d: usize, lambda: usize) -> Self {
        let n = real(d);
        let raw = raw_weights(lambda);
        let sum: f64 = raw.iter().sum();
        let mu_eff = sum * sum / raw.iter().map(|w| w * w).sum::<f64>();
        let c_1_cma = 2.0 / ((n + 1.3) * (n + 1.3) + mu_eff);

        Self {
            d,
            lambda,
            rank_weights: normalised(&raw),
            mu_eff,
            c_sigma: (mu_eff + 2.0) / (n + mu_eff + 5.0),
            c_c: (4.0 + mu_eff / n) / (n + 4.0 + 2.0 * mu_eff / n),
            c_1: ((n - 5.0) / 6.0 * c_1_cma).max(0.0),
            eta_b: libm::tanh(
                ((0.02 * real(lambda)).min(3.0 * libm::log(n)) + 5.0) / (0.23 * n + 25.0),
            ),
            chi: libm::sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n)),
            alpha: inverse_h(n) * libm::sqrt(real(lambda) / n).min(1.0),
        }
    }

    /// The weights (6) for samples with the given `lengths` of `z`, best first: among the good
    /// samples, those far from the mean count more, which speeds up long moves.
    pub(super) fn distance_weights(&self, lengths: impl Iterator<Item = f64>) -> Vec<f64> {
        let raw: Vec<f64> = raw_weights(self.lambda)
            .iter()
            .zip(lengths)
            .map(|(weight, length)| weight * libm::exp((self.alpha * length).min(100.0)))
            .collect();

        normalised(&raw)
    }

    /// The learning rate of the step size, `η_σ`, for the length of its path relative to the one
    /// of a random walk: moving, stagnating or converging.
    pub(super) fn eta_sigma(&self, length: f64) -> f64 {
        let (n, lambda) = (real(self.d), real(self.lambda));
        if length >= 1.0 {
            1.0
        } else if length >= 0.1 {
            libm::tanh((0.024 * lambda + 0.7 * n + 20.0) / (n + 12.0))
        } else {
            2.0 * libm::tanh((0.025 * lambda + 0.75 * n + 10.0) / (n + 4.0))
        }
    }
}

/// The weights before normalisation (4), `max(0, ln(λ / 2 + 1) - ln i)`.
fn raw_weights(lambda: usize) -> Vec<f64> {
    let base = libm::log(real(lambda) / 2.0 + 1.0);

    (1..=lambda)
        .map(|rank| (base - libm::log(real(rank))).max(0.0))
        .collect()
}

/// Scales `raw` to sum one and subtracts `1 / λ` from each.
fn normalised(raw: &[f64]) -> Vec<f64> {
    let sum: f64 = raw.iter().sum();

    raw.iter()
        .map(|w| w / sum - 1.0 / real(raw.len()))
        .collect()
}

/// The root of `(1 + a²) exp(a² / 2) / 0.24 - 10 - d`, the scale of the distance weights in
/// DX-NES-IC, by bisection. The left side grows with `a` and is negative at zero.
fn inverse_h(d: f64) -> f64 {
    let (mut low, mut high) = (0.0, 40.0);
    for _ in 0..60 {
        let a = f64::midpoint(low, high);
        if (1.0 + a * a) * libm::exp(a * a / 2.0) / 0.24 - 10.0 - d < 0.0 {
            low = a;
        } else {
            high = a;
        }
    }

    f64::midpoint(low, high)
}

/// Converts a count to `f64`.
pub(super) fn real(count: usize) -> f64 {
    #[expect(
        clippy::cast_precision_loss,
        reason = "dimensions and population sizes are far below 2^52"
    )]
    let value = count as f64;

    value
}
