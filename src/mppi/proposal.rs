//! The optimal sampling distribution for a quadratic model of the cost.

use alloc::vec::Vec;

use rand_core::Rng;

use super::sampler::Sampler;
use super::{dot, real};
use crate::cmaes::eigen;
use crate::standard_normal;

/// The largest distance of the mean from the plan, as a root mean square over the dimensions in
/// deviations of the sampler. Where a model has hardly any curvature its solution is arbitrarily
/// far away, and the model says nothing about the cost there.
const REACH: f64 = 3.0;

/// A Gaussian over the standard normal coordinates `z` of a [`Sampler`], chosen so that a cost
/// equal to the model needs no importance weights.
///
/// The update averages over `exp(-(f + effort · δ) / λ) N(z; 0, I)` with `δ = L z`. For the model
/// `f = g · δ + ½ δᵀ H δ` this is a Gaussian itself: in the eigenbasis `w` of `LᵀHL` with the
/// eigenvalues `h`, the precisions are `1 + h / λ`. Working in `z` keeps the precisions at `1` or
/// more however narrow the sampler is. The mean stays within [`REACH`], and the weights are exact
/// for whatever Gaussian results.
pub(super) struct Proposal {
    /// The eigenvectors of `LᵀHL` as columns, row-major.
    basis: Vec<f64>,
    /// The mean in the eigenbasis.
    mean: Vec<f64>,
    /// The eigenvalues of `LᵀHL`, negative ones replaced by zero.
    curvatures: Vec<f64>,
    /// The gradient of the implicit control cost with respect to the perturbation `δ`.
    effort: Vec<f64>,
    /// The temperature `λ`.
    lambda: f64,
}

impl Proposal {
    /// The optimal distribution for the gradient and Hessian of the rollout cost at the plan and
    /// the gradient `effort` of the implicit control cost.
    pub(super) fn new(
        sampler: &Sampler,
        gradient: &[f64],
        effort: &[f64],
        hessian: &[f64],
        lambda: f64,
    ) -> Self {
        let n = gradient.len();
        let decomposed = eigen::decompose(&whitened(sampler, hessian, n), n);
        let curvatures: Vec<f64> = decomposed.values.iter().map(|h| h.max(0.0)).collect();

        let mut slope: Vec<f64> = gradient.iter().zip(effort).map(|(g, e)| g + e).collect();
        sampler.color_transposed(&mut slope);
        let mut mean: Vec<f64> = curvatures
            .iter()
            .enumerate()
            .map(|(k, h)| {
                let along: f64 = (0..n)
                    .map(|i| decomposed.vectors[i * n + k] * slope[i])
                    .sum();
                -along / (lambda + h)
            })
            .collect();
        let excess = libm::sqrt(dot(&mean, &mean) / real(n)) / REACH;
        if excess > 1.0 {
            for m in &mut mean {
                *m /= excess;
            }
        }

        Self {
            basis: decomposed.vectors,
            mean,
            curvatures,
            effort: effort.to_vec(),
            lambda,
        }
    }

    /// Draws a perturbation into `sample` and returns its importance correction as a cost: that
    /// of the sampler's density over this one, and the implicit control cost.
    pub(super) fn sample<R: Rng + ?Sized>(
        &self,
        sampler: &Sampler,
        sample: &mut [f64],
        rng: &mut R,
    ) -> f64 {
        let mut surprise = 0.0;
        let along: Vec<f64> = self
            .mean
            .iter()
            .zip(&self.curvatures)
            .map(|(mean, h)| {
                let z = standard_normal(rng);
                surprise += z * z;
                mean + z / libm::sqrt(1.0 + h / self.lambda)
            })
            .collect();
        for (value, row) in sample.iter_mut().zip(self.basis.chunks(along.len())) {
            *value = dot(row, &along);
        }
        sampler.color(sample);

        0.5 * self.lambda * (dot(&along, &along) - surprise) + dot(&self.effort, sample)
    }
}

/// The Hessian `LᵀHL` with respect to the noise of `sampler`.
fn whitened(sampler: &Sampler, hessian: &[f64], n: usize) -> Vec<f64> {
    let mut half = hessian.to_vec();
    half.chunks_mut(n)
        .for_each(|row| sampler.color_transposed(row));
    let mut whole: Vec<f64> = (0..n * n).map(|at| half[(at % n) * n + at / n]).collect();
    whole
        .chunks_mut(n)
        .for_each(|row| sampler.color_transposed(row));

    whole
}
