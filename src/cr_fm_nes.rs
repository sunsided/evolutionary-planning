//! CR-FM-NES, the cost-reduced fast moving natural evolution strategy of Nomura and Ono
//! (arXiv:2201.11422): an evolution strategy for problems with many variables.
//!
//! [`cmaes`](crate::cmaes) learns a full covariance, which takes quadratic memory and, with its
//! decomposition, up to cubic time per generation. CR-FM-NES restricts the covariance to
//! `σ² D (I + v vᵀ) D` with a diagonal matrix `D` and one vector `v`: a scale per variable and
//! one direction in which variables move together. Time and memory per sample are linear.
//!
//! | Use | When |
//! |---|---|
//! | [`cmaes`](crate::cmaes) | Up to some tens of variables, or variables that depend on each other in several ways |
//! | [`cr_fm_nes`](crate::cr_fm_nes) | From about a hundred variables on, or when time matters more than evaluations |
//!
//! The restriction has a price: a badly conditioned problem whose directions are neither the axes
//! nor one common direction is out of reach. The ellipsoid with condition `1e6`, rotated at random,
//! is not solved even with five variables: runs end far from the optimum or use up a million
//! evaluations, where CMA-ES needs about 1500.
//! `docs/design.md` in the repository compares both.
//!
//! ```mermaid
//! graph LR
//!     ask["ask: z and -z, y = (I + v vᵀ)^½ z, x = m + σ D y"] --> eval[evaluate and rank]
//!     eval --> phase{"length of p_σ"}
//!     phase -->|long: moving| dist[weights favour distant samples]
//!     phase -->|short: converging| rank[weights by rank, faster σ]
//!     dist --> update["m, p_c, v, D, σ"]
//!     rank --> update
//!     update --> ask
//! ```
//!
//! ```
//! use evolutionary_planning::cr_fm_nes::{Config, CrFmNes};
//! use evolutionary_planning::problems::single::ellipsoid;
//! use evolutionary_planning::{Limits, SplitMix64};
//!
//! let mut nes = CrFmNes::new(vec![1.0; 100], 0.5, Config::default());
//! let mut objective = |x: &Vec<f64>| ellipsoid(x);
//! let outcome = nes.minimize(&mut objective, &mut Limits::evaluations(50_000).with_target(1e-8), &mut (), &mut SplitMix64::new(1));
//! assert!(outcome.best_cost() <= 1e-8);
//! ```

mod params;
mod shape;

#[cfg(test)]
mod tests;

use alloc::vec::Vec;

use rand_core::Rng;

use crate::cmaes::termination::History;
use crate::evaluator::Evaluator;
use crate::operators::real::Bounds;
use crate::rng::standard_normal;
use crate::{Budget, Objective, Observer, Outcome, Stats, Stop, ranking, sanitize};
use params::{Parameters, real};
use shape::{Gradient, Shape, dot};

/// User-settable options of a [`CrFmNes`] run; everything else follows the paper.
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    /// The population size λ, even and at least `2`; `None` means the default of the paper,
    /// `4 + ⌊3 ln d⌋` rounded up to an even number. More samples help on functions with many
    /// local minima.
    pub lambda: Option<usize>,
    /// Stop when the best costs of the last `10 + ⌈30 d / λ⌉` generations and the costs of the
    /// current one lie within this range. Default `1e-12`.
    pub tol_fun: f64,
    /// Stop when the standard deviation of every variable is below this. `None` means `1e-12`
    /// times the initial σ.
    pub tol_x: Option<f64>,
    /// Stop when the standard deviation of a variable exceeds the initial σ by more than this
    /// factor: the initial σ was far too small, or the run diverges because the costs have no
    /// minimum. Default `1e4`.
    pub tol_x_up: f64,
    /// Box bounds, handled in [`CrFmNes::minimize`] as by
    /// [`CmaEs`](crate::cmaes::CmaEs::minimize): the objective is evaluated at the closest point
    /// in the box, and `penalty · ‖x - x_repaired‖²` is added for ranking only. `None` is
    /// unbounded.
    pub bounds: Option<Bounds>,
    /// The factor of that penalty; choose it so that penalty and cost differences have a
    /// similar magnitude. Default `1`.
    pub penalty: f64,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            lambda: None,
            tol_fun: 1e-12,
            tol_x: None,
            tol_x_up: 1e4,
            bounds: None,
            penalty: 1.0,
        }
    }
}

/// The state of one CR-FM-NES run.
#[derive(Debug, Clone, PartialEq)]
pub struct CrFmNes {
    /// The options.
    config: Config,
    /// The constants of the paper for this dimension and population size.
    params: Parameters,
    /// The mean `m`.
    mean: Vec<f64>,
    /// The step size `σ`.
    sigma: f64,
    /// `D` and `v`; `v` is zero until the first [`CrFmNes::ask`] draws it.
    shape: Shape,
    /// The evolution path of the step size, `p_σ`.
    path_sigma: Vec<f64>,
    /// The evolution path of the rank-one update, `p_c`.
    path_c: Vec<f64>,
    /// The threshold of [`Config::tol_x`].
    tol_x: f64,
    /// The threshold of [`Config::tol_x_up`], a standard deviation.
    widest: f64,
    /// The standard normal samples `z`; the second half mirrors the first.
    z: Vec<Vec<f64>>,
    /// The samples before scaling, `y = (I + v vᵀ)^½ z`.
    y: Vec<Vec<f64>>,
    /// The candidates `x = m + σ D y`.
    x: Vec<Vec<f64>>,
    /// Whether `ask` was called since the last `tell`.
    asked: bool,
    /// Cost history for the termination criterion.
    history: History,
}

impl CrFmNes {
    /// Starts a run at `mean` with step size `sigma` in every variable.
    ///
    /// # Panics
    ///
    /// Panics if `mean` is empty, `sigma` is not positive and finite, or the configured λ is odd
    /// or zero.
    #[must_use]
    pub fn new(mean: Vec<f64>, sigma: f64, config: Config) -> Self {
        let d = mean.len();
        assert!(d > 0, "CR-FM-NES needs at least one variable");
        assert!(
            sigma > 0.0 && sigma.is_finite(),
            "the step size must be positive and finite"
        );
        let lambda = config
            .lambda
            .unwrap_or_else(|| Parameters::default_lambda(d));
        assert!(
            lambda > 0 && lambda % 2 == 0,
            "the population size must be even and positive"
        );

        Self {
            params: Parameters::new(d, lambda),
            tol_x: config.tol_x.unwrap_or(1e-12 * sigma),
            widest: config.tol_x_up * sigma,
            config,
            mean,
            sigma,
            shape: Shape::round(d),
            path_sigma: alloc::vec![0.0; d],
            path_c: alloc::vec![0.0; d],
            z: alloc::vec![alloc::vec![0.0; d]; lambda],
            y: alloc::vec![alloc::vec![0.0; d]; lambda],
            x: alloc::vec![alloc::vec![0.0; d]; lambda],
            asked: false,
            history: History::default(),
        }
    }

    /// The mean `m`, the current estimate of the optimum.
    #[must_use]
    pub fn mean(&self) -> &[f64] {
        &self.mean
    }

    /// The step size `σ`.
    #[must_use]
    pub fn sigma(&self) -> f64 {
        self.sigma
    }

    /// The standard deviation of every variable, `σ D_i √(1 + v_i²)`.
    pub fn deviations(&self) -> impl Iterator<Item = f64> + '_ {
        self.shape.deviations().map(|value| self.sigma * value)
    }

    /// Samples the λ candidates of the next generation, in mirrored pairs: candidate
    /// `i + λ / 2` is the mirror image of candidate `i` at the mean.
    pub fn ask<R: Rng + ?Sized>(&mut self, rng: &mut R) -> &[Vec<f64>] {
        if self.shape.is_undirected() {
            self.shape.draw_direction(rng);
        }

        let half = self.params.lambda / 2;
        let (drawn, mirrored) = self.z.split_at_mut(half);
        for (z, mirror) in drawn.iter_mut().zip(mirrored) {
            for (value, opposite) in z.iter_mut().zip(mirror) {
                *value = standard_normal(rng);
                *opposite = -*value;
            }
        }

        for ((z, y), x) in self.z.iter().zip(&mut self.y).zip(&mut self.x) {
            self.shape.stretch(z, y);
            for (i, value) in x.iter_mut().enumerate() {
                *value = self.mean[i] + self.sigma * self.shape.scales[i] * y[i];
            }
        }
        self.asked = true;

        &self.x
    }

    /// Updates the distribution from the costs of the last [`CrFmNes::ask`]ed candidates, in the
    /// same order; returns [`Stop::Stagnation`] if the run has converged or diverged.
    ///
    /// NaN costs count as `+∞`.
    ///
    /// # Panics
    ///
    /// Panics if `ask` was not called since the last `tell`, or `costs.len() != λ`.
    pub fn tell(&mut self, costs: &[f64]) -> Option<Stop> {
        assert!(self.asked, "tell without ask");
        assert_eq!(costs.len(), self.params.lambda, "one cost per candidate");
        self.asked = false;

        let costs: Vec<f64> = costs.iter().map(|&cost| sanitize(cost)).collect();
        let order = ranking(&costs);
        self.update(&order);

        let sorted: Vec<f64> = order.iter().map(|&k| costs[k]).collect();
        self.history.push(&sorted);

        self.stagnated(&sorted).then_some(Stop::Stagnation)
    }

    /// Lines 9 to 19 of Algorithm 1, for the ranking `order` of the current candidates.
    fn update(&mut self, order: &[usize]) {
        let p = &self.params;
        blend(
            &mut self.path_sigma,
            p.c_sigma,
            p.mu_eff,
            &weighted_sum(&self.z, order, &p.rank_weights),
        );
        let length = libm::sqrt(dot(&self.path_sigma, &self.path_sigma)) / p.chi;
        let weights = if length >= 1.0 {
            p.distance_weights(
                order
                    .iter()
                    .map(|&k| libm::sqrt(dot(&self.z[k], &self.z[k]))),
            )
        } else {
            p.rank_weights.clone()
        };

        // Σ w (x - m) / σ, which is D Σ w y.
        let mut step = weighted_sum(&self.y, order, &weights);
        for (value, scale) in step.iter_mut().zip(&self.shape.scales) {
            *value *= scale;
        }
        blend(&mut self.path_c, p.c_c, p.mu_eff, &step);
        for (mean, value) in self.mean.iter_mut().zip(&step) {
            *mean += self.sigma * value;
        }

        let mut gradient = Gradient::new(&self.shape);
        for (&k, weight) in order.iter().zip(&weights) {
            gradient.add(&self.y[k], p.eta_b * weight);
        }
        let path: Vec<f64> = self
            .path_c
            .iter()
            .zip(&self.shape.scales)
            .map(|(value, scale)| value / scale)
            .collect();
        gradient.add(&path, p.c_1);
        let (direction, scales) = gradient.natural();
        self.shape.advance(&direction, &scales);

        let growth: f64 = order
            .iter()
            .zip(&weights)
            .map(|(&k, weight)| weight * dot(&self.z[k], &self.z[k]))
            .sum();
        // The weights sum to zero, so the identity in (28) drops out.
        self.sigma *= libm::exp(0.5 * p.eta_sigma(length) * growth / real(p.d));
    }

    /// Whether the costs or the variables do not change any more, or the run diverges.
    fn stagnated(&self, sorted: &[f64]) -> bool {
        let window = 10 + (30 * self.params.d).div_ceil(self.params.lambda);
        let flat = self
            .history
            .recent_best_bounds(window)
            .is_some_and(|(low, high)| {
                high.max(sorted[sorted.len() - 1]) - low.min(sorted[0]) < self.config.tol_fun
            });

        let finite = self.sigma.is_finite() && self.mean.iter().all(|value| value.is_finite());

        flat || !finite
            || self.deviations().any(|value| value > self.widest)
            || self.deviations().all(|value| value < self.tol_x)
    }

    /// Minimises `objective` until the budget, convergence or divergence stops the run.
    ///
    /// A generation interrupted by the budget is not told; every evaluated candidate still
    /// counts for [`Outcome::best`]. The population of the outcome is the last complete
    /// generation (repaired points with their objective values).
    pub fn minimize<O, B, Obs, R>(
        &mut self,
        objective: &mut O,
        budget: &mut B,
        observer: &mut Obs,
        rng: &mut R,
    ) -> Outcome<Vec<f64>>
    where
        O: Objective<Vec<f64>> + ?Sized,
        B: Budget<Stats> + ?Sized,
        Obs: Observer + ?Sized,
        R: Rng + ?Sized,
    {
        let mut evaluator = Evaluator::new(objective, budget, observer);
        let mut last = Vec::new();
        loop {
            self.ask(rng);
            let Some((ranks, population)) =
                evaluator.generation(&self.x, self.config.bounds.as_ref(), self.config.penalty)
            else {
                return evaluator.outcome(last, Stop::Budget);
            };

            let stop = self.tell(&ranks);
            evaluator.end_generation(crate::ga::population_best(&population));
            last = population;
            if let Some(stop) = stop {
                return evaluator.outcome(last, stop);
            }
        }
    }
}

/// Moves an evolution path towards `step`: `p ← (1 - c) p + √(c (2 - c) μ_eff) step`.
fn blend(path: &mut [f64], c: f64, mu_eff: f64, step: &[f64]) {
    let factor = libm::sqrt(c * (2.0 - c) * mu_eff);
    for (value, step) in path.iter_mut().zip(step) {
        *value = (1.0 - c) * *value + factor * step;
    }
}

/// `Σ w_i v_i` over `vectors` in the given order.
fn weighted_sum(vectors: &[Vec<f64>], order: &[usize], weights: &[f64]) -> Vec<f64> {
    let mut sum = alloc::vec![0.0; vectors[0].len()];
    for (&k, weight) in order.iter().zip(weights) {
        for (total, value) in sum.iter_mut().zip(&vectors[k]) {
            *total += weight * value;
        }
    }

    sum
}
