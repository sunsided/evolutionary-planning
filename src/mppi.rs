//! Model predictive path integral control (MPPI): the information-theoretic model predictive
//! controller of Williams et al. (2018), a sampling-based controller for continuous controls
//! that needs no gradients of the dynamics or the cost.
//!
//! A plan is a control sequence of `steps × controls` reals. Every control period, [`Mppi`]
//! samples sequences with Gaussian noise around the current plan, lets the caller's objective
//! roll each one out, and replaces the plan by the average of all samples, weighted by
//! `exp(-cost / λ)`. The first control is executed, the rest is shifted by one step and warm-
//! starts the next period.
//!
//! In evolutionary terms this is one generation of an evolution strategy with a fixed
//! mutation covariance and weighted recombination of the *whole* population. Compared with
//! [`trajectory::OnlineOptimizer`](crate::trajectory::OnlineOptimizer), which adapts a full
//! covariance with CMA-ES and returns the best sample, MPPI spends one batch of independent
//! rollouts per period, costs `O(samples × steps × controls)` outside the objective, and
//! averages the noise out of the executed control.
//!
//! ```mermaid
//! graph LR
//!     plan[plan] --> ask[ask: plan + noise]
//!     ask --> rollouts[caller: rollout costs]
//!     rollouts --> tell[tell: weighted average, smoothing]
//!     tell --> first[execute first control]
//!     first --> advance[advance: shift by one step]
//!     advance --> plan
//! ```
//!
//! # Variants
//!
//! The options of [`Mppi`] turn it into most of the published variants, and can be combined:
//!
//! | Option | Method | Helps when |
//! |---|---|---|
//! | [`Mppi::set_noise`] | LP-MPPI, coloured noise | the system has inertia, or the controls chatter |
//! | [`Mppi::set_annealing`] | DIAL-MPC | one noise level is too wide to settle or too narrow to escape |
//! | [`Mppi::set_guide`] | SVG-MPPI | the average of good plans is bad, as with an obstacle ahead |
//! | [`Mppi::set_covariance`], [`optimal_covariance`] | CoVO-MPC | the Hessian of a smooth cost is known |
//! | [`Mppi::set_curvature`], [`Mppi::ask_with_model`] | variance-reduced MPPI | the cost is smooth and ill-conditioned |
//! | [`Mppi::set_points`], [`Mppi::set_elites`], [`Mppi::set_weight_range`], [`Mppi::set_variance_momentum`] | dsMPPI | there are only a few dozen rollouts |
//! | [`Mppi::repair`] with [`barrier`](crate::barrier) | Shield-MPPI | the plan must slow down before a border |
//! | [`RiskAverse`](crate::risk::RiskAverse) objective | RA-MPPI, DR²-MPPI | rare disturbances are expensive |
//!
//! Smooth noise is the first one to try: it costs no rollouts. The example `mppi_variants`
//! compares them with each other and with CMA-ES at equal numbers of rollouts.
//!
//! # Running it
//!
//! [`Mppi::replan`] runs the whole loop for a serial objective. To evaluate the rollouts in
//! parallel, call [`Mppi::ask`], cost the candidates on threads or a GPU, and hand the costs
//! to [`Mppi::tell`].
//!
//! ```
//! use evolutionary_planning::SplitMix64;
//! use evolutionary_planning::mppi::{Config, Mppi};
//!
//! // A 1D point mass with acceleration controls; drive it from x = 1 to rest at 0.
//! let rollout = |state: (f64, f64), controls: &[f64]| {
//!     let (mut x, mut v, mut cost) = (state.0, state.1, 0.0);
//!     for &a in controls {
//!         v += 0.1 * a;
//!         x += 0.1 * v;
//!         cost += x * x + 0.1 * v * v;
//!     }
//!     cost + 10.0 * (x * x + v * v) // terminal cost
//! };
//! let mut mppi = Mppi::new(Config {
//!     steps: 20,
//!     sigma: vec![1.0],
//!     lambda: 0.05,
//!     ..Config::default()
//! });
//! let mut rng = SplitMix64::new(1);
//! let mut state = (1.0, 0.0);
//! for _ in 0..60 {
//!     let plan = mppi.replan(&mut |u: &Vec<f64>| rollout(state, u), &mut rng);
//!     state.1 += 0.1 * plan.first()[0];
//!     state.0 += 0.1 * state.1;
//! }
//! assert!(state.0.abs() < 0.1);
//! ```

use alloc::vec::Vec;

use rand_core::Rng;

use crate::operators::real::Bounds;
use crate::trajectory::shift_controls;
use crate::{ranking, sanitize};

use self::model::shift_hessian;
use self::points::fill;
use self::proposal::Proposal;
use self::sampler::Sampler;

pub use self::annealing::Annealing;
pub use self::guide::Guide;
pub use self::model::{Curvature, Model, ModelUse, optimal_covariance};
pub use self::noise::Noise;
pub use self::points::Points;

mod annealing;
mod guide;
pub(crate) mod matrix;
mod model;
mod noise;
mod options;
mod points;
mod proposal;
mod replan;
mod sampler;

/// Parameters of an [`Mppi`] controller.
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    /// The number of control steps in a plan, at least `1`.
    pub steps: usize,
    /// The standard deviation of the sampling noise of each control, finite and positive. Its
    /// length is the number of controls per step.
    pub sigma: Vec<f64>,
    /// Rollouts per update, at least `1`: exactly the number of objective evaluations of one
    /// [`Mppi::replan`], unless an option adds updates ([`Mppi::set_annealing`]).
    pub samples: usize,
    /// The temperature `λ > 0`, in units of the cost. Small values follow the cheapest
    /// samples, large values average over many; tune it with [`Plan::effective_samples`].
    ///
    /// It also prices control effort: the method implicitly adds `λ/2 · uᵀΣ⁻¹u` per step to
    /// the caller's cost, measured from the base controls (see [`Config::persistence`]). Noise
    /// that is correlated over time makes it cheaper ([`Mppi::set_noise`]).
    pub lambda: f64,
    /// Where the implicit control cost is centred, as a fraction `α ∈ [0, 1]` of the current
    /// plan: `0` penalises effort (deviation from zero controls), `1` penalises only changes to
    /// the plan, values in between balance the two.
    pub persistence: f64,
    /// The fraction in `[0, 1]` of samples drawn around zero controls instead of the plan, which
    /// lets the controller recover when a disturbance makes the plan useless. The paper keeps
    /// it below one percent.
    pub exploration: f64,
    /// The half-width `m` of the quadratic Savitzky-Golay filter, over `2m + 1` steps, that
    /// smooths the plan over time against chattering. `0` disables it; `1` has no effect,
    /// since a parabola passes through any three points.
    pub smoothing: usize,
    /// Per-control bounds `(low, high)`, applied to every step; `None` is unbounded. The
    /// objective only sees controls inside them, and so does the caller.
    pub bounds: Option<Vec<(f64, f64)>>,
}

impl Default for Config {
    /// 20 steps of one control, `σ = 0.5`, 256 samples, `λ = 1`, no persistence, 1 %
    /// exploration, no smoothing, no bounds.
    fn default() -> Self {
        Self {
            steps: 20,
            sigma: alloc::vec![0.5],
            samples: 256,
            lambda: 1.0,
            persistence: 0.0,
            exploration: 0.01,
            smoothing: 0,
            bounds: None,
        }
    }
}

impl Config {
    /// Checks every documented range.
    ///
    /// # Panics
    ///
    /// Panics if a parameter is out of range.
    fn validate(&self) {
        assert!(
            self.steps > 0 && !self.sigma.is_empty(),
            "a plan needs at least one step and one control"
        );
        assert!(self.samples > 0, "an update needs at least one sample");
        assert!(
            self.sigma.iter().all(|s| s.is_finite() && *s > 0.0),
            "noise deviations must be finite and positive"
        );
        assert!(
            self.lambda.is_finite() && self.lambda > 0.0,
            "the temperature must be finite and positive"
        );
        assert!(
            (0.0..=1.0).contains(&self.persistence) && (0.0..=1.0).contains(&self.exploration),
            "persistence and exploration are fractions"
        );
    }

    /// The bounds of a whole plan, if any.
    ///
    /// # Panics
    ///
    /// Panics if there is not one valid pair per control.
    fn plan_bounds(&self) -> Option<Bounds> {
        let per_control = self.bounds.as_ref()?;
        assert_eq!(
            per_control.len(),
            self.sigma.len(),
            "one bound pair per control"
        );
        let (lower, upper) = (0..self.steps)
            .flat_map(|_| per_control.iter().copied())
            .unzip();

        Some(Bounds::new(lower, upper))
    }

    /// The number of samples drawn around the plan; the remaining ones explore around zero.
    #[expect(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "sample counts are far below 2^52 and the fraction lies in [0, 1]"
    )]
    fn plan_samples(&self) -> usize {
        self.samples - libm::round(self.exploration * self.samples as f64) as usize
    }
}

/// The result of one update.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    /// The new control sequence, `steps × controls` values, step-major, inside the bounds. It is
    /// an average of samples and has not been evaluated itself.
    pub controls: Vec<f64>,
    /// The cheapest candidate of the control period, the one that [`Plan::min_cost`] belongs to;
    /// `controls` if every rollout failed. Candidates are the samples of all stages and the plan
    /// that the guide chose, but not the rollouts that only estimate a gradient or a model.
    /// Executing it instead of the average avoids averages of incompatible plans, at the price of
    /// its noise.
    pub best: Vec<f64>,
    /// The cost of [`Plan::best`] as returned by the objective; `+∞` if every
    /// rollout failed, in which case `controls` is the unchanged previous plan. This is not the
    /// cost of `controls`.
    pub min_cost: f64,
    /// The effective sample size `1 / Σ w²`, between `1` (one rollout took all the weight: `λ`
    /// is too small for the spread of the costs) and [`Config::samples`] (all weights equal:
    /// `λ` is too large); `0` if every rollout failed.
    pub effective_samples: f64,
    /// The number of controls per step.
    per_step: usize,
}

impl Plan {
    /// The controls of the first step: what to execute now.
    #[must_use]
    pub fn first(&self) -> &[f64] {
        &self.controls[..self.per_step]
    }
}

/// A model predictive path integral controller.
#[derive(Debug, Clone, PartialEq)]
pub struct Mppi {
    /// The parameters, validated.
    config: Config,
    /// The bounds of a whole plan, if any.
    bounds: Option<Bounds>,
    /// The current plan and centre of the sampling distribution, always inside the bounds.
    nominal: Vec<f64>,
    /// The sequence that control effort is measured from, instead of a fraction of the plan.
    reference: Option<Vec<f64>>,
    /// The distribution of the perturbations.
    sampler: Sampler,
    /// The updates of one control period.
    annealing: Annealing,
    /// Moving the plan into one mode of the cost at the start of every [`Mppi::replan`].
    guide: Option<Guide>,
    /// Estimating a model of the cost before every update of [`Mppi::replan`].
    curvature: Option<Curvature>,
    /// The Hessian estimated last, for the current plan.
    hessian: Option<Vec<f64>>,
    /// The number of updates since the period began, at most the last stage.
    stage: usize,
    /// Where the noise of the samples comes from.
    points: Points,
    /// The points of [`Points::Fixed`], one for every sample around the plan but the elites.
    fixed: Vec<Vec<f64>>,
    /// How many of the best sequences are sampled again in the next update.
    elite_count: usize,
    /// Those sequences, best first.
    elites: Vec<Vec<f64>>,
    /// The range of the summed relative weights that the temperature is adapted to.
    weight_range: Option<(f64, f64)>,
    /// The temperature that the caller configured last.
    base_lambda: f64,
    /// The weight of the old variances in the new ones, if the noise adapts to the samples.
    variance_momentum: Option<f64>,
    /// The sampled sequences before clamping: the importance weights and the average are defined
    /// on these.
    samples: Vec<Vec<f64>>,
    /// The importance correction of every sample, as a cost to add to its rollout cost.
    corrections: Vec<f64>,
    /// The part of every correction that is proportional to the temperature, so that no
    /// temperature makes up for it.
    lasting: Vec<f64>,
    /// The sampled sequences inside the bounds: what the caller evaluates.
    candidates: Vec<Vec<f64>>,
    /// The last executed controls, oldest first, at most [`Config::smoothing`] steps: the past
    /// that the smoothing filter sees before the first step.
    executed: Vec<f64>,
    /// Whether `ask` was called since the last `tell`.
    asked: bool,
    /// Whether `nominal` was planned for a period that has passed by the next `replan`.
    stale: bool,
}

impl Mppi {
    /// A controller whose initial plan is zero controls (the nearest ones inside the bounds).
    ///
    /// # Panics
    ///
    /// Panics if a parameter is outside its documented range, or the bounds are not one finite,
    /// ordered pair per control.
    #[must_use]
    pub fn new(config: Config) -> Self {
        config.validate();
        let bounds = config.plan_bounds();
        let n = config.steps * config.sigma.len();
        let empty = alloc::vec![alloc::vec![0.0; n]; config.samples];
        let mut mppi = Self {
            sampler: Sampler::independent(&config.sigma, config.steps),
            corrections: alloc::vec![0.0; config.samples],
            lasting: alloc::vec![0.0; config.samples],
            base_lambda: config.lambda,
            config,
            bounds,
            nominal: alloc::vec![0.0; n],
            reference: None,
            annealing: Annealing::NONE,
            guide: None,
            curvature: None,
            hessian: None,
            stage: 0,
            points: Points::Random,
            fixed: Vec::new(),
            elite_count: 0,
            elites: Vec::new(),
            weight_range: None,
            variance_momentum: None,
            samples: empty.clone(),
            candidates: empty,
            executed: Vec::new(),
            asked: false,
            stale: false,
        };
        mppi.reset();

        mppi
    }

    /// The parameters.
    #[must_use]
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// The current plan, `steps × controls` values, step-major.
    #[must_use]
    pub fn nominal(&self) -> &[f64] {
        &self.nominal
    }

    /// Replaces the current plan, for example by the controls of a global motion planner. The
    /// values are clamped into the bounds; the next [`Mppi::replan`] starts from them without
    /// shifting. Candidates already asked for are discarded.
    ///
    /// # Panics
    ///
    /// Panics if `controls` does not hold `steps × controls` finite values.
    pub fn set_nominal(&mut self, controls: Vec<f64>) {
        self.assert_plan(&controls);
        self.nominal = controls;
        self.clamp_nominal();
        self.restore_deviations();
        self.asked = false;
        self.stage = 0;
        self.stale = false;
    }

    /// Starts a new task: back to zero controls, with no memory of executed ones.
    pub fn reset(&mut self) {
        self.set_nominal(alloc::vec![0.0; self.nominal.len()]);
        self.executed.clear();
        self.reference = None;
        self.hessian = None;
        self.elites.clear();
    }

    /// Moves the plan on by one control period, after its first control was executed: every
    /// step moves forward and the last one is repeated. Candidates already asked for are
    /// discarded.
    ///
    /// [`Mppi::replan`] does this by itself; call it between periods when using
    /// [`Mppi::ask`] and [`Mppi::tell`].
    pub fn advance(&mut self) {
        let per_step = self.config.sigma.len();
        self.executed.extend_from_slice(&self.nominal[..per_step]);
        let excess = self
            .executed
            .len()
            .saturating_sub(self.config.smoothing * per_step);
        self.executed.drain(..excess);

        self.nominal = shift_controls(&self.nominal, per_step);
        self.reference = self
            .reference
            .as_ref()
            .map(|reference| shift_controls(reference, per_step));
        for elite in &mut self.elites {
            *elite = shift_controls(elite, per_step);
        }
        self.hessian = self
            .hessian
            .as_ref()
            .map(|hessian| shift_hessian(hessian, self.nominal.len(), per_step));
        self.restore_deviations();
        self.asked = false;
        self.stage = 0;
        self.stale = false;
    }

    /// Samples [`Config::samples`] control sequences to roll out from the current state. They
    /// are independent, so their costs can be computed in any order or in parallel.
    pub fn ask<R: Rng + ?Sized>(&mut self, rng: &mut R) -> &[Vec<f64>] {
        self.sampler.scales = self.annealing.scales(self.stage, self.config.steps);
        let around_plan = self.config.plan_samples();
        let effort = self.effort_gradient(&self.nominal);
        // The plan in the coordinates of the noise: `û = L y`.
        let whitened = (around_plan < self.config.samples).then(|| {
            let mut plan = self.nominal.clone();
            self.sampler.whiten(&mut plan);
            plan
        });

        fill(&mut self.samples[self.elite_count..], &self.fixed, rng);
        for (k, sample) in self.samples.iter_mut().enumerate() {
            let exploring = whitened.as_ref().filter(|_| k >= around_plan);
            let mut correction = exploring.map_or(0.0, |plan| {
                self.config.lambda * (0.5 * dot(plan, plan) - dot(plan, sample))
            });

            self.sampler.color(sample);
            if exploring.is_none() {
                add(sample, &self.nominal);
            }
            correction += dot(&effort, sample);
            self.corrections[k] = correction;
            self.lasting[k] = correction;
        }
        self.insert_elites(&effort);
        self.clamp_candidates();
        self.asked = true;

        &self.candidates
    }

    /// Samples like [`Mppi::ask`], but around the solution of `model`: variance-reduced MPPI
    /// (Schramm et al., 2026).
    ///
    /// For a quadratic cost the optimal distribution is a Gaussian in closed form. The samples
    /// are drawn from the one for `model`, and their weights only correct what the model misses.
    /// The update converges to the same plan as without a model, from fewer samples the better
    /// the model fits; if it is exact, all weights are equal. Directions of negative curvature
    /// are treated as flat. There are no exploring samples.
    ///
    /// # Panics
    ///
    /// Panics if the dimensions of `model` do not match the plan or it is not finite.
    pub fn ask_with_model<R: Rng + ?Sized>(&mut self, model: &Model, rng: &mut R) -> &[Vec<f64>] {
        self.assert_plan(&model.center);
        self.assert_plan(&model.gradient);
        assert_square_symmetric(&model.hessian, self.nominal.len());
        self.sampler.scales = self.annealing.scales(self.stage, self.config.steps);

        let effort = self.effort_gradient(&self.nominal);
        let gradient = model.gradient_at(&self.nominal);
        let proposal = Proposal::new(
            &self.sampler,
            &gradient,
            &effort,
            &model.hessian,
            self.config.lambda,
        );
        fill(&mut self.samples[self.elite_count..], &self.fixed, rng);
        let effort_of_plan = dot(&effort, &self.nominal);
        for (k, sample) in self.samples.iter_mut().enumerate() {
            self.corrections[k] = effort_of_plan + proposal.transform(&self.sampler, sample);
            add(sample, &self.nominal);
            // At a high temperature the model does not matter any more.
            self.lasting[k] = dot(&effort, sample);
        }
        self.insert_elites(&effort);
        self.clamp_candidates();
        self.asked = true;

        &self.candidates
    }

    /// Updates the plan from the rollout costs of the last [`Mppi::ask`], in the same order. NaN
    /// counts as `+∞`, and a rollout of cost `+∞` gets no weight. If every rollout failed, the
    /// plan stays as it was.
    ///
    /// `ask` and `tell` can be repeated within one control period to refine the plan.
    ///
    /// # Panics
    ///
    /// Panics if `ask` was not called since the last change of the plan, or there is not one
    /// cost per candidate.
    pub fn tell(&mut self, costs: &[f64]) -> Plan {
        assert!(self.asked, "tell without ask");
        assert_eq!(costs.len(), self.samples.len(), "one cost per candidate");
        self.asked = false;
        self.stage = (self.stage + 1).min(self.annealing.stages - 1);

        let costs: Vec<f64> = costs.iter().map(|&c| sanitize(c)).collect();
        let order = ranking(&costs);
        let min_cost = costs[order[0]];
        if min_cost == f64::INFINITY {
            return Plan {
                controls: self.nominal.clone(),
                best: self.nominal.clone(),
                min_cost,
                effective_samples: 0.0,
                per_step: self.config.sigma.len(),
            };
        }

        self.elites = order[..self.elite_count]
            .iter()
            .map(|&k| self.candidates[k].clone())
            .collect();
        let effective_samples = self.average(&costs);

        Plan {
            controls: self.nominal.clone(),
            best: self.candidates[order[0]].clone(),
            min_cost,
            effective_samples,
            per_step: self.config.sigma.len(),
        }
    }

    /// Replaces the plan by the weighted average of the samples, given at least one finite cost,
    /// adapts the noise and the temperature, and returns the effective sample size.
    fn average(&mut self, costs: &[f64]) -> f64 {
        let totals: Vec<f64> = costs
            .iter()
            .zip(&self.corrections)
            .map(|(cost, correction)| cost + correction)
            .collect();
        let Some((weights, sum)) = softmin(&totals, self.config.lambda) else {
            return 0.0;
        };

        self.nominal = weighted_mean(&weights, &self.samples);
        if let Some(momentum) = self.variance_momentum {
            self.adapt_deviations(&weights, momentum);
        }
        if let Some(range) = self.weight_range {
            let warmer_helps = self.warmer_helps(costs, &totals, range.0);
            self.adapt_lambda(range, sum, warmer_helps);
        }
        self.smooth();
        self.clamp_nominal();

        1.0 / dot(&weights, &weights)
    }

    /// Whether a higher temperature can bring the summed relative weights closer to `low`, given
    /// the rollout `costs` and their `totals` with the corrections.
    ///
    /// It cannot if too few rollouts succeeded, or if the price of effort, which grows with the
    /// temperature, already decides the weights.
    fn warmer_helps(&self, costs: &[f64], totals: &[f64], low: f64) -> bool {
        let (lasting, varying): (Vec<f64>, Vec<f64>) = (0..costs.len())
            .filter(|&k| costs[k].is_finite())
            .map(|k| (self.lasting[k], totals[k] - self.lasting[k]))
            .unzip();
        if real(lasting.len()) < low {
            return false;
        }

        // What the samples approach at ever higher temperatures.
        let limit = softmin(&lasting, self.config.lambda).map_or(0.0, |(_, sum)| sum);

        limit >= low || variance(&varying) > variance(&lasting)
    }

    /// Moves the temperature by one step if the summed relative weights are outside `(low, high)`,
    /// but only up if that helps.
    fn adapt_lambda(&mut self, (low, high): (f64, f64), sum: f64, warmer_helps: bool) {
        /// How far the temperature may move from the configured one, as a factor. Equal costs
        /// would otherwise shrink it without end.
        const SPAN: f64 = 1e6;

        let lambda = self.config.lambda;
        let wanted = if sum > high {
            0.9 * lambda
        } else if sum < low && warmer_helps {
            1.2 * lambda
        } else {
            lambda
        };
        self.config.lambda = wanted.clamp(self.base_lambda / SPAN, self.base_lambda * SPAN);
    }

    /// Moves the variances of the noise towards those of the weighted samples around their mean,
    /// the new plan.
    fn adapt_deviations(&mut self, weights: &[f64], momentum: f64) {
        /// The smallest deviation as a fraction of the configured one. A single sample with all
        /// the weight has none.
        const FLOOR: f64 = 1e-3;

        let per_step = self.config.sigma.len();
        for (i, deviation) in self.sampler.deviations.iter_mut().enumerate() {
            let scale = self.sampler.scales[i / per_step];
            let variance: f64 = weights
                .iter()
                .zip(&self.samples)
                .map(|(weight, sample)| {
                    let offset = (sample[i] - self.nominal[i]) / scale;
                    weight * offset * offset
                })
                .sum();
            let mixed = momentum * *deviation * *deviation + (1.0 - momentum) * variance;
            *deviation = libm::sqrt(mixed).max(FLOOR * self.config.sigma[i % per_step]);
        }
    }

    /// Returns to the configured deviations, after the noise was adapted within a period.
    fn restore_deviations(&mut self) {
        self.sampler.deviations = self.config.sigma.repeat(self.config.steps);
    }

    /// Puts the best sequences of the last update in the place of the first samples.
    fn insert_elites(&mut self, effort: &[f64]) {
        for k in 0..self.elite_count {
            let elite = self.elites.get(k).unwrap_or(&self.nominal);
            self.samples[k].copy_from_slice(elite);
            self.corrections[k] = dot(effort, elite);
            self.lasting[k] = self.corrections[k];
        }
    }

    /// The gradient `λ Σ⁻¹ (center - ũ)` at `center` of the implicit control cost
    /// `λ/2 (u - ũ)ᵀ Σ⁻¹ (u - ũ)`, where `ũ` is the reference or a fraction of the plan and `Σ`
    /// is the covariance given by the configuration, whatever the sampler uses, times its
    /// [gain](Sampler::effort_gain).
    ///
    /// Weighting the samples by `exp(-gradient · v / λ)` is the exact importance weight when
    /// sampling with `Σ`. For any other covariance `S` it is the gradient step that keeps the fixed
    /// point of the updates when the cost is quadratic. Without a rollout cost that step moves the
    /// plan by `-S Σ⁻¹ (center - ũ)`. The gain keeps the eigenvalues of `S Σ⁻¹` at `1` or less for
    /// noise that is correlated over time, so that the step does not overshoot `ũ`. The exact
    /// weight, with `Σ = S`, leaves far fewer effective samples for low-pass noise, since it is
    /// steep for the parts of a plan that the noise hardly contains.
    fn effort_gradient(&self, center: &[f64]) -> Vec<f64> {
        let base = |i: usize| {
            self.reference.as_ref().map_or_else(
                || self.config.persistence * self.nominal[i],
                |reference| reference[i],
            )
        };

        self.priced((0..center.len()).map(|i| center[i] - base(i)).collect())
    }

    /// The implicit control cost of `plan` if it were the current one: `λ/2 (u - ũ)ᵀ Σ⁻¹ (u - ũ)`
    /// from the reference, or `λ/2 (1 - α) uᵀ Σ⁻¹ u` with the [persistence](Config::persistence)
    /// `α`. Its gradient is the [effort](Mppi::effort_gradient) that samples around `plan` pay for,
    /// so it makes plans comparable that the updates may start from.
    fn effort_cost(&self, plan: &[f64]) -> f64 {
        let (offset, share) = match &self.reference {
            Some(reference) => (
                plan.iter().zip(reference).map(|(u, r)| u - r).collect(),
                1.0,
            ),
            None => (plan.to_vec(), 1.0 - self.config.persistence),
        };

        0.5 * share * dot(&self.priced(offset.clone()), &offset)
    }

    /// `λ Σ⁻¹ · offset` with the covariance that prices control effort, see
    /// [`Mppi::effort_gradient`].
    fn priced(&self, mut offset: Vec<f64>) -> Vec<f64> {
        let sigma = &self.config.sigma;
        let per_step = sigma.len();
        for (i, value) in offset.iter_mut().enumerate() {
            *value /= sigma[i % per_step];
        }

        if let Some(controls) = &self.sampler.controls {
            for step in 0..self.config.steps {
                controls.solve(&mut offset, step * per_step, 1);
                controls.solve_transposed(&mut offset, step * per_step, 1);
            }
        }

        let price = self.config.lambda / self.sampler.effort_gain();
        for (i, value) in offset.iter_mut().enumerate() {
            *value *= price / sigma[i % per_step];
        }

        offset
    }

    /// Derives the candidates from the samples by clamping them into the bounds.
    fn clamp_candidates(&mut self) {
        for (candidate, sample) in self.candidates.iter_mut().zip(&self.samples) {
            candidate.copy_from_slice(sample);
            if let Some(bounds) = &self.bounds {
                bounds.clamp(candidate);
            }
        }
    }

    /// Checks that `plan` has the shape of a plan.
    ///
    /// # Panics
    ///
    /// Panics if `plan` does not hold `steps × controls` finite values.
    fn assert_plan(&self, plan: &[f64]) {
        assert_eq!(
            plan.len(),
            self.nominal.len(),
            "a plan has steps × controls values"
        );
        assert!(
            plan.iter().all(|u| u.is_finite()),
            "controls must be finite"
        );
    }

    /// Convolves every control of the plan with the Savitzky-Golay filter over time.
    fn smooth(&mut self) {
        if self.config.smoothing == 0 {
            return;
        }

        let half = self.config.smoothing;
        let weights = savitzky_golay(half);
        let per_step = self.config.sigma.len();
        let smoothed = (0..self.nominal.len())
            .map(|i| {
                let (step, control) = (i / per_step, i % per_step);
                weights
                    .iter()
                    .enumerate()
                    .map(|(j, w)| w * self.padded(step + j, half, control))
                    .sum()
            })
            .collect();
        self.nominal = smoothed;
    }

    /// The value of `control` at step `index - half`: an executed control before the plan, the
    /// last planned one after it. Where fewer than `half` steps were executed, the oldest known
    /// value is repeated.
    fn padded(&self, index: usize, half: usize, control: usize) -> f64 {
        let per_step = self.config.sigma.len();
        if index >= half {
            let step = (index - half).min(self.config.steps - 1);
            return self.nominal[step * per_step + control];
        }

        let known = self.executed.len() / per_step;
        if known == 0 {
            return self.nominal[control];
        }

        let step = known.saturating_sub(half - index);
        self.executed[step * per_step + control]
    }

    /// Moves the plan into the bounds.
    fn clamp_nominal(&mut self) {
        if let Some(bounds) = &self.bounds {
            bounds.clamp(&mut self.nominal);
        }
    }
}

/// The weights `exp(-cost / λ)`, normalised, and their sum before that relative to the cheapest
/// one (between `1` and the number of costs); `None` if every cost is `+∞`. Subtracting the
/// minimum first keeps the exponentials in range.
fn softmin(costs: &[f64], lambda: f64) -> Option<(Vec<f64>, f64)> {
    let min = costs.iter().copied().fold(f64::INFINITY, f64::min);
    if min == f64::INFINITY {
        return None;
    }

    // The minimum itself is special-cased so that a cost of -∞ does not produce a NaN.
    let mut weights: Vec<f64> = costs
        .iter()
        .map(|&cost| {
            if cost <= min {
                1.0
            } else {
                libm::exp(-(cost - min) / lambda)
            }
        })
        .collect();
    let sum: f64 = weights.iter().sum();
    for weight in &mut weights {
        *weight /= sum;
    }

    Some((weights, sum))
}

/// The variance of `values`, of which there is at least one.
fn variance(values: &[f64]) -> f64 {
    let n = real(values.len());
    let mean = values.iter().sum::<f64>() / n;

    values.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n
}

/// The weighted average of `samples`, of which there is at least one.
fn weighted_mean(weights: &[f64], samples: &[Vec<f64>]) -> Vec<f64> {
    let mut mean = alloc::vec![0.0; samples[0].len()];
    for (weight, sample) in weights.iter().zip(samples) {
        for (m, v) in mean.iter_mut().zip(sample) {
            *m += weight * v;
        }
    }

    mean
}

/// A count or an index as a real.
#[expect(
    clippy::cast_precision_loss,
    reason = "steps, stages, samples and frequency bands are far below 2^52"
)]
fn real(count: usize) -> f64 {
    count as f64
}

/// The scalar product of two vectors of equal length.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Adds `b` to `a`.
fn add(a: &mut [f64], b: &[f64]) {
    for (x, y) in a.iter_mut().zip(b) {
        *x += y;
    }
}

/// Checks the shape of a covariance or correlation matrix.
///
/// # Panics
///
/// Panics if `matrix` is not a symmetric row-major `n × n` matrix.
fn assert_square_symmetric(matrix: &[f64], n: usize) {
    assert_eq!(matrix.len(), n * n, "matrix of the wrong size");
    let largest = matrix.iter().fold(0.0, |max: f64, x| max.max(x.abs()));
    let symmetric = (0..n)
        .all(|i| (0..i).all(|j| (matrix[i * n + j] - matrix[j * n + i]).abs() <= 1e-9 * largest));
    assert!(symmetric, "the matrix must be symmetric");
}

/// The `2m + 1` weights of the quadratic Savitzky-Golay smoothing filter of half-width `m >= 1`:
/// `3 (3m² + 3m - 1 - 5j²) / ((4m² - 1)(2m + 3))` at offset `j`, the value at the centre of the
/// least-squares parabola through the window.
#[expect(
    clippy::cast_precision_loss,
    reason = "filter widths are far below 2^52"
)]
fn savitzky_golay(half: usize) -> Vec<f64> {
    let m = half as f64;
    let scale = 3.0 / ((4.0 * m * m - 1.0) * (2.0 * m + 3.0));

    (0..=2 * half)
        .map(|i| {
            let j = i as f64 - m;
            scale * (3.0 * m * m + 3.0 * m - 1.0 - 5.0 * j * j)
        })
        .collect()
}

#[cfg(test)]
mod tests;
