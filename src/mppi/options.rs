//! The options of a controller beyond its [`Config`](super::Config), which can change between
//! updates.

use alloc::vec::Vec;

use super::annealing::Annealing;
use super::guide::Guide;
use super::matrix::Lower;
use super::model::Curvature;
use super::noise::Noise;
use super::points::{Points, fixed_points};
use super::{Mppi, assert_square_symmetric, real};

impl Mppi {
    /// Correlates the noise between the controls of one step by the row-major `controls ×
    /// controls` matrix `correlation`; [`Config::sigma`](super::Config::sigma) stays the deviation
    /// of each control. The implicit control cost uses the same correlation.
    ///
    /// # Panics
    ///
    /// Panics if `correlation` is not a symmetric, positive definite matrix of that size with a
    /// unit diagonal.
    pub fn set_control_correlation(&mut self, correlation: &[f64]) {
        let n = self.config.sigma.len();
        assert_square_symmetric(correlation, n);
        assert!(
            (0..n).all(|i| (correlation[i * n + i] - 1.0).abs() < 1e-9),
            "a correlation matrix has a unit diagonal"
        );
        self.sampler.controls =
            Some(Lower::cholesky(correlation, n).expect("correlation must be positive definite"));
        self.asked = false;
    }

    /// Changes [`Config::sigma`](super::Config::sigma), keeping the plan.
    ///
    /// # Panics
    ///
    /// Panics if `sigma` does not hold one finite, positive value per control.
    pub fn set_sigma(&mut self, sigma: Vec<f64>) {
        assert_eq!(sigma.len(), self.config.sigma.len(), "one per control");
        self.config.sigma = sigma;
        self.config.validate();
        self.restore_deviations();
        self.asked = false;
    }

    /// Changes [`Config::lambda`](super::Config::lambda), keeping the plan.
    ///
    /// # Panics
    ///
    /// Panics unless `lambda` is finite and positive.
    pub fn set_lambda(&mut self, lambda: f64) {
        self.config.lambda = lambda;
        self.base_lambda = lambda;
        self.config.validate();
        self.asked = false;
    }

    /// Correlates the noise over time.
    ///
    /// Correlated noise moves a plan further than independent noise of the same deviation, so it
    /// also makes control effort cheaper: the variances in its price grow by the largest sum of
    /// correlations that one step has with all steps, roughly the number of steps over which the
    /// noise stays the same. At the price of independent noise, every update would pull the plan
    /// beyond the [base controls](super::Config::persistence), and only a few samples would get
    /// any weight, whatever the temperature.
    ///
    /// Cheaper effort also leaves the plan more freedom to change, which can outweigh the smoother
    /// noise. Against chattering controls, combine it with a persistence of `1`.
    ///
    /// # Panics
    ///
    /// Panics if a parameter of `noise` is out of its documented range.
    pub fn set_noise(&mut self, noise: Noise) {
        self.sampler.correlate_time(noise.factor(self.config.steps));
        self.asked = false;
    }

    /// Splits every control period into updates with shrinking noise. A [`Mppi::replan`] then
    /// takes [`Annealing::stages`] × [`Config::samples`](super::Config::samples) evaluations. With
    /// [`Mppi::ask`] and [`Mppi::tell`], repeat the pair once per stage before [`Mppi::advance`];
    /// updates beyond the last stage keep its noise.
    ///
    /// # Panics
    ///
    /// Panics if a parameter of `annealing` is out of its documented range.
    pub fn set_annealing(&mut self, annealing: Annealing) {
        annealing.validate();
        self.annealing = annealing;
        self.stage = 0;
        self.asked = false;
    }

    /// Estimates a [`Model`](super::Model) of the cost before every update of [`Mppi::replan`], or
    /// stops doing so. It takes 2 × [`Curvature::pairs`] more evaluations per update.
    /// [`Mppi::ask`] does not estimate anything; use [`Mppi::set_covariance`] or
    /// [`Mppi::ask_with_model`] there.
    ///
    /// [`ModelUse::Covariance`](super::ModelUse::Covariance) replaces every other setting of the
    /// noise except the annealing schedule, like [`Mppi::set_covariance`].
    ///
    /// # Panics
    ///
    /// Panics if a parameter of `curvature` is out of its documented range.
    pub fn set_curvature(&mut self, curvature: Option<Curvature>) {
        if let Some(curvature) = &curvature {
            curvature.validate();
        }
        self.curvature = curvature;
        self.hessian = None;
    }

    /// Lets guide particles pick one mode of the cost at the start of every [`Mppi::replan`], or
    /// stops doing so. It takes [`Guide::evaluations`] more evaluations per control period.
    /// [`Mppi::ask`] knows nothing of it: the particles need many small batches one after the
    /// other, which is the opposite of one large parallel batch.
    ///
    /// The fitted deviations replace [`Config::sigma`](super::Config::sigma) for the sampling of
    /// that period only, and have no effect under [`Mppi::set_covariance`]. Control effort is
    /// still priced by `sigma`.
    ///
    /// The guide only moves the plan to one that is cheaper with that price. With a
    /// [`Config::persistence`](super::Config::persistence) below `1` it often finds none, and then
    /// only the deviations change. It works best with a persistence of `1`.
    ///
    /// # Panics
    ///
    /// Panics if a parameter of `guide` is out of its documented range.
    pub fn set_guide(&mut self, guide: Option<Guide>) {
        if let Some(guide) = &guide {
            guide.validate();
        }
        self.guide = guide;
    }

    /// Chooses between random noise and a fixed set of evenly spread points. Exploring samples
    /// always stay random.
    pub fn set_points(&mut self, points: Points) {
        self.points = points;
        self.fixed = match points {
            Points::Random => Vec::new(),
            Points::Fixed => fixed_points(
                self.config.plan_samples().saturating_sub(self.elite_count),
                self.nominal.len(),
            ),
        };
        self.asked = false;
    }

    /// Samples the `count` cheapest sequences of every update again in the next one, moved forward
    /// with the plan, so that [`Plan::best`](super::Plan::best) does not lose a good sequence
    /// again. They take the place of as many samples; until there are any, the plan itself does.
    ///
    /// The weights treat them like any other sample, although they were not drawn from the
    /// current distribution: a useful bias towards what worked, but a bias.
    ///
    /// # Panics
    ///
    /// Panics unless `count` is less than [`Config::samples`](super::Config::samples).
    pub fn set_elites(&mut self, count: usize) {
        assert!(
            count < self.config.samples,
            "there must be samples besides the elites"
        );
        self.elite_count = count;
        self.elites.truncate(count);
        // The number of fixed points depends on it.
        self.set_points(self.points);
    }

    /// Adapts the temperature, or stops doing so: after every update
    /// [`Config::lambda`](super::Config::lambda) shrinks by 10 % if the weights, relative to the
    /// largest one, sum to more than the upper end of `range`, and grows by 20 % if they sum to
    /// less than the lower end. The sum is roughly the number of samples that matter; Walker et
    /// al. (2026) use `(5.0, 10.0)`.
    ///
    /// The temperature also prices control effort. With
    /// [`Config::persistence`](super::Config::persistence) `1` there is none, and only the
    /// averaging adapts.
    ///
    /// The temperature stays within a factor of a million of the configured one. It does not grow
    /// when that does not help: when too few rollouts succeed to reach the range, or when the price
    /// of control effort, which grows with the temperature, matters more than the rollout costs and
    /// leaves too few samples with any weight.
    ///
    /// # Panics
    ///
    /// Panics unless `range` satisfies `1 ≤ low ≤ high` and `low` is at most
    /// [`Config::samples`](super::Config::samples).
    pub fn set_weight_range(&mut self, range: Option<(f64, f64)>) {
        if let Some((low, high)) = range {
            assert!(
                1.0 <= low && low <= high && low <= real(self.config.samples),
                "the range must be in order and reachable"
            );
        }
        self.weight_range = range;
    }

    /// Fits the deviation of every step and control to the weighted samples after each update of a
    /// control period, keeping the fraction `momentum` of the old variance, or stops doing so. It
    /// only matters with several [stages](Mppi::set_annealing): every period starts from
    /// [`Config::sigma`](super::Config::sigma) again. It has no effect under
    /// [`Mppi::set_covariance`].
    ///
    /// # Panics
    ///
    /// Panics unless `momentum` is in `[0, 1)`.
    pub fn set_variance_momentum(&mut self, momentum: Option<f64>) {
        assert!(
            momentum.is_none_or(|m| (0.0..1.0).contains(&m)),
            "the momentum must be in [0, 1)"
        );
        self.variance_momentum = momentum;
        self.restore_deviations();
    }

    /// Samples with the row-major covariance `covariance` over the whole plan (`steps ×
    /// controls` rows), until it is replaced or [`Mppi::clear_covariance`] is called. It
    /// overrides every other setting of the noise except the annealing schedule.
    ///
    /// Only the sampling changes: control effort is still priced by
    /// [`Config::sigma`](super::Config::sigma). For a quadratic cost, repeated updates therefore
    /// settle on the same plan whatever the covariance; for other costs the covariance also
    /// decides how far the cost is smoothed. The covariance does not move with the plan; set a new
    /// one after [`Mppi::advance`] if it depends on the plan.
    ///
    /// Use a [`Config::persistence`](super::Config::persistence) near `1` or a
    /// [reference](Mppi::set_reference) if the covariance has more than about twice the variance
    /// of `sigma` in some direction, as smooth noise does. The updates would overshoot the base
    /// controls otherwise, with few effective samples at any temperature. [`Mppi::set_noise`]
    /// prices effort accordingly, this method does not.
    ///
    /// # Panics
    ///
    /// Panics if `covariance` is not a symmetric, positive definite matrix of that size.
    pub fn set_covariance(&mut self, covariance: &[f64]) {
        let n = self.nominal.len();
        assert_square_symmetric(covariance, n);
        self.sampler.full =
            Some(Lower::cholesky(covariance, n).expect("covariance must be positive definite"));
        self.asked = false;
    }

    /// Returns to the noise described by the configuration.
    pub fn clear_covariance(&mut self) {
        self.sampler.full = None;
        self.asked = false;
    }

    /// Measures control effort from `reference` (`steps × controls` values) instead of the
    /// fraction [`Config::persistence`](super::Config::persistence) of the plan, for example to
    /// stay close to the controls of a motion planner. It moves forward with the plan and lasts
    /// until [`Mppi::reset`] or [`Mppi::clear_reference`].
    ///
    /// # Panics
    ///
    /// Panics if `reference` does not hold `steps × controls` finite values.
    pub fn set_reference(&mut self, reference: Vec<f64>) {
        self.assert_plan(&reference);
        self.reference = Some(reference);
        self.asked = false;
    }

    /// Measures control effort from the fraction
    /// [`Config::persistence`](super::Config::persistence) of the plan again.
    pub fn clear_reference(&mut self) {
        self.reference = None;
        self.asked = false;
    }
}
