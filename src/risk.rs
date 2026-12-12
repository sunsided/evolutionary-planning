//! Risk-averse objectives: plans that stay good when the world does not behave as predicted.
//!
//! [`RiskAverse`] wraps any rollout cost. It replays every candidate under random disturbances,
//! measures the mean of the worst outcomes ([`cvar`], the conditional value at risk) and adds a
//! penalty if that is too high. As it is an [`Objective`], it works with
//! [`mppi`](crate::mppi), CMA-ES and every other optimiser of this crate.
//!
//! | Method | Configuration |
//! |---|---|
//! | RA-MPPI (Yin et al., 2023) | one loss per rollout, [`Penalty::Jump`] |
//! | DR²-MPPI (Beklaryan et al., 2026) | one loss per step, [`Penalty::Hinge`], [`Ambiguity`] |
//!
//! ```
//! use evolutionary_planning::mppi::{Config, Mppi};
//! use evolutionary_planning::risk::{self, Penalty, RiskAverse};
//! use evolutionary_planning::{SplitMix64, standard_normal};
//!
//! // A position per step, pulled towards zero; below zero is a cliff.
//! let cost = |plan: &Vec<f64>| plan.iter().map(|x| x * x).sum::<f64>();
//! let depth = |plan: &Vec<f64>, rng: &mut SplitMix64, losses: &mut Vec<f64>| {
//!     losses.extend(plan.iter().map(|x| -(x + 0.1 * standard_normal(rng))));
//! };
//! let config = risk::Config {
//!     penalty: Penalty::Hinge { limit: 0.0, weight: 100.0 },
//!     ..risk::Config::default()
//! };
//! let mut objective = RiskAverse::new(config, cost, depth, 7);
//!
//! let mut mppi = Mppi::new(Config { steps: 3, lambda: 0.1, ..Config::default() });
//! let mut rng = SplitMix64::new(1);
//! for _ in 0..20 {
//!     mppi.replan(&mut objective, &mut rng);
//! }
//! assert!(mppi.nominal().iter().all(|&x| x > 0.1)); // keeps its distance
//! ```

use alloc::vec::Vec;

use rand_core::Rng;

use crate::{Objective, SplitMix64, sanitize};

/// The conditional value at risk of equally likely `losses`: the mean of the worst fraction
/// `1 - level` of them. Level `0` is the mean of all, and levels close to `1` give the maximum.
///
/// A loss on the border of that fraction counts in part, so the value is continuous in `level`.
/// NaN counts as `+∞`.
///
/// # Panics
///
/// Panics if there are no losses or `level` is not in `[0, 1)`.
///
/// ```
/// use evolutionary_planning::risk::cvar;
///
/// let losses = [1.0, 4.0, 2.0, 3.0];
/// assert_eq!(cvar(&losses, 0.5), 3.5); // the worst two
/// assert_eq!(cvar(&losses, 0.0), 2.5); // all
/// ```
#[must_use]
pub fn cvar(losses: &[f64], level: f64) -> f64 {
    assert!(!losses.is_empty(), "no losses");
    assert!((0.0..1.0).contains(&level), "the level must be in [0, 1)");

    let mut worst_first: Vec<f64> = losses.iter().map(|&loss| sanitize(loss)).collect();
    worst_first.sort_by(|a, b| b.total_cmp(a));

    #[expect(
        clippy::cast_precision_loss,
        reason = "numbers of scenarios are far below 2^52"
    )]
    let tail = (1.0 - level) * losses.len() as f64;
    let mut left = tail;
    let mut sum = 0.0;
    for loss in worst_first {
        if left <= 0.0 {
            break;
        }
        sum += loss * left.min(1.0);
        left -= 1.0;
    }

    sum / tail
}

/// How wrong the disturbances of a [`RiskAverse`] objective may be: the true distribution is
/// anywhere within a Wasserstein distance of the sampled one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ambiguity {
    /// The radius `ε ≥ 0` of the Wasserstein ball, in units of the disturbance.
    pub radius: f64,
    /// The Lipschitz constant of the loss with respect to the disturbance, not negative: how much
    /// the loss can change per unit of disturbance.
    pub lipschitz: f64,
    /// The order `p ≥ 1` of the Wasserstein distance.
    pub order: f64,
}

impl Ambiguity {
    /// What the [`cvar`] at `level` can rise by at most under any distribution in the ball,
    /// `ε · L / (1 - level)^(1/p)`.
    ///
    /// # Panics
    ///
    /// Panics if a parameter is out of its documented range.
    #[must_use]
    pub fn margin(&self, level: f64) -> f64 {
        assert!(
            self.radius >= 0.0 && self.lipschitz >= 0.0 && self.order >= 1.0,
            "ambiguity parameters out of range"
        );
        assert!((0.0..1.0).contains(&level), "the level must be in [0, 1)");

        self.radius * self.lipschitz / libm::pow(1.0 - level, 1.0 / self.order)
    }
}

/// What a risk adds to the cost.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Penalty {
    /// `weight × risk` if the risk exceeds `limit`, nothing otherwise.
    Jump {
        /// The largest acceptable risk.
        limit: f64,
        /// The factor on the whole risk, not negative.
        weight: f64,
    },
    /// `weight × (risk - limit)` if the risk exceeds `limit`, nothing otherwise.
    Hinge {
        /// The largest acceptable risk.
        limit: f64,
        /// The factor on the excess, not negative.
        weight: f64,
    },
}

impl Penalty {
    /// The penalty for `risk`.
    #[must_use]
    pub fn of(self, risk: f64) -> f64 {
        match self {
            Self::Jump { limit, weight } if risk > limit => weight * risk,
            Self::Hinge { limit, weight } if risk > limit => weight * (risk - limit),
            Self::Jump { .. } | Self::Hinge { .. } => 0.0,
        }
    }
}

/// Parameters of a [`RiskAverse`] objective.
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    /// Disturbed rollouts per candidate, at least `1`.
    pub scenarios: usize,
    /// The level in `[0, 1)` of the [`cvar`]: `0.9` looks at the worst tenth.
    pub level: f64,
    /// Stretches the losses around their mean by this factor before the risk is taken, not
    /// negative. Values above `1` exaggerate rare bad outcomes that few scenarios would show
    /// only faintly; `1` changes nothing.
    pub contrast: f64,
    /// The margin for disturbances other than the sampled ones; `None` trusts the samples.
    pub ambiguity: Option<Ambiguity>,
    /// What the risk of every step adds to the cost.
    pub penalty: Penalty,
    /// Whether all candidates meet the same disturbances. That compares them fairly and keeps
    /// the objective deterministic, but a search can adapt to these very scenarios; change them
    /// between control periods with [`RiskAverse::reseed`].
    pub common_scenarios: bool,
}

impl Default for Config {
    /// 32 common scenarios, level `0.9`, no contrast and no ambiguity, and a hinge of weight `1`
    /// above zero.
    fn default() -> Self {
        Self {
            scenarios: 32,
            level: 0.9,
            contrast: 1.0,
            ambiguity: None,
            penalty: Penalty::Hinge {
                limit: 0.0,
                weight: 1.0,
            },
            common_scenarios: true,
        }
    }
}

/// An [`Objective`] that adds a penalty for the risk of a candidate to its cost.
///
/// For every candidate it evaluates the cost once and the losses [`Config::scenarios`] times.
#[derive(Debug, Clone)]
pub struct RiskAverse<C, L> {
    /// The parameters.
    config: Config,
    /// The cost without disturbances.
    cost: C,
    /// The losses of a candidate under a random disturbance.
    losses: L,
    /// The source of the scenarios: copied for every candidate if they are common.
    rng: SplitMix64,
}

impl<C, L> RiskAverse<C, L> {
    /// Combines the undisturbed `cost` of a candidate with its `losses` in scenarios.
    ///
    /// `losses` draws one disturbance from the generator, replays the candidate under it, and
    /// appends the loss of every step to the (empty) vector, or one loss for the whole rollout.
    /// Every step has its own risk and penalty. Take the largest loss if several things can go
    /// wrong in one step, for example minus the smallest clearance of all obstacles.
    ///
    /// # Panics
    ///
    /// Panics if a parameter is out of its documented range.
    pub fn new<G: ?Sized>(config: Config, cost: C, losses: L, seed: u64) -> Self
    where
        C: Objective<G>,
        L: FnMut(&G, &mut SplitMix64, &mut Vec<f64>),
    {
        assert!(config.scenarios > 0, "at least one scenario");
        assert!(
            (0.0..1.0).contains(&config.level),
            "the level must be in [0, 1)"
        );
        assert!(
            config.contrast.is_finite() && config.contrast >= 0.0,
            "the contrast must be finite and not negative"
        );
        let (Penalty::Jump { weight, .. } | Penalty::Hinge { weight, .. }) = config.penalty;
        assert!(weight >= 0.0, "the weight must not be negative");

        Self {
            config,
            cost,
            losses,
            rng: SplitMix64::new(seed),
        }
    }

    /// Changes the scenarios.
    pub fn reseed(&mut self, seed: u64) {
        self.rng = SplitMix64::new(seed);
    }

    /// The risk of every step of `candidate`, including the margin for ambiguity.
    ///
    /// # Panics
    ///
    /// Panics if the scenarios differ in the number of losses.
    pub fn risks<G: ?Sized>(&mut self, candidate: &G) -> Vec<f64>
    where
        L: FnMut(&G, &mut SplitMix64, &mut Vec<f64>),
    {
        let mut rng = if self.config.common_scenarios {
            self.rng.clone()
        } else {
            SplitMix64::new(self.rng.next_u64())
        };
        let scenarios: Vec<Vec<f64>> = (0..self.config.scenarios)
            .map(|_| {
                let mut losses = Vec::new();
                (self.losses)(candidate, &mut rng, &mut losses);
                losses
            })
            .collect();
        let steps = scenarios[0].len();
        assert!(
            scenarios.iter().all(|losses| losses.len() == steps),
            "every scenario needs the same number of losses"
        );

        (0..steps)
            .map(|step| self.risk(scenarios.iter().map(|losses| losses[step]).collect()))
            .collect()
    }

    /// The risk of one step from its losses in all scenarios.
    fn risk(&self, mut losses: Vec<f64>) -> f64 {
        let contrast = self.config.contrast;
        let mean = cvar(&losses, 0.0);
        if mean.is_finite() {
            for loss in &mut losses {
                *loss = mean + contrast * (*loss - mean);
            }
        }
        let margin = self
            .config
            .ambiguity
            .map_or(0.0, |ambiguity| ambiguity.margin(self.config.level));

        cvar(&losses, self.config.level) + margin
    }
}

impl<G, C, L> Objective<G> for RiskAverse<C, L>
where
    G: ?Sized,
    C: Objective<G>,
    L: FnMut(&G, &mut SplitMix64, &mut Vec<f64>),
{
    fn evaluate(&mut self, genome: &G) -> f64 {
        let penalty: f64 = self
            .risks(genome)
            .into_iter()
            .map(|risk| self.config.penalty.of(risk))
            .sum();

        self.cost.evaluate(genome) + penalty
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{standard_normal, uniform};

    /// Asserts that two values agree up to rounding.
    fn assert_close(a: f64, b: f64) {
        assert!((a - b).abs() < 1e-9, "{a} vs {b}");
    }

    /// Hand-computed values: fractions of a loss, the mean, the maximum, failures.
    #[test]
    fn cvar_by_hand() {
        let losses = [5.0, 1.0, 3.0, 2.0];
        // The worst 1.5 of 4: 5 and half of 3.
        assert_close(cvar(&losses, 0.625), 6.5 / 1.5);
        assert_close(cvar(&losses, 0.0), 2.75);
        assert_close(cvar(&losses, 0.999), 5.0);
        assert_close(cvar(&[-2.0], 0.3), -2.0);
        assert!(cvar(&[1.0, f64::NAN], 0.9).is_infinite());
    }

    /// The definition by Rockafellar and Uryasev, `min over t of t + E[max(L - t, 0)] / (1 - α)`,
    /// whose minimum lies at one of the losses.
    #[test]
    fn cvar_matches_its_definition() {
        let mut rng = SplitMix64::new(1);
        for _ in 0..500 {
            let n = 1 + crate::below(&mut rng, 12);
            let losses: Vec<f64> = (0..n).map(|_| standard_normal(&mut rng)).collect();
            let level = uniform(&mut rng, 0.0, 1.0);
            let tail = (1.0 - level) * f64::from(u32::try_from(n).expect("small"));
            let expected = losses
                .iter()
                .map(|t| t + losses.iter().map(|l| (l - t).max(0.0)).sum::<f64>() / tail)
                .fold(f64::INFINITY, f64::min);
            assert_close(cvar(&losses, level), expected);
        }
    }

    /// No perturbation of the losses within the ball raises the value at risk beyond the margin, and the
    /// worst one, all of it on the tail, reaches it.
    #[test]
    fn ambiguity_margin_is_a_tight_bound() {
        let mut rng = SplitMix64::new(2);
        for order in [1.0, 2.0, 4.0] {
            let ambiguity = Ambiguity {
                radius: 0.3,
                lipschitz: 2.0,
                order,
            };
            let bound = |losses: &[f64]| cvar(losses, 0.75) + ambiguity.margin(0.75);
            for _ in 0..300 {
                let losses: Vec<f64> = (0..8).map(|_| standard_normal(&mut rng)).collect();
                let directions: Vec<f64> = (0..8).map(|_| standard_normal(&mut rng)).collect();
                let power: f64 = directions.iter().map(|m| libm::pow(m.abs(), order)).sum();
                let scale = 0.3 / libm::pow(power / 8.0, 1.0 / order);
                let moved: Vec<f64> = losses
                    .iter()
                    .zip(&directions)
                    .map(|(loss, m)| loss + 2.0 * scale * m)
                    .collect();
                assert!(cvar(&moved, 0.75) <= bound(&losses) + 1e-9);
            }

            let losses = [9.0, 8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
            let mut moved = losses;
            for loss in &mut moved[..2] {
                *loss += 2.0 * 0.3 * libm::pow(4.0, 1.0 / order);
            }
            assert_close(cvar(&moved, 0.75), bound(&losses));
            let none = Ambiguity {
                radius: 0.0,
                ..ambiguity
            };
            assert_close(none.margin(0.75), 0.0);
        }
    }

    /// Both penalties below, at and above their limit.
    #[test]
    fn penalties() {
        let jump = Penalty::Jump {
            limit: 1.0,
            weight: 3.0,
        };
        let hinge = Penalty::Hinge {
            limit: 1.0,
            weight: 3.0,
        };
        assert_eq!([0.5, 1.0, 2.0].map(|risk| jump.of(risk)), [0.0, 0.0, 6.0]);
        assert_eq!([0.5, 1.0, 2.0].map(|risk| hinge.of(risk)), [0.0, 0.0, 3.0]);
    }

    /// The objective evaluates the cost once and every scenario once, treats steps separately,
    /// and repeats itself only with common scenarios.
    #[test]
    fn objective_adds_the_risk_of_every_step() {
        let (mut costs, mut replays) = (0, 0);
        let config = Config {
            scenarios: 4,
            level: 0.5,
            contrast: 2.0,
            ..Config::default()
        };
        // Losses -1, 0, 1, 2 in the first step, stretched around 0.5 to -2.5, -0.5, 1.5, 3.5;
        // the second step is always safe.
        let mut objective = RiskAverse::new(
            config.clone(),
            |x: &f64| {
                costs += 1;
                *x
            },
            |_: &f64, _: &mut SplitMix64, losses: &mut Vec<f64>| {
                losses.extend([f64::from(replays) - 1.0, -10.0]);
                replays += 1;
            },
            0,
        );
        assert_close(objective.evaluate(&7.0), 7.0 + 2.5);
        assert_eq!((costs, replays), (1, 4));

        for common_scenarios in [true, false] {
            let mut objective = RiskAverse::new(
                Config {
                    common_scenarios,
                    ..config.clone()
                },
                |_: &f64| 0.0,
                |_: &f64, rng: &mut SplitMix64, losses: &mut Vec<f64>| {
                    losses.push(uniform(rng, 0.0, 1.0));
                },
                3,
            );
            let (first, second) = (objective.evaluate(&0.0), objective.evaluate(&0.0));
            assert_eq!((first - second).abs() < 1e-12, common_scenarios);
        }
    }
}
