//! Discrete-time control barrier functions: a soft constraint for planning and a local repair of
//! the plan, as in Shield-MPPI (Yin et al., 2023).
//!
//! A barrier `h(x)` is positive in safe states and negative in unsafe ones, such as the distance
//! to an obstacle. A trajectory is acceptable if it approaches the border only so fast:
//! `h(xₖ) ≥ decay · h(xₖ₋₁)` for every step. It then slows down before it arrives, where a plain
//! penalty on `h < 0` reacts when it is too late.
//!
//! [`violation`] measures by how much a trajectory misses that condition. Add a multiple of it to
//! the rollout cost, and call [`Repair::apply`] or [`Mppi::repair`](crate::mppi::Mppi::repair) on
//! the plan before executing it: the average of acceptable samples need not be acceptable.
//!
//! This makes violations rarer and smaller. It proves nothing about safety; for guarantees, see
//! the [`robust-planning`](https://docs.rs/robust-planning) crate. [`stl::shield`](crate::stl::shield)
//! is a different tool: it picks the most robust of several given actions.
//!
//! ```
//! use evolutionary_planning::barrier::{Repair, violation};
//!
//! // Distances to a wall at 1 when moving by the controls from 0.
//! let distances = |controls: &[f64]| -> Vec<f64> {
//!     let mut x = 0.0;
//!     core::iter::once(1.0)
//!         .chain(controls.iter().map(|u| {
//!             x += u;
//!             1.0 - x
//!         }))
//!         .collect()
//! };
//! let mut unsafe_by = |u: &Vec<f64>| violation(&distances(u), 0.5);
//!
//! let mut plan = vec![0.8, 0.4, 0.0]; // into the wall
//! let repaired = Repair::default().apply(&mut plan, None, &mut unsafe_by);
//! assert!(repaired.violation < 1e-3);
//! assert!(distances(&plan).iter().all(|&h| h > -1e-3));
//! ```

use alloc::vec::Vec;

use crate::operators::real::Bounds;
use crate::{Objective, sanitize};

/// By how much the barrier `values` `h(x₀), h(x₁), …` along a trajectory fall faster than allowed:
/// the sum of `max(decay · h(xₖ₋₁) - h(xₖ), 0)`. Zero if the trajectory satisfies the barrier
/// condition everywhere; NaN counts as `+∞`.
///
/// With a `decay` close to `1` the trajectory has to slow down early; `0` only forbids unsafe
/// states.
///
/// # Panics
///
/// Panics if `decay` is not in `[0, 1]`.
#[must_use]
pub fn violation(values: &[f64], decay: f64) -> f64 {
    assert!((0.0..=1.0).contains(&decay), "the decay must be in [0, 1]");

    values
        .windows(2)
        .map(|pair| {
            let missing = decay * pair[0] - pair[1];
            if missing.is_nan() {
                f64::INFINITY
            } else {
                missing.max(0.0)
            }
        })
        .sum()
}

/// A local repair of a plan: gradient descent on its violation, with the gradient from finite
/// differences.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Repair {
    /// The largest number of descent steps.
    pub iterations: usize,
    /// How far a step moves the plan per unit of the gradient, positive. It halves whenever a
    /// step does not help.
    pub step: f64,
    /// How many values at the start of the plan may change, at least `1`; `usize::MAX` for all.
    /// Only the first controls are executed before the next plan, and every value costs one
    /// evaluation per iteration.
    pub values: usize,
    /// The change of a control for the finite differences, positive.
    pub difference: f64,
}

impl Default for Repair {
    /// Up to 20 steps of size `0.2` on all values, differences of `1e-4`.
    fn default() -> Self {
        Self {
            iterations: 20,
            step: 0.2,
            values: usize::MAX,
            difference: 1e-4,
        }
    }
}

/// The result of a [`Repair`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Repaired {
    /// The violation that is left, never more than before.
    pub violation: f64,
    /// The number of evaluations of the violation.
    pub evaluations: usize,
}

impl Repair {
    /// Reduces the `violation` of `plan`, which rolls a control sequence out and measures it, for
    /// example with [`violation()`]. A plan without violation stays untouched and costs one
    /// evaluation. The plan never gets worse, and it stays inside `bounds` if it was inside.
    ///
    /// # Panics
    ///
    /// Panics if a parameter is out of its documented range.
    pub fn apply<O>(
        &self,
        plan: &mut Vec<f64>,
        bounds: Option<&Bounds>,
        violation: &mut O,
    ) -> Repaired
    where
        O: Objective<Vec<f64>> + ?Sized,
    {
        assert!(
            self.step.is_finite() && self.step > 0.0 && self.values > 0,
            "a repair needs a positive step size and values to change"
        );
        assert!(
            self.difference.is_finite() && self.difference > 0.0,
            "the difference must be finite and positive"
        );

        let mut step = self.step;
        let mut gradient = None;
        let mut result = Repaired {
            violation: sanitize(violation.evaluate(plan)),
            evaluations: 1,
        };
        for _ in 0..self.iterations {
            // Nothing to repair, or nothing to follow.
            if result.violation <= 0.0 || result.violation == f64::INFINITY {
                break;
            }

            let slope = gradient.get_or_insert_with(|| self.gradient(plan, violation, &mut result));
            let mut moved = plan.clone();
            for (u, g) in moved.iter_mut().zip(&*slope) {
                *u -= step * g;
            }
            if let Some(bounds) = bounds {
                bounds.clamp(&mut moved);
            }

            let after = sanitize(violation.evaluate(&moved));
            result.evaluations += 1;
            if after < result.violation {
                result.violation = after;
                *plan = moved;
                gradient = None;
            } else {
                step *= 0.5;
            }
        }

        result
    }

    /// The forward differences of the violation at `plan`, whose violation is in `result`, for the
    /// values that may change. Values whose change makes the rollout fail count as flat.
    fn gradient<O>(&self, plan: &[f64], violation: &mut O, result: &mut Repaired) -> Vec<f64>
    where
        O: Objective<Vec<f64>> + ?Sized,
    {
        let mut probe = plan.to_vec();

        (0..plan.len().min(self.values))
            .map(|i| {
                probe[i] = plan[i] + self.difference;
                let slope = (violation.evaluate(&probe) - result.violation) / self.difference;
                probe[i] = plan[i];
                result.evaluations += 1;

                if slope.is_finite() { slope } else { 0.0 }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The violation of positions that start at `0` and move by the controls, with a wall at `1`.
    fn wall(controls: &Vec<f64>) -> f64 {
        let mut x = 0.0;
        let mut distances = alloc::vec![1.0];
        for u in controls {
            x += u;
            distances.push(1.0 - x);
        }

        violation(&distances, 0.5)
    }

    /// Falls that are slow enough, too fast, and into the unsafe side.
    #[test]
    fn violation_by_hand() {
        assert_eq!(violation(&[4.0, 2.0, 1.0, 3.0], 0.5), 0.0);
        assert_eq!(violation(&[4.0, 1.0, -1.0], 0.5), 1.0 + 1.5);
        assert_eq!(violation(&[4.0, 1.0, -1.0], 0.0), 1.0);
        assert!(violation(&[1.0, f64::NAN], 0.5).is_infinite());
    }

    /// Acceptable plans stay untouched for one evaluation.
    #[test]
    fn repair_leaves_good_plans_alone() {
        let mut plan = alloc::vec![0.5, 0.2, -0.1];
        let repaired = Repair::default().apply(&mut plan, None, &mut wall);
        assert_eq!(plan, [0.5, 0.2, -0.1]);
        assert_eq!((repaired.violation, repaired.evaluations), (0.0, 1));
    }

    /// Bad plans get better inside the bounds, only the allowed values change, and the reported
    /// violation and evaluations are right.
    #[test]
    fn repair_reduces_the_violation() {
        let mut evaluations = 0;
        let mut counted = |u: &Vec<f64>| {
            evaluations += 1;
            wall(u)
        };
        let mut plan = alloc::vec![0.9, 0.3, 0.3];
        let before = wall(&plan);
        let bounds = Bounds::uniform(3, -0.1, 1.0);
        let repair = Repair {
            values: 2,
            ..Repair::default()
        };
        let repaired = repair.apply(&mut plan, Some(&bounds), &mut counted);

        assert!(repaired.violation < 0.3 * before);
        assert!((repaired.violation - wall(&plan)).abs() < 1e-12);
        assert_eq!(repaired.evaluations, evaluations);
        assert!((plan[2] - 0.3).abs() < 1e-12 && plan.iter().all(|&u| u >= -0.1));
    }
}
