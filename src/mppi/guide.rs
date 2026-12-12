//! Guide particles that pick one mode of the cost before MPPI averages over it.

use alloc::vec::Vec;

use super::matrix::Lower;

/// Picking one mode of the cost before every control period, as in Stein variational guided MPPI
/// (SVG-MPPI, Honda et al., 2023).
///
/// The average of plans that pass an obstacle on the left and on the right runs into it. A few
/// guide particles therefore follow an estimated gradient first, which leads each of them to one
/// side. The cheapest one becomes the plan, and the noise of every step and control is fitted to
/// the valley that the particle descended into.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Guide {
    /// The number of particles, at least `1`. The first one starts at the current plan, the
    /// others at samples around it.
    pub particles: usize,
    /// Gradient steps per particle, at least `1`.
    pub iterations: usize,
    /// Rollouts per gradient estimate, at least `1`.
    pub samples: usize,
    /// The step size in `(0, 1]`: the fraction of the way to the weighted average of the samples.
    pub step: f64,
    /// The smallest and the largest deviation that may be fitted, as multiples of
    /// [`Config::sigma`](super::Config::sigma), positive. The largest one is also used where the
    /// particle did not see a valley.
    pub deviations: (f64, f64),
}

impl Default for Guide {
    /// One particle as in the paper, five steps of size `1` from 32 rollouts each, deviations
    /// between `0.2` and `1` times the configured ones.
    fn default() -> Self {
        Self {
            particles: 1,
            iterations: 5,
            samples: 32,
            step: 1.0,
            deviations: (0.2, 1.0),
        }
    }
}

impl Guide {
    /// The number of evaluations per control period: those of the gradients, and one for every
    /// point on the way of a particle.
    #[must_use]
    pub fn evaluations(&self) -> usize {
        self.particles * (self.iterations * (self.samples + 1) + 1)
    }

    /// Checks every documented range.
    ///
    /// # Panics
    ///
    /// Panics if a parameter is out of range.
    pub(super) fn validate(&self) {
        assert!(
            self.particles > 0 && self.iterations > 0 && self.samples > 0,
            "a guide needs at least one particle, iteration and sample"
        );
        assert!(
            self.step > 0.0 && self.step <= 1.0,
            "the step size must be in (0, 1]"
        );
        let (low, high) = self.deviations;
        assert!(
            low > 0.0 && low <= high && high.is_finite(),
            "deviations must be finite, positive and in order"
        );
    }

    /// The deviation of every value of a plan, fitted to the `path` of a particle, given the
    /// largest allowed ones times [`Guide::deviations`] as `sigma` per control.
    pub(super) fn fit_deviations(&self, path: &Path, sigma: &[f64], lambda: f64) -> Vec<f64> {
        let (low, high) = self.deviations;

        (0..path.end().len())
            .map(|i| {
                let unit = sigma[i % sigma.len()];
                let fitted = path.deviation(i, unit, lambda).unwrap_or(f64::INFINITY);
                fitted.clamp(low * unit, high * unit)
            })
            .collect()
    }
}

/// The way of one particle down the cost.
pub(super) struct Path {
    /// The plans it visited, in order; never empty.
    pub(super) plans: Vec<Vec<f64>>,
    /// The cost of each plan.
    pub(super) costs: Vec<f64>,
}

impl Path {
    /// The last plan.
    pub(super) fn end(&self) -> &[f64] {
        &self.plans[self.plans.len() - 1]
    }

    /// The cost of the last plan.
    pub(super) fn end_cost(&self) -> f64 {
        self.costs[self.costs.len() - 1]
    }

    /// The deviation of a Gaussian in value `index` fitted to the weights `b = exp(-cost / λ)`
    /// along the path, or `None` if they do not look like one.
    ///
    /// This is the weighted least-squares fit of the parabola `ln b = z₀ + z₁ a + z₂ a²` with the
    /// weights `b²`, whose deviation is `√(-1 / (2 z₂))`. The positions `a` are measured from the
    /// end of the path in units of `unit`, which only improves the conditioning.
    fn deviation(&self, index: usize, unit: f64, lambda: f64) -> Option<f64> {
        let min = self.costs.iter().copied().fold(f64::INFINITY, f64::min);
        let mut normal = [0.0; 9];
        let mut target = [0.0; 3];
        for (plan, cost) in self.plans.iter().zip(&self.costs) {
            let log_weight = -(cost - min) / lambda;
            let weight = libm::exp(2.0 * log_weight);
            // Also skips failed rollouts, whose logarithm is not finite.
            if weight.is_nan() || weight <= 0.0 {
                continue;
            }

            let a = (plan[index] - self.end()[index]) / unit;
            let powers = [1.0, a, a * a];
            for (i, p) in powers.iter().enumerate() {
                target[i] += weight * p * log_weight;
                for (j, q) in powers.iter().enumerate() {
                    normal[3 * i + j] += weight * p * q;
                }
            }
        }

        let factor = Lower::cholesky(&normal, 3)?;
        factor.solve(&mut target, 0, 1);
        factor.solve_transposed(&mut target, 0, 1);

        (target[2] < 0.0).then(|| unit * libm::sqrt(-0.5 / target[2]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A path down a parabola `c a² / 2` in one value has the deviation `√(λ / c)`, and limits
    /// apply; a value that never moved gets the largest deviation.
    #[test]
    fn deviation_of_a_parabola() {
        let path = Path {
            plans: [1.0, 0.6, 0.3, 0.1]
                .iter()
                .map(|&a| alloc::vec![a, 0.7])
                .collect(),
            costs: [1.0, 0.6, 0.3, 0.1].map(|a: f64| 2.0 * a * a).to_vec(),
        };
        let guide = Guide {
            deviations: (0.1, 2.0),
            ..Guide::default()
        };
        let fitted = guide.fit_deviations(&path, &[0.5], 0.25);
        assert!((fitted[0] - 0.25).abs() < 1e-9 && (fitted[1] - 1.0).abs() < 1e-12);

        let narrow = Guide {
            deviations: (0.1, 0.3),
            ..guide
        };
        assert!((narrow.fit_deviations(&path, &[0.5], 0.25)[0] - 0.15).abs() < 1e-12);
    }
}
