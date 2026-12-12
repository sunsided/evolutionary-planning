//! Diffusion-style annealing: several updates per control period with shrinking noise.

use alloc::vec::Vec;

use super::real;

/// A schedule of updates within one control period whose noise shrinks from stage to stage, as
/// in DIAL-MPC (Xue et al., 2024): the wide early stages find the right valley of the cost, the
/// narrow late ones settle in it.
///
/// With `N` stages, stage `s = 0, 1, …` multiplies the variance of step `h` of `H` by
/// `exp(-s / (β₁ N) - (H - h) / (β₂ H))`, where `β₁` is [`Annealing::stage_decay`] and `β₂` is
/// [`Annealing::horizon_decay`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Annealing {
    /// Updates per control period, at least `1`.
    pub stages: usize,
    /// `β₁ > 0`: the smaller, the faster the noise shrinks from stage to stage;
    /// `f64::INFINITY` repeats the same noise.
    pub stage_decay: f64,
    /// `β₂ > 0`: the smaller, the less noise the near steps get compared with the far ones. They
    /// were refined in earlier periods already. `f64::INFINITY` treats all steps alike.
    pub horizon_decay: f64,
}

impl Default for Annealing {
    /// Four stages, `β₁ = 0.5`, `β₂ = 1`.
    fn default() -> Self {
        Self {
            stages: 4,
            stage_decay: 0.5,
            horizon_decay: 1.0,
        }
    }
}

impl Annealing {
    /// One update per period with the configured noise.
    pub(super) const NONE: Self = Self {
        stages: 1,
        stage_decay: f64::INFINITY,
        horizon_decay: f64::INFINITY,
    };

    /// Checks every documented range.
    ///
    /// # Panics
    ///
    /// Panics if a parameter is out of range.
    pub(super) fn validate(&self) {
        assert!(self.stages > 0, "annealing needs at least one stage");
        assert!(
            self.stage_decay > 0.0 && self.horizon_decay > 0.0,
            "decays must be positive"
        );
    }

    /// The factor on the deviation of each of `steps` steps in stage `stage`.
    pub(super) fn scales(&self, stage: usize, steps: usize) -> Vec<f64> {
        let progress = real(stage) / real(self.stages) / self.stage_decay;

        (1..=steps)
            .map(|h| {
                let remaining = real(steps - h) / real(steps) / self.horizon_decay;
                libm::exp(-0.5 * (progress + remaining))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The variances of equation (7) by hand, and no change without annealing.
    #[test]
    fn schedule_by_hand() {
        let annealing = Annealing {
            stages: 2,
            stage_decay: 0.5,
            horizon_decay: 1.0,
        };
        let exponents: Vec<f64> = [0, 1]
            .iter()
            .flat_map(|&stage| annealing.scales(stage, 2))
            .map(|scale| -2.0 * libm::log(scale))
            .collect();
        for (actual, expected) in exponents.iter().zip([0.5, 0.0, 1.5, 1.0]) {
            assert!((actual - expected).abs() < 1e-12, "{exponents:?}");
        }

        assert_eq!(Annealing::NONE.scales(0, 3), [1.0; 3]);
    }
}
