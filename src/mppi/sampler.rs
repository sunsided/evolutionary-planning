//! The Gaussian that an MPPI controller samples its perturbations from, as a linear map of
//! standard normal noise.

use alloc::vec::Vec;

use super::matrix::Lower;

/// A zero-mean Gaussian over plans, `S = L Lᵀ`, kept as the map `L` from standard normal noise.
///
/// Usually `L` is the product of a deviation per value, a correlation between the controls of a
/// step and a correlation over time; a full factor replaces all three.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Sampler {
    /// The number of controls per step.
    per_step: usize,
    /// The standard deviation of every value of a plan, step-major.
    pub(super) deviations: Vec<f64>,
    /// The factor of the correlation over time, the same for every control; `None` is
    /// independent.
    time: Option<Lower>,
    /// The [gain](Lower::gain) of that correlation, at least `1`: how much further the noise moves
    /// a plan than independent noise would, in its smoothest directions, as a factor on the
    /// variance.
    time_gain: f64,
    /// The factor of the correlation between the controls of one step; `None` is independent.
    pub(super) controls: Option<Lower>,
    /// The factor of a covariance over the whole plan, used instead of the fields above.
    pub(super) full: Option<Lower>,
    /// A factor for every step on top of the covariance: the annealing schedule.
    pub(super) scales: Vec<f64>,
}

impl Sampler {
    /// Independent noise with the deviations `sigma`, one per control, in each of `steps` steps.
    pub(super) fn independent(sigma: &[f64], steps: usize) -> Self {
        Self {
            per_step: sigma.len(),
            deviations: sigma.repeat(steps),
            time: None,
            time_gain: 1.0,
            controls: None,
            full: None,
            scales: alloc::vec![1.0; steps],
        }
    }

    /// Replaces the correlation over time.
    pub(super) fn correlate_time(&mut self, time: Option<Lower>) {
        self.time_gain = time.as_ref().map_or(1.0, Lower::gain);
        self.time = time;
    }

    /// The factor on the variances by which control effort is priced, see
    /// [`Mppi::set_noise`](super::Mppi::set_noise). A full covariance does not change the price.
    pub(super) fn effort_gain(&self) -> f64 {
        if self.full.is_some() {
            1.0
        } else {
            self.time_gain
        }
    }

    /// Replaces standard normal `noise` by a perturbation, `L · noise`.
    pub(super) fn color(&self, noise: &mut [f64]) {
        if let Some(full) = &self.full {
            full.multiply(noise, 0, 1);
        } else {
            if let Some(time) = &self.time {
                (0..self.per_step).for_each(|c| time.multiply(noise, c, self.per_step));
            }

            if let Some(controls) = &self.controls {
                (0..self.scales.len()).for_each(|t| controls.multiply(noise, t * self.per_step, 1));
            }

            for (value, deviation) in noise.iter_mut().zip(&self.deviations) {
                *value *= deviation;
            }
        }

        for (i, value) in noise.iter_mut().enumerate() {
            *value *= self.scales[i / self.per_step];
        }
    }

    /// Replaces a gradient with respect to the perturbation by one with respect to the noise,
    /// `Lᵀ · gradient`.
    pub(super) fn color_transposed(&self, gradient: &mut [f64]) {
        for (i, value) in gradient.iter_mut().enumerate() {
            *value *= self.scales[i / self.per_step];
        }

        if let Some(full) = &self.full {
            full.multiply_transposed(gradient, 0, 1);
            return;
        }

        for (value, deviation) in gradient.iter_mut().zip(&self.deviations) {
            *value *= deviation;
        }

        if let Some(controls) = &self.controls {
            for t in 0..self.scales.len() {
                controls.multiply_transposed(gradient, t * self.per_step, 1);
            }
        }

        if let Some(time) = &self.time {
            (0..self.per_step).for_each(|c| time.multiply_transposed(gradient, c, self.per_step));
        }
    }

    /// Replaces a perturbation by the noise it comes from, `L⁻¹ · perturbation`.
    pub(super) fn whiten(&self, perturbation: &mut [f64]) {
        for (i, value) in perturbation.iter_mut().enumerate() {
            *value /= self.scales[i / self.per_step];
        }

        if let Some(full) = &self.full {
            full.solve(perturbation, 0, 1);
            return;
        }

        for (value, deviation) in perturbation.iter_mut().zip(&self.deviations) {
            *value /= deviation;
        }

        if let Some(controls) = &self.controls {
            (0..self.scales.len()).for_each(|t| controls.solve(perturbation, t * self.per_step, 1));
        }

        if let Some(time) = &self.time {
            (0..self.per_step).for_each(|c| time.solve(perturbation, c, self.per_step));
        }
    }
}
