//! The correlation of the sampling noise over time: white, low-pass filtered or coloured.

use alloc::vec::Vec;
use core::f64::consts::PI;

use super::matrix::Lower;
use super::real;

/// How the sampling noise of one control is correlated over the steps of a plan.
///
/// Smooth noise makes smooth plans, and it moves a system with inertia further than white noise
/// of the same deviation, whose pushes cancel out. Every kind is stationary and normalised:
/// [`Config::sigma`](super::Config::sigma) is the deviation of the noise at every step, after
/// the filter.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Noise {
    /// Independent noise at every step.
    #[default]
    White,
    /// White noise through a Butterworth low-pass filter in its steady state: LP-MPPI
    /// (Kicki, 2025).
    LowPass {
        /// The cutoff frequency as a fraction in `(0, 1)` of the Nyquist frequency, which is one
        /// change of direction per step. Lower is smoother.
        cutoff: f64,
        /// The order of the filter, at least `1`. Higher orders fall off more steeply above the
        /// cutoff.
        order: u32,
    },
    /// Noise whose power falls with the frequency as `f^-exponent`: `0` is white, `1` pink, `2`
    /// red (Vlahov et al., 2024).
    Colored {
        /// The exponent, finite and not negative.
        exponent: f64,
    },
}

impl Noise {
    /// The factor of the correlation matrix over `steps` steps; `None` for white noise.
    ///
    /// # Panics
    ///
    /// Panics if a parameter is out of its documented range.
    pub(super) fn factor(self, steps: usize) -> Option<Lower> {
        /// Added to the variance of the normalised noise. Strongly filtered noise has directions
        /// whose variance is below the rounding error of the factorisation.
        const JITTER: f64 = 1e-9;

        if self == Self::White {
            return None;
        }

        let correlation = self.autocorrelation(steps);
        let matrix: Vec<f64> = (0..steps * steps)
            .map(|at| {
                let (i, j) = (at / steps, at % steps);
                let jitter = if i == j { JITTER } else { 0.0 };
                (correlation[i.abs_diff(j)] + jitter) / (1.0 + JITTER)
            })
            .collect();

        Some(Lower::cholesky(&matrix, steps).expect("an autocorrelation is positive semidefinite"))
    }

    /// The correlation of two steps by their distance `0..steps`, starting at `1`.
    ///
    /// By the Wiener-Khinchin theorem it is the cosine transform of the power spectrum, taken
    /// here as a sum over bands of frequencies.
    fn autocorrelation(self, steps: usize) -> Vec<f64> {
        let spectrum = self.spectrum(steps);
        let power: f64 = spectrum.iter().map(|(_, power)| power).sum();

        (0..steps)
            .map(|lag| {
                let at_lag: f64 = spectrum
                    .iter()
                    .map(|(frequency, power)| power * libm::cos(PI * frequency * real(lag)))
                    .sum();
                at_lag / power
            })
            .collect()
    }

    /// The power in bands of frequencies, as `(fraction of the Nyquist frequency, power)`.
    ///
    /// # Panics
    ///
    /// Panics if a parameter is out of its documented range.
    fn spectrum(self, steps: usize) -> Vec<(f64, f64)> {
        match self {
            Self::White => alloc::vec![(0.0, 1.0)],
            Self::LowPass { cutoff, order } => {
                assert!(
                    cutoff > 0.0 && cutoff < 1.0 && order > 0,
                    "a low-pass filter needs a cutoff in (0, 1) and an order"
                );
                let bands = 4096.max(8 * steps);
                // A cutoff below the first band would leave no power at all. Noise that slow is
                // constant over the plan either way.
                let edge = libm::tan(0.5 * PI * cutoff.max(0.5 / real(bands)));
                (0..bands)
                    .map(|band| {
                        let frequency = (real(band) + 0.5) / real(bands);
                        let ratio = libm::tan(0.5 * PI * frequency) / edge;
                        let power = 1.0 / (1.0 + libm::pow(ratio, 2.0 * f64::from(order)));
                        (frequency, power)
                    })
                    .collect()
            }
            Self::Colored { exponent } => {
                assert!(
                    exponent.is_finite() && exponent >= 0.0,
                    "the exponent must be finite and not negative"
                );
                // The harmonics of twice the horizon: those of the horizon itself would make
                // the noise periodic, with the last step as close to the first as its neighbour.
                // The constant part gets the power of the lowest harmonic, as in the paper.
                (0..=steps)
                    .map(|n| {
                        let frequency = real(n) / real(steps);
                        let lowest = 1.0 / real(steps);
                        // Harmonics other than the ends stand for a pair ±f. The power is
                        // relative to the lowest one, which keeps large exponents finite.
                        let pair = if n == 0 || n == steps { 1.0 } else { 2.0 };
                        (
                            frequency,
                            pair * libm::pow((frequency / lowest).max(1.0), -exponent),
                        )
                    })
                    .collect()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// First-order filters have a recursion to compare with: `y = a y' + b (x + x')` with
    /// `a = (1 - w) / (1 + w)`, `w = tan(π fc / 2)`, has the correlations
    /// `r₁ = (1 + a) / 2` and `r_{k+1} = a r_k`.
    #[test]
    fn first_order_low_pass_matches_its_recursion() {
        let w = libm::tan(0.5 * PI * 0.2);
        let a = (1.0 - w) / (1.0 + w);
        let correlation = Noise::LowPass {
            cutoff: 0.2,
            order: 1,
        }
        .autocorrelation(5);

        let mut expected = f64::midpoint(1.0, a);
        for actual in &correlation[1..] {
            assert!((actual - expected).abs() < 1e-9, "{actual} vs {expected}");
            expected *= a;
        }
    }

    /// Exponent zero is white, larger exponents are smoother, and the ends of the plan are not
    /// tied together.
    #[test]
    fn colored_noise_gets_smoother_with_the_exponent() {
        let at = |exponent: f64| Noise::Colored { exponent }.autocorrelation(20);
        assert!(at(0.0)[1..].iter().all(|r| r.abs() < 1e-12));
        assert!(at(1.0)[1] > 0.2 && at(2.0)[1] > at(1.0)[1]);
        assert!(at(2.0)[19] < 0.5 * at(2.0)[1]);
    }

    /// Filters far below the resolution of the factorisation still give a usable factor.
    #[test]
    fn strong_filters_factorise() {
        for steps in [1, 2, 20, 100] {
            for order in [1, 4, 8] {
                for cutoff in [0.001, 0.05, 0.9] {
                    assert!(Noise::LowPass { cutoff, order }.factor(steps).is_some());
                }
            }
            assert!(Noise::Colored { exponent: 6.0 }.factor(steps).is_some());
        }
    }

    /// Every parameter in the documented ranges gives a usable factor, also those with hardly any
    /// power left, and the noise is nearly the same at neighbouring steps then.
    #[test]
    fn extreme_parameters_factorise() {
        for steps in [1, 2, 20, 1000] {
            for noise in [
                Noise::LowPass {
                    cutoff: 1e-6,
                    order: 1,
                },
                Noise::LowPass {
                    cutoff: 1e-6,
                    order: 32,
                },
                Noise::LowPass {
                    cutoff: f64::MIN_POSITIVE,
                    order: u32::MAX,
                },
                Noise::Colored { exponent: 1e6 },
            ] {
                assert!(noise.factor(steps).is_some(), "{noise:?}, {steps} steps");
                if steps >= 20 {
                    let neighbour = noise.autocorrelation(steps)[1];
                    assert!(neighbour > 0.9, "{noise:?}, {steps} steps: {neighbour}");
                }
            }
        }
    }
}
