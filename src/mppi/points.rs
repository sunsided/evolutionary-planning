//! Where the standard normal noise of the samples comes from: fresh random numbers or a fixed,
//! evenly spread set of points.

use alloc::vec::Vec;

use rand_core::Rng;

use super::{dot, real};
use crate::rng::shuffle;
use crate::{SplitMix64, standard_normal};

/// Where the standard normal noise of the samples comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Points {
    /// Independent random numbers for every sample.
    #[default]
    Random,
    /// One fixed set of evenly spread points, computed once, whose dimensions are permuted at
    /// random before every update, as in dsMPPI (Walker et al., 2026). Small batches then cover
    /// every step and control evenly.
    ///
    /// The points come in mirrored pairs. From a perfectly symmetric situation, such as a
    /// pendulum at rest, the pairs cancel and the average stays where it is; combine them with
    /// [`Mppi::set_elites`](super::Mppi::set_elites), or execute
    /// [`Plan::best`](super::Plan::best).
    Fixed,
}

/// `count` points in `n` dimensions with the mean and, in every dimension, the quantiles and the
/// variance of the standard normal distribution.
///
/// It is a Latin hypercube of mirrored pairs: every dimension takes every quantile once, and for
/// each point its negative is in the set too. An odd last point is the origin.
pub(super) fn fixed_points(count: usize, n: usize) -> Vec<Vec<f64>> {
    // Only fixes which hypercube it is; the caller's generator permutes its dimensions.
    let mut rng = SplitMix64::new(0x006d_7070_6921);
    let mut points = alloc::vec![alloc::vec![0.0; n]; count];
    let half = count / 2;
    for dimension in 0..n {
        let mut magnitudes: Vec<f64> = (0..half)
            .map(|i| -quantile((real(i) + 0.5) / real(count)))
            .collect();
        let power = 2.0 * dot(&magnitudes, &magnitudes) / real(count);
        shuffle(&mut rng, &mut magnitudes);

        for (pair, magnitude) in magnitudes.iter().enumerate() {
            let sign = if rng.next_u64() >> 63 == 0 { 1.0 } else { -1.0 };
            let value = sign * magnitude / libm::sqrt(power);
            points[2 * pair][dimension] = value;
            points[2 * pair + 1][dimension] = -value;
        }
    }

    points
}

/// Fills `noise` with the noise of one batch: the `fixed` points with permuted dimensions, and
/// random numbers for the samples beyond them.
pub(super) fn fill<R: Rng + ?Sized>(noise: &mut [Vec<f64>], fixed: &[Vec<f64>], rng: &mut R) {
    let (even, random) = noise.split_at_mut(fixed.len().min(noise.len()));
    if let Some(first) = fixed.first() {
        let mut order: Vec<usize> = (0..first.len()).collect();
        shuffle(rng, &mut order);
        for (sample, point) in even.iter_mut().zip(fixed) {
            for (z, &from) in sample.iter_mut().zip(&order) {
                *z = point[from];
            }
        }
    }

    for z in random.iter_mut().flatten() {
        *z = standard_normal(rng);
    }
}

/// The standard normal quantile of `probability` in `(0, ½]`, by bisection.
fn quantile(probability: f64) -> f64 {
    // The normal distribution has no mass that matters below -40.
    let (mut low, mut high) = (-40.0, 0.0);
    for _ in 0..64 {
        let middle = f64::midpoint(low, high);
        let below = 0.5 * libm::erfc(-middle * core::f64::consts::FRAC_1_SQRT_2);
        if below < probability {
            low = middle;
        } else {
            high = middle;
        }
    }

    f64::midpoint(low, high)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Known quantiles of the standard normal distribution.
    #[test]
    fn quantiles() {
        for (probability, expected) in [(0.5, 0.0), (0.025, -1.959_963_985), (1e-9, -5.997_807_015)]
        {
            assert!((quantile(probability) - expected).abs() < 1e-8);
        }
    }

    /// Every dimension has mean zero, variance one and distinct values, for even and odd counts,
    /// and permuting the dimensions keeps that.
    #[test]
    fn points_are_standardised() {
        for count in [2, 9, 64] {
            let fixed = fixed_points(count, 5);
            let mut noise = fixed.clone();
            fill(&mut noise, &fixed, &mut SplitMix64::new(1));
            for set in [fixed, noise] {
                for dimension in 0..5 {
                    let mut values: Vec<f64> = set.iter().map(|point| point[dimension]).collect();
                    assert!(values.iter().sum::<f64>().abs() < 1e-9);
                    assert!((dot(&values, &values) / real(count) - 1.0).abs() < 1e-9);
                    values.sort_by(f64::total_cmp);
                    assert!(values.windows(2).all(|w| w[0] < w[1]));
                }
            }
        }
    }

    /// Samples beyond the set are random, and an empty set leaves all of them so.
    #[test]
    fn missing_points_are_random() {
        let mut noise = alloc::vec![alloc::vec![0.0; 3]; 4];
        fill(&mut noise, &[], &mut SplitMix64::new(2));
        let mut rng = SplitMix64::new(2);
        for z in noise.iter().flatten() {
            assert!((z - standard_normal(&mut rng)).abs() < 1e-15);
        }
    }
}
