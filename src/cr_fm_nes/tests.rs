//! Tests of CR-FM-NES: the natural gradient against one computed from the definition, the
//! constants, convergence, and the limits of the state.

use alloc::vec::Vec;

use super::*;
use crate::problems::single::{ellipsoid, rosenbrock, sphere};
use crate::{Limits, SplitMix64};

/// Minimises `f` from `start` in every variable with `σ = 0.5`, until `1e-9`.
fn minimise(f: fn(&[f64]) -> f64, d: usize, start: f64, seed: u64) -> Outcome<Vec<f64>> {
    CrFmNes::new(alloc::vec![start; d], 0.5, Config::default()).minimize(
        &mut |x: &Vec<f64>| f(x),
        &mut Limits::evaluations(1_000_000).with_target(1e-9),
        &mut (),
        &mut SplitMix64::new(seed),
    )
}

/// Solves `a x = b` by elimination with pivoting; `a` is a list of rows.
fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for column in 0..n {
        let pivot = (column..n)
            .max_by(|&i, &j| a[i][column].abs().total_cmp(&a[j][column].abs()))
            .expect("rows are left");
        a.swap(column, pivot);
        b.swap(column, pivot);
        for row in 0..n {
            if row != column {
                let factor = a[row][column] / a[column][column];
                for k in column..n {
                    a[row][k] -= factor * a[column][k];
                }
                b[row] -= factor * b[column];
            }
        }
    }

    (0..n).map(|i| b[i] / a[i][i]).collect()
}

/// The product of two matrices given as rows.
fn product(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    a.iter()
        .map(|row| {
            (0..b[0].len())
                .map(|j| {
                    row.iter()
                        .zip(b)
                        .map(|(value, other)| value * other[j])
                        .sum()
                })
                .collect()
        })
        .collect()
}

/// The natural gradient of the log density of `N(0, I + v vᵀ)` at `y`, from the definition: for a
/// covariance `C(θ)` the gradient is `½ (yᵀ P_i C⁻¹ y - tr P_i)` and the Fisher information
/// `½ tr(P_i P_j)` with `P_i = C⁻¹ ∂C/∂θ_i`. The parameters are `v`, then the relative changes of
/// `D`; the blocks of the information that mix both are scaled by `alpha`.
fn gradient_by_definition(v: &[f64], y: &[f64], alpha: f64) -> Vec<f64> {
    let d = v.len();
    let gamma = 1.0 + dot(v, v);
    let unit = |i: usize, j: usize| f64::from(u8::from(i == j));
    let matrix = |entry: &dyn Fn(usize, usize) -> f64| -> Vec<Vec<f64>> {
        (0..d)
            .map(|i| (0..d).map(|j| entry(i, j)).collect())
            .collect()
    };
    let covariance = matrix(&|i, j| unit(i, j) + v[i] * v[j]);
    let inverse = matrix(&|i, j| unit(i, j) - v[i] * v[j] / gamma);
    let changes: Vec<Vec<Vec<f64>>> = (0..2 * d)
        .map(|k| {
            let change = if k < d {
                matrix(&|i, j| unit(i, k) * v[j] + unit(j, k) * v[i])
            } else {
                matrix(&|i, j| (unit(i, k - d) + unit(j, k - d)) * covariance[i][j])
            };
            product(&inverse, &change)
        })
        .collect();
    let trace = |m: &[Vec<f64>]| -> f64 { (0..d).map(|i| m[i][i]).sum() };
    let solved: Vec<f64> = inverse.iter().map(|row| dot(row, y)).collect();

    let gradient = changes
        .iter()
        .map(|p| {
            let quadratic: f64 = p.iter().zip(y).map(|(row, y)| y * dot(row, &solved)).sum();
            0.5 * (quadratic - trace(p))
        })
        .collect();
    let information = (0..2 * d)
        .map(|i| {
            (0..2 * d)
                .map(|j| {
                    let mixed = if (i < d) == (j < d) { 1.0 } else { alpha };
                    0.5 * mixed * trace(&product(&changes[i], &changes[j]))
                })
                .collect()
        })
        .collect();

    solve(information, gradient)
}

/// The five steps of the paper solve the linear system they stand for, with the exact metric and
/// with a damped one, for short and long `v` and for sums of several samples.
#[test]
fn natural_gradient_matches_its_definition() {
    let samples = [
        ([0.3, -1.2, 0.7, 2.0, -0.4, 0.9], 0.8),
        ([-0.5, 0.1, 1.5, -0.2, 1.1, 0.0], -0.3),
    ];
    for (v, exact) in [
        ([0.5, -0.4, 0.45, 0.55, 0.48, 0.5], true),
        ([3.0, 0.2, -0.1, 0.3, 0.0, 1.0], false),
        ([0.01, 0.2, -0.1, 0.0, 0.0, 0.0], false),
    ] {
        let squared = dot(&v, &v);
        let gamma: f64 = 1.0 + squared;
        let largest = v.iter().map(|v| v * v / squared).fold(0.0, f64::max);
        let inner = squared * squared + (2.0 - 1.0 / libm::sqrt(gamma)) * gamma / largest;
        let alpha = (libm::sqrt(inner) / (2.0 + squared)).min(1.0);
        assert_eq!(alpha >= 1.0, exact);

        let mut shape = Shape::round(v.len());
        shape.advance(&v, &[0.0; 6]);
        let mut gradient = Gradient::new(&shape);
        let mut expected = alloc::vec![0.0; 2 * v.len()];
        for (y, weight) in samples {
            gradient.add(&y, weight);
            let single = gradient_by_definition(&v, &y, alpha);
            for (total, value) in expected.iter_mut().zip(single) {
                *total += weight * value;
            }
        }

        let (direction, scales) = gradient.natural();
        for (value, expected) in direction.iter().chain(&scales).zip(&expected) {
            assert!(
                (value - expected).abs() < 1e-9,
                "{v:?}: {value} vs {expected}"
            );
        }
    }
}

/// The samples have the covariance `D (I + v vᵀ) D`, and its determinant stays one.
#[test]
fn shape_is_consistent() {
    let mut shape = Shape::round(3);
    shape.advance(&[1.0, -2.0, 0.5], &[0.5, -0.3, 1.0]);
    let columns: Vec<Vec<f64>> = (0..3)
        .map(|k| {
            let z: Vec<f64> = (0..3).map(|i| f64::from(u8::from(i == k))).collect();
            let mut y = alloc::vec![0.0; 3];
            shape.stretch(&z, &mut y);
            y.iter().zip(&shape.scales).map(|(y, s)| y * s).collect()
        })
        .collect();
    for (i, deviation) in shape.deviations().enumerate() {
        let variance: f64 = columns.iter().map(|column| column[i] * column[i]).sum();
        assert!((variance - deviation * deviation).abs() < 1e-12);
    }

    let determinant = shape.scales.iter().map(|s| s * s).product::<f64>() * 6.25;
    assert!((determinant - 1.0).abs() < 1e-12, "{determinant}");
}

/// A step that would make a scale negative is not taken.
#[test]
fn scales_stay_positive() {
    let mut shape = Shape::round(2);
    let before = shape.clone();
    shape.advance(&[1.0, 0.0], &[0.1, -1.5]);
    shape.advance(&[1.0, 0.0], &[0.1, f64::NAN]);

    assert_eq!(shape, before);
}

/// The population sizes printed in the paper, weights that sum to zero, and no negative learning
/// rate in low dimensions.
#[test]
fn constants() {
    for (d, lambda) in [(80, 18), (200, 20), (600, 24), (1000, 24)] {
        assert_eq!(Parameters::default_lambda(d), lambda, "d = {d}");
    }
    for d in [1, 2, 5, 80] {
        let p = Parameters::new(d, Parameters::default_lambda(d));
        let distance = p.distance_weights((1..=p.lambda).map(real));
        for weights in [&p.rank_weights, &distance] {
            assert!(weights.iter().sum::<f64>().abs() < 1e-12);
        }
        assert!(p.c_1 >= 0.0 && p.eta_b > 0.0);
    }
    // Among good samples the distant ones gain weight.
    let p = Parameters::new(20, 10);
    let distance =
        p.distance_weights([6.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0].into_iter());
    assert!(distance[0] > p.rank_weights[0]);
}

/// Standard functions from one variable to 200.
#[test]
fn converges() {
    for (f, d, start, evaluations) in [
        (sphere as fn(&[f64]) -> f64, 1, 1.0, 2_000),
        (sphere, 3, 1.0, 3_000),
        (sphere, 80, 1.0, 20_000),
        (ellipsoid, 3, 1.0, 6_000),
        (ellipsoid, 80, 1.0, 40_000),
        (ellipsoid, 200, 1.0, 90_000),
        (rosenbrock, 20, 0.0, 60_000),
    ] {
        let outcome = minimise(f, d, start, 1);

        assert!(outcome.best_cost() <= 1e-9, "d = {d}: {:?}", outcome.stats);
        assert!(
            outcome.stats.evaluations < evaluations,
            "d = {d}: {:?}",
            outcome.stats
        );
    }
}

/// The optimum in a corner of the box is found, and nothing outside is evaluated, also if an
/// infinite penalty ranks every candidate outside last.
#[test]
fn respects_bounds() {
    for penalty in [1.0, f64::INFINITY] {
        let bounds = Bounds::uniform(10, 0.5, 2.0);
        let config = Config {
            bounds: Some(bounds.clone()),
            penalty,
            ..Config::default()
        };
        let mut objective = |x: &Vec<f64>| {
            assert!(bounds.contains(x));
            sphere(x)
        };
        let outcome = CrFmNes::new(alloc::vec![1.0; 10], 0.5, config).minimize(
            &mut objective,
            &mut Limits::evaluations(20_000),
            &mut (),
            &mut SplitMix64::new(3),
        );

        let excess = outcome.best_cost() - 2.5;
        assert!(excess < 1e-6, "penalty {penalty}: {excess}");
    }
}

/// Costs without a minimum end the run early, before any candidate overflows.
#[test]
fn stops_when_diverging() {
    for d in [1, 5, 80] {
        let mut objective = |x: &Vec<f64>| {
            assert!(x.iter().all(|value| value.is_finite()));
            x[0]
        };
        let outcome = CrFmNes::new(alloc::vec![0.0; d], 0.5, Config::default()).minimize(
            &mut objective,
            &mut Limits::evaluations(100_000),
            &mut (),
            &mut SplitMix64::new(8),
        );

        assert_eq!(outcome.stop, Stop::Stagnation, "d = {d}");
        assert!(
            outcome.stats.evaluations < 20_000,
            "d = {d}: {:?}",
            outcome.stats
        );
    }
}

/// Flat costs end the run, and costs without any success do neither panic nor spoil the state.
#[test]
fn ends_without_information() {
    let flat = minimise(|_| 1.0, 5, 0.0, 4);
    assert_eq!(flat.stop, Stop::Stagnation);

    let mut nes = CrFmNes::new(alloc::vec![0.0; 5], 0.5, Config::default());
    let mut rng = SplitMix64::new(5);
    for _ in 0..200 {
        nes.ask(&mut rng);
        nes.tell(&[f64::NAN; 8]);
    }
    assert!(
        nes.mean()
            .iter()
            .chain(&[nes.sigma()])
            .all(|value| value.is_finite())
    );
}

/// Only the order of the costs matters.
#[test]
fn invariant_under_monotone_transforms() {
    let mut a = CrFmNes::new(alloc::vec![0.5; 6], 0.3, Config::default());
    let mut b = a.clone();
    let (mut rng_a, mut rng_b) = (SplitMix64::new(6), SplitMix64::new(6));
    for _ in 0..50 {
        let costs: Vec<f64> = a.ask(&mut rng_a).iter().map(|x| rosenbrock(x)).collect();
        let other: Vec<f64> = b
            .ask(&mut rng_b)
            .iter()
            .map(|x| 3.0 * libm::log1p(rosenbrock(x)) - 7.0)
            .collect();
        a.tell(&costs);
        b.tell(&other);
    }

    assert_eq!(a.mean(), b.mean());
    assert_eq!(a.sigma().to_bits(), b.sigma().to_bits());
}
