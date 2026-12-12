//! MPPI variants against plain MPPI, at equal numbers of rollouts and over several seeds.

use evolutionary_planning::SplitMix64;
use evolutionary_planning::mppi::{Annealing, Config, Mppi, Noise};

/// The seeds of every comparison.
const SEEDS: core::ops::Range<u32> = 0..20;

/// The cost of a one-dimensional plan whose steps each sit in a double well: a shallow valley
/// at `-1`, where the plans start, and a deep one at `1`, coupled by a penalty on changes.
fn double_well(plan: &[f64]) -> f64 {
    let wells: f64 = plan
        .iter()
        .map(|u| (u * u - 1.0) * (u * u - 1.0) - 0.4 * u)
        .sum();
    let changes: f64 = plan.windows(2).map(|w| (w[1] - w[0]) * (w[1] - w[0])).sum();

    wells + changes
}

/// The final cost of `controller` after `updates` updates on [`double_well`], from the shallow
/// valley.
fn escape(mut controller: Mppi, updates: usize, seed: u64) -> f64 {
    controller.set_nominal(vec![-1.0; controller.config().steps]);
    let mut rng = SplitMix64::new(seed);
    for _ in 0..updates {
        let candidates = controller.ask(&mut rng);
        let costs: Vec<f64> = candidates.iter().map(|u| double_well(u)).collect();
        controller.tell(&costs);
    }

    double_well(controller.nominal())
}

/// The mean of [`escape`] over the seeds for a controller changed by `variant`, with the
/// deviation and temperature that suit it best: 8 updates of 64 samples for 8 steps.
fn best_escape(variant: impl Fn(&mut Mppi)) -> f64 {
    let mut best = f64::INFINITY;
    for sigma in [0.3, 0.6, 1.0, 1.5, 2.0] {
        for lambda in [0.05, 0.3] {
            let total: f64 = SEEDS
                .map(|seed| {
                    let mut controller = Mppi::new(Config {
                        steps: 8,
                        sigma: vec![sigma],
                        samples: 64,
                        lambda,
                        persistence: 1.0,
                        exploration: 0.0,
                        ..Config::default()
                    });
                    variant(&mut controller);
                    escape(controller, 8, seed.into())
                })
                .sum();
            best = best.min(total / f64::from(SEEDS.end));
        }
    }

    best
}

/// Annealing and smooth noise leave the shallow valley more often than plain MPPI does with any
/// of the tried deviations and temperatures.
#[test]
fn annealing_and_smooth_noise_escape_a_local_minimum() {
    let plain = best_escape(|_| {});
    let annealed = best_escape(|controller| {
        controller.set_annealing(Annealing {
            stages: 8,
            stage_decay: 0.25,
            horizon_decay: f64::INFINITY,
        });
    });
    let smooth = best_escape(|controller| {
        controller.set_noise(Noise::Colored { exponent: 2.0 });
    });

    assert!(annealed < plain - 2.0, "{annealed} vs {plain}");
    assert!(smooth < plain - 2.0, "{smooth} vs {plain}");
}
