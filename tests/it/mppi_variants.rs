//! MPPI variants against plain MPPI, at equal numbers of rollouts and over several seeds.

use evolutionary_planning::SplitMix64;
use evolutionary_planning::mppi::{
    Annealing, Config, Curvature, Guide, Mppi, Noise, optimal_covariance,
};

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

/// The curvatures of [`ill_conditioned`].
const CURVATURES: [f64; 4] = [100.0, 1.0, 10.0, 0.1];

/// A quadratic cost with very different curvatures and its optimum at `1`.
fn ill_conditioned(plan: &[f64]) -> f64 {
    plan.iter()
        .zip(CURVATURES)
        .map(|(u, c)| 0.5 * c * (u - 1.0) * (u - 1.0))
        .sum()
}

/// The mean cost over the seeds after eight updates on [`ill_conditioned`] with `samples`
/// samples each, for a controller changed by `variant`.
fn after_eight_updates(samples: usize, variant: impl Fn(&mut Mppi)) -> f64 {
    let total: f64 = SEEDS
        .map(|seed| {
            let mut controller = Mppi::new(Config {
                steps: 4,
                samples,
                lambda: 0.1,
                persistence: 1.0,
                ..Config::default()
            });
            variant(&mut controller);
            let mut rng = SplitMix64::new(seed.into());
            for _ in 0..8 {
                // Keeps `replan` from shifting the plan: the problem does not move.
                controller.set_nominal(controller.nominal().to_vec());
                controller.replan(&mut |u: &Vec<f64>| ill_conditioned(u), &mut rng);
            }

            ill_conditioned(controller.nominal())
        })
        .sum();

    total / f64::from(SEEDS.end)
}

/// At equal rollouts the optimal covariance beats independent noise of the same determinant if
/// the Hessian is known, and sampling around an estimated model beats both although it pays for
/// the estimate.
#[test]
fn curvature_helps_on_an_ill_conditioned_cost() {
    let plain = after_eight_updates(120, |_| {});
    let shaped = after_eight_updates(120, |controller| {
        let mut hessian = vec![0.0; 16];
        for (i, curvature) in CURVATURES.into_iter().enumerate() {
            hessian[5 * i] = curvature;
        }
        controller.set_covariance(&optimal_covariance(&hessian, 0.5));
    });
    let reduced = after_eight_updates(40, |controller| {
        controller.set_curvature(Some(Curvature {
            pairs: 40,
            ..Curvature::default()
        }));
    });

    assert!(shaped < 0.7 * plain, "{shaped} vs {plain}");
    assert!(reduced < 0.3 * shaped, "{reduced} vs {shaped}");
}

/// The path of a robot that moves forward at constant speed and steers sideways with the plan:
/// `(cost, collided)`. A disc of radius `0.5` lies straight ahead at a distance of `1.5`, and
/// the robot should stay near the line through its centre.
fn pass_obstacle(plan: &[f64]) -> (f64, bool) {
    let (mut x, mut y, mut cost, mut collided) = (0.0, 0.0, 0.0, false);
    for u in plan {
        x += 0.15;
        y += 0.15 * u;
        collided |= (x - 1.5) * (x - 1.5) + y * y < 0.25;
        cost += 0.1 * y * y + 0.02 * u * u;
    }

    (cost + if collided { 100.0 } else { 0.0 }, collided)
}

/// In how many of all runs, over the seeds and a range of deviations and temperatures, the plan
/// after one control period of 512 rollouts on [`pass_obstacle`] collides.
fn collisions(guide: Option<Guide>) -> usize {
    let samples = 512 - guide.map_or(0, |guide| guide.evaluations());
    let settings = [0.5, 1.0, 1.5]
        .iter()
        .flat_map(|&sigma| [0.02, 0.1, 0.5].map(|lambda| (sigma, lambda)));

    settings
        .flat_map(|setting| SEEDS.map(move |seed| (setting, seed)))
        .filter(|&((sigma, lambda), seed)| {
            let mut controller = Mppi::new(Config {
                steps: 20,
                sigma: vec![sigma],
                samples,
                lambda,
                persistence: 1.0,
                ..Config::default()
            });
            controller.set_guide(guide);
            let mut evaluations = 0;
            let mut cost = |u: &Vec<f64>| {
                evaluations += 1;
                pass_obstacle(u).0
            };
            let plan = controller.replan(&mut cost, &mut SplitMix64::new(seed.into()));
            assert_eq!(evaluations, 512);

            pass_obstacle(&plan.controls).1
        })
        .count()
}

/// The average of plans that pass an obstacle on either side runs into it; a guide picks one
/// side first.
#[test]
fn guide_picks_one_side_of_an_obstacle() {
    let plain = collisions(None);
    for particles in [1, 4] {
        let guided = collisions(Some(Guide {
            particles,
            samples: 32 / particles,
            ..Guide::default()
        }));
        assert!(
            10 * guided < plain,
            "{guided} vs {plain} with {particles} particles"
        );
    }
}
