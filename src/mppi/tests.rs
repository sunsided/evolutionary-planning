//! Tests of the MPPI controller: the closed-form optimum of a quadratic cost, the edge cases of
//! the weights, bounds, smoothing and closed-loop control.

use super::matrix::Lower;
use super::*;
use crate::SplitMix64;

/// Asserts that `a` and `b` agree to `tolerance`, value by value.
fn assert_close(a: &[f64], b: &[f64], tolerance: f64) {
    assert_eq!(a.len(), b.len());
    assert!(
        a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tolerance),
        "{a:?} vs {b:?}"
    );
}

/// The quadratic cost `½ ‖v - target‖²`.
fn quadratic(target: f64) -> impl FnMut(&Vec<f64>) -> f64 {
    move |v| v.iter().map(|x| 0.5 * (x - target) * (x - target)).sum()
}

/// One update of a plan of two steps and two controls with deviations 0.5 and 0.8, from
/// `nominal` everywhere, under [`quadratic`] with target 1 and `λ = 0.5`.
fn quadratic_update(nominal: f64, persistence: f64, exploration: f64) -> Vec<f64> {
    let mut mppi = Mppi::new(Config {
        steps: 2,
        sigma: alloc::vec![0.5, 0.8],
        samples: 200_000,
        lambda: 0.5,
        persistence,
        exploration,
        ..Config::default()
    });
    mppi.set_nominal(alloc::vec![nominal; 4]);

    mppi.replan(&mut quadratic(1.0), &mut SplitMix64::new(11))
        .controls
}

/// For the base distribution `N(b, σ²)` and the cost `½ (v - a)²` the optimal distribution is
/// Gaussian with mean `(λ b + σ² a) / (λ + σ²)`. The update must land there from any plan, with
/// or without exploring samples: the importance weights are unbiased.
#[test]
fn quadratic_cost_has_the_closed_form_optimum() {
    let optimum = |base: f64, sigma: f64| (0.5 * base + sigma * sigma) / (0.5 + sigma * sigma);
    // Plans far from the optimum leave too few effective samples for a tight tolerance.
    for nominal in [-0.2, 0.0, 0.3] {
        for persistence in [0.0, 0.5, 1.0] {
            for exploration in [0.0, 0.3, 1.0] {
                let base = persistence * nominal;
                let expected = [optimum(base, 0.5), optimum(base, 0.8)].repeat(2);
                let controls = quadratic_update(nominal, persistence, exploration);

                assert_close(&controls, &expected, 0.02);
            }
        }
    }
}

/// With a tiny temperature the plan is the cheapest sample; with a huge one all weights are
/// equal.
#[test]
fn temperature_limits() {
    let update = |lambda| {
        let mut mppi = Mppi::new(Config {
            lambda,
            samples: 64,
            exploration: 0.0,
            ..Config::default()
        });
        let candidates = mppi.ask(&mut SplitMix64::new(2)).to_vec();
        let costs: Vec<f64> = candidates.iter().map(quadratic(1.0)).collect();
        let best = candidates[crate::ranking(&costs)[0]].clone();

        (mppi.tell(&costs), best)
    };
    let (cold, best) = update(1e-9);
    let (hot, _) = update(1e9);

    assert_close(&cold.controls, &best, 1e-12);
    assert!((cold.effective_samples - 1.0).abs() < 1e-9);
    assert!((hot.effective_samples - 64.0).abs() < 1e-6);
}

/// Failed rollouts (NaN or `+∞`) get no weight; if all fail, the plan stays.
#[test]
fn failed_rollouts() {
    let mut mppi = Mppi::new(Config {
        steps: 3,
        samples: 4,
        ..Config::default()
    });
    mppi.set_nominal(alloc::vec![0.1, 0.2, 0.3]);
    let mut rng = SplitMix64::new(3);

    mppi.ask(&mut rng);
    let failed = mppi.tell(&[f64::NAN, f64::INFINITY, f64::NAN, f64::INFINITY]);
    assert_eq!(failed.controls, [0.1, 0.2, 0.3]);
    assert_eq!(failed.min_cost, f64::INFINITY);
    assert_eq!(failed.effective_samples, 0.0);

    let survivor = mppi.ask(&mut rng)[2].clone();
    let plan = mppi.tell(&[f64::NAN, f64::INFINITY, 5.0, f64::NAN]);
    assert_close(&plan.controls, &survivor, 1e-12);
    assert_eq!(plan.min_cost, 5.0);

    let survivor = mppi.ask(&mut rng)[1].clone();
    let plan = mppi.tell(&[0.0, f64::NEG_INFINITY, 5.0, 1.0]);
    assert_close(&plan.controls, &survivor, 1e-12);
}

/// The objective and the caller only ever see controls inside the bounds, and an optimum
/// outside them is approached up to the bound itself.
#[test]
fn bounded_controls() {
    let mut mppi = Mppi::new(Config {
        steps: 4,
        sigma: alloc::vec![0.5, 0.5],
        lambda: 0.01,
        smoothing: 2,
        bounds: Some(alloc::vec![(-0.2, 0.2), (0.1, 0.3)]),
        ..Config::default()
    });
    let inside = |controls: &[f64]| {
        controls
            .chunks(2)
            .all(|u| (-0.2..=0.2).contains(&u[0]) && (0.1..=0.3).contains(&u[1]))
    };
    assert_eq!(mppi.nominal()[..2], [0.0, 0.1]);

    let mut rng = SplitMix64::new(4);
    for _ in 0..20 {
        let plan = mppi.replan(
            &mut |u: &Vec<f64>| {
                assert!(inside(u), "{u:?}");
                quadratic(5.0)(u)
            },
            &mut rng,
        );
        assert!(inside(&plan.controls), "{:?}", plan.controls);
    }

    assert_close(mppi.nominal(), &[0.2, 0.3].repeat(4), 1e-9);
}

/// `replan` spends exactly the configured number of evaluations.
#[test]
fn exact_evaluations() {
    let mut mppi = Mppi::new(Config {
        samples: 37,
        ..Config::default()
    });
    let mut evaluations = 0;
    mppi.replan(
        &mut |_: &Vec<f64>| {
            evaluations += 1;
            0.0
        },
        &mut SplitMix64::new(5),
    );

    assert_eq!(evaluations, 37);
}

/// `replan` equals the explicit ask, tell and advance loop.
#[test]
fn replan_is_ask_tell_advance() {
    let config = Config {
        smoothing: 2,
        ..Config::default()
    };
    let (mut a, mut b) = (Mppi::new(config.clone()), Mppi::new(config));
    let (mut rng_a, mut rng_b) = (SplitMix64::new(6), SplitMix64::new(6));
    for _ in 0..5 {
        let replanned = a.replan(&mut quadratic(1.0), &mut rng_a);
        let costs: Vec<f64> = b.ask(&mut rng_b).iter().map(quadratic(1.0)).collect();
        let told = b.tell(&costs);
        b.advance();

        assert_eq!(replanned, told);
    }
}

/// Advancing shifts the plan by one step and repeats the last one.
#[test]
fn advance_shifts() {
    let mut mppi = Mppi::new(Config {
        steps: 3,
        ..Config::default()
    });
    mppi.set_nominal(alloc::vec![1.0, 2.0, 3.0]);
    mppi.advance();

    assert_eq!(mppi.nominal(), [2.0, 3.0, 3.0]);
}

/// Costs of candidates that belong to an older plan are refused.
#[test]
#[should_panic(expected = "tell without ask")]
fn advance_discards_candidates() {
    let mut mppi = Mppi::new(Config::default());
    mppi.ask(&mut SplitMix64::new(1));
    mppi.advance();
    mppi.tell(&[0.0; 256]);
}

/// The published five-point quadratic filter, and no effect on three points.
#[test]
fn savitzky_golay_weights() {
    assert_close(&savitzky_golay(1), &[0.0, 1.0, 0.0], 1e-15);
    let five = [-3.0, 12.0, 17.0, 12.0, -3.0].map(|w| w / 35.0);
    assert_close(&savitzky_golay(2), &five, 1e-15);
    assert!((savitzky_golay(7).iter().sum::<f64>() - 1.0).abs() < 1e-12);
}

/// The filter keeps a parabola wherever its window lies on known values, including the
/// executed controls before the plan, for each control separately.
#[test]
fn smoothing_keeps_parabolas() {
    let parabola = |t: f64| [1.0 + 0.5 * t - 0.2 * t * t, 3.0 * t];
    let mut mppi = Mppi::new(Config {
        steps: 8,
        sigma: alloc::vec![0.5, 0.5],
        smoothing: 2,
        ..Config::default()
    });
    mppi.executed = [-2.0, -1.0].into_iter().flat_map(parabola).collect();
    mppi.nominal = (0..8).flat_map(|t| parabola(f64::from(t))).collect();
    let before = mppi.nominal.clone();
    mppi.smooth();

    assert_close(&mppi.nominal[..12], &before[..12], 1e-12);
    assert!((mppi.nominal[15] - before[15]).abs() > 0.1, "repeated end");
}

/// The closed-loop trajectory of a point mass driven to a target that jumps halfway; returns
/// the executed controls, the final state and the cost along the way.
fn closed_loop(mut mppi: Mppi) -> (Vec<f64>, (f64, f64), f64) {
    let mut rng = SplitMix64::new(7);
    let mut state = (0.0, 0.0);
    let mut executed = Vec::new();
    let mut total = 0.0;
    for period in 0..200 {
        let target = if period < 100 { 1.0 } else { -1.0 };
        let mut rollout = |u: &Vec<f64>| {
            let (mut x, mut v, mut cost) = (state.0, state.1, 0.0);
            for a in u {
                v += 0.1 * a;
                x += 0.1 * v;
                cost += (x - target) * (x - target) + 0.1 * v * v;
            }

            cost + 10.0 * ((x - target) * (x - target) + v * v)
        };
        let a = mppi.replan(&mut rollout, &mut rng).first()[0];
        state.1 += 0.1 * a;
        state.0 += 0.1 * state.1;
        total += (state.0 - target) * (state.0 - target) + 0.1 * state.1 * state.1;
        executed.push(a);
    }

    (executed, state, total)
}

/// The summed changes of consecutive controls.
fn chatter(controls: &[f64]) -> f64 {
    controls.windows(2).map(|w| (w[1] - w[0]).abs()).sum()
}

/// The controller reaches a moved target, and smoothing reduces the chattering of the executed
/// controls.
#[test]
fn closed_loop_follows_a_moving_target() {
    let config = Config {
        sigma: alloc::vec![1.0],
        lambda: 0.05,
        ..Config::default()
    };
    let (raw, raw_state, _) = closed_loop(Mppi::new(config.clone()));
    let (smooth, smooth_state, _) = closed_loop(Mppi::new(Config {
        smoothing: 4,
        ..config
    }));

    for (x, v) in [raw_state, smooth_state] {
        assert!((x + 1.0).abs() < 0.1 && v.abs() < 0.2, "{x} {v}");
    }
    let (raw, smooth) = (chatter(&raw), chatter(&smooth));
    assert!(smooth < 0.8 * raw, "{smooth} vs {raw}");
}

/// The mean plan over updates 40 to 60 under [`quadratic`] with target 1, which averages the
/// sampling noise out of the fixed point.
fn settled(mut mppi: Mppi, seed: u64) -> Vec<f64> {
    let mut rng = SplitMix64::new(seed);
    let mut mean = alloc::vec![0.0; mppi.nominal().len()];
    for update in 0..60 {
        let costs: Vec<f64> = mppi.ask(&mut rng).iter().map(quadratic(1.0)).collect();
        let plan = mppi.tell(&costs);
        if update >= 40 {
            add(&mut mean, &plan.controls);
        }
    }

    mean.iter().map(|m| m / 20.0).collect()
}

/// The fixed point of repeated updates is the optimum `σ² / (λ + σ²)` of the cost plus the
/// implicit control cost whatever covariance is sampled, with and without exploring samples.
#[test]
fn sampling_covariance_does_not_move_the_optimum() {
    for exploration in [0.0, 0.3] {
        let mut mppi = Mppi::new(Config {
            steps: 2,
            sigma: alloc::vec![0.5, 0.8],
            samples: 20_000,
            lambda: 0.5,
            exploration,
            ..Config::default()
        });
        // Correlated, and much narrower than `sigma` in the last value.
        mppi.set_covariance(&[
            0.30, 0.10, 0.05, 0.0, //
            0.10, 0.50, 0.00, 0.0, //
            0.05, 0.00, 0.20, 0.0, //
            0.00, 0.00, 0.00, 0.1,
        ]);

        let optimum = [0.25 / 0.75, 0.64 / 1.14].repeat(2);
        assert_close(&settled(mppi, 12), &optimum, 0.015);
    }
}

/// Noise that is correlated over time makes effort cheaper by its gain `κ`, which moves the fixed
/// point to `κσ² / (λ + κσ²)`.
#[test]
fn smooth_noise_makes_effort_cheaper() {
    let noise = Noise::LowPass {
        cutoff: 0.2,
        order: 2,
    };
    let gain = noise.factor(2).expect("correlated").gain();
    assert!(gain > 1.5, "{gain}");

    let mut mppi = Mppi::new(Config {
        steps: 2,
        samples: 20_000,
        lambda: 0.5,
        ..Config::default()
    });
    mppi.set_noise(noise);

    let variance = 0.25 * gain;
    assert_close(&settled(mppi, 13), &[variance / (0.5 + variance); 2], 0.015);
}

/// Every factor of the sampler at once: `whiten` undoes `color`, and the noise has the
/// covariance that the factors describe.
#[test]
fn sampler_factors_compose() {
    let mut sampler = Sampler::independent(&[0.5, 2.0], 2);
    sampler.correlate_time(Lower::cholesky(&[1.0, 0.8, 0.8, 1.0], 2));
    sampler.controls = Lower::cholesky(&[1.0, 0.5, 0.5, 1.0], 2);
    sampler.scales = alloc::vec![0.1, 1.0];
    let noise = [0.3, -1.0, 0.7, 2.0];
    let mut round_trip = noise;
    sampler.color(&mut round_trip);
    sampler.whiten(&mut round_trip);
    assert_close(&round_trip, &noise, 1e-12);

    // The images of the unit vectors are the columns of `L`.
    let columns: Vec<[f64; 4]> = (0..4)
        .map(|i| {
            let mut column = [0.0; 4];
            column[i] = 1.0;
            sampler.color(&mut column);
            column
        })
        .collect();
    let covariance = |i: usize, j: usize| columns.iter().map(|c| c[i] * c[j]).sum::<f64>();
    let actual = [(0, 0), (1, 1), (0, 1), (0, 2), (0, 3)].map(|(i, j)| covariance(i, j));
    // Variance, variance, across controls, across time, across both; the first step is scaled.
    assert_close(&actual, &[0.0025, 0.04, 0.005, 0.02, 0.04], 1e-12);
}

/// The plans of release 0.1.2 for the same seed: the options added since leave the default
/// controller alone.
#[test]
fn default_plans_are_stable() {
    let mut mppi = Mppi::new(Config {
        steps: 2,
        sigma: alloc::vec![0.5, 0.8],
        samples: 16,
        persistence: 0.5,
        exploration: 0.3,
        ..Config::default()
    });
    let mut rng = SplitMix64::new(7);
    mppi.replan(&mut quadratic(0.9), &mut rng);
    let plan = mppi.replan(&mut quadratic(0.9), &mut rng);

    assert_close(
        &plan.controls,
        &[
            0.229_173_397_431_339_16,
            0.603_107_216_121_596_3,
            0.090_674_554_846_249_6,
            0.421_887_927_263_895_5,
        ],
        1e-12,
    );
}

/// Effort is measured from the reference: without any cost the plan moves onto it, with or
/// without exploring samples, and a correlation between controls keeps the closed form.
#[test]
fn reference_and_control_correlation() {
    let config = Config {
        steps: 2,
        sigma: alloc::vec![0.5, 0.5],
        samples: 100_000,
        lambda: 0.5,
        exploration: 0.2,
        ..Config::default()
    };
    let reference = alloc::vec![0.3, -0.2, 0.1, 0.2];
    let mut mppi = Mppi::new(config.clone());
    mppi.set_control_correlation(&[1.0, 0.6, 0.6, 1.0]);
    mppi.set_nominal(alloc::vec![0.1; 4]);
    mppi.set_reference(reference.clone());
    let plan = mppi.replan(&mut |_: &Vec<f64>| 0.0, &mut SplitMix64::new(13));
    assert_close(&plan.controls, &reference, 0.01);

    // Equal targets lie in the direction (1, 1), whose variance is σ² (1 + ρ) = 0.4.
    let mut mppi = Mppi::new(config);
    mppi.set_control_correlation(&[1.0, 0.6, 0.6, 1.0]);
    let plan = mppi.replan(&mut quadratic(1.0), &mut SplitMix64::new(14));
    assert_close(&plan.controls, &[0.4 / 0.9; 4], 0.015);
}

/// The reference moves with the plan, and a reset forgets it.
#[test]
fn reference_moves_with_the_plan() {
    let mut mppi = Mppi::new(Config {
        steps: 3,
        ..Config::default()
    });
    mppi.set_reference(alloc::vec![1.0, 2.0, 3.0]);
    mppi.advance();
    assert_eq!(mppi.reference, Some(alloc::vec![2.0, 3.0, 3.0]));
    mppi.reset();
    assert_eq!(mppi.reference, None);
}

/// Smooth noise reduces the chattering without costing anything in closed loop. Effort has no price
/// here, since it would be a higher one for white noise.
#[test]
fn smooth_noise_reduces_chattering() {
    let run = |noise: Noise| {
        let mut mppi = Mppi::new(Config {
            sigma: alloc::vec![1.0],
            lambda: 0.05,
            persistence: 1.0,
            ..Config::default()
        });
        mppi.set_noise(noise);
        let (executed, _, cost) = closed_loop(mppi);
        (chatter(&executed), cost)
    };
    let (white, white_cost) = run(Noise::White);
    for noise in [
        Noise::LowPass {
            cutoff: 0.2,
            order: 2,
        },
        Noise::Colored { exponent: 2.0 },
    ] {
        let (smooth, cost) = run(noise);
        assert!(smooth < 0.9 * white, "{noise:?}: {smooth} vs {white}");
        assert!(cost < white_cost, "{noise:?}: {cost} vs {white_cost}");
    }
}

/// `replan` takes one batch per stage, equals the loop written with `ask` and `tell`, and a new
/// period starts with the wide noise again.
#[test]
fn annealed_replan_is_ask_and_tell_per_stage() {
    let annealing = Annealing::default();
    let config = Config {
        steps: 3,
        samples: 10,
        ..Config::default()
    };
    let mut whole = Mppi::new(config.clone());
    whole.set_annealing(annealing);
    let mut by_hand = whole.clone();
    let (mut rng, mut hand_rng) = (SplitMix64::new(3), SplitMix64::new(3));

    for _ in 0..3 {
        let mut evaluations = 0;
        let plan = whole.replan(
            &mut |u: &Vec<f64>| {
                evaluations += 1;
                quadratic(1.0)(u)
            },
            &mut rng,
        );
        assert_eq!(evaluations, annealing.stages * config.samples);

        for _ in 0..annealing.stages {
            let costs: Vec<f64> = by_hand
                .ask(&mut hand_rng)
                .iter()
                .map(quadratic(1.0))
                .collect();
            by_hand.tell(&costs);
        }
        assert_eq!(plan.controls, by_hand.nominal());
        by_hand.advance();
    }
}

/// With the exact derivatives of a quadratic cost every weight is equal, so the mean of a few
/// samples is the optimum plus sampling noise only, whatever the sampler looks like.
#[test]
fn exact_model_equalises_the_weights() {
    let mut mppi = Mppi::new(Config {
        steps: 2,
        sigma: alloc::vec![0.5, 0.8],
        samples: 500,
        lambda: 0.05,
        ..Config::default()
    });
    mppi.set_nominal(alloc::vec![0.4, -0.3, 0.0, 2.0]);
    let model = Model {
        center: alloc::vec![0.0; 4],
        gradient: alloc::vec![-1.0; 4],
        hessian: crate::cmaes::eigen::identity(4),
    };
    let costs: Vec<f64> = mppi
        .ask_with_model(&model, &mut SplitMix64::new(15))
        .iter()
        .map(quadratic(1.0))
        .collect();
    let plan = mppi.tell(&costs);

    assert!((plan.effective_samples - 500.0).abs() < 1e-6);
    let optimum = [0.25 / 0.30, 0.64 / 0.69].repeat(2);
    assert_close(&plan.controls, &optimum, 0.05);
}

/// A wrong model does not move the optimum; neither do correlated noise and annealing on top.
#[test]
fn wrong_models_are_corrected() {
    let mut mppi = Mppi::new(Config {
        steps: 2,
        sigma: alloc::vec![0.5, 0.5],
        samples: 200_000,
        lambda: 0.5,
        ..Config::default()
    });
    let model = Model {
        center: alloc::vec![0.1; 4],
        gradient: alloc::vec![-0.5, 0.2, 0.0, -1.0],
        hessian: [0.5, -0.4, 2.0, 0.0]
            .iter()
            .enumerate()
            .flat_map(|(i, &h)| {
                let mut row = [0.0; 4];
                row[i] = h;
                row
            })
            .collect(),
    };
    let costs: Vec<f64> = mppi
        .ask_with_model(&model, &mut SplitMix64::new(16))
        .iter()
        .map(quadratic(1.0))
        .collect();
    let plan = mppi.tell(&costs);
    assert_close(&plan.controls, &[0.25 / 0.75; 4], 0.01);

    // Two steps correlated by r move along (1, 1) with variance σ² (1 + r).
    mppi.set_nominal(alloc::vec![0.0; 4]);
    mppi.set_noise(Noise::LowPass {
        cutoff: 0.2,
        order: 1,
    });
    mppi.set_annealing(Annealing {
        horizon_decay: f64::INFINITY,
        ..Annealing::default()
    });
    let costs: Vec<f64> = mppi
        .ask_with_model(&model, &mut SplitMix64::new(17))
        .iter()
        .map(quadratic(1.0))
        .collect();
    let w = libm::tan(0.1 * core::f64::consts::PI);
    let variance = 0.25 * (1.0 + 1.0 / (1.0 + w));
    let expected = variance / (0.5 + variance);
    assert_close(&mppi.tell(&costs).controls, &[expected; 4], 0.01);
}

/// Estimated models cost their pairs of rollouts and nothing else, and every rollout stays inside
/// the bounds.
#[test]
fn estimated_models_count_their_rollouts() {
    for usage in [ModelUse::Covariance, ModelUse::Proposal] {
        let mut mppi = Mppi::new(Config {
            steps: 4,
            samples: 40,
            bounds: Some(alloc::vec![(-0.4, 0.4)]),
            ..Config::default()
        });
        mppi.set_curvature(Some(Curvature {
            usage,
            pairs: 30,
            ..Curvature::default()
        }));
        mppi.set_annealing(Annealing {
            stages: 2,
            ..Annealing::default()
        });

        let mut evaluations = 0;
        let mut rng = SplitMix64::new(18);
        for _ in 0..3 {
            let mut cost = |u: &Vec<f64>| {
                evaluations += 1;
                assert!(u.iter().all(|x| x.abs() <= 0.4));
                quadratic(1.0)(u)
            };
            mppi.replan(&mut cost, &mut rng);
        }
        assert_eq!(evaluations, 3 * 2 * (40 + 2 * 30));
    }
}

/// The best sequences of an update are evaluated again in the next one, moved forward with the
/// plan, and the plan stands in for them at first.
#[test]
fn elites_are_sampled_again() {
    let mut mppi = Mppi::new(Config {
        steps: 2,
        samples: 10,
        ..Config::default()
    });
    mppi.set_elites(2);
    let mut rng = SplitMix64::new(19);
    let candidates = mppi.ask(&mut rng).to_vec();
    assert_eq!(candidates[..2], [[0.0; 2], [0.0; 2]]);

    let mut costs = [5.0; 10];
    (costs[7], costs[4]) = (1.0, 2.0);
    let plan = mppi.tell(&costs);
    assert_eq!((&plan.best, plan.min_cost), (&candidates[7], 1.0));
    mppi.advance();
    let next = mppi.ask(&mut rng);
    assert_eq!(next[0], [candidates[7][1]; 2]);
    assert_eq!(next[1], [candidates[4][1]; 2]);
}

/// `replan` returns the cheapest sequence of all stages together with its cost.
#[test]
fn best_is_the_cheapest_evaluated_sequence() {
    let mut mppi = Mppi::new(Config {
        steps: 3,
        samples: 8,
        ..Config::default()
    });
    mppi.set_annealing(Annealing::default());
    mppi.set_guide(Some(Guide {
        samples: 4,
        ..Guide::default()
    }));
    let mut rng = SplitMix64::new(20);
    for _ in 0..5 {
        let mut cheapest = f64::INFINITY;
        let plan = mppi.replan(
            &mut |u: &Vec<f64>| {
                let cost = quadratic(1.0)(u);
                cheapest = cheapest.min(cost);
                cost
            },
            &mut rng,
        );
        // Guide samples steer the particle only; the points on its way are candidates.
        assert!(plan.min_cost >= cheapest);
        assert!((quadratic(1.0)(&plan.best) - plan.min_cost).abs() < 1e-12);
    }
}

/// Forty guided updates on a quadratic whose minimum is far from zero controls, without
/// persistence: the effective sample sizes of the second half and the final controller.
fn guided_updates(particles: usize, lambda: f64, range: Option<(f64, f64)>) -> (Vec<f64>, Mppi) {
    let mut mppi = Mppi::new(Config {
        steps: 40,
        lambda,
        ..Config::default()
    });
    mppi.set_guide(Some(Guide {
        particles,
        ..Guide::default()
    }));
    mppi.set_weight_range(range);
    let mut rng = SplitMix64::new(1);
    let effective = (0..40)
        .map(|_| mppi.replan(&mut quadratic(2.0), &mut rng).effective_samples)
        .skip(20)
        .collect();

    (effective, mppi)
}

/// At a high temperature the weights are nearly even with a guide too: it does not leave the plan
/// where the price of effort decides the weights.
#[test]
fn guided_samples_even_out_with_the_temperature() {
    for particles in [1, 4] {
        let (effective, _) = guided_updates(particles, 1000.0, None);
        assert!(effective.iter().all(|&n| n > 150.0), "{effective:?}");
    }
}

/// The temperature can keep the samples of a guided plan effective.
#[test]
fn temperature_adapts_to_guided_samples() {
    for particles in [1, 4] {
        let (effective, mppi) = guided_updates(particles, 1.0, Some((10.0, 30.0)));
        let lambda = mppi.config().lambda;
        assert!(effective.iter().all(|&n| n > 5.0), "{effective:?}");
        assert!((0.1..2.0).contains(&lambda), "{lambda}");
    }
}

/// The guide moves a plan far from the optimum to one that is cheaper with the price of effort,
/// and reports its rollout cost without that price.
#[test]
fn guide_lowers_the_cost_with_effort() {
    let mut mppi = Mppi::new(Config {
        lambda: 0.1,
        ..Config::default()
    });
    let before = quadratic(2.0)(&mppi.nominal) + mppi.effort_cost(&mppi.nominal);
    let guide = Guide {
        samples: 256,
        ..Guide::default()
    };
    let cost = mppi.follow(guide, &mut quadratic(2.0), &mut SplitMix64::new(22));

    assert!((cost - quadratic(2.0)(&mppi.nominal)).abs() < 1e-12);
    assert!(cost + mppi.effort_cost(&mppi.nominal) < 0.5 * before);
}

/// The gradient of the price of effort is the one that the samples around a plan pay for, for
/// every option that changes it.
#[test]
fn effort_cost_matches_its_gradient() {
    let mut fraction = Mppi::new(Config {
        steps: 3,
        sigma: alloc::vec![0.5, 2.0],
        lambda: 0.7,
        persistence: 0.3,
        ..Config::default()
    });
    fraction.set_control_correlation(&[1.0, 0.6, 0.6, 1.0]);
    fraction.set_noise(Noise::Colored { exponent: 2.0 });
    fraction.set_nominal(alloc::vec![0.4, -1.0, 0.3, 0.8, -0.2, 0.5]);
    let mut reference = fraction.clone();
    reference.set_reference(alloc::vec![0.1, 0.2, -0.3, 0.4, 0.5, -0.6]);

    for mppi in [fraction, reference] {
        let gradient = mppi.effort_gradient(&mppi.nominal);
        let differences: Vec<f64> = (0..gradient.len())
            .map(|i| {
                let shifted = |by: f64| {
                    let mut plan = mppi.nominal.clone();
                    plan[i] += by;
                    mppi.effort_cost(&plan)
                };
                (shifted(1e-4) - shifted(-1e-4)) / 2e-4
            })
            .collect();
        assert_close(&differences, &gradient, 1e-7);
    }
}

/// The temperature settles where the weights sum to the requested range.
#[test]
fn temperature_adapts_to_the_weights() {
    for start in [1e-4, 1e4] {
        let mut mppi = Mppi::new(Config {
            lambda: start,
            persistence: 1.0,
            ..Config::default()
        });
        mppi.set_weight_range(Some((5.0, 10.0)));
        let mut rng = SplitMix64::new(21);
        let mut effective = 0.0;
        for _ in 0..200 {
            effective = mppi.replan(&mut quadratic(1.0), &mut rng).effective_samples;
        }
        let lambda = mppi.config().lambda;
        assert!((0.01..10.0).contains(&lambda), "{lambda}");
        assert!((3.0..40.0).contains(&effective), "{effective}");
    }
}

/// The variance update by hand for two samples, the restart with every period, and its floor.
#[test]
fn variances_adapt_within_a_period() {
    let mut mppi = Mppi::new(Config {
        steps: 2,
        samples: 2,
        persistence: 1.0,
        exploration: 0.0,
        ..Config::default()
    });
    mppi.set_variance_momentum(Some(0.25));
    let samples = mppi.ask(&mut SplitMix64::new(22)).to_vec();
    mppi.tell(&[1.0, 1.0]);
    let expected = [0, 1].map(|i| {
        let half = 0.5 * (samples[0][i] - samples[1][i]);
        libm::sqrt(0.25 * 0.25 + 0.75 * half * half)
    });
    assert_close(&mppi.sampler.deviations, &expected, 1e-12);

    mppi.advance();
    assert_eq!(mppi.sampler.deviations, [0.5; 2]);
    mppi.set_variance_momentum(Some(0.0));
    mppi.ask(&mut SplitMix64::new(23));
    mppi.tell(&[1.0, f64::INFINITY]);
    assert_eq!(mppi.sampler.deviations, [0.5e-3; 2]);
}

/// Situations in which no temperature reaches the range do not drive it to zero or infinity, and
/// the controller still works afterwards.
#[test]
fn temperature_stays_usable() {
    let mut mppi = Mppi::new(Config {
        samples: 20,
        persistence: 1.0,
        ..Config::default()
    });
    mppi.set_weight_range(Some((5.0, 10.0)));
    let mut rng = SplitMix64::new(24);
    for _ in 0..3000 {
        mppi.replan(&mut |_: &Vec<f64>| 1.0, &mut rng);
    }
    assert!(mppi.config().lambda >= 1e-6);

    mppi.set_lambda(1.0);
    for _ in 0..3000 {
        mppi.ask(&mut rng);
        let mut costs = [f64::INFINITY; 20];
        (costs[3], costs[4]) = (0.0, 5.0);
        mppi.tell(&costs);
    }
    assert!((mppi.config().lambda - 1.0).abs() < 1e-12);
    assert!(mppi.replan(&mut quadratic(1.0), &mut rng).effective_samples > 0.0);
}

/// Runs 60 periods at the default persistence with a cost that wants every control to be `2`, far
/// from the free control `0`, and returns the averages of the effective sample size and the first
/// control over the second half, and the last temperature.
fn far_from_zero_effort(noise: Noise, weight_range: Option<(f64, f64)>) -> [f64; 3] {
    let mut mppi = Mppi::new(Config::default());
    mppi.set_noise(noise);
    mppi.set_weight_range(weight_range);
    let mut rng = SplitMix64::new(25);
    let (mut effective, mut first) = (0.0, 0.0);
    for period in 0..60 {
        let plan = mppi.replan(&mut quadratic(2.0), &mut rng);
        if period >= 30 {
            effective += plan.effective_samples / 30.0;
            first += plan.first()[0] / 30.0;
        }
    }

    [effective, first, mppi.config().lambda]
}

/// Effort does not take the weight away from all but a few samples when the noise is correlated
/// over time, with a fixed and with an adapted temperature, and smooth plans cost less than at the
/// price of white noise.
#[test]
fn correlated_noise_keeps_its_samples_under_effort() {
    let [_, white, _] = far_from_zero_effort(Noise::White, None);
    for noise in [
        Noise::LowPass {
            cutoff: 0.2,
            order: 2,
        },
        Noise::Colored { exponent: 2.0 },
    ] {
        for range in [None, Some((10.0, 30.0))] {
            let [effective, first, lambda] = far_from_zero_effort(noise, range);
            assert!(effective > 20.0, "{noise:?}, {range:?}: {effective}");
            assert!((0.1..10.0).contains(&lambda), "{noise:?}: {lambda}");
            assert!(white < first && first < 2.0, "{noise:?}: {first}");
        }
    }
}

/// A temperature far too low recovers although effort has a price: at first the plan follows the
/// cheapest sample, so far from the base controls that effort alone would leave one sample.
#[test]
fn temperature_recovers_under_effort() {
    for target in [2.0, 10.0] {
        let mut mppi = Mppi::new(Config {
            lambda: 1e-3,
            ..Config::default()
        });
        mppi.set_weight_range(Some((10.0, 30.0)));
        let mut rng = SplitMix64::new(27);
        let mut effective = 0.0;
        for _ in 0..200 {
            effective = mppi
                .replan(&mut quadratic(target), &mut rng)
                .effective_samples;
        }
        assert!(effective > 10.0, "{effective}");
        assert!(mppi.config().lambda < 100.0, "{}", mppi.config().lambda);
    }
}

/// The temperature does not grow when effort alone leaves too few samples, since its price would
/// grow as well. A poor model is no such reason.
#[test]
fn temperature_does_not_chase_effort() {
    let mut mppi = Mppi::new(Config::default());
    mppi.set_weight_range(Some((10.0, 30.0)));
    let mut rng = SplitMix64::new(26);
    for _ in 0..50 {
        mppi.set_nominal(alloc::vec![50.0; 20]);
        mppi.ask(&mut rng);
        mppi.tell(&[0.0; 256]);
    }
    assert!(mppi.config().lambda <= 1.0, "{}", mppi.config().lambda);

    let mut mppi = Mppi::new(Config {
        lambda: 1e-3,
        persistence: 1.0,
        ..Config::default()
    });
    mppi.set_weight_range(Some((10.0, 30.0)));
    let model = Model {
        center: alloc::vec![0.0; 20],
        gradient: alloc::vec![5.0; 20],
        hessian: (0..400)
            .map(|at| f64::from(u8::from(at % 21 == 0)))
            .collect(),
    };
    let costs: Vec<f64> = mppi
        .ask_with_model(&model, &mut rng)
        .iter()
        .map(quadratic(1.0))
        .collect();
    mppi.tell(&costs);
    assert!(mppi.config().lambda > 1e-3);
}
