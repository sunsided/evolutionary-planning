//! Risk-averse objectives and barrier repair in closed loop with MPPI, against plain MPPI.

use evolutionary_planning::barrier::{Repair, violation};
use evolutionary_planning::mppi::{Config, Mppi};
use evolutionary_planning::risk::{self, Ambiguity, Penalty, RiskAverse};
use evolutionary_planning::trajectory::{Config as CmaConfig, OnlineOptimizer};
use evolutionary_planning::{Objective, SplitMix64, uniform};

/// The seeds of every comparison.
const SEEDS: core::ops::Range<u64> = 0..20;

/// Moves a point mass by one step; the state is `(position, speed)`.
fn advance((x, v): (f64, f64), force: f64) -> (f64, f64) {
    let v = v + 0.1 * force;

    (x + 0.1 * v, v)
}

/// The positions of the point mass under `plan`, starting with the current one.
fn positions(start: (f64, f64), plan: &[f64]) -> Vec<f64> {
    let mut state = start;
    let mut visited = vec![start.0];
    for &force in plan {
        state = advance(state, force);
        visited.push(state.0);
    }

    visited
}

/// The distances to a wall at `1` along `plan`.
fn clearances(start: (f64, f64), plan: &[f64]) -> Vec<f64> {
    positions(start, plan).iter().map(|x| 1.0 - x).collect()
}

/// Drives the point mass towards a target just behind a wall, while rare gusts push it on, with
/// a penalty of weight `10` on the barrier condition. Returns in how many of all steps over the
/// seeds it was behind the wall.
fn exits(repair: Option<Repair>) -> usize {
    /// How fast the clearance may fall: to this fraction per step.
    const DECAY: f64 = 0.9;

    let mut exits = 0;
    for seed in SEEDS {
        let mut controller = Mppi::new(Config {
            steps: 15,
            sigma: vec![2.0],
            samples: 100,
            lambda: 0.05,
            persistence: 1.0,
            bounds: Some(vec![(-5.0, 5.0)]),
            ..Config::default()
        });
        let mut rng = SplitMix64::new(seed);
        let mut gusts = SplitMix64::new(seed + 100);
        let mut state = (0.0, 0.0);
        for _ in 0..60 {
            let mut missing = |plan: &Vec<f64>| violation(&clearances(state, plan), DECAY);
            let mut cost = |plan: &Vec<f64>| {
                let distance: f64 = positions(state, plan)
                    .iter()
                    .map(|x| (x - 1.1) * (x - 1.1))
                    .sum();
                distance + 10.0 * missing(plan)
            };
            controller.replan(&mut cost, &mut rng);
            if let Some(repair) = &repair {
                controller.repair(repair, &mut missing);
            }

            let gust = if uniform(&mut gusts, 0.0, 1.0) < 0.1 {
                3.0
            } else {
                0.0
            };
            state = advance(state, controller.nominal()[0] + gust);
            exits += usize::from(state.0 > 1.0);
        }
    }

    exits
}

/// Repairing the plan before its first control is executed keeps the system out of the unsafe
/// set more often than the penalty alone.
#[test]
fn repair_reduces_exits_from_the_safe_set() {
    let penalised = exits(None);
    let repaired = exits(Some(Repair {
        values: 5,
        step: 5.0,
        iterations: 10,
        ..Repair::default()
    }));
    assert!(
        penalised > 20 && 4 * repaired < penalised,
        "{repaired} vs {penalised}"
    );
}

/// The final distance to a cliff at `1`, where gusts have added up, of a plan towards a target at `0.95`, planned by MPPI
/// or by CMA-ES with 6000 evaluations and losses for falling off it in random wind.
fn clearance(config: risk::Config, cma: bool) -> f64 {
    let start = (0.0, 0.0);
    let cost = |plan: &Vec<f64>| -> f64 {
        let distances = clearances(start, plan);
        let tracking: f64 = distances.iter().map(|h| (h - 0.05) * (h - 0.05)).sum();
        tracking + 100.0 * distances.iter().map(|h| (-h).max(0.0)).sum::<f64>()
    };
    let losses = |plan: &Vec<f64>, rng: &mut SplitMix64, losses: &mut Vec<f64>| {
        // One gust in twenty rollouts.
        let wind = if uniform(rng, 0.0, 1.0) < 0.05 {
            0.4
        } else {
            0.0
        };
        let gusty: Vec<f64> = plan.iter().map(|force| force + wind).collect();
        losses.extend(clearances(start, &gusty).iter().map(|h| -h));
    };
    let mut objective = RiskAverse::new(config, cost, losses, 5);
    let last = |plan: &[f64]| clearances(start, plan)[plan.len()];
    if cma {
        let mut planner = OnlineOptimizer::new(CmaConfig {
            steps: 15,
            evaluations: 6000,
            ..CmaConfig::default()
        });
        let replan = planner.replan(&mut objective, None, &mut SplitMix64::new(6));
        return last(&replan.controls);
    }

    let mut controller = Mppi::new(Config {
        steps: 15,
        sigma: vec![2.0],
        samples: 200,
        lambda: 0.02,
        persistence: 1.0,
        ..Config::default()
    });
    let mut rng = SplitMix64::new(6);
    for seed in 0..30 {
        objective.reseed(seed);
        let costs: Vec<f64> = controller
            .ask(&mut rng)
            .iter()
            .map(|plan| objective.evaluate(plan))
            .collect();
        controller.tell(&costs);
    }

    last(controller.nominal())
}

/// Rare wind does not show in the undisturbed cost. The risk of the worst outcomes keeps the
/// plan further from the cliff, and an ambiguity margin further still, whatever the optimiser.
#[test]
fn risk_keeps_a_distance_from_rare_disasters() {
    let config = |weight, radius| risk::Config {
        scenarios: 64,
        level: 0.95,
        ambiguity: Some(Ambiguity {
            radius,
            lipschitz: 1.0,
            order: 1.0,
        }),
        penalty: Penalty::Hinge { limit: 0.0, weight },
        ..risk::Config::default()
    };
    for cma in [false, true] {
        let neutral = clearance(config(0.0, 0.0), cma);
        let averse = clearance(config(20.0, 0.0), cma);
        let robust = clearance(config(20.0, 0.01), cma);

        assert!(
            averse > neutral + 0.05,
            "{averse} vs {neutral}, CMA-ES: {cma}"
        );
        assert!(
            robust > averse + 0.05,
            "{robust} vs {averse}, CMA-ES: {cma}"
        );
    }
}
