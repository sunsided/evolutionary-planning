//! CR-FM-NES and CMA-ES on problems with many variables, at equal evaluations: the cost reached,
//! averaged over seeds with its standard error, and the time per evaluation.
//!
//! The trajectory is a plan of accelerations in the plane that brings a point mass with drag
//! around two round obstacles to a goal; more steps divide the same four seconds more finely.
//!
//! `cargo run --release --example many_variables`

use std::time::Instant;

use evolutionary_planning::cmaes::{self, CmaEs};
use evolutionary_planning::cr_fm_nes::{self, CrFmNes};
use evolutionary_planning::problems::single::{ellipsoid, rosenbrock};
use evolutionary_planning::{Limits, Outcome, SplitMix64};

/// The runs to average over.
const SEEDS: u64 = 10;

/// A cost function of the variables.
type Cost = fn(&[f64]) -> f64;

/// Rolls out the accelerations `controls`, two per step: distance to the goal at `(3, 0)`, effort,
/// speed at the end and a steep price for being inside an obstacle.
fn trajectory(controls: &[f64]) -> f64 {
    const OBSTACLES: [(f64, f64, f64); 2] = [(1.0, 0.1, 0.5), (2.0, -0.4, 0.5)];

    let steps = u32::try_from(controls.len() / 2).expect("a short plan");
    let dt = 4.0 / f64::from(steps);
    let (mut x, mut y, mut vx, mut vy) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let mut cost = 0.0;
    for control in controls.chunks_exact(2) {
        vx += dt * (control[0] - 0.3 * vx);
        vy += dt * (control[1] - 0.3 * vy);
        x += dt * vx;
        y += dt * vy;

        let distance = (x - 3.0).powi(2) + y.powi(2);
        let effort = control[0].powi(2) + control[1].powi(2);
        let depth: f64 = OBSTACLES
            .iter()
            .map(|(ox, oy, radius)| (radius - (x - ox).hypot(y - oy)).max(0.0))
            .sum();
        cost += dt * (distance + 0.05 * effort + 200.0 * depth);
    }

    cost + 10.0 * ((x - 3.0).powi(2) + y.powi(2)) + vx.powi(2) + vy.powi(2)
}

/// The cost reached and the time needed, as text for the table.
struct Summary {
    /// The mean cost and its standard error.
    cost: String,
    /// The microseconds per evaluation.
    time: f64,
}

/// Runs `minimise` for every seed.
fn summarise(minimise: impl Fn(SplitMix64) -> Outcome<Vec<f64>>) -> Summary {
    let start = Instant::now();
    let outcomes: Vec<_> = (0..SEEDS)
        .map(|seed| minimise(SplitMix64::new(seed)))
        .collect();
    let time = start.elapsed().as_secs_f64() * 1e6;

    // Runs that converge stop before the budget is used up.
    let evaluations: u64 = outcomes.iter().map(|run| run.stats.evaluations).sum();
    let evaluations = f64::from(u32::try_from(evaluations).expect("a small budget"));
    let runs = f64::from(u32::try_from(outcomes.len()).expect("a few runs"));
    let mean = outcomes.iter().map(Outcome::best_cost).sum::<f64>() / runs;
    let squares: f64 = outcomes
        .iter()
        .map(|run| (run.best_cost() - mean).powi(2))
        .sum();
    let error = (squares / (runs - 1.0) / runs).sqrt();

    Summary {
        cost: format!("{mean:.3e} ± {error:.0e}"),
        time: time / evaluations,
    }
}

/// Prints one row for `cost` in `variables` dimensions, started from `start` everywhere.
fn compare(name: &str, cost: Cost, variables: usize, start: f64, evaluations: u64) {
    let mean = vec![start; variables];
    let limits = || Limits::evaluations(evaluations);
    let cost = |x: &Vec<f64>| cost(x);
    let cma = summarise(|mut rng| {
        CmaEs::new(mean.clone(), 0.5, cmaes::Config::default()).minimize(
            &mut cost.clone(),
            &mut limits(),
            &mut (),
            &mut rng,
        )
    });
    let nes = summarise(|mut rng| {
        CrFmNes::new(mean.clone(), 0.5, cr_fm_nes::Config::default()).minimize(
            &mut cost.clone(),
            &mut limits(),
            &mut (),
            &mut rng,
        )
    });

    println!(
        "| {name} | {variables} | {evaluations} | {} | {} | {:.1} | {:.1} |",
        cma.cost, nes.cost, cma.time, nes.time
    );
}

/// Prints the table.
fn main() {
    println!(
        "| Problem | Variables | Evaluations | CMA-ES | CR-FM-NES | µs, CMA-ES | µs, CR-FM-NES |"
    );
    println!("|---|---|---|---|---|---|---|");
    for (variables, evaluations) in [(20, 5_000), (80, 20_000), (200, 20_000)] {
        compare("ellipsoid", ellipsoid, variables, 1.0, evaluations);
        compare("Rosenbrock", rosenbrock, variables, 0.0, evaluations);
    }
    for variables in [20, 40, 80, 200] {
        for evaluations in [1_000, 10_000] {
            compare("trajectory", trajectory, variables, 0.0, evaluations);
        }
    }
}
