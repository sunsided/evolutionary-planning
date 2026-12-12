//! Model predictive path integral control and its variants, and CMA-ES, on two closed-loop
//! tasks with the same number of rollouts per control period: swinging up a pendulum whose motor
//! is too weak to lift it directly, and passing a row of obstacles that stand in the way.
//!
//! The settings are the same for every variant and were not tuned per task. Which variant wins
//! depends on the task: try them on your own.
//!
//! Run with `cargo run --release --example mppi_variants`.

use std::f64::consts::PI;

use evolutionary_planning::SplitMix64;
use evolutionary_planning::mppi::{
    Annealing, Config, Curvature, Guide, ModelUse, Mppi, Noise, Plan, Points,
};
use evolutionary_planning::trajectory::{Config as CmaConfig, OnlineOptimizer};

/// The seeds of every run.
const SEEDS: std::ops::Range<u32> = 0..20;

/// The rollouts per control period to compare at.
const ROLLOUTS: [usize; 2] = [60, 300];

/// The steps of a plan.
const STEPS: usize = 20;

/// A system to control: its state and what a step costs.
struct Task {
    /// The name for the table.
    name: &'static str,
    /// The initial state.
    start: [f64; 2],
    /// The number of control periods.
    periods: usize,
    /// The next state and its cost for a control in `[-1, 1]`.
    step: fn([f64; 2], f64) -> ([f64; 2], f64),
    /// The factor on the cost of the last state of a plan.
    terminal: f64,
}

/// A pendulum with its angle measured from the top, and its speed.
fn pendulum([angle, speed]: [f64; 2], torque: f64) -> ([f64; 2], f64) {
    let speed = speed + 0.1 * (2.0 * angle.sin() + torque - 0.05 * speed);
    let angle = angle + 0.1 * speed;

    (
        [angle, speed],
        1.0 - angle.cos() + 0.05 * speed * speed + 0.001 * torque * torque,
    )
}

/// A robot driving forward at constant speed, steered sideways: its position. The line it should
/// follow runs through the centres of three obstacles.
fn slalom([x, y]: [f64; 2], steering: f64) -> ([f64; 2], f64) {
    let (x, y) = (x + 0.15, y + 0.15 * steering);
    let collided = [2.0, 5.0, 8.0]
        .iter()
        .any(|centre| (x - centre) * (x - centre) + y * y < 0.25);

    (
        [x, y],
        0.1 * y * y + 0.02 * steering * steering + if collided { 10.0 } else { 0.0 },
    )
}

impl Task {
    /// The cost of `plan` from `state`.
    fn rollout(&self, mut state: [f64; 2], plan: &[f64]) -> f64 {
        let (mut total, mut last) = (0.0, 0.0);
        for &control in plan {
            (state, last) = (self.step)(state, control);
            total += last;
        }

        total + self.terminal * last
    }

    /// The closed-loop cost of `controller`, which maps a state to the next control.
    fn run(&self, mut controller: impl FnMut([f64; 2]) -> f64) -> f64 {
        let (mut state, mut total) = (self.start, 0.0);
        for _ in 0..self.periods {
            let (next, cost) = (self.step)(state, controller(state));
            state = next;
            total += cost;
        }

        total
    }

    /// The closed-loop cost of one variant of MPPI.
    fn run_mppi(&self, variant: &Variant, rollouts: usize, seed: u64) -> f64 {
        let mut controller = Mppi::new(Config {
            steps: STEPS,
            sigma: vec![1.0],
            samples: (variant.samples)(rollouts),
            lambda: 0.1,
            persistence: 1.0,
            bounds: Some(vec![(-1.0, 1.0)]),
            ..Config::default()
        });
        (variant.options)(&mut controller, rollouts);
        let mut rng = SplitMix64::new(seed);

        self.run(|state| {
            let mut evaluations = 0;
            let mut cost = |plan: &Vec<f64>| {
                evaluations += 1;
                self.rollout(state, plan)
            };
            let plan = controller.replan(&mut cost, &mut rng);
            assert!(evaluations <= rollouts, "over budget");

            (variant.choose)(&plan)
        })
    }

    /// The closed-loop cost of CMA-ES with warm starts.
    fn run_cma(&self, rollouts: usize, seed: u64) -> f64 {
        let mut planner = OnlineOptimizer::new(CmaConfig {
            steps: STEPS,
            controls: 1,
            // The default floor suits refining a good plan; these tasks need to find one first.
            min_sigma: 0.5,
            evaluations: rollouts as u64,
            bounds: Some(vec![(-1.0, 1.0)]),
            ..CmaConfig::default()
        });
        let mut rng = SplitMix64::new(seed);

        self.run(|state| {
            let mut cost = |plan: &Vec<f64>| self.rollout(state, plan);
            planner.replan(&mut cost, None, &mut rng).controls[0]
        })
    }
}

/// A variant of MPPI.
struct Variant {
    /// The name for the table.
    name: &'static str,
    /// The samples per update for a number of rollouts per control period.
    samples: fn(usize) -> usize,
    /// Switches its options on, given the rollouts per control period.
    options: fn(&mut Mppi, usize),
    /// The control to execute.
    choose: fn(&Plan) -> f64,
}

/// Updates with the same noise.
const REPEATED: Annealing = Annealing {
    stages: 3,
    stage_decay: f64::INFINITY,
    horizon_decay: f64::INFINITY,
};

/// A model estimated from half of the rollouts.
fn curvature(usage: ModelUse, rollouts: usize) -> Curvature {
    Curvature {
        usage,
        pairs: rollouts / 4,
        ..Curvature::default()
    }
}

/// A guide that takes at most half of the rollouts.
fn guide(rollouts: usize) -> Guide {
    Guide {
        samples: rollouts / 10 - 2,
        ..Guide::default()
    }
}

/// The first control of the averaged plan.
fn first(plan: &Plan) -> f64 {
    plan.first()[0]
}

/// Plain MPPI and the variants that only change its noise.
fn noise_variants() -> Vec<Variant> {
    vec![
        Variant {
            name: "plain MPPI",
            samples: |rollouts| rollouts,
            options: |_, _| {},
            choose: first,
        },
        Variant {
            name: "low-pass noise (LP-MPPI)",
            samples: |rollouts| rollouts,
            options: |mppi, _| {
                mppi.set_noise(Noise::LowPass {
                    cutoff: 0.2,
                    order: 2,
                });
            },
            choose: first,
        },
        Variant {
            name: "coloured noise",
            samples: |rollouts| rollouts,
            options: |mppi, _| mppi.set_noise(Noise::Colored { exponent: 2.0 }),
            choose: first,
        },
        Variant {
            name: "annealing (DIAL-MPC)",
            samples: |rollouts| rollouts / 4,
            options: |mppi, _| mppi.set_annealing(Annealing::default()),
            choose: first,
        },
    ]
}

/// The variants that spend part of the rollouts on preparing the update, or several updates.
fn refined_variants() -> Vec<Variant> {
    vec![
        Variant {
            name: "optimal covariance (CoVO-MPC)",
            samples: |rollouts| rollouts / 2,
            options: |mppi, rollouts| {
                mppi.set_curvature(Some(curvature(ModelUse::Covariance, rollouts)));
            },
            choose: first,
        },
        Variant {
            name: "variance reduction",
            samples: |rollouts| rollouts / 2,
            options: |mppi, rollouts| {
                mppi.set_curvature(Some(curvature(ModelUse::Proposal, rollouts)));
            },
            choose: first,
        },
        Variant {
            name: "guide particle (SVG-MPPI)",
            samples: |rollouts| rollouts - guide(rollouts).evaluations(),
            options: |mppi, rollouts| mppi.set_guide(Some(guide(rollouts))),
            choose: first,
        },
        Variant {
            name: "deterministic samples (dsMPPI)",
            samples: |rollouts| rollouts / 3,
            options: |mppi, _| {
                mppi.set_annealing(REPEATED);
                mppi.set_noise(Noise::Colored { exponent: 1.0 });
                mppi.set_points(Points::Fixed);
                mppi.set_elites(3);
                mppi.set_weight_range(Some((5.0, 10.0)));
                mppi.set_variance_momentum(Some(0.5));
            },
            choose: |plan| plan.best[0],
        },
    ]
}

/// The mean of `cost` over the seeds.
fn mean(cost: impl Fn(u64) -> f64) -> f64 {
    SEEDS.map(|seed| cost(seed.into())).sum::<f64>() / f64::from(SEEDS.end)
}

/// Prints one table per task.
fn main() {
    let tasks = [
        Task {
            name: "pendulum swing-up",
            start: [PI, 0.0],
            periods: 80,
            step: pendulum,
            terminal: 5.0,
        },
        Task {
            name: "obstacles ahead",
            start: [0.0, 0.0],
            periods: 65,
            step: slalom,
            terminal: 0.0,
        },
    ];
    for task in &tasks {
        println!(
            "\n{}: mean closed-loop cost, {} seeds",
            task.name, SEEDS.end
        );
        println!("{:32}{:>9}{:>9}", "rollouts", ROLLOUTS[0], ROLLOUTS[1]);
        for variant in noise_variants().into_iter().chain(refined_variants()) {
            let [few, many] =
                ROLLOUTS.map(|rollouts| mean(|seed| task.run_mppi(&variant, rollouts, seed)));
            println!("{:32}{few:9.1}{many:9.1}", variant.name);
        }
        let [few, many] = ROLLOUTS.map(|rollouts| mean(|seed| task.run_cma(rollouts, seed)));
        println!("{:32}{few:9.1}{many:9.1}", "CMA-ES (trajectory)");
    }
}
