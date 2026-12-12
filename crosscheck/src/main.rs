//! Compares [`evolutionary_planning::cmaes`] and [`evolutionary_planning::cr_fm_nes`] with the
//! independent implementations in fcmaes-core:
//! how many evaluations does each need to reach a target cost, from the same start, with the same
//! step size and population size?
//!
//! The two CMA-ES are different variants, so their runs differ sample by sample and only the number of
//! evaluations is comparable. This crate follows Hansen's tutorial with negative recombination
//! weights; fcmaes-core uses slightly different learning rates and another rule for its negative
//! update. Where they disagree, the tutorial decides, not fcmaes-core.
//!
//! The tests also compare with medians recorded from pycma, Hansen's own implementation, which uses
//! the weights of the tutorial like this crate and should therefore agree much more closely.
//!
//! Both CR-FM-NES follow the same paper and differ only in their random numbers.
//!
//! `cargo run --release` prints the tables of `docs/design.md`; the tests check a part of it.

use std::thread;

use evolutionary_planning::cmaes::{CmaEs, Config, Parameters};
use evolutionary_planning::cr_fm_nes::{self, CrFmNes};
use evolutionary_planning::problems::single::{ellipsoid, rosenbrock, sphere};
use evolutionary_planning::{SplitMix64, standard_normal};
use fcmaes_core::{Cmaes, CmaesParams, Crfmnes, CrfmnesParams, Fitness};

/// The cost that counts as solved.
const TARGET: f64 = 1e-9;

/// The evaluations after which a run counts as failed.
const LIMIT: usize = 1_000_000;

/// The median is over this many seeds.
const RUNS: u64 = 11;

/// One run with a seed: the evaluations until [`TARGET`] is reached, if it is.
type Solver = fn(&Problem, u64) -> Option<usize>;

/// A cost function that several threads can call.
type Cost = Box<dyn Fn(&[f64]) -> f64 + Sync>;

/// A test function in some dimension, to be started from the point with `start` everywhere.
struct Problem {
    /// The name in the table.
    name: &'static str,
    /// The function, with minimum `0`.
    cost: Cost,
    /// The number of variables.
    dimension: usize,
    /// Every coordinate of the initial mean.
    start: f64,
}

/// How often and how fast one implementation solved a problem.
#[derive(Debug)]
struct Summary {
    /// The runs that reached [`TARGET`].
    solved: usize,
    /// The median number of evaluations of those runs, `NaN` without any.
    median: f64,
}

/// The sphere, the ellipsoid with condition `1e6`, the same one rotated, and Rosenbrock's
/// function.
///
/// The rotation is around the initial mean. CMA-ES starts with a round distribution there, so it
/// does not notice the rotation: evaluation counts on both ellipsoids follow the same law.
fn problems(dimension: usize) -> [Problem; 4] {
    let problem = |name, cost, start| Problem {
        name,
        cost,
        dimension,
        start,
    };
    let rotation = rotation(dimension);
    let rotated = move |x: &[f64]| {
        let offset: Vec<f64> = x.iter().map(|x| x - 1.0).collect();
        let y: Vec<f64> = rotation
            .iter()
            .map(|axis| 1.0 + dot(axis, &offset))
            .collect();
        ellipsoid(&y)
    };

    [
        problem("sphere", Box::new(sphere), 1.0),
        problem("ellipsoid", Box::new(ellipsoid), 1.0),
        problem("rotated ellipsoid", Box::new(rotated), 1.0),
        problem("Rosenbrock", Box::new(rosenbrock), 0.0),
    ]
}

/// A random orthonormal basis, by the Gram-Schmidt process.
fn rotation(dimension: usize) -> Vec<Vec<f64>> {
    let mut rng = SplitMix64::new(7);
    let mut basis: Vec<Vec<f64>> = Vec::new();
    while basis.len() < dimension {
        let mut axis: Vec<f64> = (0..dimension).map(|_| standard_normal(&mut rng)).collect();
        for other in &basis {
            let along = dot(other, &axis);
            for (a, o) in axis.iter_mut().zip(other) {
                *a -= along * o;
            }
        }

        let length = dot(&axis, &axis).sqrt();
        basis.push(axis.into_iter().map(|a| a / length).collect());
    }

    basis
}

/// The inner product of two vectors.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// The evaluations until a whole generation is told whose best cost is at most [`TARGET`], or
/// `None` if the optimiser stops before or needs more than [`LIMIT`]. `step` runs one generation with the given cost function
/// and returns its costs and whether the optimiser stopped.
fn evaluations(mut step: impl FnMut() -> (Vec<f64>, bool)) -> Option<usize> {
    let mut count = 0;
    loop {
        let (costs, stopped) = step();
        count += costs.len();
        if costs.iter().any(|&cost| cost <= TARGET) {
            return Some(count);
        }
        if stopped || count > LIMIT {
            return None;
        }
    }
}

/// One run of the CMA-ES of this crate.
fn our_cmaes(problem: &Problem, seed: u64) -> Option<usize> {
    let start = vec![problem.start; problem.dimension];
    let mut cma = CmaEs::new(start, 0.5, Config::default());
    let mut rng = SplitMix64::new(seed);

    evaluations(|| {
        let candidates = cma.ask(&mut rng);
        let costs: Vec<f64> = candidates.iter().map(|x| (problem.cost)(x)).collect();
        let stopped = cma.tell(&costs).is_some();
        (costs, stopped)
    })
}

/// One run of the CMA-ES of fcmaes-core with the population size of this crate.
fn their_cmaes(problem: &Problem, seed: u64) -> Option<usize> {
    let start = vec![problem.start; problem.dimension];
    let population = Parameters::default_lambda(problem.dimension);
    let params = CmaesParams {
        popsize: i32::try_from(population).expect("a small population"),
        // The damping of the step size depends on this; a large one has no effect.
        max_evaluations: 1_000_000_000,
        seed,
        ..CmaesParams::default()
    };
    let unbounded = Fitness::new(problem.dimension, 1, vec![], vec![]);
    let mut cma = Cmaes::new(unbounded, &start, &[0.5], &params);

    evaluations(|| {
        let candidates = cma.ask();
        let costs: Vec<f64> = candidates.iter().map(|x| (problem.cost)(x)).collect();
        let stopped = cma.tell(&costs) != 0;
        (costs, stopped)
    })
}

/// One run of the CR-FM-NES of this crate.
fn our_nes(problem: &Problem, seed: u64) -> Option<usize> {
    let start = vec![problem.start; problem.dimension];
    let mut nes = CrFmNes::new(start, 0.5, cr_fm_nes::Config::default());
    let mut rng = SplitMix64::new(seed);

    evaluations(|| {
        let candidates = nes.ask(&mut rng);
        let costs: Vec<f64> = candidates.iter().map(|x| (problem.cost)(x)).collect();
        let stopped = nes.tell(&costs).is_some();
        (costs, stopped)
    })
}

/// One run of the CR-FM-NES of fcmaes-core with the population size of this crate.
fn their_nes(problem: &Problem, seed: u64) -> Option<usize> {
    let start = vec![problem.start; problem.dimension];
    let population = Parameters::default_lambda(problem.dimension).next_multiple_of(2);
    let params = CrfmnesParams {
        popsize: i32::try_from(population).expect("a small population"),
        seed,
        ..CrfmnesParams::default()
    };
    let unbounded = Fitness::new(problem.dimension, 1, vec![], vec![]);
    let mut nes = Crfmnes::new(unbounded, &start, 0.5, &params);

    evaluations(|| {
        let candidates = nes.ask_pop();
        let costs: Vec<f64> = candidates.iter().map(|x| (problem.cost)(x)).collect();
        let stopped = nes.tell_pop(&costs) != 0;
        (costs, stopped)
    })
}

/// Runs `solver` on `problem` with [`RUNS`] seeds, each in a thread of its own.
fn summarise(solver: Solver, problem: &Problem) -> Summary {
    let mut counts: Vec<usize> = thread::scope(|scope| {
        let runs: Vec<_> = (0..RUNS)
            .map(|seed| scope.spawn(move || solver(problem, seed)))
            .collect();
        runs.into_iter()
            .filter_map(|run| run.join().expect("a run does not panic"))
            .collect()
    });
    counts.sort_unstable();
    let median = counts.get(counts.len() / 2).map_or(f64::NAN, |&count| {
        f64::from(u32::try_from(count).expect("fewer evaluations than 2^32"))
    });

    Summary {
        solved: counts.len(),
        median,
    }
}

/// Prints the comparison of two solvers as a Markdown table.
fn print_table(ours: Solver, theirs: Solver, dimensions: &[usize]) {
    println!("| Problem | n | Evaluations | fcmaes-core | Ratio | Solved | fcmaes-core |");
    println!("|---|---|---|---|---|---|---|");
    for &dimension in dimensions {
        for problem in problems(dimension) {
            let a = summarise(ours, &problem);
            let b = summarise(theirs, &problem);
            if a.solved + b.solved == 0 {
                println!(
                    "| {} | {dimension} | | | | 0/{RUNS} | 0/{RUNS} |",
                    problem.name
                );
                continue;
            }
            println!(
                "| {} | {dimension} | {} | {} | {:.2} | {}/{RUNS} | {}/{RUNS} |",
                problem.name,
                a.median,
                b.median,
                a.median / b.median,
                a.solved,
                b.solved,
            );
        }
    }
}

/// Prints both comparisons.
fn main() {
    println!("CR-FM-NES\n");
    print_table(our_nes, their_nes, &[5, 10, 20, 40, 80, 200]);
    println!("\nCMA-ES\n");
    print_table(our_cmaes, their_cmaes, &[5, 10, 20, 40, 80]);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Both implementations solve every problem at about the same speed; the two variants differ
    /// by up to 10 % in these dimensions, the rest is the noise of the median.
    #[test]
    fn as_fast_as_fcmaes() {
        for dimension in [10, 20] {
            for problem in problems(dimension) {
                let a = summarise(our_cmaes, &problem);
                let b = summarise(their_cmaes, &problem);
                let ratio = a.median / b.median;
                let name = problem.name;

                assert!(a.solved >= 10, "{name}, n = {dimension}: {a:?}");
                assert!(b.solved >= 9, "{name}, n = {dimension}: {b:?}");
                assert!(
                    (0.8..1.2).contains(&ratio),
                    "{name}, n = {dimension}: {a:?} vs {b:?}"
                );
            }
        }
    }

    /// Two implementations of the same CR-FM-NES need the same evaluations up to the noise of the
    /// median, and neither solves the rotated ellipsoid, whose directions are out of reach for the
    /// restricted covariance.
    #[test]
    fn cr_fm_nes_agrees_with_fcmaes() {
        for dimension in [20, 80] {
            let [sphere, ellipsoid, _, rosenbrock] = problems(dimension);
            for problem in [sphere, ellipsoid, rosenbrock] {
                let a = summarise(our_nes, &problem);
                let b = summarise(their_nes, &problem);
                let ratio = a.median / b.median;
                let name = problem.name;

                assert!(a.solved >= 10, "{name}, n = {dimension}: {a:?}");
                assert!(
                    (0.9..1.1).contains(&ratio),
                    "{name}, n = {dimension}: {a:?} vs {b:?}"
                );
            }
        }

        let [_, _, rotated, _] = problems(5);
        assert_eq!(summarise(our_nes, &rotated).solved, 0);
        assert_eq!(summarise(their_nes, &rotated).solved, 0);
    }

    /// The median evaluations on the ellipsoid agree with those of pycma 4.6.0 with the same
    /// start, step size, population size and target, over 11 seeds for `n = 20` and 7 for
    /// `n = 40`. The same medians hold for the rotated one, see [`problems`].
    #[test]
    fn as_fast_as_pycma() {
        for (dimension, expected) in [(20, 12_948.0), (40, 48_435.0)] {
            let [_, ellipsoid, rotated, _] = problems(dimension);
            for problem in [ellipsoid, rotated] {
                let summary = summarise(our_cmaes, &problem);
                let ratio = summary.median / expected;

                assert!(
                    (0.95..1.05).contains(&ratio),
                    "{}, n = {dimension}: {summary:?} vs {expected}",
                    problem.name
                );
            }
        }
    }
}
