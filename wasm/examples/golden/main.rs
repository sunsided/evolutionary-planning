//! Prints what the package must return, as JSON for `tests/golden.test.js`.
//!
//! The expected results come from direct calls of [`evolutionary_planning`] with its own types
//! on this machine, not from the WebAssembly module or the types of the bindings. A case is
//! the name of a JavaScript function or class, its arguments and the expected result; for a
//! class it is a list of method calls with a result each. [`function`] stands for a JavaScript
//! function, since JSON cannot hold one.

mod control;
mod generic;
mod multi;
mod other;
mod real;

use evolutionary_planning::{Individual, Limits, Outcome, SplitMix64};
use evolutionary_planning_wasm::genome::Genome;
use evolutionary_planning_wasm::output::OutcomeOutput;
use serde::Serialize;
use serde_json::{Value, json};

/// The limit of most runs.
const EVALUATIONS: u64 = 300;

/// The seed of every run.
const SEED: u64 = 7;

/// The expected results of all cases.
#[derive(Default)]
struct Cases(Vec<Value>);

impl Cases {
    /// Adds a function call.
    fn add(&mut self, name: &str, arguments: &Value, expected: &impl Serialize) {
        self.0.push(json!({
            "name": name,
            "arguments": arguments,
            "expected": expected,
        }));
    }

    /// Adds an object and the calls of its methods, each with its arguments and its result.
    fn object(&mut self, name: &str, arguments: &Value, calls: &[(&str, Value, Value)]) {
        self.0.push(json!({
            "name": name,
            "arguments": arguments,
            "calls": calls,
        }));
    }

    /// Adds a run of an algorithm with [`EVALUATIONS`] and [`SEED`]: `first` are the arguments
    /// before the options.
    fn run<G: Into<Genome>>(
        &mut self,
        name: &str,
        first: &[Value],
        options: &Value,
        outcome: Outcome<G>,
    ) {
        // Only for the JSON form of a genome.
        let outcome = Outcome {
            best: outcome.best.map(individual),
            population: outcome.population.into_iter().map(individual).collect(),
            stats: outcome.stats,
            stop: outcome.stop,
        };

        self.add(
            name,
            &arguments(first, options),
            &OutcomeOutput::from(outcome),
        );
    }
}

/// The same individual with the genome in the type of the bindings.
fn individual<G: Into<Genome>>(individual: Individual<G>) -> Individual<Genome> {
    Individual {
        genome: individual.genome.into(),
        cost: individual.cost,
    }
}

/// The arguments `first` and then `options` with [`EVALUATIONS`] and [`SEED`].
fn arguments(first: &[Value], options: &Value) -> Value {
    let mut options = options.clone();
    options["maxEvaluations"] = json!(EVALUATIONS);
    options["seed"] = json!(SEED);

    first.iter().cloned().chain([options]).collect()
}

/// Stands for the function `name` of `tests/functions.js`.
fn function(name: &str) -> Value {
    json!({ "$function": name })
}

/// The budget of a run.
fn budget() -> Limits {
    Limits::evaluations(EVALUATIONS)
}

/// The generator of a run.
fn rng() -> SplitMix64 {
    SplitMix64::new(SEED)
}

/// The JSON form of a box.
fn bounds_json(lower: &[f64], upper: &[f64]) -> Value {
    json!({ "lower": lower, "upper": upper })
}

/// Writes the cases to the standard output.
fn main() {
    let mut cases = Cases::default();
    generic::cases(&mut cases);
    real::cases(&mut cases);
    multi::cases(&mut cases);
    control::cases(&mut cases);
    other::cases(&mut cases);

    println!("{}", Value::from(cases.0));
}
