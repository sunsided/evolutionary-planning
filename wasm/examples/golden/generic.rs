//! The algorithms for any genome, with every operator at least once.

mod chains;
mod trees;
mod vectors;

use evolutionary_planning::diffusion::{self, Acceptance, Diffusion};
use evolutionary_planning::ga::{Config, Ga, Operators, Scheme};
use evolutionary_planning::hill_climb::{self, HillClimber};
use evolutionary_planning::memetic::{HillClimb, Memetic, Rosenbrock, Schedule};
use evolutionary_planning::operators::discrete::{BitFlip, RandomBits};
use evolutionary_planning::operators::permutation::{Insertion, RandomPermutation, Swap};
use evolutionary_planning::operators::real::{Bounds, Clamp, Polynomial, Sbx};
use evolutionary_planning::operators::selection::{
    LinearRanking, Proportional, Sampling, Selection, Tournament, Truncation, Uniform,
};
use evolutionary_planning::operators::sequence::{OnePoint, UniformCrossover};
use evolutionary_planning::operators::{Crossover, Initializer, Mutation, NoRepair, Repair};
use evolutionary_planning::problems::single::{Tour, one_max, rastrigin};
use evolutionary_planning_wasm::genome::Genome;
use serde_json::{Value, json};

use crate::{Cases, budget, function, rng};

/// The population size of the genetic algorithms.
const POPULATION: usize = 14;

/// Adds the cases.
pub fn cases(cases: &mut Cases) {
    vectors::cases(cases);
    chains::cases(cases);
    trees::cases(cases);
    selections(cases);
    schemes(cases);
    memetic(cases);
    diffusion_models(cases);
    hill_climbers(cases);
}

/// The genome of a case: its space and its objective in both languages.
struct Subject<'a, I, F> {
    /// The JSON form of the space.
    space: Value,
    /// Creates random genomes.
    init: I,
    /// The name of the objective in JavaScript.
    function: &'a str,
    /// The objective.
    objective: F,
}

/// Runs a genetic algorithm with the given crossover, mutation and repair.
fn genetic<G, I, F, X, M, P>(
    cases: &mut Cases,
    subject: &Subject<'_, I, F>,
    options: &Value,
    (crossover, mutation, repair): (X, M, P),
) where
    G: Clone + Into<Genome>,
    I: Initializer<G> + Clone,
    F: Fn(&G) -> f64,
    X: Crossover<G>,
    M: Mutation<G>,
    P: Repair<G>,
{
    let config = Config {
        population_size: POPULATION,
        ..Config::default()
    };
    let operators = Operators {
        init: subject.init.clone(),
        selection: Tournament::default(),
        crossover,
        mutation,
        repair,
    };
    let outcome = Ga::new(config, operators).run(
        &mut |genome: &G| (subject.objective)(genome),
        &mut budget(),
        &mut (),
        &mut rng(),
    );

    let mut options = options.clone();
    options["populationSize"] = json!(POPULATION);
    cases.run(
        "geneticAlgorithm",
        &[subject.space.clone(), function(subject.function)],
        &options,
        outcome,
    );
}

/// The space of bit strings.
fn bits() -> Value {
    json!({ "type": "bits", "length": 24 })
}

/// Every way to choose parents.
fn selections(cases: &mut Cases) {
    /// Runs with one of them.
    fn run(cases: &mut Cases, selection: impl Selection, json: &Value) {
        let config = Config {
            population_size: POPULATION,
            ..Config::default()
        };
        let operators = Operators {
            init: RandomBits { len: 24 },
            selection,
            crossover: OnePoint,
            mutation: BitFlip::default(),
            repair: NoRepair,
        };
        let outcome = Ga::new(config, operators).run(
            &mut |genome: &Vec<bool>| one_max(genome),
            &mut budget(),
            &mut (),
            &mut rng(),
        );
        cases.run(
            "geneticAlgorithm",
            &[bits(), function("oneMax")],
            &json!({
                "populationSize": POPULATION,
                "selection": json,
                "crossover": { "type": "onePoint" },
            }),
            outcome,
        );
    }

    run(
        cases,
        Tournament { size: 4 },
        &json!({ "type": "tournament", "size": 4 }),
    );
    run(
        cases,
        Truncation { fraction: 0.4 },
        &json!({ "type": "truncation", "fraction": 0.4 }),
    );
    run(
        cases,
        Proportional {
            sampling: Sampling::Universal,
        },
        &json!({ "type": "proportional", "sampling": "universal" }),
    );
    run(
        cases,
        LinearRanking {
            pressure: 1.8,
            sampling: Sampling::Roulette,
        },
        &json!({ "type": "ranking", "pressure": 1.8, "sampling": "roulette" }),
    );
    run(cases, Uniform, &json!({ "type": "uniform" }));
}

/// The steady state algorithm, from given genomes.
fn schemes(cases: &mut Cases) {
    let tour = Tour::circle(9);
    let seed: Vec<usize> = (0..9).collect();
    for (only_if_better, name) in [(false, "steadyState"), (true, "steadyStateIfBetter")] {
        let config = Config {
            population_size: POPULATION,
            elitism: 2,
            crossover_rate: 0.7,
            mutation_rate: 0.9,
            scheme: Scheme::SteadyState { only_if_better },
        };
        let operators = Operators {
            init: RandomPermutation { n: 9 },
            selection: Tournament::default(),
            crossover: evolutionary_planning::operators::permutation::Ox,
            mutation: Swap,
            repair: NoRepair,
        };
        let outcome = Ga::new(config, operators).run_from(
            vec![seed.clone()],
            &mut |order: &Vec<usize>| tour.length(order),
            &mut budget(),
            &mut (),
            &mut rng(),
        );
        cases.run(
            "geneticAlgorithm",
            &[
                json!({ "type": "permutation", "length": 9 }),
                function("tour"),
            ],
            &json!({
                "populationSize": POPULATION,
                "elitism": 2,
                "crossoverRate": 0.7,
                "mutationRate": 0.9,
                "scheme": name,
                "mutation": { "type": "swap" },
                "seeds": [seed],
            }),
            outcome,
        );
    }
}

/// The operators that the bindings use for real vectors if none are given.
fn real_operators<S: Selection>(selection: S) -> Operators<Bounds, S, Sbx, Polynomial, Clamp> {
    let bounds = Bounds::uniform(3, -3.0, 3.0);

    Operators {
        init: bounds.clone(),
        selection,
        crossover: Sbx {
            bounds: bounds.clone(),
            eta: 15.0,
        },
        mutation: Polynomial {
            bounds: bounds.clone(),
            eta: 20.0,
            rate: None,
        },
        repair: Clamp(bounds),
    }
}

/// The space of [`real_operators`].
fn real() -> Value {
    json!({ "type": "real", "lower": [-3.0, -3.0, -3.0], "upper": [3.0, 3.0, 3.0] })
}

/// Genetic algorithms with a local search.
fn memetic(cases: &mut Cases) {
    let config = Config {
        population_size: POPULATION,
        ..Config::default()
    };
    let outcome = Ga::new(config, real_operators(Tournament::default())).run_memetic(
        &mut Memetic::adaptive(Rosenbrock::default()),
        &mut |x: &Vec<f64>| rastrigin(x),
        &mut budget(),
        &mut (),
        &mut rng(),
    );
    cases.run(
        "geneticAlgorithm",
        &[real(), function("rastrigin")],
        &json!({
            "populationSize": POPULATION,
            "memetic": { "local": { "type": "rosenbrock" } },
        }),
        outcome,
    );

    let operators = Operators {
        init: RandomBits { len: 24 },
        selection: Tournament::default(),
        crossover: UniformCrossover::default(),
        mutation: BitFlip::default(),
        repair: NoRepair,
    };
    let mut memetic = Memetic {
        local: HillClimb {
            mutation: BitFlip::default(),
        },
        schedule: Schedule::Fixed {
            probability: 0.5,
            evaluations: 10,
        },
        lamarckian: false,
    };
    let outcome = Ga::new(config, operators).run_memetic(
        &mut memetic,
        &mut |x: &Vec<bool>| one_max(x),
        &mut budget(),
        &mut (),
        &mut rng(),
    );
    cases.run(
        "geneticAlgorithm",
        &[bits(), function("oneMax")],
        &json!({
            "populationSize": POPULATION,
            "memetic": {
                "local": { "type": "hillClimb" },
                "schedule": { "type": "fixed", "probability": 0.5, "evaluations": 10 },
                "lamarckian": false,
            },
        }),
        outcome,
    );
}

/// The diffusion model with every rule of acceptance, and with a local search.
fn diffusion_models(cases: &mut Cases) {
    for (acceptance, name) in [
        (Acceptance::Always, "always"),
        (Acceptance::LocalLeast, "localLeast"),
        (Acceptance::BetterParent, "betterParent"),
        (Acceptance::LocalElitist, "localElitist"),
    ] {
        let config = diffusion::Config {
            population_size: 16,
            deme_size: 5,
            acceptance,
            ..diffusion::Config::default()
        };
        let mut model = Diffusion::new(config, real_operators(LinearRanking::default()));
        let (mut plain, mut memetic) = (model.clone(), Memetic::adaptive(Rosenbrock::default()));
        let objective = &mut |x: &Vec<f64>| rastrigin(x);
        let options = json!({ "populationSize": 16, "demeSize": 5, "acceptance": name });

        let outcome = plain.run(objective, &mut budget(), &mut (), &mut rng());
        cases.run(
            "diffusionModel",
            &[real(), function("rastrigin")],
            &options,
            outcome,
        );

        let outcome =
            model.run_memetic(&mut memetic, objective, &mut budget(), &mut (), &mut rng());
        let mut options = options;
        options["memetic"] = json!({ "local": { "type": "rosenbrock" } });
        cases.run(
            "diffusionModel",
            &[real(), function("rastrigin")],
            &options,
            outcome,
        );
    }
}

/// The hill climber with and without restarts and a start.
fn hill_climbers(cases: &mut Cases) {
    let tour = Tour::circle(9);
    let space = json!({ "type": "permutation", "length": 9 });
    let objective = &mut |order: &Vec<usize>| tour.length(order);
    let config = hill_climb::Config {
        accept_equal: false,
        restart_after: Some(40),
    };
    let mut climber = HillClimber::new(config, RandomPermutation { n: 9 }, Insertion);

    let outcome = climber.run(objective, &mut budget(), &mut (), &mut rng());
    let mut options = json!({
        "acceptEqual": false,
        "restartAfter": 40,
        "mutation": { "type": "insertion" },
    });
    let first = [space, function("tour")];
    cases.run("hillClimb", &first, &options, outcome);

    let start: Vec<usize> = (0..9).collect();
    options["start"] = json!(start);
    let outcome = climber.run_from(start, objective, &mut budget(), &mut (), &mut rng());
    cases.run("hillClimb", &first, &options, outcome);
}
