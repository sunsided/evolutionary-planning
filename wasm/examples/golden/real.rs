//! The algorithms for real vectors.

use evolutionary_planning::cmaes::{self, CmaEs, Ipop};
use evolutionary_planning::cr_fm_nes::{self, CrFmNes};
use evolutionary_planning::de::{self, De, rades::Rades};
use evolutionary_planning::es::{self, Es, OnePlusOne};
use evolutionary_planning::operators::real::Bounds;
use evolutionary_planning::problems::single::{ellipsoid, rastrigin, rosenbrock, sphere};
use serde_json::json;

use crate::{Cases, SEED, bounds_json, budget, function, rng};

/// Where the runs start.
const START: [f64; 4] = [1.5, -0.5, 2.0, 0.25];

/// Adds one case per algorithm.
pub fn cases(cases: &mut Cases) {
    cma_es(cases);
    cr_fm_nes(cases);
    evolution_strategies(cases);
    differential_evolution(cases);
}

/// The box that the algorithms with bounds search.
fn bounds() -> Bounds {
    Bounds::uniform(4, -3.0, 3.0)
}

/// Both functions and the class of CMA-ES.
fn cma_es(cases: &mut Cases) {
    let objective = &mut |x: &Vec<f64>| rosenbrock(x);
    let outcome = CmaEs::new(START.to_vec(), 0.5, cmaes::Config::default()).minimize(
        objective,
        &mut budget(),
        &mut (),
        &mut rng(),
    );
    cases.run(
        "cmaEs",
        &[function("rosenbrock"), json!(START)],
        &json!({ "sigma": 0.5 }),
        outcome,
    );

    let config = cmaes::Config {
        lambda: Some(6),
        ..cmaes::Config::default()
    };
    let outcome = Ipop::new(config, bounds()).run(
        &mut |x: &Vec<f64>| rastrigin(x),
        &mut budget(),
        &mut (),
        &mut rng(),
    );
    cases.run(
        "ipopCmaEs",
        &[function("rastrigin"), bounds_json(&[-3.0; 4], &[3.0; 4])],
        &json!({ "lambda": 6 }),
        outcome,
    );

    let mut cma = CmaEs::new(START.to_vec(), 0.5, cmaes::Config::default());
    let mut rng = rng();
    let first = cma.ask(&mut rng).to_vec();
    let costs: Vec<f64> = first.iter().map(|x| sphere(x)).collect();
    assert_eq!(cma.tell(&costs), None);
    let second = cma.ask(&mut rng).to_vec();
    cases.object(
        "CmaEs",
        &json!([START, { "sigma": 0.5, "seed": SEED }]),
        &[
            ("ask", json!([]), json!(first)),
            ("tell", json!([costs]), json!(null)),
            ("ask", json!([]), json!(second)),
        ],
    );
}

/// The function and the class of CR-FM-NES.
fn cr_fm_nes(cases: &mut Cases) {
    let outcome = CrFmNes::new(START.to_vec(), 0.5, cr_fm_nes::Config::default()).minimize(
        &mut |x: &Vec<f64>| ellipsoid(x),
        &mut budget(),
        &mut (),
        &mut rng(),
    );
    cases.run(
        "crFmNes",
        &[function("ellipsoid"), json!(START)],
        &json!({ "sigma": 0.5 }),
        outcome,
    );

    let mut nes = CrFmNes::new(START.to_vec(), 0.5, cr_fm_nes::Config::default());
    let mut rng = rng();
    let first = nes.ask(&mut rng).to_vec();
    let costs: Vec<f64> = first.iter().map(|x| sphere(x)).collect();
    assert_eq!(nes.tell(&costs), None);
    let second = nes.ask(&mut rng).to_vec();
    cases.object(
        "CrFmNes",
        &json!([START, { "sigma": 0.5, "seed": SEED }]),
        &[
            ("ask", json!([]), json!(first)),
            ("tell", json!([costs]), json!(null)),
            ("ask", json!([]), json!(second)),
        ],
    );
}

/// The evolution strategies.
fn evolution_strategies(cases: &mut Cases) {
    let config = es::Config {
        mu: 5,
        lambda: 20,
        survival: es::Survival::Plus,
        step_sizes: es::StepSizes::Global,
        recombination: es::Recombination::Discrete,
        ..es::Config::default()
    };
    let outcome = Es::new(config, bounds()).run(
        &mut |x: &Vec<f64>| rastrigin(x),
        &mut budget(),
        &mut (),
        &mut rng(),
    );
    cases.run(
        "evolutionStrategy",
        &[function("rastrigin"), bounds_json(&[-3.0; 4], &[3.0; 4])],
        &json!({
            "mu": 5,
            "lambda": 20,
            "survival": "plus",
            "stepSizes": "global",
            "recombination": "discrete",
        }),
        outcome,
    );

    let outcome = OnePlusOne {
        sigma: 0.5,
        min_sigma: 1e-6,
    }
    .run(
        START.to_vec(),
        &mut |x: &Vec<f64>| sphere(x),
        &mut budget(),
        &mut (),
        &mut rng(),
    );
    cases.run(
        "onePlusOne",
        &[function("sphere"), json!(START)],
        &json!({ "sigma": 0.5, "minSigma": 1e-6 }),
        outcome,
    );
}

/// Differential evolution and RADES.
fn differential_evolution(cases: &mut Cases) {
    let arguments = [function("rosenbrock"), bounds_json(&[-3.0; 4], &[3.0; 4])];
    for (strategy, name) in [
        (de::Strategy::Rand1, "rand1"),
        (de::Strategy::Best1, "best1"),
        (de::Strategy::CurrentToBest1, "currentToBest1"),
        (de::Strategy::Rand2, "rand2"),
    ] {
        let config = de::Config {
            population_size: 12,
            strategy,
            crossover: de::CrossoverKind::Exponential,
            initialization: de::Initialization::Uniform,
            ..de::Config::default()
        };
        let outcome = De::new(config, bounds()).run_from(
            vec![START.to_vec()],
            &mut |x: &Vec<f64>| rosenbrock(x),
            &mut budget(),
            &mut (),
            &mut rng(),
        );
        cases.run(
            "differentialEvolution",
            &arguments,
            &json!({
                "populationSize": 12,
                "strategy": name,
                "crossover": "exponential",
                "initialization": "uniform",
                "seeds": [START],
            }),
            outcome,
        );
    }

    let config = de::rades::Config {
        population_size: 10,
        stagnation: 20,
        ..de::rades::Config::default()
    };
    let outcome = Rades::new(config, bounds()).run(
        &mut |x: &Vec<f64>| rosenbrock(x),
        &mut budget(),
        &mut (),
        &mut rng(),
    );
    cases.run(
        "rades",
        &arguments,
        &json!({ "populationSize": 10, "stagnation": 20 }),
        outcome,
    );
}
