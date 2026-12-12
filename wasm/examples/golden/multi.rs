//! Several objectives at once, and MAP-Elites.

use evolutionary_planning::map_elites::{self, Grid, MapElites};
use evolutionary_planning::moead::{self, Decomposition, Moead};
use evolutionary_planning::nsga2::{self, Nsga2};
use evolutionary_planning::nsga3::{self, Nsga3};
use evolutionary_planning::operators::discrete::{BitFlip, RandomBits};
use evolutionary_planning::operators::real::{Bounds, Clamp, Polynomial, Sbx};
use evolutionary_planning::operators::sequence::UniformCrossover;
use evolutionary_planning::operators::{NoRepair, Variation};
use evolutionary_planning::pareto::{
    crowding_distance, das_dennis, hypervolume, non_dominated, non_dominated_sort, two_layer,
};
use evolutionary_planning::problems::multi::{Dtlz, DtlzKind, Knapsack, Zdt};
use evolutionary_planning::problems::single::rastrigin;
use evolutionary_planning_wasm::output::{MultiOutput, QdOutput};
use serde_json::{Value, json};

use crate::{Cases, arguments, bounds_json, budget, function, rng};

/// Adds the cases.
pub fn cases(cases: &mut Cases) {
    sorting(cases);
    decomposition(cases);
    map_elites(cases);
    tools(cases);
}

/// The operators that the bindings use for real vectors if none are given.
fn variation(bounds: &Bounds) -> Variation<Bounds, Sbx, Polynomial, Clamp> {
    Variation {
        init: bounds.clone(),
        crossover: Sbx {
            bounds: bounds.clone(),
            eta: 15.0,
        },
        mutation: Polynomial {
            bounds: bounds.clone(),
            eta: 20.0,
            rate: None,
        },
        repair: Clamp(bounds.clone()),
    }
}

/// The space of real vectors in `bounds`.
fn real(bounds: &Bounds) -> Value {
    let mut space = bounds_json(bounds.lower(), bounds.upper());
    space["type"] = json!("real");

    space
}

/// NSGA-II, with and without constraints, and NSGA-III.
fn sorting(cases: &mut Cases) {
    let unit = Bounds::uniform(4, 0.0, 1.0);
    let config = nsga2::Config {
        population_size: 12,
        ..nsga2::Config::default()
    };
    let outcome = Nsga2::new(config, variation(&unit)).run(
        &mut Zdt::Zdt1,
        &mut budget(),
        &mut (),
        &mut rng(),
    );
    let options = json!({ "objectives": 2, "populationSize": 12 });
    cases.add(
        "nsga2",
        &arguments(&[real(&unit), function("zdt1")], &options),
        &MultiOutput::from(outcome),
    );

    let knapsack = Variation {
        init: RandomBits { len: 12 },
        crossover: UniformCrossover::default(),
        mutation: BitFlip::default(),
        repair: NoRepair,
    };
    let outcome = Nsga2::new(config, knapsack).run(
        &mut Knapsack::generate(12, 5),
        &mut budget(),
        &mut (),
        &mut rng(),
    );
    let space = json!({ "type": "bits", "length": 12 });
    cases.add(
        "nsga2",
        &arguments(&[space, function("knapsack")], &options),
        &MultiOutput::from(outcome),
    );

    let references = das_dennis(3, 4);
    let config = nsga3::Config::for_references(&references);
    let mut problem = Dtlz {
        kind: DtlzKind::Dtlz2,
        objectives: 3,
    };
    let outcome = Nsga3::new(config, references.clone(), variation(&unit)).run(
        &mut problem,
        &mut budget(),
        &mut (),
        &mut rng(),
    );
    cases.add(
        "nsga3",
        &arguments(
            &[real(&unit), function("dtlz2")],
            &json!({ "references": references }),
        ),
        &MultiOutput::from(outcome),
    );
}

/// MOEA/D with every decomposition.
fn decomposition(cases: &mut Cases) {
    let unit = Bounds::uniform(4, 0.0, 1.0);
    let weights = das_dennis(2, 11);
    for (decomposition, json) in [
        (Decomposition::WeightedSum, json!({ "type": "weightedSum" })),
        (Decomposition::Tchebycheff, json!({ "type": "tchebycheff" })),
        (
            Decomposition::Pbi { theta: 4.0 },
            json!({ "type": "pbi", "theta": 4.0 }),
        ),
    ] {
        let config = moead::Config {
            neighbourhood: 5,
            decomposition,
            archive: Some(10),
            ..moead::Config::default()
        };
        let outcome = Moead::new(config, weights.clone(), variation(&unit)).run(
            &mut Zdt::Zdt2,
            &mut budget(),
            &mut (),
            &mut rng(),
        );
        cases.add(
            "moead",
            &arguments(
                &[real(&unit), function("zdt2")],
                &json!({
                    "weights": weights,
                    "neighbourhood": 5,
                    "decomposition": json,
                    "archive": 10,
                }),
            ),
            &MultiOutput::from(outcome),
        );
    }
}

/// MAP-Elites with the first two values as the behaviour.
fn map_elites(cases: &mut Cases) {
    let bounds = Bounds::uniform(3, -3.0, 3.0);
    let config = map_elites::Config {
        initial: 30,
        ..map_elites::Config::default()
    };
    let mut problem = |x: &Vec<f64>, descriptor: &mut [f64]| {
        descriptor.copy_from_slice(&x[..2]);

        rastrigin(x)
    };
    let outcome = MapElites::new(config, variation(&bounds)).run(
        &mut problem,
        Grid::new(vec![-3.0, -3.0], vec![3.0, 3.0], vec![4, 5]),
        &mut budget(),
        &mut (),
        &mut rng(),
    );
    cases.add(
        "mapElites",
        &arguments(
            &[real(&bounds), function("behaviour")],
            &json!({
                "grid": { "lower": [-3.0, -3.0], "upper": [3.0, 3.0], "bins": [4, 5] },
                "initial": 30,
            }),
        ),
        &QdOutput::from(&outcome),
    );
}

/// The functions that compare points.
fn tools(cases: &mut Cases) {
    let points = [
        vec![1.0, 4.0],
        vec![2.0, 2.5],
        vec![3.0, 3.0],
        vec![4.0, 1.0],
        vec![5.0, 5.0],
        vec![2.5, 2.0],
    ];
    let violations = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    let fronts = non_dominated_sort(&points, &violations);
    cases.add("nonDominatedSort", &json!([points, violations]), &fronts);
    cases.add("nonDominated", &json!([points]), &non_dominated(&points));
    cases.add(
        "crowdingDistance",
        &json!([points, fronts[0]]),
        &crowding_distance(&points, &fronts[0]),
    );
    cases.add(
        "hypervolume",
        &json!([points, [6.0, 6.0]]),
        &hypervolume(&points, &[6.0, 6.0]),
    );
    cases.add("dasDennis", &json!([3, 4]), &das_dennis(3, 4));
    cases.add("twoLayer", &json!([3, 3, 2]), &two_layer(3, 3, 2));
}
