//! The test problems.

use evolutionary_planning::problems::intersection::Intersection;
use evolutionary_planning::problems::multi::{Dtlz, DtlzKind, Knapsack, Lotz, Schaffer, Zdt};
use evolutionary_planning::problems::single::{
    Tour, ellipsoid, leading_ones, one_max, rastrigin, rosenbrock, sphere,
};
use evolutionary_planning::{MultiObjective, Objective};
use serde_json::{Value, json};

use crate::{Cases, bounds_json};

/// A point that no problem treats specially.
const X: [f64; 4] = [0.3, 0.8, 0.1, 0.6];

/// Adds the cases.
pub fn cases(cases: &mut Cases) {
    single(cases);
    multi(cases);
    intersections(cases);
}

/// The problems with one objective.
fn single(cases: &mut Cases) {
    cases.add("sphere", &json!([X]), &sphere(&X));
    cases.add("ellipsoid", &json!([X]), &ellipsoid(&X));
    cases.add("rosenbrock", &json!([X]), &rosenbrock(&X));
    cases.add("rastrigin", &json!([X]), &rastrigin(&X));
    let bits = [true, true, false, true, false];
    cases.add("oneMax", &json!([bits]), &one_max(&bits));
    cases.add("leadingOnes", &json!([bits]), &leading_ones(&bits));

    let cities = vec![(0.0, 0.0), (3.0, 0.5), (1.0, 2.0), (0.5, 1.0)];
    let tour = Tour {
        cities: cities.clone(),
    };
    let order = [2, 0, 1, 3];
    cases.object(
        "Tour",
        &json!([cities]),
        &[("length", json!([order]), json!(tour.length(&order)))],
    );
}

/// The costs of a genome.
fn objectives<G>(mut problem: impl MultiObjective<G>, genome: &G) -> Vec<f64> {
    let mut costs = vec![0.0; problem.objectives()];
    problem.evaluate(genome, &mut costs);

    costs
}

/// The problems with several objectives.
fn multi(cases: &mut Cases) {
    let x = X.to_vec();
    cases.add(
        "schaffer",
        &json!([[1.5]]),
        &objectives(Schaffer, &vec![1.5]),
    );
    for (number, problem) in [(1, Zdt::Zdt1), (2, Zdt::Zdt2), (3, Zdt::Zdt3)] {
        cases.add("zdt", &json!([number, x]), &objectives(problem, &x));
        cases.add("zdtFront", &json!([number, 0.3]), &problem.front(0.3));
    }
    for (number, kind) in [(1, DtlzKind::Dtlz1), (2, DtlzKind::Dtlz2)] {
        let problem = Dtlz {
            kind,
            objectives: 3,
        };
        cases.add("dtlz", &json!([number, 3, x]), &objectives(problem, &x));
    }
    let bits = vec![true, true, false, true, false, false];
    cases.add("lotz", &json!([bits]), &objectives(Lotz, &bits));

    let items = vec![(5, 3, 8), (7, 6, 1), (4, 4, 4)];
    let knapsack = Knapsack {
        items: items.clone(),
        capacity: 10,
    };
    let take = [true, true, false];
    let (costs, violation) = knapsack.assess(&take);
    cases.object(
        "Knapsack",
        &json!([items, 10]),
        &[(
            "assess",
            json!([take]),
            json!({ "objectives": costs, "violation": violation }),
        )],
    );
}

/// The JSON form of a scene.
fn scene_json(scene: &Intersection) -> Value {
    let blocks: Vec<Value> = scene
        .blocks
        .iter()
        .map(|block| json!({ "min": block.min, "max": block.max }))
        .collect();

    json!({
        "robots": scene.robots.iter().map(|robot| &robot.reference).collect::<Vec<_>>(),
        "blocks": blocks,
        "safety": scene.safety,
        "parameterBounds": scene.parameter_bounds,
        "timeCost": scene.time_cost,
    })
}

/// Both scenes of the intersection.
fn intersections(cases: &mut Cases) {
    for mut scene in [Intersection::crossing(4), Intersection::turning(8)] {
        let x: Vec<f64> = (0..scene.robots.len()).flat_map(|_| [2.0, 1.5]).collect();
        let plan = scene.plan(&x).expect("a plan");
        let bounds = scene.bounds();
        let calls = [
            ("cost", json!([x]), json!(scene.evaluate(&x))),
            ("plan", json!([x]), json!(plan)),
            (
                "trajectoryCost",
                json!([plan[0]]),
                json!(scene.trajectory_cost(&plan[0])),
            ),
            ("collisions", json!([plan]), json!(scene.collisions(&plan))),
            (
                "bounds",
                json!(null),
                bounds_json(bounds.lower(), bounds.upper()),
            ),
        ];
        cases.object("Intersection", &json!([scene_json(&scene)]), &calls);
    }
}
