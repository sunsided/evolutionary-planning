//! Paths, planning tasks, temporal logic, programs, random numbers and the test problems.

mod problems;

use evolutionary_planning::gp::{Grammar, children, depth, is_valid, subtree_end};
use evolutionary_planning::graph_path::{self, Grid, dijkstra, path_cost, solve};
use evolutionary_planning::programmer::{
    GENOME_BITS, Instance, MetaConfig, PlannerConfig, Programmer, SelectionChoice,
};
use evolutionary_planning::sas::{self, Decoding, PlanObjective, RepairMode};
use evolutionary_planning::stl::{FitConfig, Formula, fit, score, shield};
use evolutionary_planning::{
    Objective, SplitMix64, below, chance, standard_normal, uniform, unit_f64,
};
use sas_plus::fdr::SasFile;
use serde_json::{Value, json};

use crate::{Cases, EVALUATIONS, SEED, budget, function, rng};

/// Adds the cases.
pub fn cases(cases: &mut Cases) {
    paths(cases);
    planners(cases);
    tasks(cases);
    logic(cases);
    programs(cases);
    random(cases);
    problems::cases(cases);
}

/// The rows of [`grid`].
const ROWS: [&str; 5] = [".....", ".@@..", "...@.", ".@...", "...@."];

/// A small grid with a few obstacles.
pub fn grid() -> Grid {
    let mut grid = Grid::open(5, 5, true);
    for (y, row) in ROWS.iter().enumerate() {
        for (x, cell) in row.chars().enumerate() {
            if cell == '@' {
                grid.block(x, y);
            }
        }
    }

    grid
}

/// The JSON form of [`grid`].
pub fn grid_json() -> Value {
    json!({ "type": "grid", "rows": ROWS, "diagonal": true })
}

/// The JSON form of the search for a path through [`grid`].
fn problem_json(start: usize, goal: usize) -> Value {
    json!({ "graph": grid_json(), "start": start, "goal": goal })
}

/// The evolved and the exact path.
fn paths(cases: &mut Cases) {
    let (grid, goal) = (grid(), 24);
    let config = graph_path::Config {
        population_size: 10,
        max_expansions: 30,
    };
    let (path, cost) =
        solve(&grid, 0, goal, &config, &mut budget(), &mut rng()).expect("a path exists");
    cases.add(
        "evolvePath",
        &json!([problem_json(0, goal), {
            "populationSize": 10,
            "maxExpansions": 30,
            "maxEvaluations": EVALUATIONS,
            "seed": SEED,
        }]),
        &json!({ "path": path, "cost": cost }),
    );

    let (path, cost) = dijkstra(&grid, 0, goal).expect("a path exists");
    cases.add(
        "shortestPath",
        &json!([problem_json(0, goal)]),
        &json!({ "path": path, "cost": cost }),
    );
    cases.add(
        "pathCost",
        &json!([grid_json(), path]),
        &path_cost(&grid, &path),
    );
}

/// The JSON form of a decoded planner.
fn planner_json(planner: &PlannerConfig) -> Value {
    let selection = match planner.selection {
        SelectionChoice::Tournament(size) => json!({ "type": "tournament", "size": size }),
        SelectionChoice::Truncation(fraction) => {
            json!({ "type": "truncation", "fraction": fraction })
        }
        SelectionChoice::Roulette => json!({ "type": "roulette" }),
        SelectionChoice::Ranking(pressure) => json!({ "type": "ranking", "pressure": pressure }),
    };
    let scheme = match planner.scheme {
        evolutionary_planning::ga::Scheme::Generational => "generational",
        evolutionary_planning::ga::Scheme::SteadyState {
            only_if_better: false,
        } => "steadyState",
        evolutionary_planning::ga::Scheme::SteadyState {
            only_if_better: true,
        } => "steadyStateIfBetter",
    };

    json!({
        "selection": selection,
        "elitism": planner.elitism,
        "crossoverRate": planner.crossover_rate,
        "mutationRate": planner.mutation_rate,
        "populationSize": planner.population_size,
        "maxExpansions": planner.max_expansions,
        "scheme": scheme,
    })
}

/// The search for a planner, and one decoded planner per way to choose parents.
fn planners(cases: &mut Cases) {
    let grid = grid();
    let instances = vec![Instance::new(&grid, 0, 24), Instance::new(&grid, 4, 20)];
    let problems = json!([problem_json(0, 24), problem_json(4, 20)]);
    let mut programmer = Programmer::new(instances, 60);
    let meta = MetaConfig {
        population_size: 6,
        evaluations: 18,
    };
    let (planner, score) = programmer.evolve(&meta, &mut rng());
    cases.add(
        "evolvePlanner",
        &json!([problems, {
            "populationSize": 6,
            "planners": 18,
            "evaluations": 60,
            "seed": SEED,
        }]),
        &json!({ "planner": planner_json(&planner), "score": score }),
    );

    for choice in 0..4 {
        let bits: Vec<bool> = (0..GENOME_BITS)
            .map(|i| match i {
                0 => choice >= 2,
                1 => choice % 2 == 1,
                _ => i % 3 == choice % 3,
            })
            .collect();
        let planner = PlannerConfig::decode(&bits);
        let json = planner_json(&planner);
        cases.add("decodePlanner", &json!([bits]), &json);
        cases.add(
            "runPlanner",
            &json!([json, problem_json(0, 24), { "evaluations": 80, "seed": SEED }]),
            &planner.solve(&grid, 0, 24, 80, &mut rng()),
        );
        cases.add(
            "scorePlanner",
            &json!([json, problems, { "evaluations": 60 }]),
            &programmer.score(&planner),
        );
    }
}

/// A truck that brings a package from place 0 to place 2 of a line of three places.
pub const SAS: &str = include_str!("delivery.sas");

/// A planning task with every decoding and repair.
fn tasks(cases: &mut Cases) {
    let task = SasFile::parse(SAS).expect("a valid file").to_task();
    let names = |plan: &[usize]| -> Vec<Value> {
        plan.iter()
            .map(|&op| json!({ "operator": op, "name": task.operators[op].name }))
            .collect()
    };
    for (decoding, decoding_name, repair, repair_name) in [
        (Decoding::Skip, "skip", RepairMode::Off, "off"),
        (Decoding::Skip, "skip", RepairMode::Drop, "drop"),
        (Decoding::Strict, "strict", RepairMode::Replace, "replace"),
    ] {
        let config = sas::Config {
            population_size: 12,
            max_len: 10,
            decoding,
            repair,
        };
        let result = sas::solve(&task, &config, &mut budget(), &mut rng());
        let stats = result.outcome.stats;
        cases.add(
            "evolvePlan",
            &json!([SAS, {
                "populationSize": 12,
                "maxLength": 10,
                "decoding": decoding_name,
                "repair": repair_name,
                "maxEvaluations": EVALUATIONS,
                "seed": SEED,
            }]),
            &json!({
                "plan": names(&result.plan.expect("a plan")),
                "cost": result.cost,
                "stats": {
                    "evaluations": stats.evaluations,
                    "generations": stats.generations,
                    "bestCost": stats.best_cost,
                },
                "stop": "budget",
            }),
        );

        let chain = vec![0, 4, 1, 0, 5, 2];
        let mut objective = PlanObjective::new(&task, decoding, chain.len());
        let decoded = objective.decode(&chain);
        cases.add(
            "decodePlan",
            &json!([SAS, chain, { "decoding": decoding_name }]),
            &json!({
                "plan": names(&decoded.plan),
                "cost": decoded.cost,
                "reachesGoal": decoded.reaches_goal,
                "unsatisfiedGoals": decoded.unsatisfied_goals,
                "score": objective.evaluate(&chain),
            }),
        );
    }
}

/// Signal temporal logic.
fn logic(cases: &mut Cases) {
    let formula = Formula::and(vec![
        Formula::always(0, 2, Formula::le(0, 5.0)),
        Formula::or(vec![
            Formula::eventually(1, 3, Formula::ge(1, 2.0)),
            Formula::not(Formula::until(
                0,
                3,
                Formula::ge(0, 1.0),
                Formula::le(1, 0.5),
            )),
        ]),
    ]);
    let json = json!({ "type": "and", "formulas": [
        { "type": "always", "from": 0, "to": 2,
          "formula": { "type": "atMost", "signal": 0, "threshold": 5.0 } },
        { "type": "or", "formulas": [
            { "type": "eventually", "from": 1, "to": 3,
              "formula": { "type": "atLeast", "signal": 1, "threshold": 2.0 } },
            { "type": "not", "formula": { "type": "until", "from": 0, "to": 3,
              "left": { "type": "atLeast", "signal": 0, "threshold": 1.0 },
              "right": { "type": "atMost", "signal": 1, "threshold": 0.5 } } },
        ] },
    ] });
    let trace = [[3.0, 0.2], [4.0, 1.0], [4.5, 1.5], [2.0, 2.5], [1.0, 0.0]];
    cases.add(
        "stlRobustness",
        &json!([json, trace]),
        &formula.robustness(&trace),
    );
    cases.add(
        "stlViolation",
        &json!([json, trace]),
        &formula.violation(&trace),
    );
    cases.add(
        "stlSignal",
        &json!([json, trace]),
        &formula.signal(&trace, trace.len()),
    );
    cases.add("stlComplexity", &json!([json]), &formula.complexity());
    cases.add("stlThresholds", &json!([json]), &formula.thresholds());

    demonstrations(cases);
}

/// Fitting a formula to examples and choosing with it.
fn demonstrations(cases: &mut Cases) {
    let template = Formula::always(0, 2, Formula::le(0, 0.0));
    let json = |threshold: f64| {
        json!({ "type": "always", "from": 0, "to": 2,
                "formula": { "type": "atMost", "signal": 0, "threshold": threshold } })
    };
    cases.add("stlWithThresholds", &json!([json(0.0), [2.5]]), &json(2.5));

    let traces = |speeds: [f64; 3]| speeds.map(|speed| vec![[speed]; 3]).to_vec();
    let (positives, negatives) = (traces([3.0, 3.5, 4.0]), traces([8.0, 9.0, 10.0]));
    let config = FitConfig {
        negative_weight: 5.0,
        complexity_weight: 0.1,
        sigma: 2.0,
        evaluations: 120,
    };
    let options = json!({
        "negativeWeight": 5.0,
        "complexityWeight": 0.1,
        "sigma": 2.0,
        "evaluations": 120,
        "seed": SEED,
    });
    let fitted = fit(&template, &positives, &negatives, &config, &mut rng());
    cases.add(
        "stlFit",
        &json!([json(0.0), positives, negatives, options]),
        &json!({ "formula": json(fitted.formula.thresholds()[0]), "score": fitted.score }),
    );
    let mut options = options;
    options.as_object_mut().expect("an object").remove("seed");
    cases.add(
        "stlScore",
        &json!([json(5.0), positives, negatives, options]),
        &score(
            &template.with_thresholds(&[5.0]),
            &positives,
            &negatives,
            &config,
        ),
    );

    let speeds = [6.0, 2.0, 4.0];
    let limit = template.with_thresholds(&[5.0]);
    let (index, robustness) =
        shield(&speeds, |&speed| vec![[speed], [speed + 1.0]], &limit).expect("candidates");
    cases.add(
        "stlShield",
        &json!([json(5.0), speeds, function("accelerate")]),
        &json!({ "index": index, "robustness": robustness }),
    );
}

/// The functions for programs.
fn programs(cases: &mut Cases) {
    let arities = [0, 0, 1, 2];
    let grammar = Grammar::new(arities.to_vec());
    let program = [3, 2, 0, 3, 1, 0];
    cases.add(
        "isProgram",
        &json!([arities, program]),
        &is_valid(&grammar, &program),
    );
    cases.add(
        "programDepth",
        &json!([arities, program]),
        &depth(&grammar, &program),
    );
    cases.add(
        "programChildren",
        &json!([arities, program, 0]),
        &children(&grammar, &program, 0),
    );
    cases.add(
        "subtreeEnd",
        &json!([arities, program, 1]),
        &subtree_end(&grammar, &program, 1),
    );
}

/// The random generator.
fn random(cases: &mut Cases) {
    let mut rng = SplitMix64::new(SEED);
    let calls = [
        ("next", json!([]), json!(unit_f64(&mut rng))),
        (
            "uniform",
            json!([-2.0, 3.0]),
            json!(uniform(&mut rng, -2.0, 3.0)),
        ),
        ("normal", json!([]), json!(standard_normal(&mut rng))),
        ("below", json!([1000]), json!(below(&mut rng, 1000))),
        ("chance", json!([0.5]), json!(chance(&mut rng, 0.5))),
    ];
    cases.object("Random", &json!([SEED]), &calls);
}
