//! Rolling horizon evolution with a stochastic model, and objectives that look at the risk.

use evolutionary_planning::operators::{Initializer, initializer_fn};
use evolutionary_planning::rhea::{Config, Decision, ForwardModel, RollingHorizon, Step, rollout};
use evolutionary_planning::risk::{self, Ambiguity, Penalty, RiskAverse, cvar};
use evolutionary_planning::{Objective, SplitMix64, below, unit_f64};
use rand_core::Rng;
use serde_json::{Value, json};

use super::track_cost;
use crate::{Cases, SEED, function, rng};

/// Adds the cases.
pub fn cases(cases: &mut Cases) {
    planners(cases);
    risks(cases);
}

/// What the `random` argument of a JavaScript function returns first: every call gets its own
/// generator, seeded from the one of the run.
fn first_random<R: Rng + ?Sized>(rng: &mut R) -> f64 {
    unit_f64(&mut SplitMix64::new(rng.next_u64()))
}

/// The same as `corridor` in JavaScript: action 0 goes left and 1 goes right, and one step in
/// five does not work. Cell 4 is the goal.
struct Corridor;

impl ForwardModel for Corridor {
    type State = i32;
    type Action = usize;

    fn step<R: Rng + ?Sized>(&mut self, state: &i32, action: &usize, rng: &mut R) -> Step<i32> {
        let slips = first_random(rng) < 0.2;
        let state = match (slips, action) {
            (true, _) => *state,
            (false, 0) => state - 1,
            (false, _) => state + 1,
        };

        Step {
            state,
            cost: f64::from((4 - state).abs()),
            done: state == 4,
        }
    }
}

/// The JSON form of a decision.
fn decision_json(decision: &Decision<usize>) -> Value {
    json!({
        "action": decision.action,
        "plan": decision.plan,
        "cost": decision.cost,
        "evaluations": decision.evaluations,
    })
}

/// Hill climbing and a population, for a few decisions each.
fn planners(cases: &mut Cases) {
    let climbing = Config {
        horizon: 6,
        evaluations: 30,
        reevaluate: true,
        mutation_rate: Some(0.3),
        ..Config::default()
    };
    decisions(
        cases,
        climbing,
        &json!({
            "horizon": 6,
            "evaluations": 30,
            "reevaluate": true,
            "mutationRate": 0.3,
            "seed": SEED,
        }),
    );

    let population = Config {
        horizon: 5,
        population_size: 6,
        evaluations: 40,
        discount: 0.9,
        rollouts: 2,
        shift_buffer: false,
        ..Config::default()
    };
    decisions(
        cases,
        population,
        &json!({
            "horizon": 5,
            "populationSize": 6,
            "evaluations": 40,
            "discount": 0.9,
            "rollouts": 2,
            "shiftBuffer": false,
            "seed": SEED,
        }),
    );

    let sequence = [1, 1, 0, 1, 1, 1];
    cases.add(
        "rollout",
        &json!([function("corridor"), 0, sequence, { "discount": 0.9, "seed": SEED }]),
        &rollout(&mut Corridor, &0, &sequence, 0.9, &mut rng()),
    );
}

/// Three decisions from different cells.
fn decisions(cases: &mut Cases, config: Config, options: &Value) {
    let actions = initializer_fn(|rng| below(rng, 2));
    let calls = plan_thrice(RollingHorizon::new(config, actions));
    let actions = json!({ "type": "discrete", "count": 2 });
    cases.object("RollingHorizon", &json!([actions, options]), &calls);
}

/// The calls of `plan`.
fn plan_thrice<S, M>(mut planner: RollingHorizon<usize, S, M>) -> Vec<(&'static str, Value, Value)>
where
    S: Initializer<usize>,
    M: evolutionary_planning::operators::Mutation<Vec<usize>>,
{
    let mut rng = rng();

    [0, 1, 3]
        .into_iter()
        .map(|cell| {
            let decision = planner.plan(&mut Corridor, &cell, &mut rng);

            (
                "plan",
                json!([function("corridor"), cell]),
                decision_json(&decision),
            )
        })
        .collect()
}

/// The risk measures and the objective that uses them.
fn risks(cases: &mut Cases) {
    let losses = [1.0, 4.0, 2.0, 3.0, 2.5];
    cases.add("cvar", &json!([losses, 0.7]), &cvar(&losses, 0.7));
    let (ambiguity, ambiguity_json) = ambiguity();
    cases.add(
        "ambiguityMargin",
        &json!([ambiguity_json, 0.75]),
        &ambiguity.margin(0.75),
    );

    let (limit, weight) = (-0.5, 10.0);
    risk_averse(
        cases,
        Penalty::Hinge { limit, weight },
        &json!({ "type": "hinge", "limit": limit, "weight": weight }),
        true,
    );
    risk_averse(
        cases,
        Penalty::Jump { limit, weight },
        &json!({ "type": "jump", "limit": limit, "weight": weight }),
        false,
    );
}

/// The ambiguity of all cases, in both languages.
fn ambiguity() -> (Ambiguity, Value) {
    let ambiguity = Ambiguity {
        radius: 0.1,
        lipschitz: 2.0,
        order: 2.0,
    };

    (
        ambiguity,
        json!({ "radius": 0.1, "lipschitz": 2.0, "order": 2.0 }),
    )
}

/// The class with one kind of penalty, before and after it gets new scenarios.
fn risk_averse(cases: &mut Cases, penalty: Penalty, penalty_json: &Value, common_scenarios: bool) {
    let (ambiguity, ambiguity_json) = ambiguity();
    let config = risk::Config {
        scenarios: 10,
        level: 0.8,
        contrast: 1.5,
        ambiguity: Some(ambiguity),
        penalty,
        common_scenarios,
    };
    // The same as `shortfalls` in JavaScript.
    let shortfalls = |controls: &Vec<f64>, rng: &mut SplitMix64, out: &mut Vec<f64>| {
        let push = first_random(rng);
        out.extend(controls.iter().map(|control| push * 0.5 - control));
    };
    let mut objective = RiskAverse::new(config, track_cost, shortfalls, SEED);
    let candidate = vec![0.4, 0.3, 0.2];
    let calls = [
        (
            "risks",
            json!([candidate]),
            json!(objective.risks(&candidate)),
        ),
        (
            "evaluate",
            json!([candidate]),
            json!(objective.evaluate(&candidate)),
        ),
        ("reseed", json!([3]), {
            objective.reseed(3);
            json!(null)
        }),
        (
            "evaluate",
            json!([candidate]),
            json!(objective.evaluate(&candidate)),
        ),
    ];
    cases.object(
        "RiskAverse",
        &json!([function("trackCost"), function("shortfalls"), {
            "scenarios": 10,
            "level": 0.8,
            "contrast": 1.5,
            "ambiguity": ambiguity_json,
            "penalty": penalty_json,
            "commonScenarios": common_scenarios,
            "seed": SEED,
        }]),
        &calls,
    );
}
