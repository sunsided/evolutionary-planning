//! The operators of chains of actions.

use evolutionary_planning::operators::chain::{
    Action, ActionKind, ActionModel, ActionNewParams, CutAndSplice, DeleteGene, DeleteSegment,
    DuplicateGene, GeneShift, InsertGene, InsertSegment, NPoint, ParamNewValue, ParamShift,
    ParamSpec, RandomChain, ReplaceGene, SegmentExchange, SegmentInversion, SegmentShift,
};
use evolutionary_planning::operators::permutation::Scramble;
use evolutionary_planning::operators::{Crossover, Mutation, NoCrossover, NoRepair, mix};
use serde_json::{Value, json};

use super::{Subject, genetic};
use crate::Cases;

/// The shortest chain at the start and the longest one at any time.
const LENGTHS: (usize, usize) = (2, 12);

/// Adds a case per operator.
pub fn cases(cases: &mut Cases) {
    crossovers(cases);
    moves(cases);
    lengths(cases);
    parameters(cases);
}

/// Three kinds of actions: one without parameters, one with an integer and one with two.
fn model() -> ActionModel {
    ActionModel::new(vec![
        ActionKind::new(vec![]),
        ActionKind::new(vec![ParamSpec::integer(-2.0, 5.0)]),
        ActionKind::new(vec![
            ParamSpec::real(0.0, 1.0),
            ParamSpec::integer(1.0, 3.0),
        ]),
    ])
}

/// The same actions in their JSON form.
fn model_json() -> Value {
    json!([
        { "params": [] },
        { "params": [{ "low": -2.0, "high": 5.0, "integer": true }] },
        { "params": [{ "low": 0.0, "high": 1.0 }, { "low": 1.0, "high": 3.0, "integer": true }] },
    ])
}

/// The same as `chainCost` in JavaScript: how far a chain is from a certain order of kinds
/// with small parameters.
fn cost(chain: &[Action]) -> f64 {
    let targets = [2, 1, 0, 1, 2, 0];
    let mut cost = 0.0;
    for (i, target) in targets.iter().enumerate() {
        cost += match chain.get(i) {
            Some(action) if action.kind == *target => 0.0,
            Some(_) => 1.0,
            None => 3.0,
        };
    }

    for param in chain.iter().flat_map(|action| &action.params) {
        cost += (param - 0.5) * (param - 0.5);
    }

    cost
}

/// Runs a genetic algorithm on chains.
fn run<X, M>(cases: &mut Cases, options: &Value, crossover: X, mutation: M)
where
    X: Crossover<Vec<Action>>,
    M: Mutation<Vec<Action>>,
{
    let (min_len, max_len) = LENGTHS;
    let chains = Subject {
        space: json!({
            "type": "chain",
            "actions": model_json(),
            "minLength": min_len,
            "maxLength": max_len,
        }),
        init: RandomChain {
            genes: model(),
            min_len,
            max_len,
        },
        function: "chainCost",
        objective: |chain: &Vec<Action>| cost(chain),
    };

    genetic(cases, &chains, options, (crossover, mutation, NoRepair));
}

/// The mutation that the bindings use if none is given.
fn usual() -> impl Mutation<Vec<Action>> {
    let insert = InsertGene {
        genes: model(),
        max_len: LENGTHS.1,
    };
    let replace = ReplaceGene { genes: model() };
    let shift = mix(GeneShift, 1.0, ParamShift { model: model() }, 1.0);

    mix(
        insert,
        1.0,
        mix(
            DeleteGene { min_len: 1 },
            1.0,
            mix(replace, 1.0, shift, 2.0),
            3.0,
        ),
        4.0,
    )
}

/// The crossovers that chains have and other vectors do not.
fn crossovers(cases: &mut Cases) {
    let max_len = LENGTHS.1;
    run(cases, &json!({}), CutAndSplice { max_len }, usual());
    run(
        cases,
        &json!({ "crossover": { "type": "nPoint", "points": 3 } }),
        NPoint { points: 3 },
        usual(),
    );
    run(
        cases,
        &json!({ "crossover": { "type": "segmentExchange" } }),
        SegmentExchange { max_len },
        usual(),
    );
}

/// The mutations that only change the order.
fn moves(cases: &mut Cases) {
    let options = |mutation: Value| json!({ "mutation": mutation });
    let crossover = CutAndSplice { max_len: LENGTHS.1 };
    run(
        cases,
        &options(json!({ "type": "geneShift" })),
        crossover,
        GeneShift,
    );
    run(
        cases,
        &options(json!({ "type": "scramble" })),
        crossover,
        Scramble,
    );
    run(
        cases,
        &options(json!({ "type": "segmentShift" })),
        crossover,
        SegmentShift { max_segment: None },
    );
    run(
        cases,
        &options(json!({ "type": "segmentInversion", "maxSegment": 3 })),
        crossover,
        SegmentInversion {
            max_segment: Some(3),
        },
    );
}

/// The mutations that change the length.
fn lengths(cases: &mut Cases) {
    let options =
        |mutation: Value| json!({ "crossover": { "type": "none" }, "mutation": mutation });
    let max_len = LENGTHS.1;
    run(
        cases,
        &options(json!({
            "type": "mix",
            "of": [
                { "weight": 2.0, "mutation": { "type": "insertSegment", "maxSegment": 3 } },
                { "weight": 1.0, "mutation": { "type": "deleteSegment", "maxSegment": 2 } },
            ],
        })),
        NoCrossover,
        mix(
            InsertSegment {
                genes: model(),
                max_segment: 3,
                max_len,
            },
            2.0,
            DeleteSegment {
                min_len: 1,
                max_segment: Some(2),
            },
            1.0,
        ),
    );
    run(
        cases,
        &options(json!({ "type": "duplicateGene" })),
        NoCrossover,
        DuplicateGene { max_len },
    );
    run(
        cases,
        &options(json!({ "type": "insertGene" })),
        NoCrossover,
        InsertGene {
            genes: model(),
            max_len,
        },
    );
    run(
        cases,
        &options(json!({ "type": "deleteGene" })),
        NoCrossover,
        DeleteGene { min_len: 1 },
    );
}

/// The mutations that change actions.
fn parameters(cases: &mut Cases) {
    let options = |mutation: &str| json!({ "mutation": { "type": mutation } });
    let crossover = CutAndSplice { max_len: LENGTHS.1 };
    run(
        cases,
        &options("replaceGene"),
        crossover,
        ReplaceGene { genes: model() },
    );
    run(
        cases,
        &options("paramNewValue"),
        crossover,
        ParamNewValue { model: model() },
    );
    run(
        cases,
        &options("paramShift"),
        crossover,
        ParamShift { model: model() },
    );
    run(
        cases,
        &options("actionNewParams"),
        crossover,
        ActionNewParams { model: model() },
    );
}
