//! The operators of programs and of paths in a graph.

use evolutionary_planning::Objective;
use evolutionary_planning::gp::{
    Grammar, PointMutation, RampedHalfAndHalf, SubtreeCrossover, SubtreeMutation, Symbol,
};
use evolutionary_planning::graph_path::{
    CommonVertex, PathLength, RandomPath, RemoveLoops, Reroute,
};
use evolutionary_planning::operators::NoRepair;
use serde_json::json;

use super::{Subject, genetic};
use crate::Cases;
use crate::other::{grid, grid_json};

/// Adds the cases.
pub fn cases(cases: &mut Cases) {
    programs(cases);
    paths(cases);
}

/// The arguments of every symbol: three terminals, a function of one and two of two.
const ARITIES: [u8; 6] = [0, 0, 0, 1, 2, 2];

/// The largest depth and the most symbols.
const LIMITS: (usize, usize) = (5, 30);

/// The same as `programCost` in JavaScript: how far a program is from 11 symbols that sum to
/// 20.
fn cost(program: &[Symbol]) -> f64 {
    let sum: u32 = program.iter().map(|&symbol| u32::from(symbol)).sum();
    let length = u32::try_from(program.len()).expect("short");

    f64::from(length.abs_diff(11) + sum.abs_diff(20))
}

/// Programs.
fn programs(cases: &mut Cases) {
    let grammar = Grammar::new(ARITIES.to_vec());
    let (max_depth, max_len) = LIMITS;
    let programs = Subject {
        space: json!({
            "type": "program",
            "arities": ARITIES,
            "minDepth": 1,
            "maxDepth": max_depth,
            "maxLength": max_len,
        }),
        init: RampedHalfAndHalf {
            grammar: grammar.clone(),
            min_depth: 1,
            max_depth,
        },
        function: "programCost",
        objective: |program: &Vec<Symbol>| cost(program),
    };
    let crossover = SubtreeCrossover {
        grammar: grammar.clone(),
        max_depth,
        max_len,
    };
    let subtree = |subtree_depth: usize| SubtreeMutation {
        grammar: grammar.clone(),
        subtree_depth,
        max_depth,
        max_len,
    };
    genetic(
        cases,
        &programs,
        &json!({}),
        (crossover.clone(), subtree(2), NoRepair),
    );
    genetic(
        cases,
        &programs,
        &json!({ "mutation": { "type": "subtree", "depth": 3 } }),
        (crossover.clone(), subtree(3), NoRepair),
    );
    genetic(
        cases,
        &programs,
        &json!({ "mutation": { "type": "point" } }),
        (
            crossover,
            PointMutation {
                grammar: grammar.clone(),
            },
            NoRepair,
        ),
    );
}

/// Paths through [`grid`].
fn paths(cases: &mut Cases) {
    let graph = grid();
    let (start, goal) = (0, graph.node(4, 4));
    let paths = Subject {
        space: json!({ "type": "path", "graph": grid_json(), "start": start, "goal": goal }),
        init: RandomPath {
            graph: &graph,
            start,
            goal,
        },
        function: "pathLength",
        objective: |path: &Vec<usize>| {
            PathLength {
                graph: &graph,
                start,
                goal,
            }
            .evaluate(path)
        },
    };
    for (options, max_expansions) in [
        (json!({}), 64),
        (
            json!({ "mutation": { "type": "reroute", "maxExpansions": 10 } }),
            10,
        ),
    ] {
        genetic(
            cases,
            &paths,
            &options,
            (
                CommonVertex,
                Reroute {
                    graph: &graph,
                    max_expansions,
                },
                RemoveLoops,
            ),
        );
    }
}
