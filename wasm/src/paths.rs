//! Paths in graphs: [`evolve_path`], the exact [`shortest_path`] and [`path_cost`], and the
//! search for a good path planner with [`evolve_planner`].

use evolutionary_planning::SplitMix64;
use evolutionary_planning::graph_path::{Config, dijkstra, path_cost as path_cost_of, solve};
use evolutionary_planning::programmer::{
    GENOME_BITS, Instance, MetaConfig, PlannerConfig, Programmer, SelectionChoice,
};
use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;

use crate::bridge::{ensure, raise, read, write};
use crate::evolve::{SchemeInput, check_rates};
use crate::graph::{AnyGraph, GraphInput};
use crate::options::{at_least, read_plain, read_run, read_seeded, set};
use crate::run::Run;

/// The search for a path.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct ProblemInput {
    /// The graph.
    graph: GraphInput,
    /// The first vertex.
    start: usize,
    /// The last vertex.
    goal: usize,
}

/// A checked [`ProblemInput`].
#[derive(Debug, Clone)]
struct Problem {
    /// The graph.
    graph: AnyGraph,
    /// The first vertex.
    start: usize,
    /// The last vertex.
    goal: usize,
}

impl ProblemInput {
    /// Checks the graph and the vertices.
    fn check(self) -> Result<Problem, String> {
        let graph = AnyGraph::try_from(self.graph)?;
        graph.check_vertex(self.start)?;
        graph.check_vertex(self.goal)?;

        Ok(Problem {
            graph,
            start: self.start,
            goal: self.goal,
        })
    }
}

/// Reads the argument `problem`.
fn read_problem(value: &JsValue) -> Result<Problem, JsValue> {
    read::<ProblemInput>("problem", value)?
        .check()
        .map_err(raise)
}

/// A path.
#[derive(Debug, Clone, Serialize)]
struct PathOutput {
    /// Its vertices from start to goal.
    path: Vec<usize>,
    /// Its length.
    cost: f64,
}

/// Writes a path; `undefined` if there is none.
fn write_path(path: Option<(Vec<usize>, f64)>) -> Result<JsValue, JsValue> {
    path.map_or(Ok(JsValue::UNDEFINED), |(path, cost)| {
        write(&PathOutput { path, cost })
    })
}

/// The options of [`evolve_path`].
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct PathOptions {
    /// See [`Config::population_size`].
    population_size: Option<usize>,
    /// See [`Config::max_expansions`].
    max_expansions: Option<usize>,
}

/// See [`solve`].
///
/// # Errors
///
/// Throws if an argument is invalid.
#[wasm_bindgen(js_name = evolvePath, skip_typescript)]
pub fn evolve_path(problem: &JsValue, options: &JsValue) -> Result<JsValue, JsValue> {
    let (options, settings) = read_run::<PathOptions>(options)?;
    ensure(
        options.on_event.is_none(),
        "evolvePath has no events; use geneticAlgorithm with a space of the type path",
    )
    .map_err(raise)?;
    let Problem { graph, start, goal } = read_problem(problem)?;
    let mut config = Config::default();
    set(&mut config.population_size, settings.population_size);
    set(&mut config.max_expansions, settings.max_expansions);
    at_least("populationSize", config.population_size, 2).map_err(raise)?;

    let mut run = Run::from(options);

    write_path(solve(
        &graph,
        start,
        goal,
        &config,
        &mut run.budget,
        &mut run.rng,
    ))
}

/// See [`dijkstra`].
///
/// # Errors
///
/// Throws if the problem is invalid.
#[wasm_bindgen(js_name = shortestPath, skip_typescript)]
pub fn shortest_path(problem: &JsValue) -> Result<JsValue, JsValue> {
    let Problem { graph, start, goal } = read_problem(problem)?;

    write_path(dijkstra(&graph, start, goal))
}

/// See [`path_cost_of`].
///
/// # Errors
///
/// Throws if an argument is invalid.
#[wasm_bindgen(js_name = pathCost, skip_typescript)]
pub fn path_cost(graph: &JsValue, path: &JsValue) -> Result<Option<f64>, JsValue> {
    let graph = AnyGraph::try_from(read::<GraphInput>("graph", graph)?).map_err(raise)?;
    let path: Vec<usize> = read("path", path)?;
    path.iter()
        .try_for_each(|&vertex| graph.check_vertex(vertex))
        .map_err(raise)?;

    Ok(path_cost_of(&graph, &path))
}

/// The JSON form of a [`PlannerConfig`].
#[derive(Debug, Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct PlannerJson {
    /// See [`PlannerConfig::selection`].
    selection: ChoiceJson,
    /// See [`PlannerConfig::elitism`].
    elitism: usize,
    /// See [`PlannerConfig::crossover_rate`].
    crossover_rate: f64,
    /// See [`PlannerConfig::mutation_rate`].
    mutation_rate: f64,
    /// See [`PlannerConfig::population_size`].
    population_size: usize,
    /// See [`PlannerConfig::max_expansions`].
    max_expansions: usize,
    /// See [`PlannerConfig::scheme`].
    scheme: SchemeInput,
}

/// The JSON form of a [`SelectionChoice`].
#[derive(Debug, Clone, Copy, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "camelCase", deny_unknown_fields)]
enum ChoiceJson {
    /// See [`SelectionChoice::Tournament`].
    Tournament {
        /// The number of contestants.
        size: usize,
    },
    /// See [`SelectionChoice::Truncation`].
    Truncation {
        /// The fraction that may reproduce.
        fraction: f64,
    },
    /// See [`SelectionChoice::Roulette`].
    Roulette {},
    /// See [`SelectionChoice::Ranking`].
    Ranking {
        /// The selection pressure.
        pressure: f64,
    },
}

impl From<PlannerConfig> for PlannerJson {
    fn from(planner: PlannerConfig) -> Self {
        Self {
            selection: match planner.selection {
                SelectionChoice::Tournament(size) => ChoiceJson::Tournament { size },
                SelectionChoice::Truncation(fraction) => ChoiceJson::Truncation { fraction },
                SelectionChoice::Roulette => ChoiceJson::Roulette {},
                SelectionChoice::Ranking(pressure) => ChoiceJson::Ranking { pressure },
            },
            elitism: planner.elitism,
            crossover_rate: planner.crossover_rate,
            mutation_rate: planner.mutation_rate,
            population_size: planner.population_size,
            max_expansions: planner.max_expansions,
            scheme: planner.scheme.into(),
        }
    }
}

impl PlannerJson {
    /// Checks the parameters.
    fn check(self) -> Result<PlannerConfig, String> {
        at_least("populationSize", self.population_size, 2)?;
        check_rates(self.crossover_rate, self.mutation_rate)?;
        let selection = match self.selection {
            ChoiceJson::Tournament { size } => {
                at_least("selection.size", size, 1)?;

                SelectionChoice::Tournament(size)
            }
            ChoiceJson::Truncation { fraction } => {
                ensure(
                    fraction > 0.0 && fraction <= 1.0,
                    "option selection.fraction must be above 0 and at most 1",
                )?;

                SelectionChoice::Truncation(fraction)
            }
            ChoiceJson::Roulette {} => SelectionChoice::Roulette,
            ChoiceJson::Ranking { pressure } => {
                ensure(
                    (1.0..=2.0).contains(&pressure),
                    "option selection.pressure must be between 1 and 2",
                )?;

                SelectionChoice::Ranking(pressure)
            }
        };

        Ok(PlannerConfig {
            selection,
            elitism: self.elitism,
            crossover_rate: self.crossover_rate,
            mutation_rate: self.mutation_rate,
            population_size: self.population_size,
            max_expansions: self.max_expansions,
            scheme: self.scheme.into(),
        })
    }
}

/// Reads the argument `planner`.
fn read_planner(value: &JsValue) -> Result<PlannerConfig, JsValue> {
    read::<PlannerJson>("planner", value)?
        .check()
        .map_err(raise)
}

/// Reads the problems that a planner is trained on.
fn read_problems(value: &JsValue) -> Result<Vec<Problem>, JsValue> {
    read::<Vec<ProblemInput>>("problems", value)?
        .into_iter()
        .map(ProblemInput::check)
        .collect::<Result<_, _>>()
        .map_err(raise)
}

/// Builds the objective that scores planners.
fn programmer(problems: &[Problem], evaluations: u64) -> Programmer<'_, AnyGraph> {
    let instances = problems
        .iter()
        .map(|problem| Instance::new(&problem.graph, problem.start, problem.goal))
        .collect();

    Programmer::new(instances, evaluations)
}

/// See [`PlannerConfig::decode`].
///
/// # Errors
///
/// Throws unless `bits` has the bits of a planner.
#[wasm_bindgen(js_name = decodePlanner, skip_typescript)]
pub fn decode_planner(bits: &JsValue) -> Result<JsValue, JsValue> {
    let bits: Vec<bool> = read("bits", bits)?;
    ensure(
        bits.len() == GENOME_BITS,
        &format!("a planner has {GENOME_BITS} bits, got {}", bits.len()),
    )
    .map_err(raise)?;

    write(&PlannerJson::from(PlannerConfig::decode(&bits)))
}

/// The options of [`run_planner`] and [`score_planner`].
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
struct PlannerRunOptions {
    /// The number of paths that one run of the planner looks at.
    evaluations: Option<u64>,
}

/// How many paths one run of a planner looks at if the caller does not say.
const PLANNER_EVALUATIONS: u64 = 1_000;

/// See [`PlannerConfig::solve`].
///
/// # Errors
///
/// Throws if an argument is invalid.
#[wasm_bindgen(js_name = runPlanner, skip_typescript)]
pub fn run_planner(
    planner: &JsValue,
    problem: &JsValue,
    options: &JsValue,
) -> Result<f64, JsValue> {
    let (seed, PlannerRunOptions { evaluations }) = read_seeded(options)?;
    let Problem { graph, start, goal } = read_problem(problem)?;

    Ok(read_planner(planner)?.solve(
        &graph,
        start,
        goal,
        evaluations.unwrap_or(PLANNER_EVALUATIONS),
        &mut SplitMix64::new(seed),
    ))
}

/// See [`Programmer::score`].
///
/// # Errors
///
/// Throws if an argument is invalid.
#[wasm_bindgen(js_name = scorePlanner, skip_typescript)]
pub fn score_planner(
    planner: &JsValue,
    problems: &JsValue,
    options: &JsValue,
) -> Result<f64, JsValue> {
    let PlannerRunOptions { evaluations } = read_plain(options)?;
    let problems = read_problems(problems)?;
    let planner = read_planner(planner)?;

    Ok(programmer(&problems, evaluations.unwrap_or(PLANNER_EVALUATIONS)).score(&planner))
}

/// The options of [`evolve_planner`].
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ProgrammerOptions {
    /// See [`MetaConfig::population_size`].
    population_size: usize,
    /// See [`MetaConfig::evaluations`].
    planners: u64,
    /// See [`Programmer::evaluations`].
    evaluations: Option<u64>,
}

/// The result of [`evolve_planner`].
#[derive(Debug, Clone, Copy, Serialize)]
struct ProgrammerOutput {
    /// The best planner.
    planner: PlannerJson,
    /// Its score.
    score: f64,
}

/// See [`Programmer::evolve`].
///
/// # Errors
///
/// Throws if an argument is invalid.
#[wasm_bindgen(js_name = evolvePlanner, skip_typescript)]
pub fn evolve_planner(problems: &JsValue, options: &JsValue) -> Result<JsValue, JsValue> {
    let (seed, settings) = read_seeded::<ProgrammerOptions>(options)?;
    let problems = read_problems(problems)?;
    at_least("populationSize", settings.population_size, 2).map_err(raise)?;
    let meta = MetaConfig {
        population_size: settings.population_size,
        evaluations: settings.planners,
    };

    let evaluations = settings.evaluations.unwrap_or(PLANNER_EVALUATIONS);
    let (planner, score) =
        programmer(&problems, evaluations).evolve(&meta, &mut SplitMix64::new(seed));

    write(&ProgrammerOutput {
        planner: planner.into(),
        score,
    })
}
