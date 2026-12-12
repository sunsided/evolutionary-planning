//! Classical planning tasks: [`evolve_plan`] reads the `output.sas` format of Fast Downward.

use evolutionary_planning::Objective;
use evolutionary_planning::sas::{Config, Decoding, PlanObjective, RepairMode, solve};
use sas_plus::fdr::SasFile;
use sas_plus::{OpId, Task};
use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;

use crate::bridge::{ensure, error, raise, read, write};
use crate::options::{at_least, read_plain, read_run, set};
use crate::output::{StatsOutput, stop};
use crate::run::Run;

/// Reads a task.
fn read_task(text: &str) -> Result<Task, JsValue> {
    SasFile::parse(text)
        .map(|file| file.to_task())
        .map_err(|e| error(&e.to_string()))
}

/// The options of [`evolve_plan`].
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct PlanOptions {
    /// See [`Config::population_size`].
    population_size: Option<usize>,
    /// See [`Config::max_len`].
    max_length: Option<usize>,
    /// See [`Config::decoding`].
    decoding: Option<DecodingInput>,
    /// See [`Config::repair`].
    repair: Option<RepairInput>,
}

/// The JSON form of [`Decoding`].
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "camelCase")]
enum DecodingInput {
    /// See [`Decoding::Skip`].
    Skip,
    /// See [`Decoding::Strict`].
    Strict,
}

impl From<DecodingInput> for Decoding {
    fn from(input: DecodingInput) -> Self {
        match input {
            DecodingInput::Skip => Self::Skip,
            DecodingInput::Strict => Self::Strict,
        }
    }
}

/// The JSON form of [`RepairMode`].
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "camelCase")]
enum RepairInput {
    /// See [`RepairMode::Off`].
    Off,
    /// See [`RepairMode::Drop`].
    Drop,
    /// See [`RepairMode::Replace`].
    Replace,
}

impl From<RepairInput> for RepairMode {
    fn from(input: RepairInput) -> Self {
        match input {
            RepairInput::Off => Self::Off,
            RepairInput::Drop => Self::Drop,
            RepairInput::Replace => Self::Replace,
        }
    }
}

/// The result of [`evolve_plan`].
#[derive(Debug, Clone, Serialize)]
struct PlanOutput<'a> {
    /// The operators of the best plan, in order.
    #[serde(skip_serializing_if = "Option::is_none")]
    plan: Option<Vec<StepOutput<'a>>>,
    /// Its cost.
    #[serde(skip_serializing_if = "Option::is_none")]
    cost: Option<u64>,
    /// The counters at the end.
    stats: StatsOutput,
    /// Why the run ended.
    stop: &'static str,
}

/// One operator of a plan.
#[derive(Debug, Clone, Copy, Serialize)]
struct StepOutput<'a> {
    /// Its index in the file.
    operator: OpId,
    /// Its name.
    name: &'a str,
}

/// Looks up the names of the operators of a plan.
fn steps<'a>(task: &'a Task, plan: &[OpId]) -> Vec<StepOutput<'a>> {
    plan.iter()
        .map(|&operator| StepOutput {
            operator,
            name: &task.operators[operator].name,
        })
        .collect()
}

/// See [`solve`].
///
/// # Errors
///
/// Throws if the task has an error or no operators, or an option is invalid.
#[wasm_bindgen(js_name = evolvePlan, skip_typescript)]
pub fn evolve_plan(sas: &str, options: &JsValue) -> Result<JsValue, JsValue> {
    let (options, settings) = read_run::<PlanOptions>(options)?;
    ensure(options.on_event.is_none(), "evolvePlan has no events").map_err(raise)?;
    let task = read_task(sas)?;
    ensure(!task.operators.is_empty(), "the task has no operators").map_err(raise)?;
    let mut config = Config::default();
    set(&mut config.population_size, settings.population_size);
    set(&mut config.max_len, settings.max_length);
    set(&mut config.decoding, settings.decoding.map(Into::into));
    set(&mut config.repair, settings.repair.map(Into::into));
    at_least("populationSize", config.population_size, 2).map_err(raise)?;
    at_least("maxLength", config.max_len, 1).map_err(raise)?;

    let mut run = Run::from(options);
    let result = solve(&task, &config, &mut run.budget, &mut run.rng);

    write(&PlanOutput {
        plan: result.plan.map(|plan| steps(&task, &plan)),
        cost: result.cost,
        stats: result.outcome.stats.into(),
        stop: stop(result.outcome.stop),
    })
}

/// The options of [`decode_plan`].
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
struct DecodeOptions {
    /// What happens when an operator is not applicable.
    decoding: Option<DecodingInput>,
}

/// The result of [`decode_plan`].
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct DecodedOutput<'a> {
    /// The executed operators.
    plan: Vec<StepOutput<'a>>,
    /// Their cost.
    cost: u64,
    /// Whether they reach the goal.
    reaches_goal: bool,
    /// The number of goal facts that are missing.
    unsatisfied_goals: usize,
    /// What the algorithm minimises.
    score: f64,
}

/// See [`PlanObjective::decode`].
///
/// # Errors
///
/// Throws if the task has an error or the chain an unknown operator.
#[wasm_bindgen(js_name = decodePlan, skip_typescript)]
pub fn decode_plan(sas: &str, chain: &JsValue, options: &JsValue) -> Result<JsValue, JsValue> {
    let DecodeOptions { decoding } = read_plain(options)?;
    let task = read_task(sas)?;
    let chain: Vec<OpId> = read("chain", chain)?;
    ensure(
        chain.iter().all(|&op| op < task.operators.len()),
        "chain has an operator that is not in the task",
    )
    .map_err(raise)?;

    let decoding = decoding.map_or(Decoding::Skip, Into::into);
    let mut objective = PlanObjective::new(&task, decoding, chain.len());
    let decoded = objective.decode(&chain);

    write(&DecodedOutput {
        plan: steps(&task, &decoded.plan),
        cost: decoded.cost,
        reaches_goal: decoded.reaches_goal,
        unsatisfied_goals: decoded.unsatisfied_goals,
        score: objective.evaluate(&chain),
    })
}
