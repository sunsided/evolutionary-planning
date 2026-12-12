//! Several objectives at once: [`nsga2`], [`nsga3`] and [`moead`], and [`map_elites`] for one
//! objective and many behaviours.

use evolutionary_planning::map_elites::{Config as ElitesConfig, Grid, MapElites};
use evolutionary_planning::moead::{Config as MoeadConfig, Decomposition, Moead};
use evolutionary_planning::nsga2::{Config as Nsga2Config, Nsga2};
use evolutionary_planning::nsga3::{Config as Nsga3Config, Nsga3};
use evolutionary_planning::{MultiObjectiveFn, MultiOutcome, multi_objective_fn};
use js_sys::Reflect;
use serde::Deserialize;
use wasm_bindgen::prelude::*;

use crate::bridge::{ensure, numbers, raise, write};
use crate::callback::{Callback, number};
use crate::evolve::check_rates;
use crate::genome::{Genome, Space};
use crate::operators::crossover::CrossoverInput;
use crate::operators::mutation::MutationInput;
use crate::operators::repair::RepairInput;
use crate::operators::{AnyVariation, OperatorOptions};
use crate::options::{RunOptions, at_least, probability, read_run, set};
use crate::output::{MultiOutput, QdOutput};
use crate::run::Run;

/// Wraps a function that returns `objectives` costs, or `{ objectives, violation }`.
fn problem(
    objectives: usize,
    evaluate: &Callback,
) -> MultiObjectiveFn<impl FnMut(&Genome, &mut [f64]) -> f64> {
    multi_objective_fn(objectives, move |genome: &Genome, out: &mut [f64]| {
        let costs = evaluate.call(&[&genome.to_js()], |value| {
            objective_vector(&value, out.len())
        });
        let Some((costs, violation)) = costs else {
            out.fill(f64::INFINITY);
            return f64::INFINITY;
        };
        out.copy_from_slice(&costs);

        violation
    })
}

/// Reads `expected` costs and how far a genome is from being valid.
fn objective_vector(value: &JsValue, expected: usize) -> Result<(Vec<f64>, f64), String> {
    let (costs, violation) = if value.is_array() {
        (value.clone(), 0.0)
    } else {
        (
            field(value, "objectives")?,
            number(field(value, "violation")?)?,
        )
    };
    let costs = numbers("objectives", &costs)?;
    ensure(
        costs.len() == expected,
        &format!("expected {expected} objectives, got {}", costs.len()),
    )?;

    Ok((costs, violation))
}

/// The field `name` of what a function returned.
fn field(value: &JsValue, name: &str) -> Result<JsValue, String> {
    let field = if value.is_object() {
        Reflect::get(value, &name.into()).unwrap_or_default()
    } else {
        JsValue::UNDEFINED
    };
    ensure(!field.is_undefined(), &format!("{name} is missing"))?;

    Ok(field)
}

/// What the algorithms of this module read first: the function, the operators and the run.
struct Setup {
    /// The function that evaluates a genome.
    evaluate: Callback,
    /// The operators.
    variation: AnyVariation,
    /// The limits and the randomness.
    run: Run,
}

impl Setup {
    /// Reads the arguments that all algorithms share.
    fn read(
        space: &JsValue,
        evaluate: &JsValue,
        options: RunOptions,
        operators: OperatorOptions,
    ) -> Result<Self, JsValue> {
        let space = Space::read(space, &options.failure)?;
        let evaluate = Callback::new("evaluate", evaluate, &options.failure)?;

        Ok(Self {
            evaluate,
            variation: operators.build(space).map_err(raise)?,
            run: Run::from(options),
        })
    }
}

/// Writes the result of a run.
fn finish(run: &Run, outcome: MultiOutcome<Genome>) -> Result<JsValue, JsValue> {
    write(&MultiOutput::from(run.failure.finish(outcome)?))
}

/// The options of [`nsga2`].
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Nsga2Options {
    /// The number of objectives.
    objectives: usize,
    /// See [`Nsga2Config::population_size`].
    population_size: Option<usize>,
    /// See [`Nsga2Config::crossover_rate`].
    crossover_rate: Option<f64>,
    /// See [`Nsga2Config::mutation_rate`].
    mutation_rate: Option<f64>,
    /// How parents are recombined.
    crossover: Option<CrossoverInput>,
    /// How children are changed.
    mutation: Option<MutationInput>,
    /// How children are made valid.
    repair: Option<RepairInput>,
}

/// See [`Nsga2::run`].
///
/// # Errors
///
/// Throws if an argument is invalid, and what a callback throws.
#[wasm_bindgen(skip_typescript)]
pub fn nsga2(space: &JsValue, evaluate: &JsValue, options: &JsValue) -> Result<JsValue, JsValue> {
    let (options, settings) = read_run::<Nsga2Options>(options)?;
    let mut config = Nsga2Config::default();
    set(&mut config.population_size, settings.population_size);
    set(&mut config.crossover_rate, settings.crossover_rate);
    set(&mut config.mutation_rate, settings.mutation_rate);
    at_least("objectives", settings.objectives, 1).map_err(raise)?;
    at_least("populationSize", config.population_size, 2).map_err(raise)?;
    check_rates(config.crossover_rate, config.mutation_rate).map_err(raise)?;

    let operators = OperatorOptions {
        crossover: settings.crossover,
        mutation: settings.mutation,
        repair: settings.repair,
    };
    let Setup {
        evaluate,
        variation,
        mut run,
    } = Setup::read(space, evaluate, options, operators)?;
    let outcome = Nsga2::new(config, variation).run(
        &mut problem(settings.objectives, &evaluate),
        &mut run.budget,
        &mut run.observer,
        &mut run.rng,
    );

    finish(&run, outcome)
}

/// Checks vectors with one value per objective.
fn check_vectors(name: &str, vectors: &[Vec<f64>], least: usize) -> Result<usize, String> {
    at_least(&format!("{name}.length"), vectors.len(), least)?;
    let objectives = vectors[0].len();
    ensure(
        objectives > 0 && vectors.iter().all(|vector| vector.len() == objectives),
        &format!("option {name} must hold one value per objective in every vector"),
    )?;

    Ok(objectives)
}

/// The options of [`nsga3`].
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Nsga3Options {
    /// See [`Nsga3::references`].
    references: Vec<Vec<f64>>,
    /// See [`Nsga3Config::population_size`].
    population_size: Option<usize>,
    /// See [`Nsga3Config::crossover_rate`].
    crossover_rate: Option<f64>,
    /// See [`Nsga3Config::mutation_rate`].
    mutation_rate: Option<f64>,
    /// How parents are recombined.
    crossover: Option<CrossoverInput>,
    /// How children are changed.
    mutation: Option<MutationInput>,
    /// How children are made valid.
    repair: Option<RepairInput>,
}

/// See [`Nsga3::run`].
///
/// # Errors
///
/// Throws if an argument is invalid, and what a callback throws.
#[wasm_bindgen(skip_typescript)]
pub fn nsga3(space: &JsValue, evaluate: &JsValue, options: &JsValue) -> Result<JsValue, JsValue> {
    let (options, settings) = read_run::<Nsga3Options>(options)?;
    let objectives = check_vectors("references", &settings.references, 1).map_err(raise)?;
    let mut config = Nsga3Config::for_references(&settings.references);
    set(&mut config.population_size, settings.population_size);
    set(&mut config.crossover_rate, settings.crossover_rate);
    set(&mut config.mutation_rate, settings.mutation_rate);
    at_least("populationSize", config.population_size, 2).map_err(raise)?;
    check_rates(config.crossover_rate, config.mutation_rate).map_err(raise)?;

    let operators = OperatorOptions {
        crossover: settings.crossover,
        mutation: settings.mutation,
        repair: settings.repair,
    };
    let Setup {
        evaluate,
        variation,
        mut run,
    } = Setup::read(space, evaluate, options, operators)?;
    let outcome = Nsga3::new(config, settings.references, variation).run(
        &mut problem(objectives, &evaluate),
        &mut run.budget,
        &mut run.observer,
        &mut run.rng,
    );

    finish(&run, outcome)
}

/// The options of [`moead`].
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct MoeadOptions {
    /// See [`Moead::weights`].
    weights: Vec<Vec<f64>>,
    /// See [`MoeadConfig::neighbourhood`].
    neighbourhood: Option<usize>,
    /// See [`MoeadConfig::delta`].
    delta: Option<f64>,
    /// See [`MoeadConfig::max_replacements`].
    max_replacements: Option<usize>,
    /// See [`MoeadConfig::decomposition`].
    decomposition: Option<DecompositionInput>,
    /// See [`MoeadConfig::archive`].
    archive: Option<usize>,
    /// See [`MoeadConfig::crossover_rate`].
    crossover_rate: Option<f64>,
    /// See [`MoeadConfig::mutation_rate`].
    mutation_rate: Option<f64>,
    /// How parents are recombined.
    crossover: Option<CrossoverInput>,
    /// How children are changed.
    mutation: Option<MutationInput>,
    /// How children are made valid.
    repair: Option<RepairInput>,
}

/// The JSON form of [`Decomposition`].
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(tag = "type", rename_all = "camelCase", deny_unknown_fields)]
enum DecompositionInput {
    /// See [`Decomposition::WeightedSum`].
    WeightedSum {},
    /// See [`Decomposition::Tchebycheff`].
    Tchebycheff {},
    /// See [`Decomposition::Pbi`].
    Pbi {
        /// The penalty factor.
        theta: f64,
    },
}

impl From<DecompositionInput> for Decomposition {
    fn from(input: DecompositionInput) -> Self {
        match input {
            DecompositionInput::WeightedSum {} => Self::WeightedSum,
            DecompositionInput::Tchebycheff {} => Self::Tchebycheff,
            DecompositionInput::Pbi { theta } => Self::Pbi { theta },
        }
    }
}

impl MoeadOptions {
    /// Checks the parameters.
    fn config(&self) -> Result<MoeadConfig, String> {
        let mut config = MoeadConfig {
            archive: self.archive,
            ..MoeadConfig::default()
        };
        set(&mut config.neighbourhood, self.neighbourhood);
        set(&mut config.delta, self.delta);
        set(&mut config.max_replacements, self.max_replacements);
        set(
            &mut config.decomposition,
            self.decomposition.map(Into::into),
        );
        set(&mut config.crossover_rate, self.crossover_rate);
        set(&mut config.mutation_rate, self.mutation_rate);
        at_least("neighbourhood", config.neighbourhood, 2)?;
        at_least("maxReplacements", config.max_replacements, 1)?;
        at_least("archive", config.archive.unwrap_or(1), 1)?;
        probability("delta", config.delta)?;
        check_rates(config.crossover_rate, config.mutation_rate)?;

        Ok(config)
    }
}

/// See [`Moead::run`].
///
/// # Errors
///
/// Throws if an argument is invalid, and what a callback throws.
#[wasm_bindgen(skip_typescript)]
pub fn moead(space: &JsValue, evaluate: &JsValue, options: &JsValue) -> Result<JsValue, JsValue> {
    let (options, settings) = read_run::<MoeadOptions>(options)?;
    let objectives = check_vectors("weights", &settings.weights, 2).map_err(raise)?;
    let config = settings.config().map_err(raise)?;

    let operators = OperatorOptions {
        crossover: settings.crossover,
        mutation: settings.mutation,
        repair: settings.repair,
    };
    let Setup {
        evaluate,
        variation,
        mut run,
    } = Setup::read(space, evaluate, options, operators)?;
    let outcome = Moead::new(config, settings.weights, variation).run(
        &mut problem(objectives, &evaluate),
        &mut run.budget,
        &mut run.observer,
        &mut run.rng,
    );

    finish(&run, outcome)
}

/// The options of [`map_elites`].
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ElitesOptions {
    /// The cells of the archive.
    grid: GridInput,
    /// See [`ElitesConfig::initial`].
    initial: Option<usize>,
    /// See [`ElitesConfig::crossover_rate`].
    crossover_rate: Option<f64>,
    /// See [`ElitesConfig::mutation_rate`].
    mutation_rate: Option<f64>,
    /// See [`ElitesConfig::batch`].
    batch: Option<usize>,
    /// How parents are recombined.
    crossover: Option<CrossoverInput>,
    /// How children are changed.
    mutation: Option<MutationInput>,
    /// How children are made valid.
    repair: Option<RepairInput>,
}

/// The JSON form of a [`Grid`].
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct GridInput {
    /// The smallest descriptor.
    lower: Vec<f64>,
    /// The largest descriptor.
    upper: Vec<f64>,
    /// The number of cells per dimension.
    bins: Vec<usize>,
}

impl GridInput {
    /// Checks the grid.
    fn check(self) -> Result<Grid, String> {
        let n = self.bins.len();
        ensure(
            n > 0 && self.lower.len() == n && self.upper.len() == n,
            "option grid needs as many lower and upper values as bins",
        )?;
        ensure(
            self.lower.iter().zip(&self.upper).all(|(l, u)| l < u),
            "option grid must have each lower value below the upper one",
        )?;
        let cells = self
            .bins
            .iter()
            .try_fold(1_usize, |cells, &bins| cells.checked_mul(bins));
        ensure(
            cells.is_some_and(|cells| cells > 0),
            "option grid has no cells, or too many",
        )?;

        Ok(Grid::new(self.lower, self.upper, self.bins))
    }
}

/// See [`MapElites::run`].
///
/// # Errors
///
/// Throws if an argument is invalid, and what a callback throws.
#[wasm_bindgen(js_name = mapElites, skip_typescript)]
pub fn map_elites(
    space: &JsValue,
    evaluate: &JsValue,
    options: &JsValue,
) -> Result<JsValue, JsValue> {
    let (options, settings) = read_run::<ElitesOptions>(options)?;
    let mut config = ElitesConfig::default();
    set(&mut config.initial, settings.initial);
    set(&mut config.crossover_rate, settings.crossover_rate);
    set(&mut config.mutation_rate, settings.mutation_rate);
    set(&mut config.batch, settings.batch);
    at_least("initial", config.initial, 1).map_err(raise)?;
    at_least("batch", config.batch, 1).map_err(raise)?;
    check_rates(config.crossover_rate, config.mutation_rate).map_err(raise)?;
    let grid = settings.grid.check().map_err(raise)?;

    let operators = OperatorOptions {
        crossover: settings.crossover,
        mutation: settings.mutation,
        repair: settings.repair,
    };
    let Setup {
        evaluate,
        variation,
        mut run,
    } = Setup::read(space, evaluate, options, operators)?;
    let mut problem = |genome: &Genome, descriptor: &mut [f64]| {
        let result = evaluate.call(&[&genome.to_js()], |value| {
            behaviour(&value, descriptor.len())
        });
        let Some((cost, behaviour)) = result else {
            return f64::INFINITY;
        };
        descriptor.copy_from_slice(&behaviour);

        cost
    };
    let outcome = MapElites::new(config, variation).run(
        &mut problem,
        grid,
        &mut run.budget,
        &mut run.observer,
        &mut run.rng,
    );

    write(&QdOutput::from(&run.failure.finish(outcome)?))
}

/// Reads a cost and a descriptor of `expected` values.
fn behaviour(value: &JsValue, expected: usize) -> Result<(f64, Vec<f64>), String> {
    let cost = number(field(value, "cost")?)?;
    let descriptor = numbers("descriptor", &field(value, "descriptor")?)?;
    ensure(
        descriptor.len() == expected,
        &format!(
            "expected a descriptor of {expected} values, got {}",
            descriptor.len()
        ),
    )?;

    Ok((cost, descriptor))
}
