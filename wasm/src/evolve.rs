//! The algorithms with one objective that work on any genome: [`genetic_algorithm`],
//! [`diffusion_model`] and [`hill_climb`].

use evolutionary_planning::diffusion::{Acceptance, Config as DiffusionConfig, Diffusion};
use evolutionary_planning::ga::{Config as GaConfig, Ga, Scheme};
use evolutionary_planning::hill_climb::{Config as ClimbConfig, HillClimber};
use evolutionary_planning::operators::selection::{LinearRanking, Tournament};
use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;

use crate::bridge::{ensure, error, raise, write};
use crate::callback::Callback;
use crate::genome::{Genome, Space};
use crate::memetic::{AnyMemetic, MemeticInput};
use crate::operators::crossover::CrossoverInput;
use crate::operators::mutation::MutationInput;
use crate::operators::repair::RepairInput;
use crate::operators::selection::SelectionInput;
use crate::operators::{AnySelection, OperatorOptions, with_selection};
use crate::options::{at_least, probability, raw, read_run, set};
use crate::output::OutcomeOutput;
use crate::run::Run;

/// The options of [`genetic_algorithm`].
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct GaOptions {
    /// See [`GaConfig::population_size`].
    population_size: Option<usize>,
    /// See [`GaConfig::elitism`].
    elitism: Option<usize>,
    /// See [`GaConfig::crossover_rate`].
    crossover_rate: Option<f64>,
    /// See [`GaConfig::mutation_rate`].
    mutation_rate: Option<f64>,
    /// See [`GaConfig::scheme`].
    scheme: Option<SchemeInput>,
    /// How parents are chosen.
    selection: Option<SelectionInput>,
    /// How parents are recombined.
    crossover: Option<CrossoverInput>,
    /// How children are changed.
    mutation: Option<MutationInput>,
    /// How children are made valid.
    repair: Option<RepairInput>,
    /// The local search of a memetic algorithm.
    memetic: Option<MemeticInput>,
    /// The first genomes of the population, read apart.
    #[serde(rename = "seeds")]
    _seeds: Option<serde::de::IgnoredAny>,
}

/// The JSON form of [`Scheme`].
#[derive(Debug, Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum SchemeInput {
    /// See [`Scheme::Generational`].
    Generational,
    /// See [`Scheme::SteadyState`]; every child replaces the worst.
    SteadyState,
    /// See [`Scheme::SteadyState`]; a child only replaces a worse one.
    SteadyStateIfBetter,
}

impl From<SchemeInput> for Scheme {
    fn from(input: SchemeInput) -> Self {
        match input {
            SchemeInput::Generational => Self::Generational,
            SchemeInput::SteadyState => Self::SteadyState {
                only_if_better: false,
            },
            SchemeInput::SteadyStateIfBetter => Self::SteadyState {
                only_if_better: true,
            },
        }
    }
}

impl From<Scheme> for SchemeInput {
    fn from(scheme: Scheme) -> Self {
        match scheme {
            Scheme::Generational => Self::Generational,
            Scheme::SteadyState {
                only_if_better: false,
            } => Self::SteadyState,
            Scheme::SteadyState {
                only_if_better: true,
            } => Self::SteadyStateIfBetter,
        }
    }
}

impl GaOptions {
    /// Checks the parameters.
    fn config(&self) -> Result<GaConfig, String> {
        let mut config = GaConfig::default();
        set(&mut config.population_size, self.population_size);
        set(&mut config.elitism, self.elitism);
        set(&mut config.crossover_rate, self.crossover_rate);
        set(&mut config.mutation_rate, self.mutation_rate);
        set(&mut config.scheme, self.scheme.map(Into::into));
        at_least("populationSize", config.population_size, 2)?;
        check_rates(config.crossover_rate, config.mutation_rate)?;

        Ok(config)
    }
}

/// Checks how often children are recombined and changed.
///
/// # Errors
///
/// Returns a message if one is not a probability.
pub fn check_rates(crossover_rate: f64, mutation_rate: f64) -> Result<(), String> {
    probability("crossoverRate", crossover_rate)?;

    probability("mutationRate", mutation_rate)
}

/// Builds the selection of the options, or `usual`.
fn selection(input: Option<SelectionInput>, usual: AnySelection) -> Result<AnySelection, JsValue> {
    input
        .map_or(Ok(usual), SelectionInput::build)
        .map_err(raise)
}

/// See [`Ga::run_from`] and [`Ga::run_memetic`].
///
/// # Errors
///
/// Throws if an argument is invalid, and what a callback throws.
#[wasm_bindgen(js_name = geneticAlgorithm, skip_typescript)]
pub fn genetic_algorithm(
    space: &JsValue,
    objective: &JsValue,
    options: &JsValue,
) -> Result<JsValue, JsValue> {
    let seeds = raw(options, "seeds")?;
    let (options, settings) = read_run::<GaOptions>(options)?;
    let space = Space::read(space, &options.failure)?;
    let objective = Callback::new("objective", objective, &options.failure)?;
    let seeds = space.read_genomes("option seeds", &seeds)?;
    let config = settings.config().map_err(raise)?;
    let selection = selection(
        settings.selection,
        AnySelection::Tournament(Tournament::default()),
    )?;
    let operators = OperatorOptions {
        crossover: settings.crossover,
        mutation: settings.mutation,
        repair: settings.repair,
    };
    let memetic = settings
        .memetic
        .map(|memetic| memetic.build(&space))
        .transpose()
        .map_err(raise)?;
    if memetic.is_some() && !seeds.is_empty() {
        return Err(error("option seeds does not work with option memetic"));
    }

    let variation = operators.build(space).map_err(raise)?;
    let mut ga = Ga::new(config, with_selection(variation, selection));
    let mut run = Run::from(options);
    let mut cost = |genome: &Genome| objective.cost(&[&genome.to_js()]);
    let (budget, observer, rng) = (&mut run.budget, &mut run.observer, &mut run.rng);
    let outcome = match memetic {
        Some(AnyMemetic::Climb(mut m)) => ga.run_memetic(&mut m, &mut cost, budget, observer, rng),
        Some(AnyMemetic::Rosenbrock(mut m)) => {
            ga.run_memetic(&mut m, &mut cost, budget, observer, rng)
        }
        None => ga.run_from(seeds, &mut cost, budget, observer, rng),
    };

    write(&OutcomeOutput::from(run.failure.finish(outcome)?))
}

/// The options of [`diffusion_model`].
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct DiffusionOptions {
    /// See [`DiffusionConfig::population_size`].
    population_size: Option<usize>,
    /// See [`DiffusionConfig::deme_size`].
    deme_size: Option<usize>,
    /// See [`DiffusionConfig::offspring`].
    offspring: Option<usize>,
    /// See [`DiffusionConfig::crossover_rate`].
    crossover_rate: Option<f64>,
    /// See [`DiffusionConfig::acceptance`].
    acceptance: Option<AcceptanceInput>,
    /// See [`DiffusionConfig::max_without_improvement`].
    max_without_improvement: Option<u64>,
    /// See [`DiffusionConfig::max_without_acceptance`].
    max_without_acceptance: Option<u64>,
    /// How the partner in the deme is chosen.
    selection: Option<SelectionInput>,
    /// How parents are recombined.
    crossover: Option<CrossoverInput>,
    /// How children are changed.
    mutation: Option<MutationInput>,
    /// How children are made valid.
    repair: Option<RepairInput>,
    /// The local search of `HyGLEAM`.
    memetic: Option<MemeticInput>,
}

/// The JSON form of [`Acceptance`].
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "camelCase")]
enum AcceptanceInput {
    /// See [`Acceptance::Always`].
    Always,
    /// See [`Acceptance::LocalLeast`].
    LocalLeast,
    /// See [`Acceptance::BetterParent`].
    BetterParent,
    /// See [`Acceptance::LocalElitist`].
    LocalElitist,
}

impl From<AcceptanceInput> for Acceptance {
    fn from(input: AcceptanceInput) -> Self {
        match input {
            AcceptanceInput::Always => Self::Always,
            AcceptanceInput::LocalLeast => Self::LocalLeast,
            AcceptanceInput::BetterParent => Self::BetterParent,
            AcceptanceInput::LocalElitist => Self::LocalElitist,
        }
    }
}

impl DiffusionOptions {
    /// Checks the parameters.
    fn config(&self) -> Result<DiffusionConfig, String> {
        let mut config = DiffusionConfig {
            max_without_improvement: self.max_without_improvement,
            max_without_acceptance: self.max_without_acceptance,
            ..DiffusionConfig::default()
        };
        set(&mut config.population_size, self.population_size);
        set(&mut config.deme_size, self.deme_size);
        set(&mut config.offspring, self.offspring);
        set(&mut config.crossover_rate, self.crossover_rate);
        set(&mut config.acceptance, self.acceptance.map(Into::into));
        ensure(
            config.deme_size >= 3 && config.deme_size % 2 == 1,
            "option demeSize must be odd and at least 3",
        )?;
        at_least(
            "populationSize",
            config.population_size,
            config.deme_size.saturating_mul(2),
        )?;
        at_least("offspring", config.offspring, 1)?;
        probability("crossoverRate", config.crossover_rate)?;

        Ok(config)
    }
}

/// See [`Diffusion::run`] and [`Diffusion::run_memetic`].
///
/// # Errors
///
/// Throws if an argument is invalid, and what a callback throws.
#[wasm_bindgen(js_name = diffusionModel, skip_typescript)]
pub fn diffusion_model(
    space: &JsValue,
    objective: &JsValue,
    options: &JsValue,
) -> Result<JsValue, JsValue> {
    let (options, settings) = read_run::<DiffusionOptions>(options)?;
    let space = Space::read(space, &options.failure)?;
    let objective = Callback::new("objective", objective, &options.failure)?;
    let config = settings.config().map_err(raise)?;
    let selection = selection(
        settings.selection,
        AnySelection::Ranking(LinearRanking::default()),
    )?;
    let operators = OperatorOptions {
        crossover: settings.crossover,
        mutation: settings.mutation,
        repair: settings.repair,
    };
    let memetic = settings
        .memetic
        .map(|memetic| memetic.build(&space))
        .transpose()
        .map_err(raise)?;

    let variation = operators.build(space).map_err(raise)?;
    let mut diffusion = Diffusion::new(config, with_selection(variation, selection));
    let mut run = Run::from(options);
    let mut cost = |genome: &Genome| objective.cost(&[&genome.to_js()]);
    let (budget, observer, rng) = (&mut run.budget, &mut run.observer, &mut run.rng);
    let outcome = match memetic {
        Some(AnyMemetic::Climb(mut m)) => {
            diffusion.run_memetic(&mut m, &mut cost, budget, observer, rng)
        }
        Some(AnyMemetic::Rosenbrock(mut m)) => {
            diffusion.run_memetic(&mut m, &mut cost, budget, observer, rng)
        }
        None => diffusion.run(&mut cost, budget, observer, rng),
    };

    write(&OutcomeOutput::from(run.failure.finish(outcome)?))
}

/// The options of [`hill_climb`].
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ClimbOptions {
    /// See [`ClimbConfig::accept_equal`].
    accept_equal: Option<bool>,
    /// See [`ClimbConfig::restart_after`].
    restart_after: Option<u64>,
    /// How the genome is changed.
    mutation: Option<MutationInput>,
    /// The genome to start from, read apart.
    #[serde(rename = "start")]
    _start: Option<serde::de::IgnoredAny>,
}

/// See [`HillClimber::run`] and [`HillClimber::run_from`].
///
/// # Errors
///
/// Throws if an argument is invalid, and what a callback throws.
#[wasm_bindgen(js_name = hillClimb, skip_typescript)]
pub fn hill_climb(
    space: &JsValue,
    objective: &JsValue,
    options: &JsValue,
) -> Result<JsValue, JsValue> {
    let start = raw(options, "start")?;
    let (options, settings) = read_run::<ClimbOptions>(options)?;
    let space = Space::read(space, &options.failure)?;
    let objective = Callback::new("objective", objective, &options.failure)?;
    let start = if start.is_undefined() {
        None
    } else {
        space
            .read_genomes("option start", &js_sys::Array::of1(&start))?
            .pop()
    };
    ensure(
        settings.restart_after != Some(0),
        "option restartAfter must be at least 1",
    )
    .map_err(raise)?;
    let config = ClimbConfig {
        accept_equal: settings.accept_equal.unwrap_or(true),
        restart_after: settings.restart_after,
    };
    let operators = OperatorOptions {
        mutation: settings.mutation,
        ..OperatorOptions::default()
    };
    let variation = operators.build(space).map_err(raise)?;

    let mut climber = HillClimber::new(config, variation.init, variation.mutation);
    let mut run = Run::from(options);
    let mut cost = |genome: &Genome| objective.cost(&[&genome.to_js()]);
    let (budget, observer, rng) = (&mut run.budget, &mut run.observer, &mut run.rng);
    let outcome = match start {
        Some(start) => climber.run_from(start, &mut cost, budget, observer, rng),
        None => climber.run(&mut cost, budget, observer, rng),
    };

    write(&OutcomeOutput::from(run.failure.finish(outcome)?))
}
