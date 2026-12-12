//! The algorithms for real vectors besides CMA-ES: [`evolution_strategy`], [`one_plus_one`],
//! [`differential_evolution`] and [`rades`].

use evolutionary_planning::de::rades::{Config as RadesConfig, Rades};
use evolutionary_planning::de::{Config as DeConfig, CrossoverKind, De, Initialization, Strategy};
use evolutionary_planning::es::{
    Config as EsConfig, Es, OnePlusOne, Recombination, StepSizes, Survival,
};
use serde::Deserialize;
use wasm_bindgen::prelude::*;

use crate::bridge::{array, ensure, numbers, raise, read, write};
use crate::callback::Callback;
use crate::cmaes::check_start;
use crate::options::{BoundsInput, at_least, positive, probability, read_run, set};
use crate::output::OutcomeOutput;
use crate::run::Run;

/// Reads the box that an algorithm searches.
///
/// # Errors
///
/// Returns an `Error` if it is not one.
pub fn read_bounds(
    value: &JsValue,
) -> Result<evolutionary_planning::operators::real::Bounds, JsValue> {
    read::<BoundsInput>("bounds", value)?.check().map_err(raise)
}

/// The options of [`evolution_strategy`].
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct EsOptions {
    /// See [`EsConfig::mu`].
    mu: Option<usize>,
    /// See [`EsConfig::rho`].
    rho: Option<usize>,
    /// See [`EsConfig::lambda`].
    lambda: Option<usize>,
    /// See [`EsConfig::survival`].
    survival: Option<SurvivalInput>,
    /// See [`EsConfig::step_sizes`].
    step_sizes: Option<StepSizesInput>,
    /// See [`EsConfig::recombination`].
    recombination: Option<RecombinationInput>,
    /// See [`EsConfig::initial_sigma`].
    initial_sigma: Option<f64>,
    /// See [`EsConfig::min_sigma`].
    min_sigma: Option<f64>,
}

/// The JSON form of [`Survival`].
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "camelCase")]
enum SurvivalInput {
    /// See [`Survival::Comma`].
    Comma,
    /// See [`Survival::Plus`].
    Plus,
}

/// The JSON form of [`StepSizes`].
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "camelCase")]
enum StepSizesInput {
    /// See [`StepSizes::Global`].
    Global,
    /// See [`StepSizes::PerCoordinate`].
    PerCoordinate,
}

/// The JSON form of [`Recombination`].
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "camelCase")]
enum RecombinationInput {
    /// See [`Recombination::Intermediate`].
    Intermediate,
    /// See [`Recombination::Discrete`].
    Discrete,
}

impl EsOptions {
    /// Checks the parameters.
    fn config(self) -> Result<EsConfig, String> {
        let mut config = EsConfig::default();
        set(&mut config.mu, self.mu);
        set(&mut config.rho, self.rho);
        set(&mut config.lambda, self.lambda);
        set(&mut config.initial_sigma, self.initial_sigma);
        set(&mut config.min_sigma, self.min_sigma);
        config.survival = match self.survival {
            Some(SurvivalInput::Plus) => Survival::Plus,
            Some(SurvivalInput::Comma) | None => Survival::Comma,
        };
        config.step_sizes = match self.step_sizes {
            Some(StepSizesInput::Global) => StepSizes::Global,
            Some(StepSizesInput::PerCoordinate) | None => StepSizes::PerCoordinate,
        };
        config.recombination = match self.recombination {
            Some(RecombinationInput::Discrete) => Recombination::Discrete,
            Some(RecombinationInput::Intermediate) | None => Recombination::Intermediate,
        };
        at_least("rho", config.rho, 1)?;
        at_least("mu", config.mu, config.rho)?;
        at_least("lambda", config.lambda, 1)?;
        ensure(
            config.survival == Survival::Plus || config.lambda >= config.mu,
            "comma selection needs lambda to be at least mu",
        )?;
        positive("initialSigma", config.initial_sigma)?;
        positive("minSigma", config.min_sigma)?;

        Ok(config)
    }
}

/// See [`Es::run`].
///
/// # Errors
///
/// Throws if an argument is invalid, and what the objective throws.
#[wasm_bindgen(js_name = evolutionStrategy, skip_typescript)]
pub fn evolution_strategy(
    objective: &JsValue,
    bounds: &JsValue,
    options: &JsValue,
) -> Result<JsValue, JsValue> {
    let (options, settings) = read_run::<EsOptions>(options)?;
    let objective = Callback::new("objective", objective, &options.failure)?;
    let mut es = Es::new(settings.config().map_err(raise)?, read_bounds(bounds)?);

    let mut run = Run::from(options);
    let outcome = es.run(
        &mut |x: &Vec<f64>| objective.cost(&[&array(x)]),
        &mut run.budget,
        &mut run.observer,
        &mut run.rng,
    );

    write(&OutcomeOutput::from(run.failure.finish(outcome)?))
}

/// The options of [`one_plus_one`].
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct OnePlusOneOptions {
    /// See [`OnePlusOne::sigma`].
    sigma: f64,
    /// See [`OnePlusOne::min_sigma`].
    min_sigma: Option<f64>,
}

/// See [`OnePlusOne::run`].
///
/// # Errors
///
/// Throws if an argument is invalid, and what the objective throws.
#[wasm_bindgen(js_name = onePlusOne, skip_typescript)]
pub fn one_plus_one(
    objective: &JsValue,
    start: &JsValue,
    options: &JsValue,
) -> Result<JsValue, JsValue> {
    let (options, settings) = read_run::<OnePlusOneOptions>(options)?;
    let objective = Callback::new("objective", objective, &options.failure)?;
    let start = numbers("start", start).map_err(raise)?;
    check_start(&start, settings.sigma).map_err(raise)?;
    let mut es = OnePlusOne {
        sigma: settings.sigma,
        min_sigma: settings
            .min_sigma
            .unwrap_or_else(|| EsConfig::default().min_sigma),
    };
    positive("minSigma", es.min_sigma).map_err(raise)?;

    let mut run = Run::from(options);
    let outcome = es.run(
        start,
        &mut |x: &Vec<f64>| objective.cost(&[&array(x)]),
        &mut run.budget,
        &mut run.observer,
        &mut run.rng,
    );

    write(&OutcomeOutput::from(run.failure.finish(outcome)?))
}

/// The options of [`differential_evolution`].
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct DeOptions {
    /// See [`DeConfig::population_size`].
    population_size: Option<usize>,
    /// See [`DeConfig::f`].
    f: Option<f64>,
    /// See [`DeConfig::cr`].
    cr: Option<f64>,
    /// See [`DeConfig::strategy`].
    strategy: Option<StrategyInput>,
    /// See [`DeConfig::crossover`].
    crossover: Option<CrossoverKindInput>,
    /// See [`DeConfig::initialization`].
    initialization: Option<InitializationInput>,
    /// The first members of the population.
    #[serde(default)]
    seeds: Vec<Vec<f64>>,
}

/// The JSON form of [`Strategy`].
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "camelCase")]
enum StrategyInput {
    /// See [`Strategy::Rand1`].
    Rand1,
    /// See [`Strategy::Best1`].
    Best1,
    /// See [`Strategy::CurrentToBest1`].
    CurrentToBest1,
    /// See [`Strategy::Rand2`].
    Rand2,
}

impl From<StrategyInput> for Strategy {
    fn from(input: StrategyInput) -> Self {
        match input {
            StrategyInput::Rand1 => Self::Rand1,
            StrategyInput::Best1 => Self::Best1,
            StrategyInput::CurrentToBest1 => Self::CurrentToBest1,
            StrategyInput::Rand2 => Self::Rand2,
        }
    }
}

/// The JSON form of [`CrossoverKind`].
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "camelCase")]
enum CrossoverKindInput {
    /// See [`CrossoverKind::Binomial`].
    Binomial,
    /// See [`CrossoverKind::Exponential`].
    Exponential,
}

/// The JSON form of [`Initialization`].
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "camelCase")]
enum InitializationInput {
    /// See [`Initialization::Uniform`].
    Uniform,
    /// See [`Initialization::LatinHypercube`].
    LatinHypercube,
}

impl DeOptions {
    /// Checks the parameters.
    fn config(&self) -> Result<DeConfig, String> {
        let mut config = DeConfig::default();
        set(&mut config.population_size, self.population_size);
        set(&mut config.f, self.f);
        set(&mut config.cr, self.cr);
        set(&mut config.strategy, self.strategy.map(Into::into));
        config.crossover = match self.crossover {
            Some(CrossoverKindInput::Exponential) => CrossoverKind::Exponential,
            Some(CrossoverKindInput::Binomial) | None => CrossoverKind::Binomial,
        };
        config.initialization = match self.initialization {
            Some(InitializationInput::Uniform) => Initialization::Uniform,
            Some(InitializationInput::LatinHypercube) | None => Initialization::LatinHypercube,
        };
        at_least("populationSize", config.population_size, 6)?;
        probability("cr", config.cr)?;

        Ok(config)
    }
}

/// See [`De::run_from`].
///
/// # Errors
///
/// Throws if an argument is invalid, and what the objective throws.
#[wasm_bindgen(js_name = differentialEvolution, skip_typescript)]
pub fn differential_evolution(
    objective: &JsValue,
    bounds: &JsValue,
    options: &JsValue,
) -> Result<JsValue, JsValue> {
    let (options, settings) = read_run::<DeOptions>(options)?;
    let objective = Callback::new("objective", objective, &options.failure)?;
    let bounds = read_bounds(bounds)?;
    let dimension = bounds.dimension();
    ensure(
        settings.seeds.iter().all(|seed| seed.len() == dimension),
        &format!("option seeds must hold vectors of {dimension} values"),
    )
    .map_err(raise)?;
    let mut de = De::new(settings.config().map_err(raise)?, bounds);

    let mut run = Run::from(options);
    let outcome = de.run_from(
        settings.seeds,
        &mut |x: &Vec<f64>| objective.cost(&[&array(x)]),
        &mut run.budget,
        &mut run.observer,
        &mut run.rng,
    );

    write(&OutcomeOutput::from(run.failure.finish(outcome)?))
}

/// The options of [`rades`].
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct RadesOptions {
    /// See [`RadesConfig::population_size`].
    population_size: Option<usize>,
    /// See [`RadesConfig::f`].
    f: Option<f64>,
    /// See [`RadesConfig::cr`].
    cr: Option<f64>,
    /// See [`RadesConfig::stagnation`].
    stagnation: Option<u64>,
    /// See [`RadesConfig::beta`].
    beta: Option<f64>,
}

impl RadesOptions {
    /// Checks the parameters.
    fn config(self) -> Result<RadesConfig, String> {
        let mut config = RadesConfig::default();
        set(&mut config.population_size, self.population_size);
        set(&mut config.f, self.f);
        set(&mut config.cr, self.cr);
        set(&mut config.stagnation, self.stagnation);
        set(&mut config.beta, self.beta);
        at_least("populationSize", config.population_size, 3)?;
        probability("cr", config.cr)?;
        ensure(config.beta > 1.0, "option beta must be above 1")?;

        Ok(config)
    }
}

/// See [`Rades::run`].
///
/// # Errors
///
/// Throws if an argument is invalid, and what the objective throws.
#[wasm_bindgen(skip_typescript)]
pub fn rades(objective: &JsValue, bounds: &JsValue, options: &JsValue) -> Result<JsValue, JsValue> {
    let (options, settings) = read_run::<RadesOptions>(options)?;
    let objective = Callback::new("objective", objective, &options.failure)?;
    let mut rades = Rades::new(settings.config().map_err(raise)?, read_bounds(bounds)?);

    let mut run = Run::from(options);
    let outcome = rades.run(
        &mut |x: &Vec<f64>| objective.cost(&[&array(x)]),
        &mut run.budget,
        &mut run.observer,
        &mut run.rng,
    );

    write(&OutcomeOutput::from(run.failure.finish(outcome)?))
}
