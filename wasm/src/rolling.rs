//! Rolling horizon evolution: [`RollingHorizon`] plans with a forward model written in
//! JavaScript, [`rollout`] only runs the model.

use evolutionary_planning::operators::real::Bounds;
use evolutionary_planning::operators::{Initializer, Mutation};
use evolutionary_planning::rhea::{
    Config, Decision, ForwardModel, PointMutation, RollingHorizon as Inner, Step,
    rollout as run_model,
};
use evolutionary_planning::{SplitMix64, below};
use js_sys::{Array, Reflect};
use rand_core::Rng;
use serde::{Deserialize, Serialize};
use wasm_bindgen::JsCast;
use wasm_bindgen::prelude::*;

use crate::bridge::{array, ensure, error, raise, read, write};
use crate::callback::{Callback, Failure, number};
use crate::custom::JsRandom;
use crate::options::{BoundsInput, at_least, probability, raw, read_seeded, set};

/// Where random actions come from.
#[derive(Debug, Clone)]
enum Actions {
    /// The numbers below a count.
    Discrete(usize),
    /// Vectors in a box.
    Real(Bounds),
    /// The caller's function, called with a random generator.
    Custom(Callback, JsRandom),
}

/// The JSON form of [`Actions`], except for the caller's function.
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "camelCase", deny_unknown_fields)]
enum ActionsInput {
    /// See [`Actions::Discrete`].
    Discrete {
        /// The number of actions.
        count: usize,
    },
    /// See [`Actions::Real`].
    Real {
        /// The lower bounds.
        lower: Vec<f64>,
        /// The upper bounds.
        upper: Vec<f64>,
    },
}

impl Actions {
    /// Reads the argument `value`. Errors of a function go to `failure`.
    fn read(value: &JsValue, failure: &Failure) -> Result<Self, JsValue> {
        if value.is_function() {
            let create = Callback::new("actions", value, failure)?;

            return Ok(Self::Custom(create, JsRandom::default()));
        }

        match read("actions", value)? {
            ActionsInput::Discrete { count } => {
                at_least("actions.count", count, 1).map_err(raise)?;

                Ok(Self::Discrete(count))
            }
            ActionsInput::Real { lower, upper } => BoundsInput::new(lower, upper)
                .check()
                .map(Self::Real)
                .map_err(raise),
        }
    }
}

impl Initializer<JsValue> for Actions {
    fn initialize<R: Rng + ?Sized>(&mut self, rng: &mut R) -> JsValue {
        match self {
            #[expect(clippy::cast_precision_loss, reason = "action counts are small")]
            Self::Discrete(count) => JsValue::from_f64(below(rng, *count) as f64),
            Self::Real(bounds) => array(&bounds.initialize(rng)).into(),
            // After a failure nobody looks at the action.
            Self::Custom(create, random) => {
                create.call(&[random.function(rng)], Ok).unwrap_or_default()
            }
        }
    }
}

/// How action sequences change.
#[derive(Debug, Clone)]
enum SequenceMutation {
    /// New random actions at a few steps.
    Point(PointMutation<Actions>),
    /// The caller's function, called with a sequence and a random generator.
    Custom(Callback, JsRandom),
}

impl Mutation<Vec<JsValue>> for SequenceMutation {
    fn mutate<R: Rng + ?Sized>(&mut self, genome: &mut Vec<JsValue>, rng: &mut R) {
        match self {
            Self::Point(mutation) => mutation.mutate(genome, rng),
            Self::Custom(mutate, random) => {
                let sequence: Array = genome.iter().collect();
                let expected = genome.len();
                let changed = mutate.call(&[&sequence, random.function(rng)], |value| {
                    read_sequence(value, expected)
                });
                if let Some(changed) = changed {
                    *genome = changed;
                }
            }
        }
    }
}

/// Reads a sequence of `expected` actions.
fn read_sequence(value: JsValue, expected: usize) -> Result<Vec<JsValue>, String> {
    let sequence: Array = value
        .dyn_into()
        .map_err(|_| String::from("expected an array of actions"))?;
    let actions: Vec<JsValue> = sequence.iter().collect();
    ensure(
        actions.len() == expected,
        &format!("expected {expected} actions, got {}", actions.len()),
    )?;

    Ok(actions)
}

/// A forward model written in JavaScript: `model(state, action, random)` returns
/// `{ state, cost, done }`.
#[derive(Debug)]
struct JsModel {
    /// The function.
    step: Callback,
    /// The random numbers for stochastic models.
    random: JsRandom,
}

impl JsModel {
    /// Wraps the argument `value`.
    fn new(value: &JsValue, failure: &Failure) -> Result<Self, JsValue> {
        Ok(Self {
            step: Callback::new("model", value, failure)?,
            random: JsRandom::default(),
        })
    }
}

impl ForwardModel for JsModel {
    type State = JsValue;
    type Action = JsValue;

    fn step<R: Rng + ?Sized>(
        &mut self,
        state: &JsValue,
        action: &JsValue,
        rng: &mut R,
    ) -> Step<JsValue> {
        let arguments = [state, action, self.random.function(rng)];

        // A failure ends the rollout.
        self.step.call(&arguments, read_step).unwrap_or(Step {
            state: JsValue::UNDEFINED,
            cost: f64::INFINITY,
            done: true,
        })
    }
}

/// Reads what the model returned.
#[expect(
    clippy::needless_pass_by_value,
    reason = "a converter of Callback::call"
)]
fn read_step(value: JsValue) -> Result<Step<JsValue>, String> {
    ensure(value.is_object(), "expected { state, cost, done }")?;
    let field = |name: &str| Reflect::get(&value, &name.into()).unwrap_or_default();
    let cost = number(field("cost")).map_err(|message| format!("cost: {message}"))?;

    Ok(Step {
        state: field("state"),
        cost,
        done: field("done").is_truthy(),
    })
}

/// The options of [`RollingHorizon`].
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct RollingOptions {
    /// See [`Config::horizon`].
    horizon: Option<usize>,
    /// See [`Config::population_size`].
    population_size: Option<usize>,
    /// See [`Config::evaluations`].
    evaluations: Option<u64>,
    /// See [`Config::discount`].
    discount: Option<f64>,
    /// See [`Config::rollouts`].
    rollouts: Option<usize>,
    /// See [`Config::shift_buffer`].
    shift_buffer: Option<bool>,
    /// See [`Config::reevaluate`].
    reevaluate: Option<bool>,
    /// See [`Config::mutation_rate`].
    mutation_rate: Option<f64>,
    /// The mutation of a sequence, read apart because it is a function.
    #[serde(rename = "mutate")]
    _mutate: Option<serde::de::IgnoredAny>,
}

impl RollingOptions {
    /// Checks the parameters.
    fn config(&self) -> Result<Config, String> {
        let mut config = Config {
            mutation_rate: self.mutation_rate,
            ..Config::default()
        };
        set(&mut config.horizon, self.horizon);
        set(&mut config.population_size, self.population_size);
        set(&mut config.evaluations, self.evaluations);
        set(&mut config.discount, self.discount);
        set(&mut config.rollouts, self.rollouts);
        set(&mut config.shift_buffer, self.shift_buffer);
        set(&mut config.reevaluate, self.reevaluate);
        at_least("horizon", config.horizon, 1)?;
        at_least("populationSize", config.population_size, 1)?;
        at_least("rollouts", config.rollouts, 1)?;
        check_discount(config.discount)?;
        probability("mutationRate", config.mutation_rate.unwrap_or(1.0))?;

        Ok(config)
    }
}

/// Checks a discount.
fn check_discount(discount: f64) -> Result<(), String> {
    ensure(
        discount > 0.0 && discount <= 1.0,
        "option discount must be above 0 and at most 1",
    )
}

/// The result of a decision. The actions are the caller's own values, so it is built by hand.
fn decision_output(decision: &Decision<JsValue>) -> Result<JsValue, JsValue> {
    /// The fields that are plain data.
    #[derive(Debug, Clone, Copy, Serialize)]
    struct Counters {
        /// See [`Decision::cost`].
        cost: f64,
        /// See [`Decision::evaluations`].
        evaluations: u64,
    }

    let output = write(&Counters {
        cost: decision.cost,
        evaluations: decision.evaluations,
    })?;
    Reflect::set(&output, &"action".into(), &decision.action)?;
    Reflect::set(
        &output,
        &"plan".into(),
        &decision.plan.iter().collect::<Array>(),
    )?;

    Ok(output)
}

/// A planner that evolves action sequences before every move.
#[derive(Debug)]
#[wasm_bindgen(skip_typescript)]
pub struct RollingHorizon {
    /// The state.
    inner: Inner<JsValue, Actions, SequenceMutation>,
    /// The source of all randomness.
    rng: SplitMix64,
    /// Where the errors of the operators go.
    failure: Failure,
}

#[wasm_bindgen]
impl RollingHorizon {
    /// See [`Inner::with_mutation`].
    ///
    /// # Errors
    ///
    /// Throws if an argument is invalid.
    #[wasm_bindgen(constructor)]
    pub fn new(actions: &JsValue, options: &JsValue) -> Result<Self, JsValue> {
        let mutate = raw(options, "mutate")?;
        let (seed, settings) = read_seeded::<RollingOptions>(options)?;
        let config = settings.config().map_err(raise)?;
        let failure = Failure::default();
        let actions = Actions::read(actions, &failure)?;
        let mutation = if mutate.is_undefined() {
            SequenceMutation::Point(PointMutation {
                actions: actions.clone(),
                rate: config.mutation_rate,
            })
        } else {
            if config.mutation_rate.is_some() {
                return Err(error(
                    "option mutationRate does not work with option mutate",
                ));
            }

            SequenceMutation::Custom(
                Callback::new("option mutate", &mutate, &failure)?,
                JsRandom::default(),
            )
        };

        Ok(Self {
            inner: Inner::with_mutation(config, actions, mutation),
            rng: SplitMix64::new(seed),
            failure,
        })
    }

    /// See [`Inner::plan`].
    ///
    /// # Errors
    ///
    /// Throws what a callback throws, and then forgets nothing.
    pub fn plan(&mut self, model: &JsValue, state: &JsValue) -> Result<JsValue, JsValue> {
        let mut model = JsModel::new(model, &self.failure)?;
        let mut next = self.inner.clone();
        let decision = next.plan(&mut model, state, &mut self.rng);
        let decision = self.failure.finish(decision)?;
        self.inner = next;

        decision_output(&decision)
    }

    /// See [`Inner::reset`].
    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

/// The options of [`rollout`].
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
struct RolloutOptions {
    /// See [`Config::discount`].
    discount: Option<f64>,
}

/// See [`run_model`].
///
/// # Errors
///
/// Throws if an argument is invalid, and what the model throws.
#[wasm_bindgen(skip_typescript)]
pub fn rollout(
    model: &JsValue,
    state: &JsValue,
    sequence: &JsValue,
    options: &JsValue,
) -> Result<f64, JsValue> {
    let (seed, RolloutOptions { discount }) = read_seeded(options)?;
    let discount = discount.unwrap_or(1.0);
    check_discount(discount).map_err(raise)?;
    let failure = Failure::default();
    let mut model = JsModel::new(model, &failure)?;
    let sequence: &Array = sequence
        .dyn_ref()
        .ok_or_else(|| error("sequence must be an array of actions"))?;
    let actions: Vec<JsValue> = sequence.iter().collect();

    let cost = run_model(
        &mut model,
        state,
        &actions,
        discount,
        &mut SplitMix64::new(seed),
    );

    failure.finish(cost)
}
