//! Reading options: one flat JavaScript object with the limits of a run and the algorithm's
//! own settings. Unknown names are errors, so that a typo does not go unnoticed.
//!
//! Every field is optional unless the algorithm cannot run without it; a missing one keeps
//! the default of the crate.

use evolutionary_planning::Limits;
use evolutionary_planning::operators::real::Bounds;
use js_sys::Reflect;
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::{Map, Value};
use wasm_bindgen::JsValue;

use crate::bridge::{ensure, error, raise, read};
use crate::callback::{Callback, Failure};

/// The limits and other settings that every run has.
#[derive(Debug)]
pub struct RunOptions {
    /// The limits that only depend on the counters.
    pub limits: Limits,
    /// The longest time in milliseconds.
    pub timeout_ms: Option<f64>,
    /// The seed of every random choice.
    pub seed: u64,
    /// Called with every event.
    pub on_event: Option<Callback>,
    /// The first error of a callback of this run.
    pub failure: Failure,
}

/// Reads the options of an algorithm; `undefined` means no options.
///
/// # Errors
///
/// Returns an `Error` for an unknown option or a value that does not fit.
pub fn read_run<T: DeserializeOwned>(value: &JsValue) -> Result<(RunOptions, T), JsValue> {
    let failure = Failure::default();
    let mut options = read_map(value)?;
    let on_event = match options.remove("onEvent") {
        Some(_) => {
            let function = Reflect::get(value, &"onEvent".into())?;
            Some(Callback::new("option onEvent", &function, &failure)?)
        }
        None => None,
    };
    let run = RunOptions {
        limits: Limits {
            max_evaluations: match take(&mut options, "maxEvaluations")? {
                Some(Count::Limit(max)) => Some(max),
                Some(Count::Unlimited(_)) => None,
                None => Limits::DEFAULT.max_evaluations,
            },
            max_generations: match take(&mut options, "maxGenerations")? {
                Some(Count::Limit(max)) => Some(max),
                Some(Count::Unlimited(_)) | None => None,
            },
            target_cost: take(&mut options, "targetCost")?,
        },
        timeout_ms: take::<Extended>(&mut options, "timeoutMs")?.map(f64::from),
        seed: take(&mut options, "seed")?.unwrap_or_default(),
        on_event,
        failure,
    };
    if run.timeout_ms.is_some_and(|ms| ms < 0.0) {
        return Err(error("option timeoutMs must not be negative"));
    }

    Ok((run, settings(&options)?))
}

/// Reads the options of something that only needs a seed, such as a controller.
///
/// # Errors
///
/// Returns an `Error` for an unknown option or a value that does not fit.
pub fn read_seeded<T: DeserializeOwned>(value: &JsValue) -> Result<(u64, T), JsValue> {
    let mut options = read_map(value)?;
    let seed = take(&mut options, "seed")?.unwrap_or_default();

    Ok((seed, settings(&options)?))
}

/// Reads a seed that is not part of the options.
///
/// # Errors
///
/// Returns an `Error` unless `value` is a whole number that is not negative.
pub fn read_seed(value: &JsValue) -> Result<u64, JsValue> {
    if value.is_undefined() {
        return Err(error("seed is missing"));
    }

    read("seed", value)
}

/// The option `name` as it is, for what has no JSON form; `undefined` without options.
///
/// # Errors
///
/// Never fails for a plain object.
pub fn raw(options: &JsValue, name: &str) -> Result<JsValue, JsValue> {
    if options.is_object() {
        Reflect::get(options, &name.into())
    } else {
        Ok(JsValue::UNDEFINED)
    }
}

/// Reads options without a seed; `undefined` means no options.
///
/// # Errors
///
/// Returns an `Error` for an unknown option or a value that does not fit.
pub fn read_plain<T: DeserializeOwned>(value: &JsValue) -> Result<T, JsValue> {
    settings(&read_map(value)?)
}

/// Reads an object, or no object at all.
fn read_map(value: &JsValue) -> Result<Map<String, Value>, JsValue> {
    if value.is_undefined() {
        return Ok(Map::new());
    }

    read("options", value)
}

/// Reads what is left of the options as the settings of one algorithm.
fn settings<T: DeserializeOwned>(options: &Map<String, Value>) -> Result<T, JsValue> {
    serde_json::from_value(Value::Object(options.clone())).map_err(|e| {
        let message = e.to_string();
        let name = culprit::<T>(options, &message).unwrap_or_default();

        error(&format!("invalid options{name}: {message}"))
    })
}

/// The option that `message` is about, since `serde_json` does not tell: the one without which
/// reading the options does not end in the same message. `None` if there is none, as for an
/// option that is missing.
fn culprit<T: DeserializeOwned>(options: &Map<String, Value>, message: &str) -> Option<String> {
    let fails_without = |name: &String| {
        let mut others = options.clone();
        others.remove(name);

        serde_json::from_value::<T>(Value::Object(others)).is_err_and(|e| e.to_string() == message)
    };

    options
        .keys()
        .find(|name| !fails_without(name))
        .map(|name| format!(", {name}"))
}

/// Takes the option `name`, if it is there.
fn take<T: DeserializeOwned>(
    options: &mut Map<String, Value>,
    name: &str,
) -> Result<Option<T>, JsValue> {
    options
        .remove(name)
        .map(|value| serde_json::from_value(value).map_err(|e| format!("option {name}: {e}")))
        .transpose()
        .map_err(raise)
}

/// The positive infinity, which [`read`] passes on as a string because JSON has none.
#[derive(Debug, Clone, Copy, Deserialize)]
pub enum Infinity {
    /// Its name in JavaScript.
    Infinity,
}

/// A number that may be `Infinity`.
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(untagged, expecting = "expected a number or Infinity")]
pub enum Extended {
    /// An ordinary number.
    Finite(f64),
    /// No limit.
    Infinite(Infinity),
}

impl From<Extended> for f64 {
    fn from(value: Extended) -> Self {
        match value {
            Extended::Finite(value) => value,
            Extended::Infinite(_) => Self::INFINITY,
        }
    }
}

/// A counter limit that may be `Infinity`.
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(untagged, expecting = "expected a whole number or Infinity")]
enum Count {
    /// The largest value.
    Limit(u64),
    /// No limit.
    Unlimited(Infinity),
}

/// A box, one lower and one upper bound per value.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BoundsInput {
    /// The lower bounds.
    lower: Vec<f64>,
    /// The upper bounds.
    upper: Vec<f64>,
}

impl BoundsInput {
    /// The box between `lower` and `upper`.
    #[must_use]
    pub fn new(lower: Vec<f64>, upper: Vec<f64>) -> Self {
        Self { lower, upper }
    }

    /// Checks the box.
    ///
    /// # Errors
    ///
    /// Returns a message if there are no values, the lengths differ or a lower bound is above
    /// the upper one.
    pub fn check(self) -> Result<Bounds, String> {
        ensure(!self.lower.is_empty(), "bounds need at least one dimension")?;
        ensure(
            self.lower.len() == self.upper.len(),
            "bounds need as many lower as upper values",
        )?;
        ensure(
            self.lower.iter().zip(&self.upper).all(|(l, u)| l <= u),
            "a lower bound is above its upper bound",
        )?;

        Ok(Bounds::new(self.lower, self.upper))
    }

    /// Checks the box and that it has `dimension` values.
    ///
    /// # Errors
    ///
    /// See [`BoundsInput::check`].
    pub fn check_dimension(self, dimension: usize) -> Result<Bounds, String> {
        let bounds = self.check()?;
        let found = bounds.dimension();
        ensure(
            found == dimension,
            &format!("expected bounds for {dimension} values, got {found}"),
        )?;

        Ok(bounds)
    }
}

/// Replaces the `setting` by the option if there is one.
pub fn set<T>(setting: &mut T, option: Option<T>) {
    if let Some(value) = option {
        *setting = value;
    }
}

/// Checks that `value` is above zero.
///
/// # Errors
///
/// Returns a message with the `name` of the option otherwise.
pub fn positive(name: &str, value: f64) -> Result<(), String> {
    ensure(value > 0.0, &format!("option {name} must be positive"))
}

/// Checks that `value` is at least `least`.
///
/// # Errors
///
/// Returns a message with the `name` of the option otherwise.
pub fn at_least(name: &str, value: usize, least: usize) -> Result<(), String> {
    ensure(
        value >= least,
        &format!("option {name} must be at least {least}"),
    )
}

/// Checks that `value` is a probability.
///
/// # Errors
///
/// Returns a message with the `name` of the option otherwise.
pub fn probability(name: &str, value: f64) -> Result<(), String> {
    ensure(
        (0.0..=1.0).contains(&value),
        &format!("option {name} must be between 0 and 1"),
    )
}
