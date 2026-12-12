//! Planning under uncertainty: [`cvar`], [`ambiguity_margin`] and the class [`RiskAverse`].

use std::cell::Cell;
use std::fmt;
use std::rc::Rc;

use evolutionary_planning::risk::{
    Ambiguity, Config, Penalty, RiskAverse as Inner, cvar as cvar_of,
};
use evolutionary_planning::{Objective, SplitMix64};
use js_sys::Array;
use serde::Deserialize;
use wasm_bindgen::prelude::*;

use crate::bridge::{array, ensure, numbers, raise, read};
use crate::callback::{Callback, Failure};
use crate::custom::JsRandom;
use crate::options::{at_least, read_seed, read_seeded, set};

/// Checks the level of a risk.
fn check_level(level: f64) -> Result<(), String> {
    ensure(
        (0.0..1.0).contains(&level),
        "level must be at least 0 and below 1",
    )
}

/// See [`cvar_of`].
///
/// # Errors
///
/// Throws if there are no losses or `level` is out of range.
#[wasm_bindgen(skip_typescript)]
pub fn cvar(losses: &JsValue, level: f64) -> Result<f64, JsValue> {
    let losses = numbers("losses", losses).map_err(raise)?;
    ensure(!losses.is_empty(), "losses must not be empty")
        .and_then(|()| check_level(level))
        .map_err(raise)?;

    Ok(cvar_of(&losses, level))
}

/// The JSON form of an [`Ambiguity`].
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
struct AmbiguityInput {
    /// See [`Ambiguity::radius`].
    radius: f64,
    /// See [`Ambiguity::lipschitz`].
    lipschitz: f64,
    /// See [`Ambiguity::order`].
    order: f64,
}

impl AmbiguityInput {
    /// Checks the parameters.
    fn check(self) -> Result<Ambiguity, String> {
        ensure(
            self.radius >= 0.0 && self.lipschitz >= 0.0 && self.order >= 1.0,
            "ambiguity needs a radius and a lipschitz constant of at least 0 and an order of at \
             least 1",
        )?;

        Ok(Ambiguity {
            radius: self.radius,
            lipschitz: self.lipschitz,
            order: self.order,
        })
    }
}

/// See [`Ambiguity::margin`].
///
/// # Errors
///
/// Throws if an argument is out of range.
#[wasm_bindgen(js_name = ambiguityMargin, skip_typescript)]
pub fn ambiguity_margin(ambiguity: &JsValue, level: f64) -> Result<f64, JsValue> {
    let ambiguity = read::<AmbiguityInput>("ambiguity", ambiguity)?
        .check()
        .map_err(raise)?;
    check_level(level).map_err(raise)?;

    Ok(ambiguity.margin(level))
}

/// The options of [`RiskAverse`].
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct RiskOptions {
    /// See [`Config::scenarios`].
    scenarios: Option<usize>,
    /// See [`Config::level`].
    level: Option<f64>,
    /// See [`Config::contrast`].
    contrast: Option<f64>,
    /// See [`Config::ambiguity`].
    ambiguity: Option<AmbiguityInput>,
    /// See [`Config::penalty`].
    penalty: Option<PenaltyInput>,
    /// See [`Config::common_scenarios`].
    common_scenarios: Option<bool>,
}

/// The JSON form of a [`Penalty`].
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(tag = "type", rename_all = "camelCase", deny_unknown_fields)]
enum PenaltyInput {
    /// See [`Penalty::Jump`].
    Jump {
        /// The largest acceptable risk.
        limit: f64,
        /// The factor on the whole risk.
        weight: f64,
    },
    /// See [`Penalty::Hinge`].
    Hinge {
        /// The largest acceptable risk.
        limit: f64,
        /// The factor on the excess.
        weight: f64,
    },
}

impl PenaltyInput {
    /// Checks the parameters.
    fn check(self) -> Result<Penalty, String> {
        let (Self::Jump { weight, .. } | Self::Hinge { weight, .. }) = self;
        ensure(weight >= 0.0, "option penalty.weight must not be negative")?;

        Ok(match self {
            Self::Jump { limit, weight } => Penalty::Jump { limit, weight },
            Self::Hinge { limit, weight } => Penalty::Hinge { limit, weight },
        })
    }
}

impl RiskOptions {
    /// Checks the parameters.
    fn config(self) -> Result<Config, String> {
        let mut config = Config {
            ambiguity: self.ambiguity.map(AmbiguityInput::check).transpose()?,
            ..Config::default()
        };
        set(&mut config.scenarios, self.scenarios);
        set(&mut config.level, self.level);
        set(&mut config.contrast, self.contrast);
        set(
            &mut config.penalty,
            self.penalty.map(PenaltyInput::check).transpose()?,
        );
        set(&mut config.common_scenarios, self.common_scenarios);
        at_least("scenarios", config.scenarios, 1)?;
        check_level(config.level)?;
        ensure(
            config.contrast >= 0.0,
            "option contrast must not be negative",
        )?;

        Ok(config)
    }
}

/// The cost of a candidate without disturbances.
type Cost = Box<dyn FnMut(&JsValue) -> f64>;

/// The losses of a candidate in one scenario.
type Losses = Box<dyn FnMut(&JsValue, &mut SplitMix64, &mut Vec<f64>)>;

/// An objective that adds a penalty for the risk of a candidate.
#[wasm_bindgen(skip_typescript)]
pub struct RiskAverse {
    /// The objective.
    inner: Inner<Cost, Losses>,
    /// The number of losses per scenario of the candidate at hand, once the first is known.
    steps: Rc<Cell<Option<usize>>>,
    /// Where the errors of both functions go.
    failure: Failure,
}

impl fmt::Debug for RiskAverse {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RiskAverse").finish_non_exhaustive()
    }
}

/// Wraps `losses(candidate, random)`.
fn losses_of(losses: Callback, steps: Rc<Cell<Option<usize>>>) -> Losses {
    let random = JsRandom::default();

    Box::new(move |candidate, rng, out| {
        let values = losses.call(&[candidate, random.function(rng)], |value| {
            let values = numbers("the losses", &value)?;
            let expected = steps.get().unwrap_or(values.len());
            ensure(
                values.len() == expected,
                &format!(
                    "expected {expected} losses as in the scenario before, got {}",
                    values.len()
                ),
            )?;

            Ok(values)
        });
        // After a failure the risk does not matter, but every scenario needs as many losses.
        let values = values.unwrap_or_else(|| vec![f64::INFINITY; steps.get().unwrap_or_default()]);
        steps.set(Some(values.len()));
        out.extend(values);
    })
}

#[wasm_bindgen]
impl RiskAverse {
    /// See [`Inner::new`].
    ///
    /// # Errors
    ///
    /// Throws if an argument is invalid.
    #[wasm_bindgen(constructor)]
    pub fn new(cost: &JsValue, losses: &JsValue, options: &JsValue) -> Result<Self, JsValue> {
        let (seed, options) = read_seeded::<RiskOptions>(options)?;
        let config = options.config().map_err(raise)?;
        let failure = Failure::default();
        let cost = Callback::new("cost", cost, &failure)?;
        let losses = Callback::new("losses", losses, &failure)?;
        let steps = Rc::new(Cell::new(None));

        let cost: Cost = Box::new(move |candidate| cost.cost(&[candidate]));
        let losses = losses_of(losses, Rc::clone(&steps));

        Ok(Self {
            inner: Inner::new::<JsValue>(config, cost, losses, seed),
            steps,
            failure,
        })
    }

    /// The cost with the penalty, see [`Inner`].
    ///
    /// # Errors
    ///
    /// Throws what a callback throws.
    pub fn evaluate(&mut self, candidate: &JsValue) -> Result<f64, JsValue> {
        self.steps.set(None);
        let cost = self.inner.evaluate(candidate);

        self.failure.finish(cost)
    }

    /// See [`Inner::risks`].
    ///
    /// # Errors
    ///
    /// Throws what a callback throws.
    pub fn risks(&mut self, candidate: &JsValue) -> Result<Array, JsValue> {
        self.steps.set(None);
        let risks = self.inner.risks(candidate);

        Ok(array(&self.failure.finish(risks)?))
    }

    /// See [`Inner::reseed`].
    ///
    /// # Errors
    ///
    /// Throws unless `seed` is a whole number.
    pub fn reseed(&mut self, seed: &JsValue) -> Result<(), JsValue> {
        self.inner.reseed(read_seed(seed)?);

        Ok(())
    }
}
