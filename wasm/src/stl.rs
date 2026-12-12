//! Signal temporal logic: how well a trace satisfies a formula, and formulas from examples.

use evolutionary_planning::SplitMix64;
use evolutionary_planning::stl::{FitConfig, Formula, fit, score, shield};
use js_sys::Array;
use serde::{Deserialize, Serialize};
use wasm_bindgen::JsCast;
use wasm_bindgen::prelude::*;

use crate::bridge::{array, ensure, error, numbers, raise, read, write};
use crate::callback::{Callback, Failure};
use crate::options::{positive, read_seeded, set};

/// The JSON form of a [`Formula`].
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "camelCase", deny_unknown_fields)]
enum FormulaJson {
    /// See [`Formula::True`].
    True {},
    /// See [`Formula::AtLeast`].
    AtLeast {
        /// The index of the signal.
        signal: usize,
        /// The threshold.
        threshold: f64,
    },
    /// See [`Formula::AtMost`].
    AtMost {
        /// The index of the signal.
        signal: usize,
        /// The threshold.
        threshold: f64,
    },
    /// See [`Formula::Not`].
    Not {
        /// What must not hold.
        formula: Box<FormulaJson>,
    },
    /// See [`Formula::And`].
    And {
        /// The parts.
        formulas: Vec<FormulaJson>,
    },
    /// See [`Formula::Or`].
    Or {
        /// The parts.
        formulas: Vec<FormulaJson>,
    },
    /// See [`Formula::Always`].
    Always {
        /// The start of the window.
        from: usize,
        /// The end of the window.
        to: usize,
        /// What must hold throughout.
        formula: Box<FormulaJson>,
    },
    /// See [`Formula::Eventually`].
    Eventually {
        /// The start of the window.
        from: usize,
        /// The end of the window.
        to: usize,
        /// What must hold once.
        formula: Box<FormulaJson>,
    },
    /// See [`Formula::Until`].
    Until {
        /// The start of the window.
        from: usize,
        /// The end of the window.
        to: usize,
        /// What must hold until then.
        left: Box<FormulaJson>,
        /// What must hold once.
        right: Box<FormulaJson>,
    },
}

impl TryFrom<FormulaJson> for Formula {
    type Error = String;

    fn try_from(json: FormulaJson) -> Result<Self, String> {
        let nested = |formula: Box<FormulaJson>| Self::try_from(*formula);
        let all = |formulas: Vec<FormulaJson>| {
            formulas
                .into_iter()
                .map(Self::try_from)
                .collect::<Result<Vec<_>, String>>()
        };

        Ok(match json {
            FormulaJson::True {} => Self::True,
            FormulaJson::AtLeast { signal, threshold } => Self::ge(signal, threshold),
            FormulaJson::AtMost { signal, threshold } => Self::le(signal, threshold),
            FormulaJson::Not { formula } => Self::not(nested(formula)?),
            FormulaJson::And { formulas } => Self::and(all(formulas)?),
            FormulaJson::Or { formulas } => Self::or(all(formulas)?),
            FormulaJson::Always { from, to, formula } => {
                check_window(from, to)?;

                Self::always(from, to, nested(formula)?)
            }
            FormulaJson::Eventually { from, to, formula } => {
                check_window(from, to)?;

                Self::eventually(from, to, nested(formula)?)
            }
            FormulaJson::Until {
                from,
                to,
                left,
                right,
            } => {
                check_window(from, to)?;

                Self::until(from, to, nested(left)?, nested(right)?)
            }
        })
    }
}

/// Checks that a window does not end before it starts.
fn check_window(from: usize, to: usize) -> Result<(), String> {
    ensure(
        from <= to,
        &format!("the window from {from} to {to} ends before it starts"),
    )
}

impl From<Formula> for FormulaJson {
    fn from(formula: Formula) -> Self {
        let nested = |formula: Box<Formula>| Box::new(Self::from(*formula));

        match formula {
            Formula::True => Self::True {},
            Formula::AtLeast { signal, threshold } => Self::AtLeast { signal, threshold },
            Formula::AtMost { signal, threshold } => Self::AtMost { signal, threshold },
            Formula::Not(formula) => Self::Not {
                formula: nested(formula),
            },
            Formula::And(formulas) => Self::And {
                formulas: formulas.into_iter().map(Self::from).collect(),
            },
            Formula::Or(formulas) => Self::Or {
                formulas: formulas.into_iter().map(Self::from).collect(),
            },
            Formula::Always { from, to, formula } => Self::Always {
                from,
                to,
                formula: nested(formula),
            },
            Formula::Eventually { from, to, formula } => Self::Eventually {
                from,
                to,
                formula: nested(formula),
            },
            Formula::Until {
                from,
                to,
                left,
                right,
            } => Self::Until {
                from,
                to,
                left: nested(left),
                right: nested(right),
            },
        }
    }
}

/// Reads the argument `formula`.
fn read_formula(value: &JsValue) -> Result<Formula, JsValue> {
    let json: FormulaJson = read("formula", value)?;

    Formula::try_from(json).map_err(raise)
}

/// The values of all signals at every step.
type Trace = Vec<Vec<f64>>;

/// Reads a trace: one array of signal values per step.
fn read_trace(name: &str, value: &JsValue) -> Result<Trace, String> {
    let steps: &Array = value
        .dyn_ref()
        .ok_or_else(|| format!("{name} must be an array with one array of signals per step"))?;

    steps.iter().map(|step| numbers(name, &step)).collect()
}

/// Reads an array of traces.
fn read_traces(name: &str, value: &JsValue) -> Result<Vec<Trace>, JsValue> {
    let traces: &Array = value
        .dyn_ref()
        .ok_or_else(|| error(&format!("{name} must be an array of traces")))?;

    traces
        .iter()
        .map(|trace| read_trace(name, &trace).map_err(raise))
        .collect()
}

/// See [`Formula::robustness`].
///
/// # Errors
///
/// Throws if an argument is invalid.
#[wasm_bindgen(js_name = stlRobustness, skip_typescript)]
pub fn stl_robustness(formula: &JsValue, trace: &JsValue) -> Result<f64, JsValue> {
    let trace = read_trace("trace", trace).map_err(raise)?;

    Ok(read_formula(formula)?.robustness(&trace))
}

/// See [`Formula::violation`].
///
/// # Errors
///
/// Throws if an argument is invalid.
#[wasm_bindgen(js_name = stlViolation, skip_typescript)]
pub fn stl_violation(formula: &JsValue, trace: &JsValue) -> Result<f64, JsValue> {
    let trace = read_trace("trace", trace).map_err(raise)?;

    Ok(read_formula(formula)?.violation(&trace))
}

/// See [`Formula::signal`], for every step of the trace.
///
/// # Errors
///
/// Throws if an argument is invalid.
#[wasm_bindgen(js_name = stlSignal, skip_typescript)]
pub fn stl_signal(formula: &JsValue, trace: &JsValue) -> Result<Array, JsValue> {
    let trace = read_trace("trace", trace).map_err(raise)?;

    Ok(array(&read_formula(formula)?.signal(&trace, trace.len())))
}

/// See [`Formula::complexity`].
///
/// # Errors
///
/// Throws if the formula is invalid.
#[wasm_bindgen(js_name = stlComplexity, skip_typescript)]
pub fn stl_complexity(formula: &JsValue) -> Result<usize, JsValue> {
    Ok(read_formula(formula)?.complexity())
}

/// See [`Formula::thresholds`].
///
/// # Errors
///
/// Throws if the formula is invalid.
#[wasm_bindgen(js_name = stlThresholds, skip_typescript)]
pub fn stl_thresholds(formula: &JsValue) -> Result<Array, JsValue> {
    Ok(array(&read_formula(formula)?.thresholds()))
}

/// See [`Formula::with_thresholds`].
///
/// # Errors
///
/// Throws if an argument is invalid.
#[wasm_bindgen(js_name = stlWithThresholds, skip_typescript)]
pub fn stl_with_thresholds(formula: &JsValue, thresholds: &JsValue) -> Result<JsValue, JsValue> {
    let thresholds = numbers("thresholds", thresholds).map_err(raise)?;

    write(&FormulaJson::from(
        read_formula(formula)?.with_thresholds(&thresholds),
    ))
}

/// The options of [`stl_fit`] and [`stl_score`].
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct FitOptions {
    /// See [`FitConfig::negative_weight`].
    negative_weight: Option<f64>,
    /// See [`FitConfig::complexity_weight`].
    complexity_weight: Option<f64>,
    /// See [`FitConfig::sigma`].
    sigma: Option<f64>,
    /// See [`FitConfig::evaluations`].
    evaluations: Option<u64>,
}

impl FitOptions {
    /// Checks the parameters.
    fn config(self) -> Result<FitConfig, String> {
        let mut config = FitConfig::default();
        set(&mut config.negative_weight, self.negative_weight);
        set(&mut config.complexity_weight, self.complexity_weight);
        set(&mut config.sigma, self.sigma);
        set(&mut config.evaluations, self.evaluations);
        positive("sigma", config.sigma)?;

        Ok(config)
    }
}

/// See [`score`].
///
/// # Errors
///
/// Throws if an argument is invalid.
#[wasm_bindgen(js_name = stlScore, skip_typescript)]
pub fn stl_score(
    formula: &JsValue,
    positives: &JsValue,
    negatives: &JsValue,
    options: &JsValue,
) -> Result<f64, JsValue> {
    let (_, options) = read_seeded::<FitOptions>(options)?;

    Ok(score(
        &read_formula(formula)?,
        &read_traces("positives", positives)?,
        &read_traces("negatives", negatives)?,
        &options.config().map_err(raise)?,
    ))
}

/// The JSON form of a fitted formula.
#[derive(Debug, Clone, Serialize)]
struct FittedOutput {
    /// The formula with the new thresholds.
    formula: FormulaJson,
    /// Its score.
    score: f64,
}

/// See [`fit`].
///
/// # Errors
///
/// Throws if an argument is invalid.
#[wasm_bindgen(js_name = stlFit, skip_typescript)]
pub fn stl_fit(
    template: &JsValue,
    positives: &JsValue,
    negatives: &JsValue,
    options: &JsValue,
) -> Result<JsValue, JsValue> {
    let (seed, options) = read_seeded::<FitOptions>(options)?;
    let fitted = fit(
        &read_formula(template)?,
        &read_traces("positives", positives)?,
        &read_traces("negatives", negatives)?,
        &options.config().map_err(raise)?,
        &mut SplitMix64::new(seed),
    );

    write(&FittedOutput {
        formula: fitted.formula.into(),
        score: fitted.score,
    })
}

/// The choice of [`stl_shield`].
#[derive(Debug, Clone, Copy, Serialize)]
struct ShieldOutput {
    /// The index of the candidate.
    index: usize,
    /// The robustness of its trace.
    robustness: f64,
}

/// See [`shield`].
///
/// # Errors
///
/// Throws if an argument is invalid, and what `rollout` throws.
#[wasm_bindgen(js_name = stlShield, skip_typescript)]
pub fn stl_shield(
    formula: &JsValue,
    candidates: &JsValue,
    rollout: &JsValue,
) -> Result<JsValue, JsValue> {
    let formula = read_formula(formula)?;
    let failure = Failure::default();
    let rollout = Callback::new("rollout", rollout, &failure)?;
    let candidates: &Array = candidates
        .dyn_ref()
        .ok_or_else(|| error("candidates must be an array"))?;
    let candidates: Vec<JsValue> = candidates.iter().collect();

    let trace = |candidate: &JsValue| {
        let trace = rollout.call(&[candidate], |value| read_trace("the trace", &value));

        trace.unwrap_or_default()
    };
    let best = failure.finish(shield(&candidates, trace, &formula))?;

    best.map_or(Ok(JsValue::UNDEFINED), |(index, robustness)| {
        write(&ShieldOutput { index, robustness })
    })
}
