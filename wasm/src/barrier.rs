//! Barrier conditions: [`barrier_violation`] measures how much a trajectory misses one, and
//! [`repair_plan`] changes a plan until it does not.

use evolutionary_planning::barrier::{Repair, violation};
use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;

use crate::bridge::{array, ensure, numbers, raise, write};
use crate::callback::{Callback, Failure};
use crate::options::{BoundsInput, at_least, positive, read_plain, set};

/// See [`violation()`].
///
/// # Errors
///
/// Throws unless `values` are numbers and `decay` is between 0 and 1.
#[wasm_bindgen(js_name = barrierViolation, skip_typescript)]
pub fn barrier_violation(values: &JsValue, decay: f64) -> Result<f64, JsValue> {
    let values = numbers("values", values).map_err(raise)?;
    ensure(
        (0.0..=1.0).contains(&decay),
        "decay must be between 0 and 1",
    )
    .map_err(raise)?;

    Ok(violation(&values, decay))
}

/// The JSON form of a [`Repair`].
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RepairOptions {
    /// See [`Repair::iterations`].
    iterations: Option<usize>,
    /// See [`Repair::step`].
    step: Option<f64>,
    /// See [`Repair::values`].
    values: Option<usize>,
    /// See [`Repair::difference`].
    difference: Option<f64>,
    /// The box that the plan stays in.
    bounds: Option<BoundsInput>,
}

impl RepairOptions {
    /// Builds the repair inside a controller, which has its own bounds.
    ///
    /// # Errors
    ///
    /// Returns a message if an option is out of range.
    pub fn build(self) -> Result<Repair, String> {
        ensure(
            self.bounds.is_none(),
            "the controller has bounds already; option bounds is for repairPlan",
        )?;

        self.parameters()
    }

    /// Checks the parameters.
    fn parameters(&self) -> Result<Repair, String> {
        let mut repair = Repair::default();
        set(&mut repair.iterations, self.iterations);
        set(&mut repair.step, self.step);
        set(&mut repair.values, self.values);
        set(&mut repair.difference, self.difference);
        positive("step", repair.step)?;
        positive("difference", repair.difference)?;
        at_least("values", repair.values, 1)?;

        Ok(repair)
    }
}

/// The result of [`repair_plan`].
#[derive(Debug, Clone, Serialize)]
struct RepairedPlanOutput {
    /// The changed plan.
    plan: Vec<f64>,
    /// The violation that is left.
    violation: f64,
    /// The number of evaluations.
    evaluations: usize,
}

/// See [`Repair::apply`].
///
/// # Errors
///
/// Throws if an argument is invalid, and what `violation` throws.
#[wasm_bindgen(js_name = repairPlan, skip_typescript)]
pub fn repair_plan(
    plan: &JsValue,
    violation: &JsValue,
    options: &JsValue,
) -> Result<JsValue, JsValue> {
    let options = read_plain::<RepairOptions>(options)?;
    let failure = Failure::default();
    let violation = Callback::new("violation", violation, &failure)?;
    let mut plan = numbers("plan", plan).map_err(raise)?;
    ensure(
        plan.iter().all(|u| u.is_finite()),
        "plan must hold finite numbers",
    )
    .map_err(raise)?;
    let repair = options.parameters().map_err(raise)?;
    let bounds = options
        .bounds
        .map(|bounds| bounds.check_dimension(plan.len()))
        .transpose()
        .map_err(raise)?;

    let mut measure = |x: &Vec<f64>| violation.cost(&[&array(x)]);
    let repaired = repair.apply(&mut plan, bounds.as_ref(), &mut measure);
    let repaired = failure.finish(repaired)?;

    write(&RepairedPlanOutput {
        plan,
        violation: repaired.violation,
        evaluations: repaired.evaluations,
    })
}
