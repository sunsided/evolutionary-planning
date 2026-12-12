//! Model predictive path integral control: the class [`Mppi`] with the options of all its
//! variants, [`optimal_covariance`] and [`estimate_model`].

mod options;

use evolutionary_planning::SplitMix64;
use evolutionary_planning::barrier::Repaired;
use evolutionary_planning::mppi::{
    Model, Mppi as Inner, Plan, optimal_covariance as optimal_covariance_of,
};
use js_sys::Array;
use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;

use crate::barrier::RepairOptions;
use crate::bridge::{array, costs, ensure, error, numbers, raise, read, rows, write};
use crate::callback::{Callback, Failure};
use crate::options::{at_least, read_plain, read_seeded};

use options::MppiOptions;

/// The JSON form of a [`Plan`].
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct PlanOutput<'a> {
    /// See [`Plan::controls`].
    controls: &'a [f64],
    /// See [`Plan::first`].
    first: &'a [f64],
    /// See [`Plan::best`].
    best: &'a [f64],
    /// See [`Plan::min_cost`].
    min_cost: f64,
    /// See [`Plan::effective_samples`].
    effective_samples: f64,
}

impl<'a> From<&'a Plan> for PlanOutput<'a> {
    fn from(plan: &'a Plan) -> Self {
        Self {
            controls: &plan.controls,
            first: plan.first(),
            best: &plan.best,
            min_cost: plan.min_cost,
            effective_samples: plan.effective_samples,
        }
    }
}

/// The JSON form of a [`Repaired`].
#[derive(Debug, Clone, Copy, Serialize)]
pub struct RepairedOutput {
    /// See [`Repaired::violation`].
    violation: f64,
    /// See [`Repaired::evaluations`].
    evaluations: usize,
}

impl From<Repaired> for RepairedOutput {
    fn from(repaired: Repaired) -> Self {
        Self {
            violation: repaired.violation,
            evaluations: repaired.evaluations,
        }
    }
}

/// The JSON form of a [`Model`].
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct ModelJson {
    /// See [`Model::center`].
    center: Vec<f64>,
    /// See [`Model::gradient`].
    gradient: Vec<f64>,
    /// See [`Model::hessian`].
    hessian: Vec<f64>,
}

impl ModelJson {
    /// Checks that the model is one of `n` values.
    fn check(self, n: usize) -> Result<Model, String> {
        ensure(
            self.center.len() == n && self.gradient.len() == n,
            &format!("the model needs a center and a gradient of {n} values"),
        )?;
        check_symmetric("the hessian of the model", &self.hessian, n)?;

        Ok(Model {
            center: self.center,
            gradient: self.gradient,
            hessian: self.hessian,
        })
    }
}

/// Checks that `matrix` has `n` rows and is symmetric.
fn check_symmetric(name: &str, matrix: &[f64], n: usize) -> Result<(), String> {
    ensure(
        matrix.len() == n * n,
        &format!(
            "{name} must have {n} x {n} values row by row, got {}",
            matrix.len()
        ),
    )?;
    let largest = matrix.iter().fold(0.0, |max: f64, x| max.max(x.abs()));
    let symmetric = (0..n)
        .all(|i| (0..i).all(|j| (matrix[i * n + j] - matrix[j * n + i]).abs() <= 1e-9 * largest));

    ensure(symmetric, &format!("{name} must be symmetric"))
}

/// Checks that a covariance or correlation matrix is symmetric and positive definite, by the
/// Cholesky decomposition that the sampler needs.
///
/// # Errors
///
/// Returns a message with the `name` of the matrix otherwise.
pub fn check_definite(name: &str, matrix: &[f64], n: usize) -> Result<(), String> {
    check_symmetric(name, matrix, n)?;

    let mut factor = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let known: f64 = (0..j).map(|k| factor[i * n + k] * factor[j * n + k]).sum();
            let rest = matrix[i * n + j] - known;
            if i != j {
                factor[i * n + j] = rest / factor[j * n + j];
                continue;
            }

            ensure(
                rest > 0.0 && rest.is_finite(),
                &format!("{name} must be positive definite"),
            )?;
            factor[i * n + i] = rest.sqrt();
        }
    }

    Ok(())
}

/// A controller that plans again in every control period.
#[derive(Debug)]
#[wasm_bindgen(skip_typescript)]
pub struct Mppi {
    /// The state.
    inner: Inner,
    /// The source of the samples.
    rng: SplitMix64,
    /// How many candidates of the last [`Mppi::ask`] still wait for their costs.
    asked: Option<usize>,
}

#[wasm_bindgen]
impl Mppi {
    /// See [`Inner::new`] and its setters.
    ///
    /// # Errors
    ///
    /// Throws if an option is invalid.
    #[wasm_bindgen(constructor)]
    pub fn new(options: &JsValue) -> Result<Self, JsValue> {
        let (seed, settings) = read_seeded::<MppiOptions>(options)?;

        Ok(Self {
            inner: settings.build().map_err(raise)?,
            rng: SplitMix64::new(seed),
            asked: None,
        })
    }

    /// See [`Inner::nominal`].
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn nominal(&self) -> Array {
        array(self.inner.nominal())
    }

    /// See [`Inner::set_nominal`].
    ///
    /// # Errors
    ///
    /// Throws if `controls` is not a whole plan.
    #[wasm_bindgen(js_name = setNominal)]
    pub fn set_nominal(&mut self, controls: &JsValue) -> Result<(), JsValue> {
        let controls = self.read_plan("controls", controls)?;
        self.inner.set_nominal(controls);
        self.asked = None;

        Ok(())
    }

    /// Reads one value per step and control.
    fn read_plan(&self, name: &str, value: &JsValue) -> Result<Vec<f64>, JsValue> {
        let plan = numbers(name, value).map_err(raise)?;
        let n = self.inner.nominal().len();
        ensure(
            plan.len() == n && plan.iter().all(|u| u.is_finite()),
            &format!("{name} must hold {n} finite numbers, one per step and control"),
        )
        .map_err(raise)?;

        Ok(plan)
    }

    /// The temperature, which [`Inner::set_weight_range`] lets the updates adapt.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn lambda(&self) -> f64 {
        self.inner.config().lambda
    }

    /// See [`Inner::set_lambda`].
    ///
    /// # Errors
    ///
    /// Throws unless `lambda` is finite and positive.
    #[wasm_bindgen(js_name = setLambda)]
    pub fn set_lambda(&mut self, lambda: f64) -> Result<(), JsValue> {
        ensure(
            lambda.is_finite() && lambda > 0.0,
            "lambda must be finite and positive",
        )
        .map_err(raise)?;
        self.inner.set_lambda(lambda);

        Ok(())
    }

    /// See [`evolutionary_planning::mppi::Config::sigma`].
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn sigma(&self) -> Array {
        array(&self.inner.config().sigma)
    }

    /// See [`Inner::set_sigma`].
    ///
    /// # Errors
    ///
    /// Throws if `sigma` does not hold one positive number per control.
    #[wasm_bindgen(js_name = setSigma)]
    pub fn set_sigma(&mut self, sigma: &JsValue) -> Result<(), JsValue> {
        let sigma = numbers("sigma", sigma).map_err(raise)?;
        let controls = self.inner.config().sigma.len();
        ensure(
            sigma.len() == controls,
            &format!("sigma must hold one value for each of {controls} controls"),
        )
        .and_then(|()| options::check_deviations("sigma", &sigma))
        .map_err(raise)?;
        self.inner.set_sigma(sigma);

        Ok(())
    }

    /// See [`Inner::set_covariance`].
    ///
    /// # Errors
    ///
    /// Throws if `covariance` is not one over the whole plan.
    #[wasm_bindgen(js_name = setCovariance)]
    pub fn set_covariance(&mut self, covariance: &JsValue) -> Result<(), JsValue> {
        let covariance = numbers("covariance", covariance).map_err(raise)?;
        check_definite("covariance", &covariance, self.inner.nominal().len()).map_err(raise)?;
        self.inner.set_covariance(&covariance);

        Ok(())
    }

    /// See [`Inner::clear_covariance`].
    #[wasm_bindgen(js_name = clearCovariance)]
    pub fn clear_covariance(&mut self) {
        self.inner.clear_covariance();
    }

    /// See [`Inner::set_reference`].
    ///
    /// # Errors
    ///
    /// Throws if `reference` is not a whole plan.
    #[wasm_bindgen(js_name = setReference)]
    pub fn set_reference(&mut self, reference: &JsValue) -> Result<(), JsValue> {
        let reference = self.read_plan("reference", reference)?;
        self.inner.set_reference(reference);

        Ok(())
    }

    /// See [`Inner::clear_reference`].
    #[wasm_bindgen(js_name = clearReference)]
    pub fn clear_reference(&mut self) {
        self.inner.clear_reference();
    }

    /// See [`Inner::reset`].
    pub fn reset(&mut self) {
        self.inner.reset();
        self.asked = None;
    }

    /// See [`Inner::advance`].
    pub fn advance(&mut self) {
        self.inner.advance();
        self.asked = None;
    }

    /// See [`Inner::ask`].
    pub fn ask(&mut self) -> Array {
        let candidates = self.inner.ask(&mut self.rng);
        self.asked = Some(candidates.len());

        rows(candidates)
    }

    /// See [`Inner::ask_with_model`].
    ///
    /// # Errors
    ///
    /// Throws if `model` is not one of the whole plan.
    #[wasm_bindgen(js_name = askWithModel)]
    pub fn ask_with_model(&mut self, model: &JsValue) -> Result<Array, JsValue> {
        let model = read::<ModelJson>("model", model)?
            .check(self.inner.nominal().len())
            .map_err(raise)?;
        let candidates = self.inner.ask_with_model(&model, &mut self.rng);
        self.asked = Some(candidates.len());

        Ok(rows(candidates))
    }

    /// See [`Inner::tell`].
    ///
    /// # Errors
    ///
    /// Throws without candidates to tell about, or if there is not one cost for each.
    pub fn tell(&mut self, values: &JsValue) -> Result<JsValue, JsValue> {
        let expected = self.asked.ok_or_else(|| error("call ask before tell"))?;
        let costs = costs(values, expected)?;
        self.asked = None;

        write(&PlanOutput::from(&self.inner.tell(&costs)))
    }

    /// See [`Inner::replan`].
    ///
    /// # Errors
    ///
    /// Throws what the objective throws, and then keeps the plan as it was.
    pub fn replan(&mut self, objective: &JsValue) -> Result<JsValue, JsValue> {
        let failure = Failure::default();
        let objective = Callback::new("objective", objective, &failure)?;
        let mut next = self.inner.clone();
        let plan = next.replan(
            &mut |controls: &Vec<f64>| objective.cost(&[&array(controls)]),
            &mut self.rng,
        );
        let plan = failure.finish(plan)?;
        self.inner = next;
        self.asked = None;

        write(&PlanOutput::from(&plan))
    }

    /// See [`Inner::repair`].
    ///
    /// # Errors
    ///
    /// Throws if an option is invalid, and what `violation` throws. Then it keeps the plan as it
    /// was.
    pub fn repair(&mut self, violation: &JsValue, options: &JsValue) -> Result<JsValue, JsValue> {
        let repair = read_plain::<RepairOptions>(options)?
            .build()
            .map_err(raise)?;
        let failure = Failure::default();
        let violation = Callback::new("violation", violation, &failure)?;
        let mut next = self.inner.clone();
        let repaired = next.repair(&repair, &mut |controls: &Vec<f64>| {
            violation.cost(&[&array(controls)])
        });
        let repaired = failure.finish(repaired)?;
        self.inner = next;
        self.asked = None;

        write(&RepairedOutput::from(repaired))
    }
}

/// See [`optimal_covariance_of`].
///
/// # Errors
///
/// Throws if the Hessian is not square and finite or the deviation not positive.
#[wasm_bindgen(js_name = optimalCovariance, skip_typescript)]
pub fn optimal_covariance(hessian: &JsValue, deviation: f64) -> Result<Array, JsValue> {
    let hessian = numbers("hessian", hessian).map_err(raise)?;
    let n = hessian.len().isqrt();
    ensure(
        n > 0 && n * n == hessian.len() && hessian.iter().all(|h| h.is_finite()),
        "hessian must be a square matrix of finite numbers, row by row",
    )
    .and_then(|()| {
        ensure(
            deviation.is_finite() && deviation > 0.0,
            "deviation must be finite and positive",
        )
    })
    .map_err(raise)?;

    Ok(array(&optimal_covariance_of(&hessian, deviation)))
}

/// The options of [`estimate_model`].
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
struct EstimateOptions {
    /// The number of mirrored pairs of evaluations.
    pairs: usize,
}

/// See [`Model::estimate`].
///
/// # Errors
///
/// Throws if an argument is invalid, and what the objective throws.
#[wasm_bindgen(js_name = estimateModel, skip_typescript)]
pub fn estimate_model(
    objective: &JsValue,
    center: &JsValue,
    deviations: &JsValue,
    options: &JsValue,
) -> Result<JsValue, JsValue> {
    let (seed, EstimateOptions { pairs }) = read_seeded(options)?;
    let failure = Failure::default();
    let objective = Callback::new("objective", objective, &failure)?;
    let center = numbers("center", center).map_err(raise)?;
    let deviations = numbers("deviations", deviations).map_err(raise)?;
    at_least("pairs", pairs, 2).map_err(raise)?;
    ensure(
        !center.is_empty() && center.iter().all(|x| x.is_finite()),
        "center must hold finite numbers",
    )
    .map_err(raise)?;
    ensure(
        deviations.len() == center.len(),
        "deviations must hold one value for each of center",
    )
    .and_then(|()| options::check_deviations("deviations", &deviations))
    .map_err(raise)?;

    let model = Model::estimate(
        &mut |x: &Vec<f64>| objective.cost(&[&array(x)]),
        &center,
        &deviations,
        pairs,
        &mut SplitMix64::new(seed),
    );
    let model = failure.finish(model)?;

    write(&ModelJson {
        center: model.center,
        gradient: model.gradient,
        hessian: model.hessian,
    })
}
