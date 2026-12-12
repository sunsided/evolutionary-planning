//! CR-FM-NES: [`cr_fm_nes`] runs it on an objective, [`CrFmNes`] lets the caller evaluate the
//! candidates.

use evolutionary_planning::SplitMix64;
use evolutionary_planning::cr_fm_nes::{Config, CrFmNes as Inner};
use js_sys::Array;
use serde::Deserialize;
use wasm_bindgen::prelude::*;

use crate::bridge::{array, costs, ensure, error, numbers, raise, rows, write};
use crate::callback::Callback;
use crate::cmaes::check_start;
use crate::options::{BoundsInput, Extended, read_run, read_seeded, set};
use crate::output::{OutcomeOutput, stop};
use crate::run::Run;

/// The settings of one run.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct NesOptions {
    /// The initial step size.
    sigma: f64,
    /// See [`Config::lambda`].
    lambda: Option<usize>,
    /// See [`Config::tol_fun`].
    tol_fun: Option<f64>,
    /// See [`Config::tol_x`].
    tol_x: Option<f64>,
    /// See [`Config::tol_x_up`].
    tol_x_up: Option<Extended>,
    /// See [`Config::bounds`].
    bounds: Option<BoundsInput>,
    /// See [`Config::penalty`].
    penalty: Option<f64>,
}

impl NesOptions {
    /// Starts a run at `mean`.
    fn start(self, mean: Vec<f64>) -> Result<Inner, String> {
        let n = mean.len();
        check_start(&mean, self.sigma)?;
        ensure(
            self.lambda.is_none_or(|l| l > 0 && l % 2 == 0),
            "option lambda must be even and at least 2",
        )?;

        let mut config = Config {
            lambda: self.lambda,
            tol_x: self.tol_x,
            bounds: self.bounds.map(|b| b.check_dimension(n)).transpose()?,
            ..Config::default()
        };
        set(&mut config.tol_fun, self.tol_fun);
        set(&mut config.tol_x_up, self.tol_x_up.map(Into::into));
        set(&mut config.penalty, self.penalty);

        Ok(Inner::new(mean, self.sigma, config))
    }
}

/// See [`Inner::minimize`].
///
/// # Errors
///
/// Throws if an argument is invalid, and what the objective throws.
#[wasm_bindgen(js_name = crFmNes, skip_typescript)]
pub fn cr_fm_nes(
    objective: &JsValue,
    start: &JsValue,
    options: &JsValue,
) -> Result<JsValue, JsValue> {
    let (options, settings) = read_run::<NesOptions>(options)?;
    let objective = Callback::new("objective", objective, &options.failure)?;
    let start = numbers("start", start).map_err(raise)?;
    let mut nes = settings.start(start).map_err(raise)?;

    let mut run = Run::from(options);
    let outcome = nes.minimize(
        &mut |x: &Vec<f64>| objective.cost(&[&array(x)]),
        &mut run.budget,
        &mut run.observer,
        &mut run.rng,
    );

    write(&OutcomeOutput::from(run.failure.finish(outcome)?))
}

/// CR-FM-NES whose candidates the caller evaluates.
#[derive(Debug)]
#[wasm_bindgen(skip_typescript)]
pub struct CrFmNes {
    /// The state.
    inner: Inner,
    /// The source of the samples.
    rng: SplitMix64,
    /// How many candidates of the last [`CrFmNes::ask`] still wait for their costs.
    asked: Option<usize>,
}

#[wasm_bindgen]
impl CrFmNes {
    /// See [`Inner::new`].
    ///
    /// # Errors
    ///
    /// Throws if an argument is invalid.
    #[wasm_bindgen(constructor)]
    pub fn new(start: &JsValue, options: &JsValue) -> Result<Self, JsValue> {
        let (seed, settings) = read_seeded::<NesOptions>(options)?;
        let start = numbers("start", start).map_err(raise)?;

        Ok(Self {
            inner: settings.start(start).map_err(raise)?,
            rng: SplitMix64::new(seed),
            asked: None,
        })
    }

    /// See [`Inner::ask`].
    pub fn ask(&mut self) -> Array {
        let candidates = self.inner.ask(&mut self.rng);
        self.asked = Some(candidates.len());

        rows(candidates)
    }

    /// See [`Inner::tell`].
    ///
    /// # Errors
    ///
    /// Throws without candidates to tell about, or if there is not one cost for each.
    pub fn tell(&mut self, values: &JsValue) -> Result<Option<String>, JsValue> {
        let expected = self.asked.ok_or_else(|| error("call ask before tell"))?;
        let costs = costs(values, expected)?;
        self.asked = None;

        Ok(self.inner.tell(&costs).map(|reason| stop(reason).into()))
    }

    /// See [`Inner::mean`].
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn mean(&self) -> Array {
        array(self.inner.mean())
    }

    /// See [`Inner::sigma`].
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn sigma(&self) -> f64 {
        self.inner.sigma()
    }

    /// See [`Inner::deviations`].
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn deviations(&self) -> Array {
        array(&self.inner.deviations().collect::<Vec<_>>())
    }
}
