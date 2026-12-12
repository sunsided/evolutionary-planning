//! CMA-ES: [`cma_es`] and [`ipop_cma_es`] run it on an objective, [`CmaEs`] lets the caller
//! evaluate the candidates.

use evolutionary_planning::SplitMix64;
use evolutionary_planning::cmaes::{CmaEs as Inner, Config, Ipop};
use js_sys::Array;
use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;

use crate::bridge::{array, costs, ensure, error, numbers, raise, rows, write};
use crate::callback::Callback;
use crate::options::{BoundsInput, Extended, at_least, positive, read_run, read_seeded, set};
use crate::output::{OutcomeOutput, termination};
use crate::run::Run;

/// The settings of one CMA-ES run.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct CmaEsOptions {
    /// The initial step size.
    sigma: f64,
    /// The initial covariance matrix, row by row.
    covariance: Option<Vec<f64>>,
    /// See [`Config::lambda`].
    lambda: Option<usize>,
    /// See [`Config::tol_fun`].
    tol_fun: Option<f64>,
    /// See [`Config::tol_x`].
    tol_x: Option<f64>,
    /// See [`Config::tol_x_up`].
    tol_x_up: Option<Extended>,
    /// See [`Config::max_condition`].
    max_condition: Option<Extended>,
    /// See [`Config::bounds`].
    bounds: Option<BoundsInput>,
    /// See [`Config::penalty`].
    penalty: Option<f64>,
}

impl CmaEsOptions {
    /// Starts a run at `mean`.
    fn start(self, mean: Vec<f64>) -> Result<Inner, String> {
        let n = mean.len();
        check_start(&mean, self.sigma)?;
        if let Some(lambda) = self.lambda {
            at_least("lambda", lambda, 2)?;
        }
        if let Some(covariance) = &self.covariance {
            check_covariance(covariance, n)?;
        }

        let mut config = Config {
            lambda: self.lambda,
            tol_x: self.tol_x,
            bounds: self.bounds.map(|b| b.check_dimension(n)).transpose()?,
            ..Config::default()
        };
        set(&mut config.tol_fun, self.tol_fun);
        set(&mut config.tol_x_up, self.tol_x_up.map(Into::into));
        set(
            &mut config.max_condition,
            self.max_condition.map(Into::into),
        );
        set(&mut config.penalty, self.penalty);

        Ok(match self.covariance {
            Some(covariance) => Inner::with_covariance(mean, self.sigma, covariance, config),
            None => Inner::new(mean, self.sigma, config),
        })
    }
}

/// Checks where a search starts and how far it looks at first.
///
/// # Errors
///
/// Returns a message if `start` is empty or not finite, or `sigma` is not positive.
pub fn check_start(start: &[f64], sigma: f64) -> Result<(), String> {
    ensure(!start.is_empty(), "start needs at least one value")?;
    ensure(
        start.iter().all(|x| x.is_finite()),
        "start must hold finite numbers",
    )?;

    positive("sigma", sigma)
}

/// Checks the form of a covariance matrix of `n` variables.
fn check_covariance(covariance: &[f64], n: usize) -> Result<(), String> {
    ensure(
        covariance.len() == n * n,
        &format!(
            "option covariance must have {n} x {n} values, got {}",
            covariance.len()
        ),
    )?;
    let symmetric = (0..n).all(|i| {
        (0..i).all(|j| covariance[i * n + j].to_bits() == covariance[j * n + i].to_bits())
            && covariance[i * n + i] > 0.0
    });

    ensure(
        symmetric,
        "option covariance must be symmetric with a positive diagonal",
    )
}

/// The settings of [`Ipop`].
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct IpopOptions {
    /// See [`Ipop::sigma_fraction`].
    sigma_fraction: Option<f64>,
    /// See [`Ipop::factor`].
    factor: Option<f64>,
    /// See [`Ipop::max_restarts`].
    max_restarts: Option<u64>,
    /// See [`Config::lambda`].
    lambda: Option<usize>,
    /// See [`Config::tol_fun`].
    tol_fun: Option<f64>,
    /// See [`Config::tol_x`].
    tol_x: Option<f64>,
    /// See [`Config::tol_x_up`].
    tol_x_up: Option<Extended>,
    /// See [`Config::max_condition`].
    max_condition: Option<Extended>,
    /// The box the objective is evaluated in, if it has limits at all.
    bounds: Option<BoundsInput>,
    /// See [`Config::penalty`].
    penalty: Option<f64>,
}

impl IpopOptions {
    /// Builds the algorithm, which starts in the box `start`.
    fn build(self, start: BoundsInput) -> Result<Ipop, String> {
        let start = start.check()?;
        let n = start.dimension();
        ensure(
            (0..n).any(|i| start.width(i) > 0.0),
            "the box to start in must have a width",
        )?;
        if let Some(lambda) = self.lambda {
            at_least("lambda", lambda, 2)?;
        }

        let mut config = Config {
            lambda: self.lambda,
            tol_x: self.tol_x,
            bounds: self.bounds.map(|b| b.check_dimension(n)).transpose()?,
            ..Config::default()
        };
        set(&mut config.tol_fun, self.tol_fun);
        set(&mut config.tol_x_up, self.tol_x_up.map(Into::into));
        set(
            &mut config.max_condition,
            self.max_condition.map(Into::into),
        );
        set(&mut config.penalty, self.penalty);

        let mut ipop = Ipop::new(config, start);
        set(&mut ipop.sigma_fraction, self.sigma_fraction);
        set(&mut ipop.factor, self.factor);
        set(&mut ipop.max_restarts, self.max_restarts);
        positive("sigmaFraction", ipop.sigma_fraction)?;
        ensure(ipop.factor >= 1.0, "option factor must be at least 1")?;

        Ok(ipop)
    }
}

/// See [`Inner::minimize`].
///
/// # Errors
///
/// Throws if an argument is invalid, and what the objective throws.
#[wasm_bindgen(js_name = cmaEs, skip_typescript)]
pub fn cma_es(objective: &JsValue, start: &JsValue, options: &JsValue) -> Result<JsValue, JsValue> {
    let (options, settings) = read_run::<CmaEsOptions>(options)?;
    let objective = Callback::new("objective", objective, &options.failure)?;
    let start = numbers("start", start).map_err(raise)?;
    let mut cma = settings.start(start).map_err(raise)?;

    let mut run = Run::from(options);
    let outcome = cma.minimize(
        &mut |x: &Vec<f64>| objective.cost(&[&array(x)]),
        &mut run.budget,
        &mut run.observer,
        &mut run.rng,
    );

    write(&OutcomeOutput::from(run.failure.finish(outcome)?))
}

/// See [`Ipop::run`].
///
/// # Errors
///
/// Throws if an argument is invalid, and what the objective throws.
#[wasm_bindgen(js_name = ipopCmaEs, skip_typescript)]
pub fn ipop_cma_es(
    objective: &JsValue,
    start: &JsValue,
    options: &JsValue,
) -> Result<JsValue, JsValue> {
    let (options, settings) = read_run::<IpopOptions>(options)?;
    let objective = Callback::new("objective", objective, &options.failure)?;
    let start = crate::bridge::read("start", start)?;
    let mut ipop = settings.build(start).map_err(raise)?;

    let mut run = Run::from(options);
    let outcome = ipop.run(
        &mut |x: &Vec<f64>| objective.cost(&[&array(x)]),
        &mut run.budget,
        &mut run.observer,
        &mut run.rng,
    );

    write(&OutcomeOutput::from(run.failure.finish(outcome)?))
}

/// The strategy parameters that follow from the dimension and the population size.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct ParametersOutput<'a> {
    /// The number of candidates per generation.
    lambda: usize,
    /// The number of candidates with a positive weight.
    mu: usize,
    /// The weights by rank.
    weights: &'a [f64],
    /// The variance effective selection mass.
    mu_eff: f64,
    /// The cumulation constant of the step-size path.
    c_sigma: f64,
    /// The damping of the step size.
    d_sigma: f64,
    /// The cumulation constant of the rank-one path.
    c_c: f64,
    /// The rank-one learning rate.
    c_1: f64,
    /// The rank-μ learning rate.
    c_mu: f64,
}

/// CMA-ES whose candidates the caller evaluates.
#[derive(Debug)]
#[wasm_bindgen(skip_typescript)]
pub struct CmaEs {
    /// The state.
    inner: Inner,
    /// The source of the samples.
    rng: SplitMix64,
    /// Whether the candidates of the last [`CmaEs::ask`] still wait for their costs.
    asked: bool,
}

#[wasm_bindgen]
impl CmaEs {
    /// See [`Inner::new`].
    ///
    /// # Errors
    ///
    /// Throws if an argument is invalid.
    #[wasm_bindgen(constructor)]
    pub fn new(start: &JsValue, options: &JsValue) -> Result<Self, JsValue> {
        let (seed, settings) = read_seeded::<CmaEsOptions>(options)?;
        let start = numbers("start", start).map_err(raise)?;

        Ok(Self {
            inner: settings.start(start).map_err(raise)?,
            rng: SplitMix64::new(seed),
            asked: false,
        })
    }

    /// See [`Inner::ask`].
    pub fn ask(&mut self) -> Array {
        self.asked = true;

        rows(self.inner.ask(&mut self.rng))
    }

    /// See [`Inner::tell`].
    ///
    /// # Errors
    ///
    /// Throws without candidates to tell about, or if there is not one cost for each.
    pub fn tell(&mut self, values: &JsValue) -> Result<Option<String>, JsValue> {
        if !self.asked {
            return Err(error("call ask before tell"));
        }

        let costs = costs(values, self.inner.parameters().lambda)?;
        self.asked = false;

        Ok(self.inner.tell(&costs).map(|c| termination(c).into()))
    }

    /// See [`Inner::mean`].
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn mean(&self) -> Array {
        array(self.inner.mean())
    }

    /// See [`Inner::set_mean`].
    ///
    /// # Errors
    ///
    /// Throws if `mean` is not as long as before or not finite.
    #[wasm_bindgen(js_name = setMean)]
    pub fn set_mean(&mut self, mean: &JsValue) -> Result<(), JsValue> {
        let mean = numbers("mean", mean).map_err(raise)?;
        let fits = mean.len() == self.inner.mean().len() && mean.iter().all(|x| x.is_finite());
        ensure(fits, "mean must hold one finite number per variable").map_err(raise)?;
        self.inner.set_mean(mean);
        self.asked = false;

        Ok(())
    }

    /// See [`Inner::sigma`].
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn sigma(&self) -> f64 {
        self.inner.sigma()
    }

    /// See [`Inner::covariance`].
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn covariance(&self) -> Array {
        array(self.inner.covariance())
    }

    /// See [`Inner::condition`].
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn condition(&self) -> f64 {
        self.inner.condition()
    }

    /// See [`Inner::generation`].
    #[wasm_bindgen(getter)]
    #[must_use]
    #[expect(
        clippy::cast_precision_loss,
        reason = "generation counts are far below 2^52"
    )]
    pub fn generation(&self) -> f64 {
        self.inner.generation() as f64
    }

    /// See [`Inner::parameters`].
    ///
    /// # Errors
    ///
    /// Never throws.
    #[wasm_bindgen(getter)]
    pub fn parameters(&self) -> Result<JsValue, JsValue> {
        let p = self.inner.parameters();

        write(&ParametersOutput {
            lambda: p.lambda,
            mu: p.mu,
            weights: &p.weights,
            mu_eff: p.mu_eff,
            c_sigma: p.c_sigma,
            d_sigma: p.d_sigma,
            c_c: p.c_c,
            c_1: p.c_1,
            c_mu: p.c_mu,
        })
    }
}
