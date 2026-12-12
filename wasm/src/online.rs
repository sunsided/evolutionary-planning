//! Planning a trajectory again and again with CMA-ES: [`OnlineOptimizer`] and its
//! [`WarmStartLibrary`] of solved tasks.

use evolutionary_planning::SplitMix64;
use evolutionary_planning::de::WarmStartLibrary as InnerLibrary;
use evolutionary_planning::trajectory::{Config, OnlineOptimizer as Inner, Replan, WarmStart};
use js_sys::Array;
use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;

use crate::bridge::{array, ensure, numbers, raise, rows, write};
use crate::callback::{Callback, Failure};
use crate::options::{BoundsInput, at_least, positive, read_seeded, set};

/// Solutions of earlier tasks, found again by a descriptor of the task.
#[derive(Debug, Default)]
#[wasm_bindgen(skip_typescript)]
pub struct WarmStartLibrary {
    /// The solutions.
    inner: InnerLibrary,
}

/// The JSON form of the nearest entry.
#[derive(Debug, Clone, Copy, Serialize)]
struct NearestOutput<'a> {
    /// How far its descriptor is from the query.
    distance: f64,
    /// The solution.
    solution: &'a [f64],
}

#[wasm_bindgen]
impl WarmStartLibrary {
    /// See [`InnerLibrary::new`].
    #[wasm_bindgen(constructor)]
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// See [`InnerLibrary::len`].
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn length(&self) -> usize {
        self.inner.len()
    }

    /// See [`InnerLibrary::insert`].
    ///
    /// # Errors
    ///
    /// Throws unless both are arrays of numbers.
    pub fn insert(&mut self, descriptor: &JsValue, solution: &JsValue) -> Result<(), JsValue> {
        let descriptor = numbers("descriptor", descriptor).map_err(raise)?;
        let solution = numbers("solution", solution).map_err(raise)?;
        self.inner.insert(descriptor, solution);

        Ok(())
    }

    /// See [`InnerLibrary::nearest`].
    ///
    /// # Errors
    ///
    /// Throws unless `query` is an array of numbers.
    pub fn nearest(&self, query: &JsValue, radius: f64) -> Result<JsValue, JsValue> {
        let query = numbers("query", query).map_err(raise)?;

        self.inner.nearest(&query, radius).map_or_else(
            || Ok(JsValue::UNDEFINED),
            |(distance, solution)| write(&NearestOutput { distance, solution }),
        )
    }

    /// See [`InnerLibrary::neighbours`].
    ///
    /// # Errors
    ///
    /// Throws unless `query` is an array of numbers.
    pub fn neighbours(&self, query: &JsValue, radius: f64, count: usize) -> Result<Array, JsValue> {
        let query = numbers("query", query).map_err(raise)?;

        Ok(rows(&self.inner.neighbours(&query, radius, count)))
    }
}

/// The options of [`OnlineOptimizer`].
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct OnlineOptions {
    /// See [`Config::steps`].
    steps: usize,
    /// See [`Config::controls`].
    controls: usize,
    /// See [`Config::sigma`].
    sigma: Option<f64>,
    /// See [`Config::min_sigma`].
    min_sigma: Option<f64>,
    /// See [`Config::evaluations`].
    evaluations: Option<u64>,
    /// See [`Config::lambda`].
    lambda: Option<usize>,
    /// See [`Config::bounds`].
    bounds: Option<BoundsInput>,
    /// See [`Config::library_radius`].
    library_radius: Option<f64>,
}

impl OnlineOptions {
    /// Checks the parameters.
    fn config(self) -> Result<Config, String> {
        at_least("steps", self.steps, 1)?;
        at_least("controls", self.controls, 1)?;
        at_least("lambda", self.lambda.unwrap_or(2), 2)?;
        let bounds = self
            .bounds
            .map(|bounds| bounds.check_dimension(self.controls))
            .transpose()?;

        let mut config = Config {
            steps: self.steps,
            controls: self.controls,
            lambda: self.lambda,
            bounds: bounds.map(|b| {
                std::iter::zip(b.lower(), b.upper())
                    .map(|(l, u)| (*l, *u))
                    .collect()
            }),
            ..Config::default()
        };
        set(&mut config.sigma, self.sigma);
        set(&mut config.min_sigma, self.min_sigma);
        set(&mut config.evaluations, self.evaluations);
        set(&mut config.library_radius, self.library_radius);
        positive("sigma", config.sigma)?;
        positive("minSigma", config.min_sigma)?;

        Ok(config)
    }
}

/// The JSON form of a [`Replan`].
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct ReplanOutput<'a> {
    /// See [`Replan::controls`].
    controls: &'a [f64],
    /// See [`Replan::first`].
    first: &'a [f64],
    /// See [`Replan::cost`].
    cost: f64,
    /// See [`Replan::warm_start`].
    warm_start: &'static str,
}

impl<'a> From<&'a Replan> for ReplanOutput<'a> {
    fn from(replan: &'a Replan) -> Self {
        Self {
            controls: &replan.controls,
            first: replan.first(),
            cost: replan.cost,
            warm_start: match replan.warm_start {
                WarmStart::Cold => "cold",
                WarmStart::Shifted => "shifted",
                WarmStart::Library => "library",
            },
        }
    }
}

/// A trajectory optimiser that starts every plan from the previous one.
#[derive(Debug)]
#[wasm_bindgen(skip_typescript)]
pub struct OnlineOptimizer {
    /// The state.
    inner: Inner,
    /// The source of the samples.
    rng: SplitMix64,
}

#[wasm_bindgen]
impl OnlineOptimizer {
    /// See [`Inner::new`].
    ///
    /// # Errors
    ///
    /// Throws if an option is invalid.
    #[wasm_bindgen(constructor)]
    pub fn new(options: &JsValue) -> Result<Self, JsValue> {
        let (seed, settings) = read_seeded::<OnlineOptions>(options)?;

        Ok(Self {
            inner: Inner::new(settings.config().map_err(raise)?),
            rng: SplitMix64::new(seed),
        })
    }

    /// A copy of [`Inner::library`].
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn library(&self) -> WarmStartLibrary {
        WarmStartLibrary {
            inner: self.inner.library.clone(),
        }
    }

    /// Replaces [`Inner::library`] by a copy of `library`.
    #[wasm_bindgen(js_name = setLibrary)]
    pub fn set_library(&mut self, library: &WarmStartLibrary) {
        self.inner.library = library.inner.clone();
    }

    /// See [`Inner::reset`].
    pub fn reset(&mut self) {
        self.inner.reset();
    }

    /// See [`Inner::remember`].
    ///
    /// # Errors
    ///
    /// Throws unless `descriptor` is an array of numbers.
    pub fn remember(&mut self, descriptor: &JsValue) -> Result<(), JsValue> {
        let descriptor = numbers("descriptor", descriptor).map_err(raise)?;
        self.inner.remember(descriptor);

        Ok(())
    }

    /// See [`Inner::replan`].
    ///
    /// # Errors
    ///
    /// Throws if the descriptor or a solution of the library does not fit, and what the
    /// objective throws. Then it keeps the plan as it was.
    pub fn replan(
        &mut self,
        objective: &JsValue,
        descriptor: &JsValue,
    ) -> Result<JsValue, JsValue> {
        let failure = Failure::default();
        let objective = Callback::new("objective", objective, &failure)?;
        let descriptor = if descriptor.is_undefined() {
            None
        } else {
            Some(numbers("descriptor", descriptor).map_err(raise)?)
        };
        if let Some(descriptor) = &descriptor {
            self.check_library(descriptor).map_err(raise)?;
        }

        let mut next = self.inner.clone();
        let replan = next.replan(
            &mut |controls: &Vec<f64>| objective.cost(&[&array(controls)]),
            descriptor.as_deref(),
            &mut self.rng,
        );
        let replan = failure.finish(replan)?;
        self.inner = next;

        write(&ReplanOutput::from(&replan))
    }

    /// Checks that the solution that a replan may start from is a whole plan.
    fn check_library(&self, descriptor: &[f64]) -> Result<(), String> {
        let config = &self.inner.config;
        let expected = config.steps * config.controls;
        let nearest = self
            .inner
            .library
            .nearest(descriptor, config.library_radius);

        ensure(
            nearest.is_none_or(|(_, solution)| {
                solution.len() == expected && solution.iter().all(|x| x.is_finite())
            }),
            &format!("the library has a solution that is not a plan of {expected} values"),
        )
    }
}
