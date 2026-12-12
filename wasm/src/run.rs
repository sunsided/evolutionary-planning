//! What every run needs from the caller: a budget with a time limit, an observer and the
//! random generator.

use evolutionary_planning::{Budget, Event, Limits, Observer, SplitMix64, Stats};
use wasm_bindgen::JsValue;
use wasm_bindgen::prelude::*;

use crate::bridge::write;
use crate::callback::{Callback, Failure};
use crate::options::RunOptions;
use crate::output::EventOutput;

#[wasm_bindgen]
extern "C" {
    /// Milliseconds on a clock that never goes back. In browsers, workers and Node.
    #[wasm_bindgen(js_namespace = performance)]
    fn now() -> f64;
}

/// The surroundings of one run.
#[derive(Debug)]
pub struct Run {
    /// When to stop.
    pub budget: RunBudget,
    /// Where the events go.
    pub observer: RunObserver,
    /// The source of all randomness.
    pub rng: SplitMix64,
    /// The first error of a callback.
    pub failure: Failure,
}

impl From<RunOptions> for Run {
    /// The time starts now.
    fn from(options: RunOptions) -> Self {
        Self {
            budget: RunBudget {
                limits: options.limits,
                deadline: options.timeout_ms.map(|timeout| now() + timeout),
                failure: options.failure.clone(),
            },
            observer: RunObserver(options.on_event),
            rng: SplitMix64::new(options.seed),
            failure: options.failure,
        }
    }
}

/// The limits of a run. A failed callback ends it too.
#[derive(Debug)]
pub struct RunBudget {
    /// The limits on the counters.
    limits: Limits,
    /// When the time is up.
    deadline: Option<f64>,
    /// Set by a callback that failed.
    failure: Failure,
}

impl Budget<Stats> for RunBudget {
    fn exhausted(&mut self, stats: &Stats) -> bool {
        self.failure.happened()
            || self.limits.exhausted(stats)
            || self.deadline.is_some_and(|deadline| now() >= deadline)
    }
}

/// Passes the events on to a JavaScript function, if there is one.
#[derive(Debug)]
pub struct RunObserver(Option<Callback>);

impl Observer for RunObserver {
    fn observe(&mut self, event: Event) {
        let Self(Some(callback)) = self else {
            return;
        };

        // An event that these bindings do not know yet is not worth an error.
        let Some(event) = EventOutput::new(event) else {
            return;
        };

        if let Ok(value) = write(&event) {
            callback.call(&[&value], |_: JsValue| Ok(()));
        }
    }
}
