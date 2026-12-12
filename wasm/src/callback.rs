//! Calling JavaScript functions while an algorithm runs.
//!
//! The algorithms cannot fail in the middle, but a function can throw or return nonsense.
//! [`Failure`] keeps the first such error; the run then stops, or ends without calling
//! anything again, and the binding throws the error.

use std::cell::RefCell;
use std::rc::Rc;

use js_sys::Function;
use wasm_bindgen::{JsCast, JsValue};

use crate::bridge::error;

/// The first error of the callbacks of one run. Clones share it.
#[derive(Debug, Clone, Default)]
pub struct Failure(Rc<RefCell<Option<JsValue>>>);

impl Failure {
    /// Whether a callback failed.
    #[must_use]
    pub fn happened(&self) -> bool {
        self.0.borrow().is_some()
    }

    /// The value of `result`, or `None` after keeping its error.
    pub fn catch<T>(&self, result: Result<T, JsValue>) -> Option<T> {
        match result {
            Ok(value) => Some(value),
            Err(error) => {
                self.0.borrow_mut().get_or_insert(error);

                None
            }
        }
    }

    /// Returns `value` unless a callback failed.
    ///
    /// # Errors
    ///
    /// Returns the first error of a callback.
    pub fn finish<T>(&self, value: T) -> Result<T, JsValue> {
        match self.0.borrow_mut().take() {
            Some(error) => Err(error),
            None => Ok(value),
        }
    }
}

/// A JavaScript function that an algorithm calls.
#[derive(Debug, Clone)]
pub struct Callback {
    /// What the function is for, for the error messages.
    name: &'static str,
    /// The function.
    function: Function,
    /// Where its errors go.
    failure: Failure,
}

impl Callback {
    /// Wraps the argument `value`.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if `value` is not a function.
    pub fn new(name: &'static str, value: &JsValue, failure: &Failure) -> Result<Self, JsValue> {
        let function = value
            .dyn_ref::<Function>()
            .ok_or_else(|| error(&format!("{name} must be a function")))?;

        Ok(Self {
            name,
            function: function.clone(),
            failure: failure.clone(),
        })
    }

    /// Calls the function and converts what it returns; `None` if this or an earlier call
    /// failed.
    pub fn call<T>(
        &self,
        arguments: &[&JsValue],
        convert: impl FnOnce(JsValue) -> Result<T, String>,
    ) -> Option<T> {
        if self.failure.happened() {
            return None;
        }

        let array = arguments.iter().copied().collect::<js_sys::Array>();
        let returned = self.function.apply(&JsValue::UNDEFINED, &array);
        let value = self.failure.catch(returned)?;
        let converted = convert(value)
            .map_err(|message| error(&format!("{} returned a wrong value: {message}", self.name)));

        self.failure.catch(converted)
    }

    /// Calls the function for a cost; infinite if a call failed.
    #[must_use]
    pub fn cost(&self, arguments: &[&JsValue]) -> f64 {
        self.call(arguments, number).unwrap_or(f64::INFINITY)
    }
}

/// Reads a number. `NaN` is one: it stands for a candidate that has no cost.
///
/// # Errors
///
/// Returns a message for anything else, such as the `undefined` of a missing `return`.
#[expect(
    clippy::needless_pass_by_value,
    reason = "a converter of Callback::call"
)]
pub fn number(value: JsValue) -> Result<f64, String> {
    value
        .as_f64()
        .ok_or_else(|| format!("expected a number, got {}", kind(&value)))
}

/// What `typeof` says about `value`, for error messages.
#[must_use]
pub fn kind(value: &JsValue) -> String {
    value.js_typeof().as_string().unwrap_or_default()
}
