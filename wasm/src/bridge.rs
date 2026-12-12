//! Moving values between JavaScript and Rust: [`read`] for options and other small data,
//! [`write`] for results, [`array`] and [`costs`] for numbers.

use js_sys::{Array, Float64Array, JSON};
use serde::Serialize;
use serde::de::DeserializeOwned;
use wasm_bindgen::JsCast;
use wasm_bindgen::prelude::*;

use crate::callback::kind;

/// Turns a panic, which is a bug in the library, into a JavaScript exception with the
/// message instead of a bare `unreachable`.
#[wasm_bindgen(start)]
fn start() {
    std::panic::set_hook(Box::new(|info| {
        wasm_bindgen::throw_str(&format!("bug in evolutionary-planning: {info}"))
    }));
}

/// A JavaScript `Error` with `message`.
#[must_use]
pub fn error(message: &str) -> JsValue {
    js_sys::Error::new(message).into()
}

/// Turns a message into a JavaScript `Error`, for `map_err`.
#[must_use]
#[expect(clippy::needless_pass_by_value, reason = "the signature of map_err")]
pub fn raise(message: String) -> JsValue {
    error(&message)
}

/// Fails with `message` unless `condition` holds.
///
/// # Errors
///
/// Returns `message` if the condition does not hold.
pub fn ensure(condition: bool, message: &str) -> Result<(), String> {
    if condition {
        Ok(())
    } else {
        Err(message.into())
    }
}

/// Reads `value` as a `T`. `name` is the argument's name for the error message.
///
/// # Errors
///
/// Returns an `Error` if `value` is not what `T` expects.
pub fn read<T: DeserializeOwned>(name: &str, value: &JsValue) -> Result<T, JsValue> {
    // JSON would turn `NaN` into `null` and leave functions out, and both would go unnoticed.
    // As strings they end in an error that names them.
    let visible = Closure::<dyn Fn(JsValue, JsValue) -> JsValue>::new(|_, value: JsValue| {
        if value.is_function() {
            return "a function".into();
        }

        match value.as_f64() {
            Some(number) if number.is_nan() => "NaN".into(),
            Some(f64::INFINITY) => "Infinity".into(),
            Some(f64::NEG_INFINITY) => "-Infinity".into(),
            _ => value,
        }
    });
    let text = JSON::stringify_with_replacer(value, visible.as_ref())?.as_string();

    serde_json::from_str(text.as_deref().unwrap_or("null"))
        .map_err(|e| error(&format!("invalid {name}: {e}")))
}

/// Writes `value` as a plain JavaScript value. Infinities stay infinite.
///
/// # Errors
///
/// Returns an `Error` if `value` has no JavaScript form.
pub fn write(value: &(impl Serialize + ?Sized)) -> Result<JsValue, JsValue> {
    value
        .serialize(&serde_wasm_bindgen::Serializer::json_compatible())
        .map_err(JsValue::from)
}

/// `values` as an array of numbers.
#[must_use]
pub fn array(values: &[f64]) -> Array {
    // Two calls into JavaScript, however long the array is.
    Array::from(&Float64Array::from(values))
}

/// `rows` as an array of arrays.
#[must_use]
pub fn rows(rows: &[Vec<f64>]) -> Array {
    rows.iter().map(|row| array(row)).collect()
}

/// Reads an array of numbers, which may be infinite or `NaN`. `name` says what it is for the
/// error message.
///
/// # Errors
///
/// Returns a message if `value` is not an array of numbers.
pub fn numbers(name: &str, value: &JsValue) -> Result<Vec<f64>, String> {
    if let Some(typed) = value.dyn_ref::<Float64Array>() {
        return Ok(typed.to_vec());
    }

    let array: &Array = value
        .dyn_ref()
        .ok_or_else(|| format!("{name} must be an array of numbers"))?;

    array
        .iter()
        .map(|item| {
            item.as_f64()
                .ok_or_else(|| format!("{name} must be an array of numbers, found {}", kind(&item)))
        })
        .collect()
}

/// Reads one cost for each of `expected` candidates.
///
/// # Errors
///
/// Returns an `Error` if `value` is not an array of that many numbers.
pub fn costs(value: &JsValue, expected: usize) -> Result<Vec<f64>, JsValue> {
    let costs = numbers("costs", value).map_err(raise)?;
    if costs.len() != expected {
        let found = costs.len();
        return Err(error(&format!(
            "expected one cost per candidate, {expected} in all, got {found}"
        )));
    }

    Ok(costs)
}
