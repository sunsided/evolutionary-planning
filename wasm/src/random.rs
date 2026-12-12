//! The random generator of the library as the class [`Random`].

use evolutionary_planning::{SplitMix64, below, chance, standard_normal, uniform, unit_f64};
use wasm_bindgen::prelude::*;

use crate::bridge::{ensure, raise, read};
use crate::options::read_seed;

/// A seeded random generator.
#[derive(Debug)]
#[wasm_bindgen(skip_typescript)]
pub struct Random {
    /// The generator.
    rng: SplitMix64,
}

#[wasm_bindgen]
impl Random {
    /// See [`SplitMix64::new`].
    ///
    /// # Errors
    ///
    /// Throws unless `seed` is a whole number.
    #[wasm_bindgen(constructor)]
    pub fn new(seed: &JsValue) -> Result<Self, JsValue> {
        Ok(Self {
            rng: SplitMix64::new(read_seed(seed)?),
        })
    }

    /// See [`SplitMix64::fork`].
    ///
    /// # Errors
    ///
    /// Throws unless `stream` is a whole number.
    pub fn fork(&self, stream: &JsValue) -> Result<Self, JsValue> {
        Ok(Self {
            rng: self.rng.fork(read("stream", stream)?),
        })
    }

    /// See [`unit_f64`].
    #[wasm_bindgen(js_name = next)]
    pub fn next_unit(&mut self) -> f64 {
        unit_f64(&mut self.rng)
    }

    /// See [`uniform`].
    pub fn uniform(&mut self, low: f64, high: f64) -> f64 {
        uniform(&mut self.rng, low, high)
    }

    /// See [`standard_normal`].
    pub fn normal(&mut self) -> f64 {
        standard_normal(&mut self.rng)
    }

    /// See [`below`].
    ///
    /// # Errors
    ///
    /// Throws unless `count` is at least 1.
    pub fn below(&mut self, count: usize) -> Result<usize, JsValue> {
        ensure(count > 0, "count must be at least 1").map_err(raise)?;

        Ok(below(&mut self.rng, count))
    }

    /// See [`chance`].
    pub fn chance(&mut self, probability: f64) -> bool {
        chance(&mut self.rng, probability)
    }
}
