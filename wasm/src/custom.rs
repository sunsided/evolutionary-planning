//! Genomes of any kind, with the operators as JavaScript functions.

use std::cell::RefCell;
use std::fmt;
use std::rc::Rc;

use evolutionary_planning::operators::{Crossover, Initializer, Mutation, Repair};
use evolutionary_planning::{SplitMix64, unit_f64};
use js_sys::{Array, Object, Reflect};
use rand_core::Rng;
use wasm_bindgen::prelude::*;

use crate::bridge::error;
use crate::callback::{Callback, Failure};
use crate::genome::Genome;

/// A replacement for `Math.random` that the seed of a run decides: the `random` argument of
/// the caller's functions.
#[derive(Clone)]
pub struct JsRandom {
    /// What the function draws from.
    rng: Rc<RefCell<SplitMix64>>,
    /// The function.
    function: Rc<Closure<dyn FnMut() -> f64>>,
}

impl fmt::Debug for JsRandom {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("JsRandom").finish_non_exhaustive()
    }
}

impl Default for JsRandom {
    fn default() -> Self {
        let rng = Rc::new(RefCell::new(SplitMix64::new(0)));
        let shared = Rc::clone(&rng);
        let function = Closure::new(move || unit_f64(&mut *shared.borrow_mut()));

        Self {
            rng,
            function: Rc::new(function),
        }
    }
}

impl JsRandom {
    /// The function, which continues from one number of `rng`.
    pub fn function<R: Rng + ?Sized>(&self, rng: &mut R) -> &JsValue {
        *self.rng.borrow_mut() = SplitMix64::new(rng.next_u64());

        (*self.function).as_ref()
    }
}

/// The caller's operators.
#[derive(Debug, Clone)]
pub struct CustomSpace {
    /// `create(random)` returns a new genome.
    create: Callback,
    /// `crossover(a, b, random)` returns two children.
    crossover: Option<Callback>,
    /// `mutate(genome, random)` returns a changed copy.
    mutate: Option<Callback>,
    /// `repair(genome, random)` returns a valid copy.
    repair: Option<Callback>,
    /// The random numbers of these functions.
    random: JsRandom,
}

/// The fields of a [`CustomSpace`].
const FIELDS: [&str; 5] = ["type", "create", "crossover", "mutate", "repair"];

impl CustomSpace {
    /// Reads the functions of the object `value`.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if there is no `create`, or something else that does not belong here.
    pub fn read(value: &JsValue, failure: &Failure) -> Result<Self, JsValue> {
        let keys = Object::keys(value.unchecked_ref::<Object>()).into_iter();
        for key in keys.filter_map(|key| key.as_string()) {
            if !FIELDS.contains(&key.as_str()) {
                return Err(error(&format!("invalid space: unknown field `{key}`")));
            }
        }

        let function = |name: &'static str| -> Result<Option<Callback>, JsValue> {
            let function = Reflect::get(value, &name.into())?;
            if function.is_undefined() {
                return Ok(None);
            }

            Callback::new(name, &function, failure).map(Some)
        };

        Ok(Self {
            create: function("create")?
                .ok_or_else(|| error("invalid space: missing field `create`"))?,
            crossover: function("crossover")?,
            mutate: function("mutate")?,
            repair: function("repair")?,
            random: JsRandom::default(),
        })
    }

    /// Replaces `genome` by what `function` makes of it.
    fn apply<R: Rng + ?Sized>(
        &self,
        function: Option<&Callback>,
        genome: &mut Genome,
        rng: &mut R,
    ) {
        let Some(function) = function else {
            return;
        };

        let arguments = [&genome.to_js(), self.random.function(rng)];
        if let Some(changed) = function.call(&arguments, defined) {
            *genome = Genome::Custom(changed);
        }
    }
}

/// Accepts every genome but `undefined`, which is a forgotten `return`.
fn defined(value: JsValue) -> Result<JsValue, String> {
    if value.is_undefined() {
        return Err("expected a genome, got undefined".into());
    }

    Ok(value)
}

/// Reads the two children of a crossover.
fn children(value: JsValue) -> Result<[Genome; 2], String> {
    let children = value.dyn_into::<Array>().unwrap_or_default();
    if children.length() != 2 {
        return Err("expected an array of two genomes".into());
    }

    Ok([
        Genome::Custom(defined(children.get(0))?),
        Genome::Custom(defined(children.get(1))?),
    ])
}

impl Initializer<Genome> for CustomSpace {
    fn initialize<R: Rng + ?Sized>(&mut self, rng: &mut R) -> Genome {
        let genome = self.create.call(&[self.random.function(rng)], defined);

        // After a failure the run ends without a look at this genome.
        Genome::Custom(genome.unwrap_or_default())
    }
}

impl Crossover<Genome> for CustomSpace {
    fn crossover<R: Rng + ?Sized>(&mut self, a: &Genome, b: &Genome, rng: &mut R) -> [Genome; 2] {
        self.crossover
            .as_ref()
            .and_then(|crossover| {
                let arguments = [&a.to_js(), &b.to_js(), self.random.function(rng)];

                crossover.call(&arguments, children)
            })
            .unwrap_or_else(|| [a.clone(), b.clone()])
    }
}

impl Mutation<Genome> for CustomSpace {
    fn mutate<R: Rng + ?Sized>(&mut self, genome: &mut Genome, rng: &mut R) {
        self.apply(self.mutate.as_ref(), genome, rng);
    }
}

impl Repair<Genome> for CustomSpace {
    fn repair<R: Rng + ?Sized>(&mut self, genome: &mut Genome, rng: &mut R) {
        self.apply(self.repair.as_ref(), genome, rng);
    }
}
