//! Test problems with known optima, to try the algorithms on.

mod intersection;

use evolutionary_planning::MultiObjective;
use evolutionary_planning::operators::permutation::is_permutation;
use evolutionary_planning::problems::multi::{
    Dtlz, DtlzKind, Knapsack as InnerKnapsack, Lotz, Schaffer, Zdt,
};
use evolutionary_planning::problems::single;
use js_sys::Array;
use serde::Serialize;
use wasm_bindgen::prelude::*;

use crate::bridge::{array, ensure, numbers, raise, read, write};
use crate::options::read_seed;

/// Reads the argument `x`.
fn read_x(value: &JsValue) -> Result<Vec<f64>, JsValue> {
    numbers("x", value).map_err(raise)
}

/// See [`single::sphere`].
///
/// # Errors
///
/// Throws unless `x` is an array of numbers.
#[wasm_bindgen(skip_typescript)]
pub fn sphere(x: &JsValue) -> Result<f64, JsValue> {
    Ok(single::sphere(&read_x(x)?))
}

/// See [`single::ellipsoid`].
///
/// # Errors
///
/// Throws unless `x` is an array of numbers.
#[wasm_bindgen(skip_typescript)]
pub fn ellipsoid(x: &JsValue) -> Result<f64, JsValue> {
    Ok(single::ellipsoid(&read_x(x)?))
}

/// See [`single::rosenbrock`].
///
/// # Errors
///
/// Throws unless `x` is an array of numbers.
#[wasm_bindgen(skip_typescript)]
pub fn rosenbrock(x: &JsValue) -> Result<f64, JsValue> {
    Ok(single::rosenbrock(&read_x(x)?))
}

/// See [`single::rastrigin`].
///
/// # Errors
///
/// Throws unless `x` is an array of numbers.
#[wasm_bindgen(skip_typescript)]
pub fn rastrigin(x: &JsValue) -> Result<f64, JsValue> {
    Ok(single::rastrigin(&read_x(x)?))
}

/// See [`single::one_max`].
///
/// # Errors
///
/// Throws unless `bits` is an array of booleans.
#[wasm_bindgen(js_name = oneMax, skip_typescript)]
pub fn one_max(bits: &JsValue) -> Result<f64, JsValue> {
    Ok(single::one_max(&read::<Vec<bool>>("bits", bits)?))
}

/// See [`single::leading_ones`].
///
/// # Errors
///
/// Throws unless `bits` is an array of booleans.
#[wasm_bindgen(js_name = leadingOnes, skip_typescript)]
pub fn leading_ones(bits: &JsValue) -> Result<f64, JsValue> {
    Ok(single::leading_ones(&read::<Vec<bool>>("bits", bits)?))
}

/// Cities and the length of a tour through them.
#[derive(Debug)]
#[wasm_bindgen(skip_typescript)]
pub struct Tour {
    /// The cities.
    inner: single::Tour,
}

#[wasm_bindgen]
impl Tour {
    /// A problem with the given cities.
    ///
    /// # Errors
    ///
    /// Throws unless every city is a pair of numbers.
    #[wasm_bindgen(constructor)]
    pub fn new(cities: &JsValue) -> Result<Self, JsValue> {
        Ok(Self {
            inner: single::Tour {
                cities: read("cities", cities)?,
            },
        })
    }

    /// See [`single::Tour::circle`].
    #[must_use]
    pub fn circle(count: usize) -> Self {
        Self {
            inner: single::Tour::circle(count),
        }
    }

    /// See [`single::Tour::circle_optimum`].
    #[wasm_bindgen(js_name = circleOptimum)]
    #[must_use]
    pub fn circle_optimum(count: usize) -> f64 {
        single::Tour::circle_optimum(count)
    }

    /// See [`single::Tour::cities`].
    ///
    /// # Errors
    ///
    /// Never throws.
    #[wasm_bindgen(getter)]
    pub fn cities(&self) -> Result<JsValue, JsValue> {
        write(&self.inner.cities)
    }

    /// See [`single::Tour::length`].
    ///
    /// # Errors
    ///
    /// Throws unless `order` visits every city once.
    pub fn length(&self, order: &JsValue) -> Result<f64, JsValue> {
        let order: Vec<usize> = read("order", order)?;
        ensure(
            order.len() == self.inner.cities.len() && is_permutation(&order),
            "order must visit every city once",
        )
        .map_err(raise)?;

        Ok(self.inner.length(&order))
    }
}

/// Evaluates a problem with several objectives that has no constraints.
fn objectives<G>(problem: &mut impl MultiObjective<G>, genome: &G) -> Array {
    let mut costs = vec![0.0; problem.objectives()];
    problem.evaluate(genome, &mut costs);

    array(&costs)
}

/// See [`Schaffer`].
///
/// # Errors
///
/// Throws unless `x` has a number.
#[wasm_bindgen(skip_typescript)]
pub fn schaffer(x: &JsValue) -> Result<Array, JsValue> {
    let x = read_x(x)?;
    ensure(!x.is_empty(), "x needs at least one value").map_err(raise)?;

    Ok(objectives(&mut Schaffer, &x))
}

/// See [`Zdt`].
///
/// # Errors
///
/// Throws unless `x` has a number and `problem` is 1, 2 or 3.
#[wasm_bindgen(skip_typescript)]
pub fn zdt(problem: u32, x: &JsValue) -> Result<Array, JsValue> {
    let x = read_x(x)?;
    ensure(!x.is_empty(), "x needs at least one value").map_err(raise)?;

    Ok(objectives(&mut zdt_of(problem)?, &x))
}

/// See [`Zdt::front`].
///
/// # Errors
///
/// Throws unless `problem` is 1, 2 or 3.
#[wasm_bindgen(js_name = zdtFront, skip_typescript)]
pub fn zdt_front(problem: u32, f1: f64) -> Result<f64, JsValue> {
    Ok(zdt_of(problem)?.front(f1))
}

/// The ZDT problem with the given number.
fn zdt_of(problem: u32) -> Result<Zdt, JsValue> {
    match problem {
        1 => Ok(Zdt::Zdt1),
        2 => Ok(Zdt::Zdt2),
        3 => Ok(Zdt::Zdt3),
        _ => Err(raise(format!("there is no ZDT{problem} here, only 1 to 3"))),
    }
}

/// See [`Dtlz`].
///
/// # Errors
///
/// Throws unless `problem` is 1 or 2, with at least two objectives and as many values.
#[wasm_bindgen(skip_typescript)]
pub fn dtlz(problem: u32, objective_count: usize, x: &JsValue) -> Result<Array, JsValue> {
    let x = read_x(x)?;
    let kind = match problem {
        1 => DtlzKind::Dtlz1,
        2 => DtlzKind::Dtlz2,
        _ => {
            return Err(raise(format!(
                "there is no DTLZ{problem} here, only 1 and 2"
            )));
        }
    };
    ensure(
        objective_count >= 2 && x.len() >= objective_count,
        "dtlz needs at least two objectives and as many values",
    )
    .map_err(raise)?;

    Ok(objectives(
        &mut Dtlz {
            kind,
            objectives: objective_count,
        },
        &x,
    ))
}

/// See [`Lotz`].
///
/// # Errors
///
/// Throws unless `bits` is an array of booleans.
#[wasm_bindgen(skip_typescript)]
pub fn lotz(bits: &JsValue) -> Result<Array, JsValue> {
    Ok(objectives(&mut Lotz, &read::<Vec<bool>>("bits", bits)?))
}

/// Items with two values each and a weight limit.
#[derive(Debug)]
#[wasm_bindgen(skip_typescript)]
pub struct Knapsack {
    /// The problem.
    inner: InnerKnapsack,
}

/// The costs of a selection of items.
#[derive(Debug, Clone, Copy, Serialize)]
struct AssessmentOutput {
    /// The negated values.
    objectives: [f64; 2],
    /// The excess weight.
    violation: f64,
}

#[wasm_bindgen]
impl Knapsack {
    /// A problem with the given `[weight, value1, value2]` per item.
    ///
    /// # Errors
    ///
    /// Throws unless the items are triples of whole numbers with a total weight below 2^32.
    #[wasm_bindgen(constructor)]
    pub fn new(items: &JsValue, capacity: u32) -> Result<Self, JsValue> {
        let items: Vec<(u32, u32, u32)> = read("items", items)?;
        let total = |part: fn(&(u32, u32, u32)) -> u32| {
            items
                .iter()
                .try_fold(0_u32, |sum, item| sum.checked_add(part(item)))
        };
        ensure(
            [total(|i| i.0), total(|i| i.1), total(|i| i.2)]
                .iter()
                .all(Option::is_some),
            "the weights and the values must each sum to less than 2^32",
        )
        .map_err(raise)?;

        Ok(Self {
            inner: InnerKnapsack { items, capacity },
        })
    }

    /// See [`InnerKnapsack::generate`].
    ///
    /// # Errors
    ///
    /// Throws unless `seed` is a whole number and there are at most a million items.
    pub fn generate(count: usize, seed: &JsValue) -> Result<Self, JsValue> {
        ensure(count <= 1_000_000, "there are more than a million items").map_err(raise)?;

        Ok(Self {
            inner: InnerKnapsack::generate(count, read_seed(seed)?),
        })
    }

    /// See [`InnerKnapsack::items`].
    ///
    /// # Errors
    ///
    /// Never throws.
    #[wasm_bindgen(getter)]
    pub fn items(&self) -> Result<JsValue, JsValue> {
        write(&self.inner.items)
    }

    /// See [`InnerKnapsack::capacity`].
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn capacity(&self) -> u32 {
        self.inner.capacity
    }

    /// See [`InnerKnapsack::assess`].
    ///
    /// # Errors
    ///
    /// Throws unless `take` has one boolean per item.
    pub fn assess(&self, take: &JsValue) -> Result<JsValue, JsValue> {
        let take: Vec<bool> = read("take", take)?;
        ensure(
            take.len() == self.inner.items.len(),
            "take must hold one boolean per item",
        )
        .map_err(raise)?;
        let (objectives, violation) = self.inner.assess(&take);

        write(&AssessmentOutput {
            objectives,
            violation,
        })
    }
}
