//! Comparing several objectives: domination, hypervolume, reference points and the class
//! [`ParetoArchive`].

use evolutionary_planning::pareto;
use js_sys::{Array, Reflect};
use serde::Serialize;
use wasm_bindgen::JsCast;
use wasm_bindgen::prelude::*;

use crate::bridge::{array, ensure, error, numbers, raise, read, rows, write};

/// Reads points with one value per objective.
fn read_points(name: &str, value: &JsValue) -> Result<Vec<Vec<f64>>, String> {
    let points: &Array = value
        .dyn_ref()
        .ok_or_else(|| format!("{name} must be an array of points"))?;
    let points = points
        .iter()
        .map(|point| numbers(name, &point))
        .collect::<Result<Vec<_>, _>>()?;
    ensure(
        points.windows(2).all(|pair| pair[0].len() == pair[1].len()),
        &format!("{name} must all have the same number of objectives"),
    )?;

    Ok(points)
}

/// Reads two points that can be compared.
fn read_pair(a: &JsValue, b: &JsValue) -> Result<(Vec<f64>, Vec<f64>), JsValue> {
    let a = numbers("a", a).map_err(raise)?;
    let b = numbers("b", b).map_err(raise)?;
    ensure(
        a.len() == b.len(),
        "a and b must have the same number of objectives",
    )
    .map_err(raise)?;

    Ok((a, b))
}

/// See [`pareto::dominates`].
///
/// # Errors
///
/// Throws unless both points have the same number of objectives.
#[wasm_bindgen(skip_typescript)]
pub fn dominates(a: &JsValue, b: &JsValue) -> Result<bool, JsValue> {
    let (a, b) = read_pair(a, b)?;

    Ok(pareto::dominates(&a, &b))
}

/// See [`pareto::constrained_dominates`].
///
/// # Errors
///
/// Throws unless both points have the same number of objectives.
#[wasm_bindgen(js_name = constrainedDominates, skip_typescript)]
pub fn constrained_dominates(
    a: &JsValue,
    violation_a: f64,
    b: &JsValue,
    violation_b: f64,
) -> Result<bool, JsValue> {
    let (a, b) = read_pair(a, b)?;

    Ok(pareto::constrained_dominates(
        &a,
        violation_a,
        &b,
        violation_b,
    ))
}

/// See [`pareto::non_dominated_sort`].
///
/// # Errors
///
/// Throws if an argument is invalid.
#[wasm_bindgen(js_name = nonDominatedSort, skip_typescript)]
pub fn non_dominated_sort(points: &JsValue, violations: &JsValue) -> Result<JsValue, JsValue> {
    let points = read_points("points", points).map_err(raise)?;
    let violations = if violations.is_undefined() {
        vec![0.0; points.len()]
    } else {
        numbers("violations", violations).map_err(raise)?
    };
    ensure(
        violations.len() == points.len(),
        "violations must hold one number per point",
    )
    .map_err(raise)?;

    write(&pareto::non_dominated_sort(&points, &violations))
}

/// See [`pareto::non_dominated`].
///
/// # Errors
///
/// Throws if the points are invalid.
#[wasm_bindgen(js_name = nonDominated, skip_typescript)]
pub fn non_dominated(points: &JsValue) -> Result<JsValue, JsValue> {
    let points = read_points("points", points).map_err(raise)?;

    write(&pareto::non_dominated(&points))
}

/// See [`pareto::crowding_distance`].
///
/// # Errors
///
/// Throws if the points are invalid or the front has a wrong index.
#[wasm_bindgen(js_name = crowdingDistance, skip_typescript)]
pub fn crowding_distance(points: &JsValue, front: &JsValue) -> Result<Array, JsValue> {
    let points = read_points("points", points).map_err(raise)?;
    let front: Vec<usize> = read("front", front)?;
    ensure(
        front.iter().all(|&index| index < points.len()),
        "front must hold indices into points",
    )
    .map_err(raise)?;

    Ok(array(&pareto::crowding_distance(&points, &front)))
}

/// See [`pareto::hypervolume()`].
///
/// # Errors
///
/// Throws if the points do not have the objectives of the reference.
#[wasm_bindgen(skip_typescript)]
pub fn hypervolume(points: &JsValue, reference: &JsValue) -> Result<f64, JsValue> {
    let points = read_points("points", points).map_err(raise)?;
    let reference = numbers("reference", reference).map_err(raise)?;
    ensure(
        !reference.is_empty() && points.first().is_none_or(|p| p.len() == reference.len()),
        "reference must have one value per objective",
    )
    .map_err(raise)?;

    Ok(pareto::hypervolume(&points, &reference))
}

/// See [`pareto::das_dennis`].
///
/// # Errors
///
/// Throws unless both arguments are at least 1.
#[wasm_bindgen(js_name = dasDennis, skip_typescript)]
pub fn das_dennis(objectives: usize, divisions: usize) -> Result<Array, JsValue> {
    ensure(
        objectives > 0 && divisions > 0,
        "dasDennis needs at least one objective and one division",
    )
    .map_err(raise)?;

    Ok(rows(&pareto::das_dennis(objectives, divisions)))
}

/// See [`pareto::two_layer`].
///
/// # Errors
///
/// Throws unless all arguments are at least 1.
#[wasm_bindgen(js_name = twoLayer, skip_typescript)]
pub fn two_layer(objectives: usize, outer: usize, inner: usize) -> Result<Array, JsValue> {
    ensure(
        objectives > 0 && outer > 0 && inner > 0,
        "twoLayer needs at least one objective and one division per layer",
    )
    .map_err(raise)?;

    Ok(rows(&pareto::two_layer(objectives, outer, inner)))
}

/// The best compromises seen so far.
#[derive(Debug)]
#[wasm_bindgen(skip_typescript)]
pub struct ParetoArchive {
    /// The members, with whatever the caller calls a genome.
    inner: pareto::ParetoArchive<JsValue>,
    /// The number of objectives, once the first point is known.
    objectives: Option<usize>,
}

#[wasm_bindgen]
impl ParetoArchive {
    /// See [`pareto::ParetoArchive::new`].
    ///
    /// # Errors
    ///
    /// Throws if the capacity is zero.
    #[wasm_bindgen(constructor)]
    pub fn new(capacity: Option<usize>) -> Result<Self, JsValue> {
        if capacity == Some(0) {
            return Err(error("capacity must be at least 1"));
        }

        Ok(Self {
            inner: pareto::ParetoArchive::new(capacity),
            objectives: None,
        })
    }

    /// See [`pareto::ParetoArchive::insert`].
    ///
    /// # Errors
    ///
    /// Throws unless every point has the same number of objectives.
    pub fn insert(
        &mut self,
        genome: JsValue,
        objectives: &JsValue,
        violation: Option<f64>,
    ) -> Result<bool, JsValue> {
        let objectives = numbers("objectives", objectives).map_err(raise)?;
        let expected = self.objectives.unwrap_or(objectives.len());
        ensure(
            objectives.len() == expected,
            &format!("expected {expected} objectives, got {}", objectives.len()),
        )
        .map_err(raise)?;
        self.objectives = Some(expected);

        Ok(self
            .inner
            .insert(genome, objectives, violation.unwrap_or_default()))
    }

    /// See [`pareto::ParetoArchive::members`].
    ///
    /// # Errors
    ///
    /// Never throws.
    #[wasm_bindgen(getter)]
    pub fn members(&self) -> Result<Array, JsValue> {
        /// The fields that are plain data.
        #[derive(Debug, Clone, Copy, Serialize)]
        struct Member<'a> {
            /// The costs.
            objectives: &'a [f64],
            /// How far the genome is from being valid.
            violation: f64,
        }

        self.inner
            .members()
            .iter()
            .map(|member| {
                let output = write(&Member {
                    objectives: &member.objectives,
                    violation: member.violation,
                })?;
                Reflect::set(&output, &"genome".into(), &member.genome)?;

                Ok(output)
            })
            .collect()
    }
}
