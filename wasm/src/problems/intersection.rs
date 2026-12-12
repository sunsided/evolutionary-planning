//! Robots that cross an intersection, as the class [`Intersection`].

use evolutionary_planning::Objective;
use evolutionary_planning::problems::intersection::{Block, Intersection as Inner, Point, Robot};
use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;

use crate::bridge::{ensure, numbers, raise, read, write};

/// The JSON form of a scene.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SceneJson {
    /// The reference path of every robot.
    robots: Vec<Vec<Point>>,
    /// The buildings.
    blocks: Vec<BlockJson>,
    /// See [`Inner::safety`].
    safety: f64,
    /// See [`Inner::parameter_bounds`].
    parameter_bounds: [Point; 2],
    /// See [`Inner::time_cost`].
    time_cost: f64,
}

/// The JSON form of a [`Block`].
#[derive(Debug, Clone, Copy, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct BlockJson {
    /// The lower left corner.
    min: Point,
    /// The upper right corner.
    max: Point,
}

impl SceneJson {
    /// Checks the scene.
    fn check(self) -> Result<Inner, String> {
        ensure(!self.robots.is_empty(), "the scene has no robots")?;
        ensure(
            self.robots.iter().all(|path| path.len() >= 2),
            "every robot needs a path with a start and a goal",
        )?;
        ensure(
            self.safety >= 0.0 && self.time_cost >= 0.0,
            "safety and timeCost must not be negative",
        )?;
        ensure(
            self.parameter_bounds.iter().all(|(low, high)| low <= high),
            "parameterBounds must be in order",
        )?;
        // The first parameter is the distance between two points on a path.
        ensure(
            self.parameter_bounds[0].0 > 0.0,
            "the first of parameterBounds must be positive",
        )?;

        Ok(Inner {
            robots: self
                .robots
                .into_iter()
                .map(|reference| Robot { reference })
                .collect(),
            blocks: self
                .blocks
                .into_iter()
                .map(|BlockJson { min, max }| Block { min, max })
                .collect(),
            safety: self.safety,
            parameter_bounds: self.parameter_bounds,
            time_cost: self.time_cost,
        })
    }
}

impl From<&Inner> for SceneJson {
    fn from(scene: &Inner) -> Self {
        Self {
            robots: scene
                .robots
                .iter()
                .map(|robot| robot.reference.clone())
                .collect(),
            blocks: scene
                .blocks
                .iter()
                .map(|block| BlockJson {
                    min: block.min,
                    max: block.max,
                })
                .collect(),
            safety: scene.safety,
            parameter_bounds: scene.parameter_bounds,
            time_cost: scene.time_cost,
        }
    }
}

/// The box of the parameters.
#[derive(Debug, Clone, Copy, Serialize)]
struct BoundsOutput<'a> {
    /// The lower bounds.
    lower: &'a [f64],
    /// The upper bounds.
    upper: &'a [f64],
}

/// An intersection with robots whose paths have two parameters each.
#[derive(Debug)]
#[wasm_bindgen(skip_typescript)]
pub struct Intersection {
    /// The scene.
    inner: Inner,
}

#[wasm_bindgen]
impl Intersection {
    /// An own scene, in the form of [`Intersection::scene`].
    ///
    /// # Errors
    ///
    /// Throws if the scene is invalid.
    #[wasm_bindgen(constructor)]
    pub fn new(scene: &JsValue) -> Result<Self, JsValue> {
        Ok(Self {
            inner: read::<SceneJson>("scene", scene)?.check().map_err(raise)?,
        })
    }

    /// See [`Inner::crossing`].
    ///
    /// # Errors
    ///
    /// Throws unless there are one to eight robots.
    pub fn crossing(robots: usize) -> Result<Self, JsValue> {
        ensure(
            (1..=8).contains(&robots),
            "the crossing has one to eight robots",
        )
        .map_err(raise)?;

        Ok(Self {
            inner: Inner::crossing(robots),
        })
    }

    /// See [`Inner::turning`].
    ///
    /// # Errors
    ///
    /// Throws unless there are one to twelve robots.
    pub fn turning(robots: usize) -> Result<Self, JsValue> {
        ensure(
            (1..=12).contains(&robots),
            "the turning scene has one to twelve robots",
        )
        .map_err(raise)?;

        Ok(Self {
            inner: Inner::turning(robots),
        })
    }

    /// The robots, the buildings and the settings.
    ///
    /// # Errors
    ///
    /// Never throws.
    #[wasm_bindgen(getter)]
    pub fn scene(&self) -> Result<JsValue, JsValue> {
        write(&SceneJson::from(&self.inner))
    }

    /// See [`Inner::bounds`].
    ///
    /// # Errors
    ///
    /// Never throws.
    #[wasm_bindgen(getter)]
    pub fn bounds(&self) -> Result<JsValue, JsValue> {
        let bounds = self.inner.bounds();

        write(&BoundsOutput {
            lower: bounds.lower(),
            upper: bounds.upper(),
        })
    }

    /// Reads two parameters per robot.
    fn read_x(&self, value: &JsValue) -> Result<Vec<f64>, JsValue> {
        let x = numbers("x", value).map_err(raise)?;
        let expected = 2 * self.inner.robots.len();
        ensure(
            x.len() == expected && x.iter().all(|value| value.is_finite()),
            &format!("x must hold {expected} finite numbers, two per robot"),
        )
        .map_err(raise)?;

        Ok(x)
    }

    /// The cost of the plan for the parameters `x`.
    ///
    /// # Errors
    ///
    /// Throws unless `x` has two numbers per robot.
    pub fn cost(&mut self, x: &JsValue) -> Result<f64, JsValue> {
        let x = self.read_x(x)?;

        Ok(self.inner.evaluate(&x))
    }

    /// See [`Inner::plan`].
    ///
    /// # Errors
    ///
    /// Throws unless `x` has two numbers per robot.
    pub fn plan(&self, x: &JsValue) -> Result<JsValue, JsValue> {
        let x = self.read_x(x)?;

        self.inner
            .plan(&x)
            .map_or(Ok(JsValue::UNDEFINED), |plan| write(&plan))
    }

    /// See [`Inner::trajectory_cost`].
    ///
    /// # Errors
    ///
    /// Throws unless `trajectory` is an array of points.
    #[wasm_bindgen(js_name = trajectoryCost)]
    pub fn trajectory_cost(&self, trajectory: &JsValue) -> Result<f64, JsValue> {
        let trajectory: Vec<Point> = read("trajectory", trajectory)?;

        Ok(self.inner.trajectory_cost(&trajectory))
    }

    /// See [`Inner::collisions`].
    ///
    /// # Errors
    ///
    /// Throws unless `trajectories` is an array of arrays of points.
    pub fn collisions(&self, trajectories: &JsValue) -> Result<usize, JsValue> {
        let trajectories: Vec<Vec<Point>> = read("trajectories", trajectories)?;
        ensure(
            trajectories.iter().all(|trajectory| !trajectory.is_empty()),
            "a trajectory is empty",
        )
        .map_err(raise)?;

        Ok(self.inner.collisions(&trajectories))
    }
}
