//! The local search inside the genetic algorithms, which makes them memetic.

use evolutionary_planning::Individual;
use evolutionary_planning::memetic::{
    Adaptive, HillClimb, Levels, LocalSearch, Memetic, Rosenbrock, Schedule,
};
use rand_core::Rng;
use serde::Deserialize;

use crate::bridge::ensure;
use crate::genome::{Genome, Space};
use crate::operators::AnyMutation;
use crate::operators::mutation::MutationInput;
use crate::options::{positive, probability, set};

/// The JSON form of a [`Memetic`].
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct MemeticInput {
    /// The local search.
    local: LocalInput,
    /// How often and how long it runs.
    #[serde(default)]
    schedule: ScheduleInput,
    /// See [`Memetic::lamarckian`].
    lamarckian: Option<bool>,
}

/// The JSON form of a local search.
#[derive(Debug, Clone, Deserialize)]
#[serde(
    tag = "type",
    rename_all = "camelCase",
    rename_all_fields = "camelCase",
    deny_unknown_fields
)]
enum LocalInput {
    /// See [`HillClimb`].
    HillClimb {
        /// See [`HillClimb::mutation`].
        mutation: Option<MutationInput>,
    },
    /// See [`Rosenbrock`].
    Rosenbrock {
        /// See [`Rosenbrock::initial_step`].
        initial_step: Option<f64>,
        /// See [`Rosenbrock::alpha`].
        alpha: Option<f64>,
        /// See [`Rosenbrock::beta`].
        beta: Option<f64>,
        /// See [`Rosenbrock::min_step`].
        min_step: Option<f64>,
    },
}

/// The JSON form of a [`Schedule`].
#[derive(Debug, Clone, Deserialize)]
#[serde(
    tag = "type",
    rename_all = "camelCase",
    rename_all_fields = "camelCase",
    deny_unknown_fields
)]
enum ScheduleInput {
    /// See [`Schedule::Fixed`].
    Fixed {
        /// The probability of improving a child.
        probability: f64,
        /// The most evaluations per search.
        evaluations: u64,
    },
    /// See [`Schedule::Adaptive`].
    Adaptive {
        /// The numbers of evaluations to choose from.
        intensities: Option<Vec<u64>>,
        /// The probabilities to choose from.
        frequencies: Option<Vec<f64>>,
        /// See [`Adaptive::window`].
        window: Option<u64>,
        /// See [`Adaptive::floor`].
        floor: Option<f64>,
    },
}

impl Default for ScheduleInput {
    /// Adaptive, as [`Memetic::adaptive`].
    fn default() -> Self {
        Self::Adaptive {
            intensities: None,
            frequencies: None,
            window: None,
            floor: None,
        }
    }
}

/// A local search with its schedule.
#[derive(Debug, Clone)]
pub enum AnyMemetic {
    /// See [`HillClimb`].
    Climb(Memetic<HillClimb<AnyMutation>>),
    /// See [`Rosenbrock`].
    Rosenbrock(Memetic<RealRosenbrock>),
}

impl MemeticInput {
    /// Builds the local search for `space`.
    ///
    /// # Errors
    ///
    /// Returns a message if it does not work on the genomes of the space, or a setting is out
    /// of range.
    pub fn build(self, space: &Space) -> Result<AnyMemetic, String> {
        let schedule = self.schedule.build()?;
        let lamarckian = self.lamarckian.unwrap_or(true);

        match self.local {
            LocalInput::HillClimb { mutation } => {
                let mutation = match mutation {
                    Some(mutation) => mutation.build(space)?,
                    None => AnyMutation::usual(space),
                };

                Ok(AnyMemetic::Climb(Memetic {
                    local: HillClimb { mutation },
                    schedule,
                    lamarckian,
                }))
            }
            LocalInput::Rosenbrock {
                initial_step,
                alpha,
                beta,
                min_step,
            } => {
                ensure(
                    matches!(space, Space::Real(_)),
                    "the rosenbrock method needs a space of the type real",
                )?;
                let mut local = Rosenbrock::default();
                set(&mut local.initial_step, initial_step);
                set(&mut local.alpha, alpha);
                set(&mut local.beta, beta);
                set(&mut local.min_step, min_step);
                check_rosenbrock(&local)?;

                Ok(AnyMemetic::Rosenbrock(Memetic {
                    local: RealRosenbrock(local),
                    schedule,
                    lamarckian,
                }))
            }
        }
    }
}

/// Checks the settings of the Rosenbrock method.
fn check_rosenbrock(local: &Rosenbrock) -> Result<(), String> {
    positive("initialStep", local.initial_step)?;
    positive("minStep", local.min_step)?;
    ensure(local.alpha > 1.0, "option alpha must be above 1")?;

    ensure(
        local.beta > 0.0 && local.beta < 1.0,
        "option beta must be between 0 and 1",
    )
}

impl ScheduleInput {
    /// Builds the schedule.
    fn build(self) -> Result<Schedule, String> {
        match self {
            Self::Fixed {
                probability: p,
                evaluations,
            } => {
                probability("schedule.probability", p)?;

                Ok(Schedule::Fixed {
                    probability: p,
                    evaluations,
                })
            }
            Self::Adaptive {
                intensities,
                frequencies,
                window,
                floor,
            } => {
                let mut adaptive = Adaptive::default();
                if let Some(values) = intensities {
                    ensure(!values.is_empty(), "intensities must not be empty")?;
                    adaptive.intensity = Levels::new(values);
                }
                if let Some(values) = frequencies {
                    ensure(!values.is_empty(), "frequencies must not be empty")?;
                    values
                        .iter()
                        .try_for_each(|&p| probability("schedule.frequencies", p))?;
                    adaptive.frequency = Levels::new(values);
                }
                set(&mut adaptive.window, window);
                set(&mut adaptive.floor, floor);
                ensure(adaptive.window > 0, "option window must be at least 1")?;
                probability("schedule.floor", adaptive.floor)?;

                Ok(Schedule::Adaptive(adaptive))
            }
        }
    }
}

/// [`Rosenbrock`] on a [`Genome`] of real numbers.
#[derive(Debug, Clone)]
pub struct RealRosenbrock(Rosenbrock);

impl LocalSearch<Genome> for RealRosenbrock {
    fn improve<E, R>(
        &mut self,
        start: Individual<Genome>,
        max_evaluations: u64,
        evaluate: &mut E,
        rng: &mut R,
    ) -> Individual<Genome>
    where
        E: FnMut(&Genome) -> Option<f64>,
        R: Rng + ?Sized,
    {
        let Individual {
            genome: Genome::Real(genome),
            cost,
        } = start
        else {
            unreachable!("the search was built for a real space");
        };
        let improved = self.0.improve(
            Individual { genome, cost },
            max_evaluations,
            &mut |x: &Vec<f64>| evaluate(&Genome::Real(x.clone())),
            rng,
        );

        Individual {
            genome: improved.genome.into(),
            cost: improved.cost,
        }
    }
}
