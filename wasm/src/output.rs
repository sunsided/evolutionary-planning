//! The JavaScript forms of the results.

use evolutionary_planning::cmaes::Termination;
use evolutionary_planning::map_elites::QdOutcome;
use evolutionary_planning::pareto::Evaluated;
use evolutionary_planning::{Event, Individual, MultiOutcome, Outcome, Stats, Stop};
use serde::Serialize;

/// The counters of a run.
#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct StatsOutput {
    /// See [`Stats::evaluations`].
    evaluations: u64,
    /// See [`Stats::generations`].
    generations: u64,
    /// See [`Stats::best_cost`].
    best_cost: f64,
}

impl From<Stats> for StatsOutput {
    fn from(stats: Stats) -> Self {
        Self {
            evaluations: stats.evaluations,
            generations: stats.generations,
            best_cost: stats.best_cost,
        }
    }
}

/// An [`Event`].
#[derive(Debug, Clone, Copy, Serialize)]
#[serde(
    tag = "type",
    rename_all = "camelCase",
    rename_all_fields = "camelCase"
)]
pub enum EventOutput {
    /// See [`Event::Generation`].
    Generation {
        /// The counters after the generation.
        stats: StatsOutput,
        /// The cost of the best member of the population.
        population_best: f64,
    },
    /// See [`Event::Improved`].
    Improved {
        /// Evaluations so far.
        evaluations: u64,
        /// The new best cost.
        cost: f64,
    },
    /// See [`Event::Restart`].
    Restart {
        /// The number of the restart.
        restart: u64,
        /// The population size after it.
        population: usize,
    },
}

impl EventOutput {
    /// The form of `event`, unless the crate got a new kind.
    #[must_use]
    pub fn new(event: Event) -> Option<Self> {
        match event {
            Event::Generation {
                stats,
                population_best,
            } => Some(Self::Generation {
                stats: stats.into(),
                population_best,
            }),
            Event::Improved { evaluations, cost } => Some(Self::Improved { evaluations, cost }),
            Event::Restart {
                restart,
                population,
            } => Some(Self::Restart {
                restart,
                population,
            }),
            _ => None,
        }
    }
}

/// A genome and its cost.
#[derive(Debug, Clone, Serialize)]
pub struct IndividualOutput<G> {
    /// The genome.
    genome: G,
    /// Its cost.
    cost: f64,
}

impl<G> From<Individual<G>> for IndividualOutput<G> {
    fn from(individual: Individual<G>) -> Self {
        Self {
            genome: individual.genome,
            cost: individual.cost,
        }
    }
}

/// The result of a run with one objective.
#[derive(Debug, Clone, Serialize)]
pub struct OutcomeOutput<G> {
    /// The best genome of the whole run; missing if nothing was evaluated.
    #[serde(skip_serializing_if = "Option::is_none")]
    best: Option<IndividualOutput<G>>,
    /// The last population, best first.
    population: Vec<IndividualOutput<G>>,
    /// The counters at the end.
    stats: StatsOutput,
    /// Why the run ended.
    stop: &'static str,
}

impl<G> From<Outcome<G>> for OutcomeOutput<G> {
    fn from(outcome: Outcome<G>) -> Self {
        Self {
            best: outcome.best.map(Into::into),
            population: outcome.population.into_iter().map(Into::into).collect(),
            stats: outcome.stats.into(),
            stop: stop(outcome.stop),
        }
    }
}

/// Why a run ended.
#[must_use]
pub fn stop(stop: Stop) -> &'static str {
    match stop {
        Stop::Budget => "budget",
        Stop::CmaEs(criterion) => termination(criterion),
        // `Stop` can grow: whatever else ends a run is some form of stagnation.
        _ => "stagnation",
    }
}

/// The name of a termination criterion.
#[must_use]
pub fn termination(criterion: Termination) -> &'static str {
    match criterion {
        Termination::NoEffectAxis => "noEffectAxis",
        Termination::NoEffectCoord => "noEffectCoord",
        Termination::ConditionCov => "conditionCov",
        Termination::EqualFunValues => "equalFunValues",
        Termination::Stagnation => "stagnation",
        Termination::TolXUp => "tolXUp",
        Termination::TolFun => "tolFun",
        Termination::TolX => "tolX",
    }
}

/// A genome with several costs.
#[derive(Debug, Clone, Serialize)]
pub struct EvaluatedOutput<G> {
    /// The genome.
    genome: G,
    /// Its costs.
    objectives: Vec<f64>,
    /// How far it is from being valid.
    violation: f64,
}

impl<G> From<Evaluated<G>> for EvaluatedOutput<G> {
    fn from(evaluated: Evaluated<G>) -> Self {
        Self {
            genome: evaluated.genome,
            objectives: evaluated.objectives,
            violation: evaluated.violation,
        }
    }
}

/// The counters of a run without a single best cost.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct CountsOutput {
    /// See [`Stats::evaluations`].
    evaluations: u64,
    /// See [`Stats::generations`].
    generations: u64,
}

/// The result of a run with several objectives.
#[derive(Debug, Clone, Serialize)]
pub struct MultiOutput<G> {
    /// See [`MultiOutcome::front`].
    front: Vec<EvaluatedOutput<G>>,
    /// See [`MultiOutcome::population`].
    population: Vec<EvaluatedOutput<G>>,
    /// The counters at the end.
    stats: CountsOutput,
    /// Why the run ended.
    stop: &'static str,
}

impl<G> From<MultiOutcome<G>> for MultiOutput<G> {
    fn from(outcome: MultiOutcome<G>) -> Self {
        Self {
            front: outcome.front.into_iter().map(Into::into).collect(),
            population: outcome.population.into_iter().map(Into::into).collect(),
            stats: CountsOutput {
                evaluations: outcome.stats.evaluations,
                generations: outcome.stats.generations,
            },
            stop: stop(outcome.stop),
        }
    }
}

/// The best genome of one cell.
#[derive(Debug, Clone, Serialize)]
pub struct EliteOutput<G> {
    /// The index of the cell.
    cell: usize,
    /// The genome.
    genome: G,
    /// Its cost.
    cost: f64,
    /// Its behaviour.
    descriptor: Vec<f64>,
}

/// The result of MAP-Elites.
#[derive(Debug, Clone, Serialize)]
pub struct QdOutput<G> {
    /// The filled cells in the order they were filled.
    elites: Vec<EliteOutput<G>>,
    /// See [`Archive::coverage`](evolutionary_planning::map_elites::Archive::coverage).
    coverage: f64,
    /// The counters at the end.
    stats: StatsOutput,
    /// Why the run ended.
    stop: &'static str,
}

impl<G: Clone> From<&QdOutcome<G>> for QdOutput<G> {
    fn from(outcome: &QdOutcome<G>) -> Self {
        let elites = outcome.archive.elites();

        Self {
            elites: elites
                .map(|(cell, elite)| EliteOutput {
                    cell,
                    genome: elite.genome.clone(),
                    cost: elite.cost,
                    descriptor: elite.descriptor.clone(),
                })
                .collect(),
            coverage: outcome.archive.coverage(),
            stats: outcome.stats.into(),
            stop: stop(outcome.stop),
        }
    }
}
