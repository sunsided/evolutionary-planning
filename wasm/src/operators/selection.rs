//! Choosing parents by name.

use evolutionary_planning::operators::selection::{
    LinearRanking, Proportional, Sampling, Selection, Tournament, Truncation, Uniform,
};
use rand_core::Rng;
use serde::Deserialize;

use crate::bridge::ensure;
use crate::options::at_least;

/// The JSON form of [`Sampling`].
#[derive(Debug, Clone, Copy, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
enum SamplingInput {
    /// One spin per pick.
    #[default]
    Roulette,
    /// One spin for all picks.
    Universal,
}

impl From<SamplingInput> for Sampling {
    fn from(input: SamplingInput) -> Self {
        match input {
            SamplingInput::Roulette => Self::Roulette,
            SamplingInput::Universal => Self::Universal,
        }
    }
}

/// The JSON form of an [`AnySelection`].
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(tag = "type", rename_all = "camelCase", deny_unknown_fields)]
pub enum SelectionInput {
    /// See [`Tournament`].
    Tournament(SizeInput),
    /// See [`Truncation`].
    Truncation(FractionInput),
    /// See [`Proportional`].
    Proportional(ProportionalInput),
    /// See [`LinearRanking`].
    Ranking(RankingInput),
    /// See [`Uniform`].
    Uniform {},
}

/// The settings of [`Tournament`].
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SizeInput {
    /// See [`Tournament::size`].
    size: usize,
}

/// The settings of [`Truncation`].
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FractionInput {
    /// See [`Truncation::fraction`].
    fraction: f64,
}

/// The settings of [`Proportional`].
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProportionalInput {
    /// See [`Proportional::sampling`].
    #[serde(default)]
    sampling: SamplingInput,
}

/// The settings of [`LinearRanking`].
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RankingInput {
    /// See [`LinearRanking::pressure`].
    pressure: f64,
    /// See [`LinearRanking::sampling`].
    #[serde(default)]
    sampling: SamplingInput,
}

/// Any way to choose parents.
#[derive(Debug, Clone, Copy)]
pub enum AnySelection {
    /// See [`Tournament`].
    Tournament(Tournament),
    /// See [`Truncation`].
    Truncation(Truncation),
    /// See [`Proportional`].
    Proportional(Proportional),
    /// See [`LinearRanking`].
    Ranking(LinearRanking),
    /// See [`Uniform`].
    Uniform,
}

impl SelectionInput {
    /// Checks the settings.
    ///
    /// # Errors
    ///
    /// Returns a message if one is out of range.
    pub fn build(self) -> Result<AnySelection, String> {
        match self {
            Self::Tournament(SizeInput { size }) => {
                at_least("selection.size", size, 1)?;

                Ok(AnySelection::Tournament(Tournament { size }))
            }
            Self::Truncation(FractionInput { fraction }) => {
                ensure(
                    fraction > 0.0 && fraction <= 1.0,
                    "option selection.fraction must be above 0 and at most 1",
                )?;

                Ok(AnySelection::Truncation(Truncation { fraction }))
            }
            Self::Proportional(ProportionalInput { sampling }) => {
                Ok(AnySelection::Proportional(Proportional {
                    sampling: sampling.into(),
                }))
            }
            Self::Ranking(RankingInput { pressure, sampling }) => {
                ensure(
                    (1.0..=2.0).contains(&pressure),
                    "option selection.pressure must be between 1 and 2",
                )?;

                Ok(AnySelection::Ranking(LinearRanking {
                    pressure,
                    sampling: sampling.into(),
                }))
            }
            Self::Uniform {} => Ok(AnySelection::Uniform),
        }
    }
}

impl Selection for AnySelection {
    fn select<R: Rng + ?Sized>(
        &mut self,
        costs: &[f64],
        count: usize,
        rng: &mut R,
        out: &mut Vec<usize>,
    ) {
        match self {
            Self::Tournament(selection) => selection.select(costs, count, rng, out),
            Self::Truncation(selection) => selection.select(costs, count, rng, out),
            Self::Proportional(selection) => selection.select(costs, count, rng, out),
            Self::Ranking(selection) => selection.select(costs, count, rng, out),
            Self::Uniform => Uniform.select(costs, count, rng, out),
        }
    }
}
