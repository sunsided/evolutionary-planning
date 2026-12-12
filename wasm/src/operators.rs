//! The operators of the algorithms that work on any genome: [`AnySelection`],
//! [`AnyCrossover`], [`AnyMutation`] and [`AnyRepair`], each chosen by name.
//!
//! [`OperatorOptions`] builds those that fit a [`Space`], so an operator never meets a genome
//! of the wrong kind.

pub mod crossover;
pub mod mutation;
pub mod repair;
pub mod selection;

use evolutionary_planning::ga::Operators;
use evolutionary_planning::operators::Variation;
use serde::Deserialize;

use crate::genome::Space;

pub use crossover::AnyCrossover;
pub use mutation::AnyMutation;
pub use repair::AnyRepair;
pub use selection::AnySelection;

use crossover::CrossoverInput;
use mutation::MutationInput;
use repair::RepairInput;

/// The operators of the options of an algorithm.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct OperatorOptions {
    /// Recombines two parents.
    pub crossover: Option<CrossoverInput>,
    /// Changes a child.
    pub mutation: Option<MutationInput>,
    /// Makes a child valid.
    pub repair: Option<RepairInput>,
}

/// The operators of an algorithm with its own selection.
pub type AnyVariation = Variation<Space, AnyCrossover, AnyMutation, AnyRepair>;

/// The operators of an algorithm that selects parents.
pub type AnyOperators = Operators<Space, AnySelection, AnyCrossover, AnyMutation, AnyRepair>;

impl OperatorOptions {
    /// Builds the operators for `space`. Those that are not given are the usual ones for its
    /// kind of genome.
    ///
    /// # Errors
    ///
    /// Returns a message if an operator does not fit the space or a setting is out of range.
    pub fn build(self, space: Space) -> Result<AnyVariation, String> {
        Ok(Variation {
            crossover: match self.crossover {
                Some(input) => input.build(&space)?,
                None => AnyCrossover::usual(&space),
            },
            mutation: match self.mutation {
                Some(input) => input.build(&space)?,
                None => AnyMutation::usual(&space),
            },
            repair: match self.repair {
                Some(input) => input.build(&space)?,
                None => AnyRepair::usual(&space),
            },
            init: space,
        })
    }
}

/// Adds a selection to `variation`.
#[must_use]
pub fn with_selection(variation: AnyVariation, selection: AnySelection) -> AnyOperators {
    Operators {
        init: variation.init,
        selection,
        crossover: variation.crossover,
        mutation: variation.mutation,
        repair: variation.repair,
    }
}

/// The message for an operator that does not work on the genomes of a space.
fn misfit(kind: &str) -> String {
    format!("this {kind} does not work on genomes of this space")
}
