//! Making a genome valid again by name.

use evolutionary_planning::graph_path::RemoveLoops;
use evolutionary_planning::operators::Repair;
use evolutionary_planning::operators::discrete::Domains;
use evolutionary_planning::operators::real::{Clamp, Reflect};
use rand_core::Rng;
use serde::Deserialize;

use super::misfit;
use crate::custom::CustomSpace;
use crate::genome::{Genome, Space};

/// The JSON form of an [`AnyRepair`].
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum RepairInput {
    /// No repair.
    None,
    /// See [`Clamp`].
    Clamp,
    /// See [`Reflect`].
    Reflect,
}

/// Any way to make a genome valid again.
#[derive(Debug, Clone)]
pub enum AnyRepair {
    /// No repair.
    None,
    /// See [`Clamp`].
    Clamp(Clamp),
    /// See [`Reflect`].
    Reflect(Reflect),
    /// Clamps integers to their ranges.
    Domains(Domains),
    /// See [`RemoveLoops`].
    RemoveLoops,
    /// The caller's function.
    Custom(CustomSpace),
}

impl RepairInput {
    /// Builds the operator for `space`.
    ///
    /// # Errors
    ///
    /// Returns a message if it does not work on the genomes of the space.
    pub fn build(self, space: &Space) -> Result<AnyRepair, String> {
        match (self, space) {
            (Self::None, _) => Ok(AnyRepair::None),
            (Self::Clamp, Space::Real(_) | Space::Integers(_)) => Ok(AnyRepair::usual(space)),
            (Self::Reflect, Space::Real(bounds)) => Ok(AnyRepair::Reflect(Reflect(bounds.clone()))),
            _ => Err(misfit("repair")),
        }
    }
}

impl AnyRepair {
    /// The usual one for the genomes of `space`.
    #[must_use]
    pub fn usual(space: &Space) -> Self {
        match space {
            Space::Real(bounds) => Self::Clamp(Clamp(bounds.clone())),
            Space::Integers(domains) => Self::Domains(domains.clone()),
            Space::Path { .. } => Self::RemoveLoops,
            Space::Custom(space) => Self::Custom(space.clone()),
            Space::Bits(_) | Space::Permutation(_) | Space::Chain(_) | Space::Program(..) => {
                Self::None
            }
        }
    }
}

impl Repair<Genome> for AnyRepair {
    fn repair<R: Rng + ?Sized>(&mut self, genome: &mut Genome, rng: &mut R) {
        match (self, genome) {
            (Self::None, _) => {}
            (Self::Custom(repair), genome) => repair.repair(genome, rng),
            (Self::Clamp(repair), Genome::Real(genome)) => repair.repair(genome, rng),
            (Self::Reflect(repair), Genome::Real(genome)) => repair.repair(genome, rng),
            (Self::Domains(repair), Genome::Integers(genome)) => repair.repair(genome, rng),
            (Self::RemoveLoops, Genome::Order(genome)) => RemoveLoops.repair(genome, rng),
            _ => unreachable!("the operator was built for this space"),
        }
    }
}
