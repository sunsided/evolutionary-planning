//! Changing one genome by name.

use evolutionary_planning::gp::{PointMutation, SubtreeMutation};
use evolutionary_planning::graph_path::Reroute;
use evolutionary_planning::operators::chain::{
    Action, ActionModel, ActionNewParams, DeleteGene, DeleteSegment, DuplicateGene, GeneShift,
    InsertGene, InsertSegment, ParamNewValue, ParamShift, ReplaceGene, SegmentInversion,
    SegmentShift,
};
use evolutionary_planning::operators::discrete::{BitFlip, Creep, Domains, RandomReset};
use evolutionary_planning::operators::permutation::{Insertion, Inversion, Scramble, Swap};
use evolutionary_planning::operators::real::{Gaussian, Polynomial, UniformReset};
use evolutionary_planning::operators::{Mix, Mutation, Sometimes, mix};
use rand_core::Rng;
use serde::Deserialize;

use super::misfit;
use crate::bridge::ensure;
use crate::custom::CustomSpace;
use crate::genome::{Genome, Space};
use crate::graph::AnyGraph;
use crate::options::{at_least, positive, probability};

/// The JSON form of an [`AnyMutation`].
#[derive(Debug, Clone, Deserialize)]
#[serde(
    tag = "type",
    rename_all = "camelCase",
    rename_all_fields = "camelCase",
    deny_unknown_fields
)]
pub enum MutationInput {
    /// No change.
    None {},
    /// One of several mutations, each time another one.
    Mix {
        /// The choices.
        of: Vec<WeightedInput>,
    },
    /// Several mutations, one after the other.
    Then {
        /// The steps.
        of: Vec<MutationInput>,
    },
    /// See [`Sometimes`].
    Sometimes {
        /// See [`Sometimes::probability`].
        probability: f64,
        /// See [`Sometimes::inner`].
        mutation: Box<MutationInput>,
    },
    /// See [`Gaussian`].
    Gaussian {
        /// See [`Gaussian::sigma`].
        sigma: f64,
        /// See [`Gaussian::rate`].
        rate: Option<f64>,
    },
    /// See [`Polynomial`].
    Polynomial {
        /// See [`Polynomial::eta`].
        eta: Option<f64>,
        /// See [`Polynomial::rate`].
        rate: Option<f64>,
    },
    /// See [`UniformReset`] and [`RandomReset`].
    Reset {
        /// See [`UniformReset::rate`].
        rate: Option<f64>,
    },
    /// See [`BitFlip`].
    BitFlip {
        /// See [`BitFlip::rate`].
        rate: Option<f64>,
    },
    /// See [`Creep`].
    Creep {
        /// See [`Creep::max_step`].
        max_step: u32,
        /// See [`Creep::rate`].
        rate: Option<f64>,
    },
    /// See [`Swap`].
    Swap {},
    /// See [`Insertion`].
    Insertion {},
    /// See [`Inversion`].
    Inversion {},
    /// See [`Scramble`].
    Scramble {},
    /// See [`GeneShift`].
    GeneShift {},
    /// See [`SegmentShift`].
    SegmentShift {
        /// See [`SegmentShift::max_segment`].
        max_segment: Option<usize>,
    },
    /// See [`SegmentInversion`].
    SegmentInversion {
        /// See [`SegmentInversion::max_segment`].
        max_segment: Option<usize>,
    },
    /// See [`InsertGene`].
    InsertGene {},
    /// See [`InsertSegment`].
    InsertSegment {
        /// See [`InsertSegment::max_segment`].
        max_segment: usize,
    },
    /// See [`DeleteGene`].
    DeleteGene {},
    /// See [`DeleteSegment`].
    DeleteSegment {
        /// See [`DeleteSegment::max_segment`].
        max_segment: Option<usize>,
    },
    /// See [`DuplicateGene`].
    DuplicateGene {},
    /// See [`ReplaceGene`].
    ReplaceGene {},
    /// See [`ParamNewValue`].
    ParamNewValue {},
    /// See [`ParamShift`].
    ParamShift {},
    /// See [`ActionNewParams`].
    ActionNewParams {},
    /// See [`SubtreeMutation`].
    Subtree {
        /// See [`SubtreeMutation::subtree_depth`].
        depth: Option<usize>,
    },
    /// See [`PointMutation`].
    Point {},
    /// See [`Reroute`].
    Reroute {
        /// See [`Reroute::max_expansions`].
        max_expansions: Option<usize>,
    },
}

/// One choice of [`MutationInput::Mix`].
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WeightedInput {
    /// How often, in proportion to the other weights.
    weight: f64,
    /// The mutation.
    mutation: MutationInput,
}

/// Any way to change a genome.
#[derive(Debug, Clone)]
pub enum AnyMutation {
    /// No change.
    None,
    /// See [`Mix`]; more than two choices are nested.
    Mix(Box<Mix<AnyMutation, AnyMutation>>),
    /// One after the other.
    Then(Vec<AnyMutation>),
    /// See [`Sometimes`].
    Sometimes(Box<Sometimes<AnyMutation>>),
    /// See [`Gaussian`].
    Gaussian(Gaussian),
    /// See [`Polynomial`].
    Polynomial(Polynomial),
    /// See [`UniformReset`].
    UniformReset(UniformReset),
    /// See [`RandomReset`].
    RandomReset(RandomReset),
    /// See [`BitFlip`].
    BitFlip(BitFlip),
    /// See [`Creep`].
    Creep(Creep),
    /// See [`Swap`].
    Swap,
    /// See [`Insertion`].
    Insertion,
    /// See [`Inversion`].
    Inversion,
    /// See [`Scramble`].
    Scramble,
    /// A mutation of chains.
    Chain(ChainMutation),
    /// See [`SubtreeMutation`].
    Subtree(SubtreeMutation),
    /// See [`PointMutation`].
    Point(PointMutation),
    /// See [`Reroute`].
    Reroute {
        /// The graph.
        graph: AnyGraph,
        /// See [`Reroute::max_expansions`].
        max_expansions: usize,
    },
    /// The caller's function.
    Custom(CustomSpace),
}

/// The mutations of chains of actions.
#[derive(Debug, Clone)]
pub enum ChainMutation {
    /// See [`GeneShift`].
    GeneShift,
    /// See [`SegmentShift`].
    SegmentShift(SegmentShift),
    /// See [`SegmentInversion`].
    SegmentInversion(SegmentInversion),
    /// See [`InsertGene`].
    InsertGene(InsertGene<ActionModel>),
    /// See [`InsertSegment`].
    InsertSegment(InsertSegment<ActionModel>),
    /// See [`DeleteGene`].
    DeleteGene(DeleteGene),
    /// See [`DeleteSegment`].
    DeleteSegment(DeleteSegment),
    /// See [`DuplicateGene`].
    DuplicateGene(DuplicateGene),
    /// See [`ReplaceGene`].
    ReplaceGene(ReplaceGene<ActionModel>),
    /// See [`ParamNewValue`].
    ParamNewValue(ParamNewValue),
    /// See [`ParamShift`].
    ParamShift(ParamShift),
    /// See [`ActionNewParams`].
    ActionNewParams(ActionNewParams),
}

/// The distribution index of [`Polynomial`] when none is given.
const ETA: f64 = 20.0;

/// The depth of a new subtree when none is given.
const SUBTREE_DEPTH: usize = 2;

/// The longest search for a detour when none is given.
const EXPANSIONS: usize = 64;

impl MutationInput {
    /// Builds the operator for `space`.
    ///
    /// # Errors
    ///
    /// Returns a message if it does not work on the genomes of the space, or a setting is out
    /// of range.
    pub fn build(self, space: &Space) -> Result<AnyMutation, String> {
        match (self, space) {
            (Self::None {}, _) => Ok(AnyMutation::None),
            (Self::Mix { of }, _) => build_mix(of, space),
            (Self::Then { of }, _) => Ok(AnyMutation::Then(
                of.into_iter()
                    .map(|step| step.build(space))
                    .collect::<Result<_, _>>()?,
            )),
            (
                Self::Sometimes {
                    probability: p,
                    mutation,
                },
                _,
            ) => {
                probability("mutation.probability", p)?;

                Ok(AnyMutation::Sometimes(Box::new(Sometimes {
                    inner: mutation.build(space)?,
                    probability: p,
                })))
            }
            (Self::Swap {}, Space::Permutation(_) | Space::Chain(_)) => Ok(AnyMutation::Swap),
            (Self::Insertion {}, Space::Permutation(_) | Space::Chain(_)) => {
                Ok(AnyMutation::Insertion)
            }
            (Self::Inversion {}, Space::Permutation(_) | Space::Chain(_)) => {
                Ok(AnyMutation::Inversion)
            }
            (Self::Scramble {}, Space::Permutation(_) | Space::Chain(_)) => {
                Ok(AnyMutation::Scramble)
            }
            (input, Space::Chain(chain)) => input
                .build_chain(&chain.genes, chain.max_len)
                .map(AnyMutation::Chain),
            (input, _) => input.build_fixed(space),
        }
    }

    /// [`MutationInput::build`] for vectors of one length, programs and paths.
    fn build_fixed(self, space: &Space) -> Result<AnyMutation, String> {
        match (self, space) {
            (Self::Gaussian { sigma, rate }, Space::Real(_)) => {
                positive("mutation.sigma", sigma)?;
                check_rate(rate)?;

                Ok(AnyMutation::Gaussian(Gaussian { sigma, rate }))
            }
            (Self::Polynomial { eta, rate }, Space::Real(bounds)) => {
                let eta = eta.unwrap_or(ETA);
                ensure(eta >= 0.0, "option mutation.eta must not be negative")?;
                check_rate(rate)?;

                Ok(AnyMutation::Polynomial(Polynomial {
                    bounds: bounds.clone(),
                    eta,
                    rate,
                }))
            }
            (Self::Reset { rate }, Space::Real(bounds)) => {
                check_rate(rate)?;

                Ok(AnyMutation::UniformReset(UniformReset {
                    bounds: bounds.clone(),
                    rate,
                }))
            }
            (Self::Reset { rate }, Space::Integers(domains)) => random_reset(domains, rate),
            (Self::BitFlip { rate }, Space::Bits(_)) => {
                check_rate(rate)?;

                Ok(AnyMutation::BitFlip(BitFlip { rate }))
            }
            (Self::Creep { max_step, rate }, Space::Integers(domains)) => {
                ensure(max_step > 0, "option mutation.maxStep must be at least 1")?;
                check_rate(rate)?;

                Ok(AnyMutation::Creep(Creep {
                    domains: domains.clone(),
                    max_step,
                    rate,
                }))
            }
            (input, _) => input.build_tree(space),
        }
    }

    /// [`MutationInput::build`] for programs and paths.
    fn build_tree(self, space: &Space) -> Result<AnyMutation, String> {
        match (self, space) {
            (Self::Subtree { depth }, Space::Program(language, max_len)) => {
                Ok(AnyMutation::Subtree(SubtreeMutation {
                    grammar: language.grammar.clone(),
                    subtree_depth: depth.unwrap_or(SUBTREE_DEPTH),
                    max_depth: language.max_depth,
                    max_len: *max_len,
                }))
            }
            (Self::Point {}, Space::Program(language, _)) => {
                Ok(AnyMutation::Point(PointMutation {
                    grammar: language.grammar.clone(),
                }))
            }
            (Self::Reroute { max_expansions }, Space::Path { graph, .. }) => {
                Ok(AnyMutation::Reroute {
                    graph: graph.clone(),
                    max_expansions: max_expansions.unwrap_or(EXPANSIONS),
                })
            }
            _ => Err(misfit("mutation")),
        }
    }

    /// [`MutationInput::build`] for chains of at most `max_len` actions of `model`.
    fn build_chain(self, model: &ActionModel, max_len: usize) -> Result<ChainMutation, String> {
        let model = model.clone();
        match self {
            Self::GeneShift {} => Ok(ChainMutation::GeneShift),
            Self::SegmentShift { max_segment } => {
                check_segment(max_segment)?;

                Ok(ChainMutation::SegmentShift(SegmentShift { max_segment }))
            }
            Self::SegmentInversion { max_segment } => {
                check_segment(max_segment)?;

                Ok(ChainMutation::SegmentInversion(SegmentInversion {
                    max_segment,
                }))
            }
            Self::InsertGene {} => Ok(ChainMutation::InsertGene(InsertGene {
                genes: model,
                max_len,
            })),
            Self::InsertSegment { max_segment } => {
                check_segment(Some(max_segment))?;

                Ok(ChainMutation::InsertSegment(InsertSegment {
                    genes: model,
                    max_segment,
                    max_len,
                }))
            }
            Self::DeleteGene {} => Ok(ChainMutation::DeleteGene(DeleteGene { min_len: 1 })),
            Self::DeleteSegment { max_segment } => {
                check_segment(max_segment)?;

                Ok(ChainMutation::DeleteSegment(DeleteSegment {
                    min_len: 1,
                    max_segment,
                }))
            }
            Self::DuplicateGene {} => Ok(ChainMutation::DuplicateGene(DuplicateGene { max_len })),
            Self::ReplaceGene {} => Ok(ChainMutation::ReplaceGene(ReplaceGene { genes: model })),
            Self::ParamNewValue {} => Ok(ChainMutation::ParamNewValue(ParamNewValue { model })),
            Self::ParamShift {} => Ok(ChainMutation::ParamShift(ParamShift { model })),
            Self::ActionNewParams {} => {
                Ok(ChainMutation::ActionNewParams(ActionNewParams { model }))
            }
            _ => Err(misfit("mutation")),
        }
    }
}

/// Builds a [`RandomReset`].
fn random_reset(domains: &Domains, rate: Option<f64>) -> Result<AnyMutation, String> {
    check_rate(rate)?;

    Ok(AnyMutation::RandomReset(RandomReset {
        domains: domains.clone(),
        rate,
    }))
}

/// Checks the rate per gene.
fn check_rate(rate: Option<f64>) -> Result<(), String> {
    rate.map_or(Ok(()), |rate| probability("mutation.rate", rate))
}

/// Checks the longest segment.
fn check_segment(max_segment: Option<usize>) -> Result<(), String> {
    max_segment.map_or(Ok(()), |max| at_least("mutation.maxSegment", max, 1))
}

/// Builds a choice between several mutations: the first one, or a choice between the others.
fn build_mix(of: Vec<WeightedInput>, space: &Space) -> Result<AnyMutation, String> {
    let weights: Vec<f64> = of.iter().map(|choice| choice.weight).collect();
    ensure(
        !weights.is_empty() && weights.iter().all(|&weight| weight > 0.0),
        "a mix needs choices with positive weights",
    )?;

    let choices = of
        .into_iter()
        .map(|choice| choice.mutation.build(space))
        .collect::<Result<Vec<_>, _>>()?;

    Ok(nested_mix(weights.into_iter().zip(choices).collect()))
}

/// Nests a [`Mix`] for every choice but the last.
fn nested_mix(choices: Vec<(f64, AnyMutation)>) -> AnyMutation {
    choices
        .into_iter()
        .rev()
        .reduce(|(others, rest), (weight, choice)| {
            let mixed = mix(choice, weight, rest, others);

            (weight + others, AnyMutation::Mix(Box::new(mixed)))
        })
        .map_or(AnyMutation::None, |(_, mutation)| mutation)
}

impl AnyMutation {
    /// The usual one for the genomes of `space`.
    #[must_use]
    pub fn usual(space: &Space) -> Self {
        match space {
            Space::Real(bounds) => Self::Polynomial(Polynomial {
                bounds: bounds.clone(),
                eta: ETA,
                rate: None,
            }),
            Space::Bits(_) => Self::BitFlip(BitFlip::default()),
            Space::Integers(domains) => Self::RandomReset(RandomReset {
                domains: domains.clone(),
                rate: None,
            }),
            Space::Permutation(_) => Self::Inversion,
            Space::Chain(chain) => usual_chain(&chain.genes, chain.max_len),
            Space::Program(language, max_len) => Self::Subtree(SubtreeMutation {
                grammar: language.grammar.clone(),
                subtree_depth: SUBTREE_DEPTH,
                max_depth: language.max_depth,
                max_len: *max_len,
            }),
            Space::Path { graph, .. } => Self::Reroute {
                graph: graph.clone(),
                max_expansions: EXPANSIONS,
            },
            Space::Custom(space) => Self::Custom(space.clone()),
        }
    }
}

/// The usual mutation of chains: each change that a plan can need, equally often.
fn usual_chain(model: &ActionModel, max_len: usize) -> AnyMutation {
    let choices = [
        ChainMutation::InsertGene(InsertGene {
            genes: model.clone(),
            max_len,
        }),
        ChainMutation::DeleteGene(DeleteGene { min_len: 1 }),
        ChainMutation::ReplaceGene(ReplaceGene {
            genes: model.clone(),
        }),
        ChainMutation::GeneShift,
        ChainMutation::ParamShift(ParamShift {
            model: model.clone(),
        }),
    ];

    nested_mix(
        choices
            .into_iter()
            .map(|choice| (1.0, AnyMutation::Chain(choice)))
            .collect(),
    )
}

/// Applies an operator for any order to a genome that has one.
fn on_orders<M, R>(mutation: &mut M, genome: &mut Genome, rng: &mut R)
where
    M: Mutation<Vec<usize>> + Mutation<Vec<Action>>,
    R: Rng + ?Sized,
{
    match genome {
        Genome::Order(genome) => mutation.mutate(genome, rng),
        Genome::Chain(genome) => mutation.mutate(genome, rng),
        _ => unreachable!("the operator was built for this space"),
    }
}

impl Mutation<Genome> for AnyMutation {
    fn mutate<R: Rng + ?Sized>(&mut self, genome: &mut Genome, rng: &mut R) {
        match (self, genome) {
            (Self::None, _) => {}
            (Self::Mix(m), genome) => m.mutate(genome, rng),
            (Self::Then(steps), genome) => {
                for step in steps {
                    step.mutate(genome, rng);
                }
            }
            (Self::Sometimes(m), genome) => m.mutate(genome, rng),
            (Self::Swap, genome) => on_orders(&mut Swap, genome, rng),
            (Self::Insertion, genome) => on_orders(&mut Insertion, genome, rng),
            (Self::Inversion, genome) => on_orders(&mut Inversion, genome, rng),
            (Self::Scramble, genome) => on_orders(&mut Scramble, genome, rng),
            (Self::Custom(m), genome) => m.mutate(genome, rng),
            (Self::Gaussian(m), Genome::Real(genome)) => m.mutate(genome, rng),
            (Self::Polynomial(m), Genome::Real(genome)) => m.mutate(genome, rng),
            (Self::UniformReset(m), Genome::Real(genome)) => m.mutate(genome, rng),
            (Self::RandomReset(m), Genome::Integers(genome)) => m.mutate(genome, rng),
            (Self::BitFlip(m), Genome::Bits(genome)) => m.mutate(genome, rng),
            (Self::Creep(m), Genome::Integers(genome)) => m.mutate(genome, rng),
            (Self::Chain(m), Genome::Chain(genome)) => m.mutate(genome, rng),
            (Self::Subtree(m), Genome::Program(genome)) => m.mutate(genome, rng),
            (Self::Point(m), Genome::Program(genome)) => m.mutate(genome, rng),
            (
                Self::Reroute {
                    graph,
                    max_expansions,
                },
                Genome::Order(genome),
            ) => Reroute {
                graph: &*graph,
                max_expansions: *max_expansions,
            }
            .mutate(genome, rng),
            _ => unreachable!("the operator was built for this space"),
        }
    }
}

impl Mutation<Vec<Action>> for ChainMutation {
    fn mutate<R: Rng + ?Sized>(&mut self, genome: &mut Vec<Action>, rng: &mut R) {
        match self {
            Self::GeneShift => GeneShift.mutate(genome, rng),
            Self::SegmentShift(m) => m.mutate(genome, rng),
            Self::SegmentInversion(m) => m.mutate(genome, rng),
            Self::InsertGene(m) => m.mutate(genome, rng),
            Self::InsertSegment(m) => m.mutate(genome, rng),
            Self::DeleteGene(m) => m.mutate(genome, rng),
            Self::DeleteSegment(m) => m.mutate(genome, rng),
            Self::DuplicateGene(m) => m.mutate(genome, rng),
            Self::ReplaceGene(m) => m.mutate(genome, rng),
            Self::ParamNewValue(m) => m.mutate(genome, rng),
            Self::ParamShift(m) => m.mutate(genome, rng),
            Self::ActionNewParams(m) => m.mutate(genome, rng),
        }
    }
}
