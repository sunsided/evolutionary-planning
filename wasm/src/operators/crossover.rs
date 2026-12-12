//! Recombining two parents by name.

use evolutionary_planning::gp::SubtreeCrossover;
use evolutionary_planning::graph_path::CommonVertex;
use evolutionary_planning::operators::chain::{Action, CutAndSplice, NPoint, SegmentExchange};
use evolutionary_planning::operators::permutation::{Cx, EdgeRecombination, Ox, Pmx};
use evolutionary_planning::operators::real::{Arithmetic, Blx, IsoLineDd, Sbx};
use evolutionary_planning::operators::sequence::{OnePoint, TwoPoint, UniformCrossover};
use evolutionary_planning::operators::{Crossover, NoCrossover};
use rand_core::Rng;
use serde::Deserialize;

use super::misfit;
use crate::custom::CustomSpace;
use crate::genome::{Genome, Space};
use crate::options::{at_least, probability};

/// The JSON form of an [`AnyCrossover`].
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(
    tag = "type",
    rename_all = "camelCase",
    rename_all_fields = "camelCase",
    deny_unknown_fields
)]
pub enum CrossoverInput {
    /// See [`NoCrossover`].
    None {},
    /// See [`OnePoint`].
    OnePoint {},
    /// See [`TwoPoint`].
    TwoPoint {},
    /// See [`UniformCrossover`].
    Uniform {
        /// See [`UniformCrossover::swap`].
        swap: Option<f64>,
    },
    /// See [`Sbx`].
    Sbx {
        /// See [`Sbx::eta`].
        eta: Option<f64>,
    },
    /// See [`Blx`].
    Blx {
        /// See [`Blx::alpha`].
        alpha: Option<f64>,
    },
    /// See [`Arithmetic`].
    Arithmetic {},
    /// See [`IsoLineDd`].
    IsoLine {
        /// See [`IsoLineDd::sigma_iso`].
        sigma_iso: f64,
        /// See [`IsoLineDd::sigma_line`].
        sigma_line: f64,
    },
    /// See [`Pmx`].
    Pmx {},
    /// See [`Ox`].
    Ox {},
    /// See [`Cx`].
    Cx {},
    /// See [`EdgeRecombination`].
    EdgeRecombination {},
    /// See [`CutAndSplice`].
    CutAndSplice {},
    /// See [`NPoint`].
    NPoint {
        /// See [`NPoint::points`].
        points: usize,
    },
    /// See [`SegmentExchange`].
    SegmentExchange {},
}

/// Any way to recombine two parents.
#[derive(Debug, Clone)]
pub enum AnyCrossover {
    /// See [`NoCrossover`].
    None,
    /// See [`OnePoint`].
    OnePoint,
    /// See [`TwoPoint`].
    TwoPoint,
    /// See [`UniformCrossover`].
    Uniform(UniformCrossover),
    /// See [`Sbx`].
    Sbx(Sbx),
    /// See [`Blx`].
    Blx(Blx),
    /// See [`Arithmetic`].
    Arithmetic,
    /// See [`IsoLineDd`].
    IsoLine(IsoLineDd),
    /// See [`Pmx`].
    Pmx,
    /// See [`Ox`].
    Ox,
    /// See [`Cx`].
    Cx,
    /// See [`EdgeRecombination`].
    EdgeRecombination,
    /// See [`CutAndSplice`].
    CutAndSplice(CutAndSplice),
    /// See [`NPoint`].
    NPoint(NPoint),
    /// See [`SegmentExchange`].
    SegmentExchange(SegmentExchange),
    /// See [`SubtreeCrossover`].
    Subtree(SubtreeCrossover),
    /// See [`CommonVertex`].
    CommonVertex,
    /// The caller's function.
    Custom(CustomSpace),
}

/// The distribution index of [`Sbx`] when none is given.
const ETA: f64 = 15.0;

impl CrossoverInput {
    /// Builds the operator for `space`.
    ///
    /// # Errors
    ///
    /// Returns a message if it does not work on the genomes of the space, or a setting is out
    /// of range.
    pub fn build(self, space: &Space) -> Result<AnyCrossover, String> {
        match (self, space) {
            (Self::None {}, _) => Ok(AnyCrossover::None),
            (_, Space::Real(_) | Space::Bits(_) | Space::Integers(_)) => self.build_fixed(space),
            (Self::Pmx {}, Space::Permutation(_)) => Ok(AnyCrossover::Pmx),
            (Self::Ox {}, Space::Permutation(_)) => Ok(AnyCrossover::Ox),
            (Self::Cx {}, Space::Permutation(_)) => Ok(AnyCrossover::Cx),
            (Self::EdgeRecombination {}, Space::Permutation(_)) => {
                Ok(AnyCrossover::EdgeRecombination)
            }
            (_, Space::Chain(chain)) => self.build_chain(chain.max_len),
            _ => Err(misfit("crossover")),
        }
    }

    /// [`CrossoverInput::build`] for vectors that all have the same length.
    fn build_fixed(self, space: &Space) -> Result<AnyCrossover, String> {
        match (self, space) {
            (Self::OnePoint {}, _) => Ok(AnyCrossover::OnePoint),
            (Self::TwoPoint {}, _) => Ok(AnyCrossover::TwoPoint),
            (Self::Uniform { swap }, _) => uniform(swap),
            (Self::Sbx { eta }, Space::Real(bounds)) => {
                let eta = eta.unwrap_or(ETA);
                not_negative("crossover.eta", eta)?;

                Ok(AnyCrossover::Sbx(Sbx {
                    bounds: bounds.clone(),
                    eta,
                }))
            }
            (Self::Blx { alpha }, Space::Real(bounds)) => {
                let alpha = alpha.unwrap_or(0.5);
                not_negative("crossover.alpha", alpha)?;

                Ok(AnyCrossover::Blx(Blx {
                    bounds: bounds.clone(),
                    alpha,
                }))
            }
            (Self::Arithmetic {}, Space::Real(_)) => Ok(AnyCrossover::Arithmetic),
            (
                Self::IsoLine {
                    sigma_iso,
                    sigma_line,
                },
                Space::Real(_),
            ) => Ok(AnyCrossover::IsoLine(IsoLineDd {
                sigma_iso,
                sigma_line,
            })),
            _ => Err(misfit("crossover")),
        }
    }

    /// [`CrossoverInput::build`] for chains of at most `max_len` genes.
    fn build_chain(self, max_len: usize) -> Result<AnyCrossover, String> {
        match self {
            Self::OnePoint {} => Ok(AnyCrossover::OnePoint),
            Self::TwoPoint {} => Ok(AnyCrossover::TwoPoint),
            Self::Uniform { swap } => uniform(swap),
            Self::CutAndSplice {} => Ok(AnyCrossover::CutAndSplice(CutAndSplice { max_len })),
            Self::SegmentExchange {} => {
                Ok(AnyCrossover::SegmentExchange(SegmentExchange { max_len }))
            }
            Self::NPoint { points } => {
                at_least("crossover.points", points, 1)?;

                Ok(AnyCrossover::NPoint(NPoint { points }))
            }
            _ => Err(misfit("crossover")),
        }
    }
}

/// Checks that a setting is zero or more.
fn not_negative(name: &str, value: f64) -> Result<(), String> {
    crate::bridge::ensure(value >= 0.0, &format!("option {name} must not be negative"))
}

/// Builds a [`UniformCrossover`].
fn uniform(swap: Option<f64>) -> Result<AnyCrossover, String> {
    let crossover = swap.map_or_else(UniformCrossover::default, |swap| UniformCrossover { swap });
    probability("crossover.swap", crossover.swap)?;

    Ok(AnyCrossover::Uniform(crossover))
}

impl AnyCrossover {
    /// The usual one for the genomes of `space`.
    #[must_use]
    pub fn usual(space: &Space) -> Self {
        match space {
            Space::Real(bounds) => Self::Sbx(Sbx {
                bounds: bounds.clone(),
                eta: ETA,
            }),
            Space::Bits(_) | Space::Integers(_) => Self::Uniform(UniformCrossover::default()),
            Space::Permutation(_) => Self::Ox,
            Space::Chain(chain) => Self::CutAndSplice(CutAndSplice {
                max_len: chain.max_len,
            }),
            Space::Program(language, max_len) => Self::Subtree(SubtreeCrossover {
                grammar: language.grammar.clone(),
                max_depth: language.max_depth,
                max_len: *max_len,
            }),
            Space::Path { .. } => Self::CommonVertex,
            Space::Custom(space) => Self::Custom(space.clone()),
        }
    }
}

/// Applies an operator for any sequence to two genomes of the same kind.
fn on_sequences<X, R>(crossover: &mut X, a: &Genome, b: &Genome, rng: &mut R) -> [Genome; 2]
where
    X: Crossover<Vec<f64>> + Crossover<Vec<bool>> + Crossover<Vec<u32>> + Crossover<Vec<Action>>,
    R: Rng + ?Sized,
{
    match (a, b) {
        (Genome::Real(a), Genome::Real(b)) => on(crossover, a, b, rng),
        (Genome::Bits(a), Genome::Bits(b)) => on(crossover, a, b, rng),
        (Genome::Integers(a), Genome::Integers(b)) => on(crossover, a, b, rng),
        (Genome::Chain(a), Genome::Chain(b)) => on(crossover, a, b, rng),
        _ => unreachable!("the operator was built for this space"),
    }
}

/// Applies an operator to the crate's own genomes.
fn on<G, X, R>(crossover: &mut X, a: &G, b: &G, rng: &mut R) -> [Genome; 2]
where
    G: Into<Genome>,
    X: Crossover<G>,
    R: Rng + ?Sized,
{
    crossover.crossover(a, b, rng).map(Into::into)
}

impl Crossover<Genome> for AnyCrossover {
    fn crossover<R: Rng + ?Sized>(&mut self, a: &Genome, b: &Genome, rng: &mut R) -> [Genome; 2] {
        match (self, a, b) {
            (Self::None, _, _) => NoCrossover.crossover(a, b, rng),
            (Self::OnePoint, _, _) => on_sequences(&mut OnePoint, a, b, rng),
            (Self::TwoPoint, _, _) => on_sequences(&mut TwoPoint, a, b, rng),
            (Self::Uniform(x), _, _) => on_sequences(x, a, b, rng),
            (Self::Custom(x), _, _) => x.crossover(a, b, rng),
            (Self::Sbx(x), Genome::Real(a), Genome::Real(b)) => on(x, a, b, rng),
            (Self::Blx(x), Genome::Real(a), Genome::Real(b)) => on(x, a, b, rng),
            (Self::Arithmetic, Genome::Real(a), Genome::Real(b)) => on(&mut Arithmetic, a, b, rng),
            (Self::IsoLine(x), Genome::Real(a), Genome::Real(b)) => on(x, a, b, rng),
            (Self::Pmx, Genome::Order(a), Genome::Order(b)) => on(&mut Pmx, a, b, rng),
            (Self::Ox, Genome::Order(a), Genome::Order(b)) => on(&mut Ox, a, b, rng),
            (Self::Cx, Genome::Order(a), Genome::Order(b)) => on(&mut Cx, a, b, rng),
            (Self::EdgeRecombination, Genome::Order(a), Genome::Order(b)) => {
                on(&mut EdgeRecombination, a, b, rng)
            }
            (Self::CommonVertex, Genome::Order(a), Genome::Order(b)) => {
                on(&mut CommonVertex, a, b, rng)
            }
            (Self::CutAndSplice(x), Genome::Chain(a), Genome::Chain(b)) => on(x, a, b, rng),
            (Self::NPoint(x), Genome::Chain(a), Genome::Chain(b)) => on(x, a, b, rng),
            (Self::SegmentExchange(x), Genome::Chain(a), Genome::Chain(b)) => on(x, a, b, rng),
            (Self::Subtree(x), Genome::Program(a), Genome::Program(b)) => on(x, a, b, rng),
            _ => unreachable!("the operator was built for this space"),
        }
    }
}
