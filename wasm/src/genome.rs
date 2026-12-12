//! The genomes of the algorithms that work on any kind: [`Genome`] holds one, [`Space`]
//! describes them and creates random ones.
//!
//! One type for all of them means one copy of each algorithm in the module. [`Space`] and the
//! [operators](crate::operators) only pass the calls on, so the results are those of the
//! crate's own types.

use evolutionary_planning::gp::{Grammar, RampedHalfAndHalf, Symbol, is_valid};
use evolutionary_planning::graph_path::{RandomPath, path_cost};
use evolutionary_planning::operators::Initializer;
use evolutionary_planning::operators::chain::{
    Action, ActionKind, ActionModel, ParamSpec, RandomChain,
};
use evolutionary_planning::operators::discrete::{Domains, RandomBits};
use evolutionary_planning::operators::permutation::{RandomPermutation, is_permutation};
use evolutionary_planning::operators::real::Bounds;
use js_sys::Reflect;
use rand_core::Rng;
use serde::{Deserialize, Serialize, Serializer};
use wasm_bindgen::JsValue;

use crate::bridge::{array, ensure, raise, read, write};
use crate::callback::Failure;
use crate::custom::CustomSpace;
use crate::graph::{AnyGraph, GraphInput};
use crate::options::{BoundsInput, at_least};

/// A genome of any kind.
#[derive(Debug, Clone)]
pub enum Genome {
    /// Real numbers.
    Real(Vec<f64>),
    /// Bits.
    Bits(Vec<bool>),
    /// Integers from a range per gene.
    Integers(Vec<u32>),
    /// A permutation of `0..n`, or the vertices of a path.
    Order(Vec<usize>),
    /// Actions with parameters, of any number.
    Chain(Vec<Action>),
    /// The symbols of a program in prefix order.
    Program(Vec<Symbol>),
    /// Whatever the caller's own operators make.
    Custom(JsValue),
}

/// Implements `From` for the crate's own genome types.
macro_rules! from_native {
    ($($native:ty => $variant:ident),+ $(,)?) => {
        $(impl From<$native> for Genome {
            fn from(genome: $native) -> Self {
                Self::$variant(genome)
            }
        })+
    };
}

from_native! {
    Vec<f64> => Real,
    Vec<bool> => Bits,
    Vec<u32> => Integers,
    Vec<usize> => Order,
    Vec<Action> => Chain,
    Vec<Symbol> => Program,
}

/// An [`Action`] in its JSON form.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct ActionJson {
    /// The index of its type.
    kind: usize,
    /// One value per parameter.
    params: Vec<f64>,
}

impl Serialize for Genome {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Real(genome) => genome.serialize(serializer),
            Self::Bits(genome) => genome.serialize(serializer),
            Self::Integers(genome) => genome.serialize(serializer),
            Self::Order(genome) => genome.serialize(serializer),
            Self::Chain(genome) => serializer.collect_seq(genome.iter().map(|action| ActionJson {
                kind: action.kind,
                params: action.params.clone(),
            })),
            Self::Program(genome) => genome.serialize(serializer),
            Self::Custom(genome) => serde_wasm_bindgen::preserve::serialize(genome, serializer),
        }
    }
}

impl Genome {
    /// What the caller's functions get.
    #[must_use]
    pub fn to_js(&self) -> JsValue {
        match self {
            Self::Real(genome) => array(genome).into(),
            Self::Custom(genome) => genome.clone(),
            // Arrays of numbers, booleans and plain objects always have a JavaScript form.
            other => write(other).unwrap_or_default(),
        }
    }
}

/// The JSON form of a [`Space`], except for the one with the caller's own operators.
#[derive(Debug, Clone, Deserialize)]
#[serde(
    tag = "type",
    rename_all = "camelCase",
    rename_all_fields = "camelCase",
    deny_unknown_fields
)]
enum SpaceInput {
    /// Real vectors in a box.
    Real {
        /// The lower bounds.
        lower: Vec<f64>,
        /// The upper bounds.
        upper: Vec<f64>,
    },
    /// Bit strings.
    Bits {
        /// The number of bits.
        length: usize,
    },
    /// Integer strings.
    Integers {
        /// Gene `i` is below `sizes[i]`.
        sizes: Vec<u32>,
    },
    /// Permutations.
    Permutation {
        /// The number of elements.
        length: usize,
    },
    /// Chains of actions.
    Chain {
        /// The action types.
        actions: Vec<ActionKindInput>,
        /// The shortest chain at the start.
        min_length: usize,
        /// The longest chain.
        max_length: usize,
    },
    /// Programs of a small language.
    Program {
        /// The number of arguments of every symbol.
        arities: Vec<u8>,
        /// The smallest depth at the start.
        min_depth: usize,
        /// The largest depth.
        max_depth: usize,
        /// The most symbols.
        max_length: usize,
    },
    /// Paths in a graph.
    Path {
        /// The graph.
        graph: GraphInput,
        /// The first vertex.
        start: usize,
        /// The last vertex.
        goal: usize,
    },
}

/// The JSON form of an [`ActionKind`].
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct ActionKindInput {
    /// Its parameters.
    params: Vec<ParamInput>,
}

/// The JSON form of a [`ParamSpec`].
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
struct ParamInput {
    /// The smallest value.
    low: f64,
    /// The largest value.
    high: f64,
    /// Whether it only takes whole numbers.
    #[serde(default)]
    integer: bool,
}

/// The set that an algorithm searches.
#[derive(Debug, Clone)]
pub enum Space {
    /// Real vectors in a box.
    Real(Bounds),
    /// Bit strings.
    Bits(RandomBits),
    /// Integer strings.
    Integers(Domains),
    /// Permutations.
    Permutation(RandomPermutation),
    /// Chains of actions.
    Chain(RandomChain<ActionModel>),
    /// Programs, and the most symbols of one.
    Program(RampedHalfAndHalf, usize),
    /// Paths between two vertices.
    Path {
        /// The graph.
        graph: AnyGraph,
        /// The first vertex.
        start: usize,
        /// The last vertex.
        goal: usize,
    },
    /// Whatever the caller's functions create.
    Custom(CustomSpace),
}

impl Space {
    /// Reads the argument `value`. Errors of the caller's own operators go to `failure`.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if it does not describe a space.
    pub fn read(value: &JsValue, failure: &Failure) -> Result<Self, JsValue> {
        let is_custom = value.is_object() && Reflect::get(value, &"type".into())? == "custom";
        if is_custom {
            return CustomSpace::read(value, failure).map(Self::Custom);
        }

        read::<SpaceInput>("space", value)?
            .check()
            .map_err(|message| raise(format!("invalid space: {message}")))
    }

    /// Reads genomes of this space, for example to start from. `name` is for the error message.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if one is not in the space.
    pub fn read_genomes(&self, name: &str, value: &JsValue) -> Result<Vec<Genome>, JsValue> {
        if value.is_undefined() {
            return Ok(Vec::new());
        }
        if let Self::Custom(_) = self {
            let array = js_sys::Array::from(value);
            return Ok(array.iter().map(Genome::Custom).collect());
        }

        let genomes = self.parse(name, value)?;
        let fit = genomes.iter().all(|genome| self.contains(genome));
        ensure(fit, &format!("{name}: a genome is not in the space")).map_err(raise)?;

        Ok(genomes)
    }

    /// Reads genomes of the right type.
    fn parse(&self, name: &str, value: &JsValue) -> Result<Vec<Genome>, JsValue> {
        /// Reads an array of `T`.
        fn all<T>(name: &str, value: &JsValue) -> Result<Vec<Genome>, JsValue>
        where
            T: serde::de::DeserializeOwned + Into<Genome>,
        {
            let genomes = read::<Vec<T>>(name, value)?;

            Ok(genomes.into_iter().map(Into::into).collect())
        }

        match self {
            Self::Real(_) => all::<Vec<f64>>(name, value),
            Self::Bits(_) => all::<Vec<bool>>(name, value),
            Self::Integers(_) => all::<Vec<u32>>(name, value),
            Self::Permutation(_) | Self::Path { .. } => all::<Vec<usize>>(name, value),
            Self::Chain(_) => all::<Vec<ActionJson>>(name, value),
            Self::Program(..) => all::<Vec<Symbol>>(name, value),
            Self::Custom(_) => Ok(Vec::new()),
        }
    }

    /// Whether `genome` is one of the space.
    fn contains(&self, genome: &Genome) -> bool {
        match (self, genome) {
            (Self::Real(bounds), Genome::Real(x)) => bounds.contains(x),
            (Self::Bits(bits), Genome::Bits(x)) => x.len() == bits.len,
            (Self::Integers(Domains(sizes)), Genome::Integers(x)) => {
                x.len() == sizes.len() && x.iter().zip(sizes).all(|(gene, size)| gene < size)
            }
            (Self::Permutation(p), Genome::Order(x)) => x.len() == p.n && is_permutation(x),
            (Self::Chain(chain), Genome::Chain(x)) => {
                x.len() <= chain.max_len && x.iter().all(|action| chain.genes.is_valid(action))
            }
            (Self::Program(language, max_length), Genome::Program(x)) => {
                x.len() <= *max_length && is_valid(&language.grammar, x)
            }
            (Self::Path { graph, start, goal }, Genome::Order(x)) => {
                x.first() == Some(start) && x.last() == Some(goal) && path_cost(graph, x).is_some()
            }
            _ => false,
        }
    }
}

impl From<Vec<ActionJson>> for Genome {
    fn from(chain: Vec<ActionJson>) -> Self {
        Self::Chain(
            chain
                .into_iter()
                .map(|ActionJson { kind, params }| Action { kind, params })
                .collect(),
        )
    }
}

impl SpaceInput {
    /// Checks the space.
    fn check(self) -> Result<Space, String> {
        match self {
            Self::Real { lower, upper } => Ok(Space::Real(BoundsInput::new(lower, upper).check()?)),
            Self::Bits { length } => {
                at_least("length", length, 1)?;

                Ok(Space::Bits(RandomBits { len: length }))
            }
            Self::Integers { sizes } => {
                ensure(!sizes.is_empty(), "sizes must not be empty")?;
                ensure(sizes.iter().all(|&size| size > 0), "a size is zero")?;

                Ok(Space::Integers(Domains(sizes)))
            }
            Self::Permutation { length } => {
                at_least("length", length, 1)?;

                Ok(Space::Permutation(RandomPermutation { n: length }))
            }
            Self::Chain {
                actions,
                min_length,
                max_length,
            } => {
                at_least("minLength", min_length, 1)?;
                at_least("maxLength", max_length, min_length)?;

                Ok(Space::Chain(RandomChain {
                    genes: action_model(actions)?,
                    min_len: min_length,
                    max_len: max_length,
                }))
            }
            Self::Program {
                arities,
                min_depth,
                max_depth,
                max_length,
            } => {
                at_least("maxDepth", max_depth, min_depth)?;
                at_least("maxLength", max_length, 1)?;

                Ok(Space::Program(
                    RampedHalfAndHalf {
                        grammar: grammar(arities)?,
                        min_depth,
                        max_depth,
                    },
                    max_length,
                ))
            }
            Self::Path { graph, start, goal } => {
                let graph = AnyGraph::try_from(graph)?;
                graph.check_vertex(start)?;
                graph.check_vertex(goal)?;

                Ok(Space::Path { graph, start, goal })
            }
        }
    }
}

/// Builds the language whose symbols take the given numbers of arguments.
///
/// # Errors
///
/// Returns a message if every symbol needs arguments, or there are too many.
pub fn grammar(arities: Vec<u8>) -> Result<Grammar, String> {
    ensure(arities.contains(&0), "a symbol must have the arity 0")?;
    ensure(
        arities.len() <= usize::from(Symbol::MAX),
        "there are too many symbols",
    )?;

    Ok(Grammar::new(arities))
}

/// Builds the types of actions of a chain.
fn action_model(actions: Vec<ActionKindInput>) -> Result<ActionModel, String> {
    ensure(!actions.is_empty(), "actions must not be empty")?;
    let kinds = actions
        .into_iter()
        .map(|action| {
            let params = action.params.into_iter().map(param_spec);

            Ok(ActionKind::new(params.collect::<Result<_, String>>()?))
        })
        .collect::<Result<_, String>>()?;

    Ok(ActionModel::new(kinds))
}

/// Builds the range of one parameter.
fn param_spec(ParamInput { low, high, integer }: ParamInput) -> Result<ParamSpec, String> {
    let (first, last) = if integer {
        (low.ceil(), high.floor())
    } else {
        (low, high)
    };
    ensure(
        first <= last,
        &format!("there is no parameter value between {low} and {high}"),
    )?;

    Ok(ParamSpec { low, high, integer })
}

impl Initializer<Genome> for Space {
    fn initialize<R: Rng + ?Sized>(&mut self, rng: &mut R) -> Genome {
        match self {
            Self::Real(bounds) => bounds.initialize(rng).into(),
            Self::Bits(bits) => bits.initialize(rng).into(),
            Self::Integers(domains) => domains.initialize(rng).into(),
            Self::Permutation(permutation) => permutation.initialize(rng).into(),
            Self::Chain(chain) => chain.initialize(rng).into(),
            Self::Program(language, _) => language.initialize(rng).into(),
            Self::Path { graph, start, goal } => RandomPath {
                graph: &*graph,
                start: *start,
                goal: *goal,
            }
            .initialize(rng)
            .into(),
            Self::Custom(space) => space.initialize(rng),
        }
    }
}
