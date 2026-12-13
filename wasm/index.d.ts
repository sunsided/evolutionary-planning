/**
 * Evolutionary search and sampling-based control.
 *
 * Everything is minimized. A function that returns `Infinity` or `NaN` rejects a candidate.
 * Every run returns when a limit stops it or it has converged; in a browser, call long ones
 * from a Web Worker. The same `seed` gives the same result. Invalid arguments throw an
 * `Error`, and so does a function of yours that throws: the run ends with its error.
 *
 * Objects of a class hold memory of the WebAssembly module. `free()` returns it at once;
 * otherwise the garbage collector does.
 */

/** A box: one lower and one upper bound per value. */
export interface Bounds {
  lower: number[];
  upper: number[];
}

/**
 * A function with the same range as `Math.random`, but decided by the `seed` of the run. Use
 * it only during the call that got it.
 */
export type RandomFunction = () => number;

/** Reports on a run while it goes on. */
export type Event =
  | { type: "generation"; stats: Stats; populationBest: number }
  | { type: "improved"; evaluations: number; cost: number }
  | { type: "restart"; restart: number; population: number };

/** When a run stops, and what every run has. */
export interface RunOptions {
  /** The most evaluations; `Infinity` for no limit. Default: 1 000 000. */
  maxEvaluations?: number;
  /** The most generations. Default: no limit. */
  maxGenerations?: number;
  /** Stops at a cost of at most this. It has no effect with several objectives. */
  targetCost?: number;
  /** The longest time in milliseconds. The result then depends on the machine. */
  timeoutMs?: number;
  /** The seed of every random choice, an integer from 0. Default: 0. */
  seed?: number;
  /** Called with every event. */
  onEvent?: (event: Event) => void;
}

/** The counters of a run. */
export interface Stats {
  evaluations: number;
  generations: number;
  bestCost: number;
}

/**
 * Why a run ended: a limit of {@link RunOptions} (`"budget"`), no more progress
 * (`"stagnation"`), or one of the criteria of CMA-ES and CR-FM-NES.
 */
export type Stop =
  | "budget"
  | "stagnation"
  | "noEffectAxis"
  | "noEffectCoord"
  | "conditionCov"
  | "equalFunValues"
  | "tolXUp"
  | "tolFun"
  | "tolX";

export interface Individual<G> {
  genome: G;
  cost: number;
}

export interface Outcome<G> {
  /** The best genome of the whole run. Missing only if nothing was evaluated. */
  best?: Individual<G>;
  /** The last population, best first. Empty for algorithms without one. */
  population: Individual<G>[];
  stats: Stats;
  stop: Stop;
}

/** The cost of a vector of numbers. */
export type RealObjective = (x: number[]) => number;

// Spaces and operators

/** Vectors of numbers in a box. */
export interface RealSpace extends Bounds {
  type: "real";
}

/** Strings of bits, as booleans. */
export interface BitSpace {
  type: "bits";
  length: number;
}

/** Strings of integers: gene `i` is from 0 to `sizes[i] - 1`. */
export interface IntegerSpace {
  type: "integers";
  sizes: number[];
}

/** Orders of the numbers from 0 to `length - 1`. */
export interface PermutationSpace {
  type: "permutation";
  length: number;
}

/** One action of a chain. */
export interface Action {
  /** The index in {@link ChainSpace.actions}. */
  kind: number;
  /** One value for each of its parameters. */
  params: number[];
}

/** Chains of actions of different lengths, as in GLEAM. */
export interface ChainSpace {
  type: "chain";
  /** The kinds of actions. */
  actions: { params: { low: number; high: number; integer?: boolean }[] }[];
  /** The shortest chain at the start. */
  minLength: number;
  /** The longest chain at any time. */
  maxLength: number;
}

/**
 * Programs for genetic programming. A program is an array of symbols in prefix order: every
 * symbol is followed by its arguments.
 */
export interface ProgramSpace {
  type: "program";
  /** The number of arguments of every symbol. One must be 0. */
  arities: number[];
  /** The smallest depth at the start; a single symbol has the depth 0. */
  minDepth: number;
  /** The largest depth at any time. */
  maxDepth: number;
  /** The most symbols at any time. */
  maxLength: number;
}

/** A grid. Its vertices count the cells row by row: `y * width + x`. */
export interface GridGraph {
  type: "grid";
  /** The rows from top to bottom, all of the same length: `.` is free, `@` is blocked. */
  rows: string[];
  /** Whether diagonal moves are allowed, at a cost of √2. Default: `false`. */
  diagonal?: boolean;
}

/** A graph given by its edges. */
export interface EdgeGraph {
  type: "edges";
  /** The vertices are the numbers from 0 to `vertexCount - 1`. */
  vertexCount: number;
  edges: [from: number, to: number, cost: number][];
  /** `false` if every edge goes both ways. */
  directed: boolean;
}

export type Graph = GridGraph | EdgeGraph;

/** The way from one vertex of a graph to another. */
export interface PathProblem {
  graph: Graph;
  start: number;
  goal: number;
}

/** Paths in a graph from `start` to `goal`, as arrays of vertices. */
export interface PathSpace extends PathProblem {
  type: "path";
}

/**
 * Genomes of any type with your own operators. They must return new genomes and not change
 * their arguments.
 */
export interface CustomSpace<G = any> {
  type: "custom";
  create: (random: RandomFunction) => G;
  /** Default: the children are copies. */
  crossover?: (a: G, b: G, random: RandomFunction) => [G, G];
  /** Default: no mutation. */
  mutate?: (genome: G, random: RandomFunction) => G;
  /** Called with every new genome. */
  repair?: (genome: G, random: RandomFunction) => G;
}

/** What an algorithm searches. */
export type Space =
  | RealSpace
  | BitSpace
  | IntegerSpace
  | PermutationSpace
  | ChainSpace
  | ProgramSpace
  | PathSpace
  | CustomSpace;

/** The genomes of a space. */
export type GenomeOf<S extends Space> = S extends CustomSpace<infer G>
  ? G
  : S extends BitSpace
    ? boolean[]
    : S extends ChainSpace
      ? Action[]
      : number[];

type Sequence = { type: "onePoint" } | { type: "twoPoint" } | { type: "uniform"; swap?: number };

/** How two parents are recombined. The default depends on the space. */
export type Crossover<S extends Space = Space> =
  | { type: "none" }
  | (S extends RealSpace
      ?
          | Sequence
          /** Simulated binary crossover. Default, with `eta` 15. */
          | { type: "sbx"; eta?: number }
          /** Blend crossover. Default `alpha`: 0.5. */
          | { type: "blx"; alpha?: number }
          | { type: "arithmetic" }
          /** The directional variation of MAP-Elites. */
          | { type: "isoLine"; sigmaIso: number; sigmaLine: number }
      : S extends BitSpace | IntegerSpace
        ? /** Default: `"uniform"` with `swap` 0.5. */ Sequence
        : S extends PermutationSpace
          ? /** Default: `"ox"`. */ { type: "pmx" | "ox" | "cx" | "edgeRecombination" }
          : S extends ChainSpace
            ?
                | Sequence
                /** Default. */
                | { type: "cutAndSplice" }
                | { type: "nPoint"; points: number }
                | { type: "segmentExchange" }
            : never);

/** How a genome is changed. The default depends on the space. */
export type Mutation<S extends Space = Space> =
  | { type: "none" }
  /** One of several mutations, chosen by weight each time. */
  | { type: "mix"; of: { weight: number; mutation: Mutation<S> }[] }
  /** Several mutations, one after the other. */
  | { type: "then"; of: Mutation<S>[] }
  | { type: "sometimes"; probability: number; mutation: Mutation<S> }
  | MutationOf<S>;

/**
 * The mutations of one kind of space. `rate` is the probability per gene; its default is one
 * gene on average.
 */
type MutationOf<S extends Space> = S extends RealSpace
  ?
      | { type: "gaussian"; sigma: number; rate?: number }
      /** Default, with `eta` 20. */
      | { type: "polynomial"; eta?: number; rate?: number }
      | { type: "reset"; rate?: number }
  : S extends BitSpace
    ? { type: "bitFlip"; rate?: number }
    : S extends IntegerSpace
      ? /** Default. */ { type: "reset"; rate?: number } | { type: "creep"; maxStep: number; rate?: number }
      : S extends PermutationSpace
        ? /** Default: `"inversion"`. */ OrderMutation
        : S extends ChainSpace
          ? OrderMutation | ChainMutation
          : S extends ProgramSpace
            ? /** Default, with `depth` 2. */ { type: "subtree"; depth?: number } | { type: "point" }
            : S extends PathSpace
              ? /** Default, with 64. */ { type: "reroute"; maxExpansions?: number }
              : never;

type OrderMutation = { type: "swap" | "insertion" | "inversion" | "scramble" };

/**
 * The default for chains is a mix of `insertGene`, `deleteGene`, `replaceGene`, `geneShift`
 * and `paramShift`.
 */
type ChainMutation =
  | {
      type:
        | "geneShift"
        | "insertGene"
        | "deleteGene"
        | "duplicateGene"
        | "replaceGene"
        | "paramNewValue"
        | "paramShift"
        | "actionNewParams";
    }
  | { type: "segmentShift" | "segmentInversion" | "deleteSegment"; maxSegment?: number }
  | { type: "insertSegment"; maxSegment: number };

/**
 * How genomes outside the space get back in. Default: `"clamp"` for numbers and integers.
 * Paths always lose their loops.
 */
export type Repair<S extends Space = Space> =
  | "none"
  | (S extends RealSpace ? "clamp" | "reflect" : S extends IntegerSpace ? "clamp" : never);

/** The operators of an algorithm. A {@link CustomSpace} has its own. */
export interface OperatorOptions<S extends Space = Space> {
  crossover?: Crossover<S>;
  mutation?: Mutation<S>;
  repair?: Repair<S>;
}

/** How parents are chosen. `sampling`: one spin per parent (default) or one for all. */
export type Selection =
  | { type: "tournament"; size: number }
  | { type: "truncation"; fraction: number }
  | { type: "proportional"; sampling?: "roulette" | "universal" }
  /** `pressure` is from 1 (none) to 2. */
  | { type: "ranking"; pressure: number; sampling?: "roulette" | "universal" }
  | { type: "uniform" };

/** A local search that improves children. */
export interface Memetic<S extends Space = Space> {
  local:
    | { type: "hillClimb"; mutation?: Mutation<S> }
    | (S extends RealSpace
        ? {
            /** Rosenbrock's method with rotating coordinates. */
            type: "rosenbrock";
            /** The first step, as a fraction of each value's magnitude. Default: 0.1. */
            initialStep?: number;
            /** The factor after a success, above 1. Default: 3. */
            alpha?: number;
            /** The factor after a failure, below 1. Default: 0.5. */
            beta?: number;
            /** Default: 1e-12. */
            minStep?: number;
          }
        : never);
  /** How often it runs, and for how many evaluations. Default: adaptive. */
  schedule?:
    | { type: "fixed"; probability: number; evaluations: number }
    | {
        type: "adaptive";
        /** The numbers of evaluations to choose from. Default: 50, 100, 200, 400, 800. */
        intensities?: number[];
        /** The probabilities to choose from. Default: 0.1, 0.25, 0.5, 1. */
        frequencies?: number[];
        /** The searches between two adaptations. Default: 20. */
        window?: number;
        /** The smallest probability of a choice. Default: 0.1. */
        floor?: number;
      };
  /** Whether the improved genome replaces the child, not only its cost. Default: `true`. */
  lamarckian?: boolean;
}

// One objective, any genome

/** One generation at a time, or two children at a time that replace the worst. */
export type Scheme = "generational" | "steadyState" | "steadyStateIfBetter";

export interface GeneticAlgorithmOptions<S extends Space = Space>
  extends RunOptions, OperatorOptions<S> {
  /** Default: 100. */
  populationSize?: number;
  /** How many of the best survive unchanged. Default: 1. */
  elitism?: number;
  /** Default: 0.9. */
  crossoverRate?: number;
  /** The probability that a child is mutated at all. Default: 1. */
  mutationRate?: number;
  /** Default: `"generational"`. */
  scheme?: Scheme;
  /** Default: a tournament of 2. */
  selection?: Selection;
  /** Makes it a memetic algorithm. */
  memetic?: Memetic<S>;
  /** Genomes for the first population. Not together with `memetic`. */
  seeds?: GenomeOf<S>[];
}

/** A genetic algorithm. */
export function geneticAlgorithm<S extends Space>(
  space: S,
  objective: (genome: GenomeOf<S>) => number,
  options?: GeneticAlgorithmOptions<S>,
): Outcome<GenomeOf<S>>;

export interface DiffusionModelOptions<S extends Space = Space>
  extends RunOptions, OperatorOptions<S> {
  /** The number of individuals on the ring, at least two demes. Default: 60. */
  populationSize?: number;
  /** An individual and its neighbours, odd, at least 3. Default: 9. */
  demeSize?: number;
  /** Children per mating; the best one competes. Default: 2. */
  offspring?: number;
  /** Default: 0.6. */
  crossoverRate?: number;
  /** When a child replaces its parent. Default: `"localElitist"`. */
  acceptance?: "always" | "localLeast" | "betterParent" | "localElitist";
  /** Stops after this many generations without a better best. */
  maxWithoutImprovement?: number;
  /** Stops after this many generations without an accepted child. */
  maxWithoutAcceptance?: number;
  /** How the partner in the deme is chosen. Default: linear ranking. */
  selection?: Selection;
  /** Makes it HyGLEAM. */
  memetic?: Memetic<S>;
}

/** The diffusion model of GLEAM: a population on a ring that only mates with neighbours. */
export function diffusionModel<S extends Space>(
  space: S,
  objective: (genome: GenomeOf<S>) => number,
  options?: DiffusionModelOptions<S>,
): Outcome<GenomeOf<S>>;

export interface HillClimbOptions<S extends Space = Space> extends RunOptions {
  mutation?: Mutation<S>;
  /** Whether a change without a better cost is kept. Default: `true`. */
  acceptEqual?: boolean;
  /** Starts again after this many failures in a row, at least 1. Default: never. */
  restartAfter?: number;
  /** Where to start. Default: a random genome. */
  start?: GenomeOf<S>;
}

/** Random-mutation hill climbing. */
export function hillClimb<S extends Space>(
  space: S,
  objective: (genome: GenomeOf<S>) => number,
  options?: HillClimbOptions<S>,
): Outcome<GenomeOf<S>>;

// One objective, vectors of numbers

export interface CmaEsSettings {
  /** Candidates per generation. Default: `4 + ⌊3 ln n⌋`. */
  lambda?: number;
  /** Stops when the costs of the last generations are this close. Default: 1e-12. */
  tolFun?: number;
  /** Stops when all deviations are below this. Default: 1e-12 times the initial ones. */
  tolX?: number;
  /** Stops when a deviation grew by this factor. Default: 10 000. */
  tolXUp?: number;
  /** The box in which the objective is evaluated. Default: none. */
  bounds?: Bounds;
  /** The penalty per squared distance from the box, for the ranking only. Default: 1. */
  penalty?: number;
}

export interface CmaEsStart extends CmaEsSettings {
  /** The initial step size: about a third of the distance to the optimum. */
  sigma: number;
  /** The initial covariance matrix, row by row, positive definite. Default: the identity. */
  covariance?: number[];
  /** Stops at this condition number of the covariance matrix. Default: 1e14. */
  maxCondition?: number;
}

export interface CmaEsOptions extends CmaEsStart, RunOptions {}

/** CMA-ES (Hansen's tutorial, with active updates). */
export function cmaEs(
  objective: RealObjective,
  start: number[],
  options: CmaEsOptions,
): Outcome<number[]>;

export interface IpopCmaEsOptions extends CmaEsSettings, RunOptions {
  /** The initial step size as a fraction of the width of the box. Default: 0.3. */
  sigmaFraction?: number;
  /** The growth of the population per restart. Default: 2. */
  factor?: number;
  /** Default: 9. */
  maxRestarts?: number;
  /** Stops a run at this condition number of the covariance matrix. Default: 1e14. */
  maxCondition?: number;
}

/**
 * IPOP-CMA-ES: restarts with a growing population from random points in `start`. Only the
 * option `bounds` limits where the objective is evaluated.
 */
export function ipopCmaEs(
  objective: RealObjective,
  start: Bounds,
  options?: IpopCmaEsOptions,
): Outcome<number[]>;

/** The strategy parameters of Hansen's tutorial. */
export interface CmaEsParameters {
  lambda: number;
  mu: number;
  weights: number[];
  muEff: number;
  cSigma: number;
  dSigma: number;
  cC: number;
  c1: number;
  cMu: number;
}

/**
 * CMA-ES whose candidates you evaluate, for example in parallel or against the real world.
 * The options `bounds` and `penalty` have no effect here.
 */
export class CmaEs {
  constructor(start: number[], options: CmaEsStart & { seed?: number });
  /** New candidates. */
  ask(): number[][];
  /** Their costs, in the same order. Returns why to stop, if there is a reason. */
  tell(costs: number[]): Stop | undefined;
  /** The best guess at the optimum. */
  readonly mean: number[];
  setMean(mean: number[]): void;
  readonly sigma: number;
  /** The covariance matrix, row by row. */
  readonly covariance: number[];
  readonly condition: number;
  readonly generation: number;
  readonly parameters: CmaEsParameters;
  free(): void;
}

export interface CrFmNesStart extends CmaEsSettings {
  /** The initial step size. */
  sigma: number;
  /** Candidates per generation, even. Default: as CMA-ES, rounded up. */
  lambda?: number;
}

export interface CrFmNesOptions extends CrFmNesStart, RunOptions {}

/** CR-FM-NES, for hundreds of variables and more: its time and memory grow linearly. */
export function crFmNes(
  objective: RealObjective,
  start: number[],
  options: CrFmNesOptions,
): Outcome<number[]>;

/** CR-FM-NES whose candidates you evaluate. `bounds` and `penalty` have no effect here. */
export class CrFmNes {
  constructor(start: number[], options: CrFmNesStart & { seed?: number });
  /** New candidates. */
  ask(): number[][];
  /** Their costs, in the same order. Returns why to stop, if there is a reason. */
  tell(costs: number[]): Stop | undefined;
  /** The best guess at the optimum. */
  readonly mean: number[];
  readonly sigma: number;
  /** The standard deviation of every variable. */
  readonly deviations: number[];
  free(): void;
}

export interface EvolutionStrategyOptions extends RunOptions {
  /** The number of parents μ. Default: 15. */
  mu?: number;
  /** The parents ρ of each child. Default: 2. */
  rho?: number;
  /** The number of children λ. Default: 100. */
  lambda?: number;
  /** Whether parents compete with the children (`"plus"`). Default: `"comma"`. */
  survival?: "comma" | "plus";
  /** Default: `"perCoordinate"`. */
  stepSizes?: "global" | "perCoordinate";
  /** Default: `"intermediate"`. */
  recombination?: "intermediate" | "discrete";
  /** The first step size as a fraction of the width of the box. Default: 0.3. */
  initialSigma?: number;
  minSigma?: number;
}

/** A (μ/ρ +, λ) evolution strategy that adapts its step sizes. */
export function evolutionStrategy(
  objective: RealObjective,
  bounds: Bounds,
  options?: EvolutionStrategyOptions,
): Outcome<number[]>;

export interface OnePlusOneOptions extends RunOptions {
  /** The initial step size. */
  sigma: number;
  minSigma?: number;
}

/** The (1+1) evolution strategy with the one-fifth success rule. */
export function onePlusOne(
  objective: RealObjective,
  start: number[],
  options: OnePlusOneOptions,
): Outcome<number[]>;

export interface DifferentialEvolutionOptions extends RunOptions {
  /** At least 6. Default: 40. */
  populationSize?: number;
  /** The factor F of the differences. Default: 0.5. */
  f?: number;
  /** The crossover rate CR. Default: 0.9. */
  cr?: number;
  /** Default: `"rand1"`. */
  strategy?: "rand1" | "best1" | "currentToBest1" | "rand2";
  /** Default: `"binomial"`. */
  crossover?: "binomial" | "exponential";
  /** Default: `"latinHypercube"`. */
  initialization?: "uniform" | "latinHypercube";
  /** Vectors for the first population, for example from a {@link WarmStartLibrary}. */
  seeds?: number[][];
}

/** Differential evolution. */
export function differentialEvolution(
  objective: RealObjective,
  bounds: Bounds,
  options?: DifferentialEvolutionOptions,
): Outcome<number[]>;

export interface RadesOptions extends RunOptions {
  /** At least 3. Default: 10. */
  populationSize?: number;
  /** Default: 0.7. */
  f?: number;
  /** Default: 0.5. */
  cr?: number;
  /** Failures in a row before a member starts again. Default: 128. */
  stagnation?: number;
  /** The exponent of the restart distribution, above 1. Default: 2. */
  beta?: number;
}

/** RADES: differential evolution whose stuck members start again near the best one. */
export function rades(
  objective: RealObjective,
  bounds: Bounds,
  options?: RadesOptions,
): Outcome<number[]>;

/** Solutions of earlier tasks, found again by a vector that describes the task. */
export class WarmStartLibrary {
  constructor();
  readonly length: number;
  insert(descriptor: number[], solution: number[]): void;
  /** The solution of the nearest task within `radius`. */
  nearest(query: number[], radius: number): { distance: number; solution: number[] } | undefined;
  /** Up to `count` solutions within `radius`, nearest first. */
  neighbours(query: number[], radius: number, count: number): number[][];
  free(): void;
}

// Several objectives

/** The costs of a genome, with the amount by which it violates constraints, if any. */
export type Objectives = number[] | { objectives: number[]; violation: number };

export interface Evaluated<G> {
  genome: G;
  objectives: number[];
  /** 0 if the genome satisfies all constraints. */
  violation: number;
}

export interface MultiOutcome<G> {
  /** The best compromises: no other one is better in every objective. */
  front: Evaluated<G>[];
  population: Evaluated<G>[];
  stats: { evaluations: number; generations: number };
  stop: Stop;
}

interface MultiObjectiveOptions<S extends Space> extends RunOptions, OperatorOptions<S> {
  /** Default: 0.9 for NSGA-II, 1 for the others. */
  crossoverRate?: number;
  /** The probability that a child is mutated at all. Default: 1. */
  mutationRate?: number;
}

export interface Nsga2Options<S extends Space = Space> extends MultiObjectiveOptions<S> {
  /** The number of objectives. */
  objectives: number;
  /** Default: 100. */
  populationSize?: number;
}

/** NSGA-II, for two or three objectives. */
export function nsga2<S extends Space>(
  space: S,
  evaluate: (genome: GenomeOf<S>) => Objectives,
  options: Nsga2Options<S>,
): MultiOutcome<GenomeOf<S>>;

export interface Nsga3Options<S extends Space = Space> extends MultiObjectiveOptions<S> {
  /** Directions to find solutions for, one value per objective: {@link dasDennis}. */
  references: number[][];
  /** Default: the number of references, rounded up to a multiple of 4. */
  populationSize?: number;
}

/** NSGA-III, for three objectives and more. */
export function nsga3<S extends Space>(
  space: S,
  evaluate: (genome: GenomeOf<S>) => Objectives,
  options: Nsga3Options<S>,
): MultiOutcome<GenomeOf<S>>;

export interface MoeadOptions<S extends Space = Space> extends MultiObjectiveOptions<S> {
  /** One weight vector per member of the population, at least two: {@link dasDennis}. */
  weights: number[][];
  /** The number of neighbours that cooperate. Default: 20. */
  neighbourhood?: number;
  /** The probability of mating within the neighbourhood. Default: 0.9. */
  delta?: number;
  /** The most members that one child replaces. Default: 2. */
  maxReplacements?: number;
  /** Default: `"tchebycheff"`. */
  decomposition?:
    | { type: "weightedSum" }
    | { type: "tchebycheff" }
    | { type: "pbi"; theta: number };
  /** Keeps the best compromises of the whole run, at most this many. Default: no archive. */
  archive?: number;
}

/** MOEA/D: one scalar problem per weight vector. */
export function moead<S extends Space>(
  space: S,
  evaluate: (genome: GenomeOf<S>) => Objectives,
  options: MoeadOptions<S>,
): MultiOutcome<GenomeOf<S>>;

export interface MapElitesOptions<S extends Space = Space>
  extends RunOptions, OperatorOptions<S> {
  /** The cells: the range of every value of a descriptor, and the number of parts. */
  grid: { lower: number[]; upper: number[]; bins: number[] };
  /** Random genomes at the start. Default: 100. */
  initial?: number;
  /** Default: 0. */
  crossoverRate?: number;
  /** Default: 1. */
  mutationRate?: number;
  /** Children per generation, which only matters for the events. Default: 100. */
  batch?: number;
}

export interface MapElitesOutcome<G> {
  /** The best genome of every cell that was reached. */
  elites: { cell: number; genome: G; cost: number; descriptor: number[] }[];
  /** The fraction of cells that were reached. */
  coverage: number;
  stats: Stats;
  stop: Stop;
}

/** MAP-Elites: the best genome for every kind of behaviour. */
export function mapElites<S extends Space>(
  space: S,
  evaluate: (genome: GenomeOf<S>) => { cost: number; descriptor: number[] },
  options: MapElitesOptions<S>,
): MapElitesOutcome<GenomeOf<S>>;

/** Whether `a` is at least as good as `b` everywhere and better somewhere. */
export function dominates(a: number[], b: number[]): boolean;

/** {@link dominates}, where a smaller violation comes first. */
export function constrainedDominates(
  a: number[],
  violationA: number,
  b: number[],
  violationB: number,
): boolean;

/** The indices of the points in fronts, the best front first. */
export function nonDominatedSort(points: number[][], violations?: number[]): number[][];

/** The indices of the points that no other point dominates. */
export function nonDominated(points: number[][]): number[];

/** How much room each member of `front` has around it; `Infinity` at the ends. */
export function crowdingDistance(points: number[][], front: number[]): number[];

/** The volume between the points and a `reference` that is worse than all of them. */
export function hypervolume(points: number[][], reference: number[]): number;

/** Evenly spread weight vectors: all multiples of `1 / divisions` that sum to 1. */
export function dasDennis(objectives: number, divisions: number): number[][];

/** Two layers of {@link dasDennis}, for many objectives. */
export function twoLayer(objectives: number, outer: number, inner: number): number[][];

/** Collects the best compromises. */
export class ParetoArchive<G = unknown> {
  /** With a `capacity`, the most crowded member leaves a full archive. */
  constructor(capacity?: number);
  /** Returns whether the genome entered the archive. */
  insert(genome: G, objectives: number[], violation?: number): boolean;
  readonly members: Evaluated<G>[];
  free(): void;
}

// Control

export interface MppiOptions {
  /** The number of steps of a plan. */
  steps: number;
  /** The standard deviation of the noise, one value per control. */
  sigma: number[];
  /** Candidates per update. Default: 256. */
  samples?: number;
  /** The temperature: small values follow the best candidates. Default: 1. */
  lambda?: number;
  /** Penalizes effort (0) or changes of the plan (1). Default: 0. */
  persistence?: number;
  /** The fraction of candidates around zero instead of the plan. Default: 0.01. */
  exploration?: number;
  /** Smooths the plan over `2 * smoothing + 1` steps. Default: 0, off. */
  smoothing?: number;
  /** The range of every control, at every step. */
  bounds?: Bounds;
  /** The noise over time: LP-MPPI and colored noise. Default: `"white"`. */
  noise?:
    | { type: "white" }
    /** `cutoff` is between 0 and 1, the fastest change there is. */
    | { type: "lowPass"; cutoff: number; order: number }
    /** The power falls with `frequency ** -exponent`. */
    | { type: "colored"; exponent: number };
  /** The correlation matrix of the controls, row by row. */
  controlCorrelation?: number[];
  /**
   * DIAL-MPC: several updates per plan with less and less noise. Defaults: 4 stages,
   * `stageDecay` 0.5, `horizonDecay` 1. `Infinity` turns a decay off.
   */
  annealing?: { stages?: number; stageDecay?: number; horizonDecay?: number };
  /**
   * Estimates a quadratic model of the cost with `2 * pairs` more evaluations per update,
   * for the noise (`"covariance"`, CoVO-MPC) or for the samples (`"proposal"`,
   * variance-reduced MPPI). Defaults: `"proposal"`, 128 pairs, `spread` 1, `smoothing` 0.8.
   * Only {@link Mppi.replan} uses it.
   */
  curvature?: {
    usage?: "covariance" | "proposal";
    pairs?: number;
    spread?: number;
    smoothing?: number;
  };
  /**
   * SVG-MPPI: particles that first pick one way around an obstacle. Defaults: 1 particle,
   * 5 iterations, 32 samples, `step` 1, `deviations` from 0.2 to 1 times `sigma`. Only
   * {@link Mppi.replan} uses it. It works best with a `persistence` of 1: below that it often
   * keeps the current plan and only fits the noise.
   */
  guide?: {
    particles?: number;
    iterations?: number;
    samples?: number;
    step?: number;
    deviations?: [low: number, high: number];
  };
  /** dsMPPI: one fixed set of evenly spread points instead of random ones. */
  points?: "random" | "fixed";
  /** How many of the best candidates are sampled again. Default: 0. */
  elites?: number;
  /** Adapts `lambda` so that about this many candidates matter, for example `[5, 10]`. */
  weightRange?: [low: number, high: number];
  /** Fits the noise to the good candidates from stage to stage, below 1. Default: off. */
  varianceMomentum?: number;
  /** Default: 0. */
  seed?: number;
}

/** The result of an update. Plans hold the controls of the first step first. */
export interface MppiPlan {
  /** The new plan: an average, which was not evaluated itself. */
  controls: number[];
  /** The controls of the first step: what to execute now. */
  first: number[];
  /** The best candidate. */
  best: number[];
  /** The cost of `best`; `Infinity` if all candidates failed, and the plan is the old one. */
  minCost: number;
  /** How many candidates mattered. Close to 1, `lambda` is too small. */
  effectiveSamples: number;
}

/** A quadratic model of the cost around `center`, for whole plans. */
export interface CostModel {
  center: number[];
  gradient: number[];
  /** Symmetric, row by row. */
  hessian: number[];
}

/**
 * Model predictive path integral control. `objective` simulates a plan from the current
 * state and returns its cost.
 */
export class Mppi {
  constructor(options: MppiOptions);
  /** Moves the plan on by one step and improves it. */
  replan(objective: RealObjective): MppiPlan;
  /** Candidates to evaluate yourself. Call {@link Mppi.advance} between two periods. */
  ask(): number[][];
  /** Candidates around the optimum of `model`. */
  askWithModel(model: CostModel): number[][];
  /** The costs of the candidates, in the same order. */
  tell(costs: number[]): MppiPlan;
  /** Moves the plan on by one step, after its first controls were executed. */
  advance(): void;
  /** Back to a plan of zeros, for a new task. */
  reset(): void;
  /**
   * Changes the plan until `violation` is 0, for example with {@link barrierViolation}.
   * Execute the first controls of {@link Mppi.nominal} afterwards.
   */
  repair(
    violation: RealObjective,
    options?: RepairOptions,
  ): { violation: number; evaluations: number };
  /** The current plan. */
  readonly nominal: number[];
  setNominal(controls: number[]): void;
  readonly sigma: number[];
  setSigma(sigma: number[]): void;
  /** The temperature, which the option `weightRange` adapts. */
  readonly lambda: number;
  setLambda(lambda: number): void;
  /** Samples with a covariance over the whole plan, for example {@link optimalCovariance}. */
  setCovariance(covariance: number[]): void;
  clearCovariance(): void;
  /** Penalizes the distance from these controls instead of the effort. */
  setReference(controls: number[]): void;
  clearReference(): void;
  free(): void;
}

/** The best covariance of the noise for a cost with this Hessian (CoVO-MPC). */
export function optimalCovariance(hessian: number[], deviation: number): number[];

/** Fits a {@link CostModel} to `2 * pairs` evaluations around `center`. */
export function estimateModel(
  objective: RealObjective,
  center: number[],
  deviations: number[],
  options: { pairs: number; seed?: number },
): CostModel;

export interface OnlineOptimizerOptions {
  /** The number of steps of a plan. */
  steps: number;
  /** The number of controls per step. */
  controls: number;
  /** The step size of a new search. Default: 0.5. */
  sigma?: number;
  /** The smallest step size of a continued search. Default: 0.05. */
  minSigma?: number;
  /** Evaluations per plan. Default: 300. */
  evaluations?: number;
  /** Candidates per generation. */
  lambda?: number;
  /** The range of every control, at every step. */
  bounds?: Bounds;
  /** How close a solved task must be to start from its solution. Default: 0.05. */
  libraryRadius?: number;
  /** Default: 0. */
  seed?: number;
}

export interface Replan {
  controls: number[];
  /** The controls of the first step: what to execute now. */
  first: number[];
  cost: number;
  /** Whether the search started fresh, from the last plan or from the library. */
  warmStart: "cold" | "shifted" | "library";
}

/** Plans trajectories with CMA-ES, each from the one before. */
export class OnlineOptimizer {
  constructor(options: OnlineOptimizerOptions);
  /** `descriptor` describes the task, to find a similar one in the library. */
  replan(objective: RealObjective, descriptor?: number[]): Replan;
  /** Stores the last plan in the library. */
  remember(descriptor: number[]): void;
  /** Starts a new task. */
  reset(): void;
  /** A copy of the library. */
  readonly library: WarmStartLibrary;
  /** Replaces the library by a copy of `library`. */
  setLibrary(library: WarmStartLibrary): void;
  free(): void;
}

/** What happens when an action is taken in a state. It must not change `state`. */
export type ForwardModel<S, A> = (
  state: S,
  action: A,
  random: RandomFunction,
) => { state: S; cost: number; done: boolean };

/** Where random actions come from: a number below `count`, a vector or your function. */
export type Actions<A> =
  | (A extends number ? { type: "discrete"; count: number } : never)
  | (A extends number[] ? { type: "real"; lower: number[]; upper: number[] } : never)
  | ((random: RandomFunction) => A);

export interface RollingHorizonOptions<A = any> {
  /** The number of actions of a plan. Default: 10. */
  horizon?: number;
  /** Default: 1, which is hill climbing. */
  populationSize?: number;
  /** Evaluated plans per decision. Default: 200. */
  evaluations?: number;
  /** The weight of every step compared with the one before, at most 1. Default: 1. */
  discount?: number;
  /** Simulations per evaluation, for a model with randomness. Default: 1. */
  rollouts?: number;
  /** Starts from the plan of the last decision. Default: `true`. */
  shiftBuffer?: boolean;
  /** Evaluates the best plan again, so that luck does not last. Default: `false`. */
  reevaluate?: boolean;
  /** The probability of a new action per step. Default: one step on average. */
  mutationRate?: number;
  /** Replaces the mutation: returns a changed copy of the same length. */
  mutate?: (sequence: A[], random: RandomFunction) => A[];
  /** Default: 0. */
  seed?: number;
}

export interface Decision<A> {
  /** What to do now: the first action of the plan. */
  action: A;
  plan: A[];
  cost: number;
  evaluations: number;
}

/** Rolling horizon evolution: plans actions with a model of the world. */
export class RollingHorizon<A = number> {
  constructor(actions: Actions<A>, options?: RollingHorizonOptions<A>);
  plan<S>(model: ForwardModel<S, A>, state: S): Decision<A>;
  /** Forgets the last plan, at the start of a new episode. */
  reset(): void;
  free(): void;
}

/** The cost of a sequence of actions. */
export function rollout<S, A>(
  model: ForwardModel<S, A>,
  state: S,
  sequence: A[],
  options?: { discount?: number; seed?: number },
): number;

// Safety and risk

/**
 * How much faster than allowed a safety margin falls along a trajectory: the sum of
 * `max(decay * values[k - 1] - values[k], 0)`. 0 means that the trajectory is safe.
 */
export function barrierViolation(values: number[], decay: number): number;

export interface RepairOptions {
  /** Default: 20. */
  iterations?: number;
  /** The change per unit of the gradient. Default: 0.2. */
  step?: number;
  /** How many values at the start of the plan may change. Default: all. */
  values?: number;
  /** The change of a value for the gradient. Default: 0.0001. */
  difference?: number;
}

/** Changes a plan step by step until `violation` is 0, or as small as it gets. */
export function repairPlan(
  plan: number[],
  violation: RealObjective,
  options?: RepairOptions & { bounds?: Bounds },
): { plan: number[]; violation: number; evaluations: number };

/**
 * The conditional value at risk: the mean of the worst `1 - level` of the losses. `level` is
 * at least 0 and below 1.
 */
export function cvar(losses: number[], level: number): number;

/** How far the real disturbances may be from the simulated ones (Wasserstein distance). */
export interface Ambiguity {
  radius: number;
  /** How much a loss changes per unit of disturbance, at most. */
  lipschitz: number;
  /** The order of the distance, at least 1. */
  order: number;
}

/** By how much {@link cvar} can rise under such disturbances. */
export function ambiguityMargin(ambiguity: Ambiguity, level: number): number;

export interface RiskAverseOptions {
  /** Simulations with disturbances per candidate. Default: 32. */
  scenarios?: number;
  /** The level of {@link cvar}. Default: 0.9. */
  level?: number;
  /** Stretches the losses around their mean. Default: 1. */
  contrast?: number;
  ambiguity?: Ambiguity;
  /**
   * What a risk above `limit` costs: `weight` times the whole risk (`"jump"`) or the excess
   * (`"hinge"`). Default: a hinge above 0 with weight 1.
   */
  penalty?: { type: "jump" | "hinge"; limit: number; weight: number };
  /** Whether all candidates meet the same disturbances. Default: `true`. */
  commonScenarios?: boolean;
  /** Default: 0. */
  seed?: number;
}

/**
 * Adds the risk of a candidate to its cost. Pass
 * `(candidate) => riskAverse.evaluate(candidate)` as the objective of any algorithm.
 */
export class RiskAverse<G = number[]> {
  /**
   * `cost` is the cost without disturbances. `losses` simulates one random disturbance and
   * returns the loss of every step, or one for all; always the same number of losses.
   */
  constructor(
    cost: (candidate: G) => number,
    losses: (candidate: G, random: RandomFunction) => number[],
    options?: RiskAverseOptions,
  );
  evaluate(candidate: G): number;
  /** The risk of every step. */
  risks(candidate: G): number[];
  /** Changes the disturbances. */
  reseed(seed: number): void;
  free(): void;
}

/**
 * A formula of signal temporal logic. Signals count from 0, and the steps `from` and `to` of a
 * window count from the current step, both included.
 */
export type Formula =
  | { type: "true" }
  | { type: "atLeast" | "atMost"; signal: number; threshold: number }
  | { type: "not"; formula: Formula }
  | { type: "and" | "or"; formulas: Formula[] }
  | { type: "always" | "eventually"; from: number; to: number; formula: Formula }
  /** `right` holds at some step of the window, and `left` at every step before. */
  | { type: "until"; from: number; to: number; left: Formula; right: Formula };

/**
 * The values of all signals at every step. A signal or step that a formula needs and the trace
 * does not have counts as `-Infinity`.
 */
export type Trace = number[][];

/** How clearly a trace satisfies a formula; negative if it does not. */
export function stlRobustness(formula: Formula, trace: Trace): number;

/** How much a trace violates a formula; 0 if it does not. */
export function stlViolation(formula: Formula, trace: Trace): number;

/** {@link stlRobustness} from every step on. */
export function stlSignal(formula: Formula, trace: Trace): number[];

/** The number of parts of a formula. */
export function stlComplexity(formula: Formula): number;

/** All thresholds of a formula, from left to right. */
export function stlThresholds(formula: Formula): number[];

/**
 * A copy with other thresholds, in the order of {@link stlThresholds}. Those without a new value
 * stay.
 */
export function stlWithThresholds(formula: Formula, thresholds: number[]): Formula;

export interface StlScoreOptions {
  /** The penalty for negative examples that satisfy the formula. Default: 2. */
  negativeWeight?: number;
  /** The penalty per part of the formula. Default: 0.01. */
  complexityWeight?: number;
  /** The initial step size of the search. Default: 1. */
  sigma?: number;
  /** Default: 3000. */
  evaluations?: number;
}

/** How well a formula separates positive from negative examples; larger is better. */
export function stlScore(
  formula: Formula,
  positives: Trace[],
  negatives: Trace[],
  options?: StlScoreOptions,
): number;

/** Finds the thresholds of `template` with the best {@link stlScore}. */
export function stlFit(
  template: Formula,
  positives: Trace[],
  negatives: Trace[],
  options?: StlScoreOptions & { seed?: number },
): { formula: Formula; score: number };

/** The candidate whose trace satisfies the formula most clearly. */
export function stlShield<C>(
  formula: Formula,
  candidates: C[],
  rollout: (candidate: C) => Trace,
): { index: number; robustness: number } | undefined;

// Paths

export interface GraphPath {
  path: number[];
  cost: number;
}

/** Searches a short path with a genetic algorithm. */
export function evolvePath(
  problem: PathProblem,
  options?: Omit<RunOptions, "onEvent"> & {
    /** Default: 50. */
    populationSize?: number;
    /** The longest search for a detour. Default: 64. */
    maxExpansions?: number;
  },
): GraphPath | undefined;

/** The shortest path, by Dijkstra's algorithm. */
export function shortestPath(problem: PathProblem): GraphPath | undefined;

/** The cost of a path; `undefined` if an edge is missing. */
export function pathCost(graph: Graph, path: number[]): number | undefined;

/** The settings of a genetic algorithm that searches paths. */
export interface Planner {
  selection:
    | { type: "tournament"; size: number }
    | { type: "truncation"; fraction: number }
    | { type: "roulette" }
    | { type: "ranking"; pressure: number };
  elitism: number;
  crossoverRate: number;
  mutationRate: number;
  populationSize: number;
  maxExpansions: number;
  scheme: Scheme;
}

/**
 * Searches the best {@link Planner} for a set of problems, itself with a genetic algorithm.
 * See {@link scorePlanner} for the score.
 */
export function evolvePlanner(
  problems: PathProblem[],
  options: {
    /** The number of planners per generation. */
    populationSize: number;
    /** The number of planners that are tried in all. */
    planners: number;
    /** The number of paths that a planner may try per problem. Default: 1000. */
    evaluations?: number;
    seed?: number;
  },
): { planner: Planner; score: number };

/** The planner that 18 bits stand for. */
export function decodePlanner(bits: boolean[]): Planner;

/** The length of the path that a planner finds; `Infinity` if it finds none. */
export function runPlanner(
  planner: Planner,
  problem: PathProblem,
  options?: { evaluations?: number; seed?: number },
): number;

/** How much longer than the shortest paths a planner's are on average; 0.1 means 10 %. */
export function scorePlanner(
  planner: Planner,
  problems: PathProblem[],
  options?: { evaluations?: number },
): number;

// Classical planning

/** An operator of a plan: its index in the task and its name. */
export interface PlanStep {
  operator: number;
  name: string;
}

export interface PlanOutcome {
  /** Missing if no plan was found. */
  plan?: PlanStep[];
  cost?: number;
  stats: Stats;
  stop: Stop;
}

/**
 * Searches a cheap plan for a planning task in the `output.sas` format of Fast Downward's
 * translator.
 */
export function evolvePlan(
  sas: string,
  options?: Omit<RunOptions, "onEvent"> & {
    /** Default: 60. */
    populationSize?: number;
    /** The longest chain of operators. Default: 40. */
    maxLength?: number;
    /** Skip operators that are not applicable, or stop at them. Default: `"skip"`. */
    decoding?: "skip" | "strict";
    /** Whether such operators are dropped from the genome or replaced. Default: `"off"`. */
    repair?: "off" | "drop" | "replace";
  },
): PlanOutcome;

/** Simulates a chain of operators, given by their indices. */
export function decodePlan(
  sas: string,
  chain: number[],
  options?: { decoding?: "skip" | "strict" },
): {
  /** The operators that were executed. */
  plan: PlanStep[];
  cost: number;
  reachesGoal: boolean;
  unsatisfiedGoals: number;
  /** What {@link evolvePlan} minimizes. */
  score: number;
};

// Programs

/** Whether `program` is complete in the language of a {@link ProgramSpace}. */
export function isProgram(arities: number[], program: number[]): boolean;

/** The depth of a program; a single symbol has the depth 0. */
export function programDepth(arities: number[], program: number[]): number;

/** The positions of the arguments of the symbol at position `at`. */
export function programChildren(arities: number[], program: number[], at: number): number[];

/** The position after the last symbol that belongs to the one at position `at`. */
export function subtreeEnd(arities: number[], program: number[], at: number): number;

// Randomness

/** The random generator of the library, SplitMix64. */
export class Random {
  constructor(seed: number);
  /** A number from 0 to below 1. */
  next(): number;
  uniform(low: number, high: number): number;
  /** A number from the standard normal distribution. */
  normal(): number;
  /** An independent generator, for example one per run. The same `stream` gives the same one. */
  fork(stream: number): Random;
  /** An integer from 0 to `count - 1`. */
  below(count: number): number;
  /** `true` with the given probability. */
  chance(probability: number): boolean;
  free(): void;
}

// Test problems

/** The sum of squares. Best: 0 at the origin. */
export function sphere(x: number[]): number;

/** A sphere stretched by up to 10^6. Best: 0 at the origin. */
export function ellipsoid(x: number[]): number;

/** A curved valley. Best: 0 where all values are 1. */
export function rosenbrock(x: number[]): number;

/** Many local optima. Best: 0 at the origin. */
export function rastrigin(x: number[]): number;

/** The number of bits that are `false`. */
export function oneMax(bits: boolean[]): number;

/** The number of bits from the first `false` on. */
export function leadingOnes(bits: boolean[]): number;

/** The travelling salesperson problem. */
export class Tour {
  constructor(cities: [x: number, y: number][]);
  /** Cities on a circle with the radius 1, in a mixed order. */
  static circle(count: number): Tour;
  /** The length of the best tour of {@link Tour.circle}. */
  static circleOptimum(count: number): number;
  readonly cities: [x: number, y: number][];
  /** The length of the closed tour. */
  length(order: number[]): number;
  free(): void;
}

/** Two objectives, `x²` and `(x - 2)²`, for the first value of `x`. */
export function schaffer(x: number[]): number[];

/** ZDT1 to ZDT3: two objectives for values between 0 and 1. */
export function zdt(problem: 1 | 2 | 3, x: number[]): number[];

/** The best second objective of a {@link zdt} problem for a first one. */
export function zdtFront(problem: 1 | 2 | 3, f1: number): number;

/** DTLZ1 and DTLZ2: any number of objectives for at least as many values from 0 to 1. */
export function dtlz(problem: 1 | 2, objectives: number, x: number[]): number[];

/** LOTZ: the negated numbers of leading `true` and trailing `false` bits. */
export function lotz(bits: boolean[]): number[];

/** A knapsack problem with two values per item. */
export class Knapsack {
  constructor(items: [weight: number, value1: number, value2: number][], capacity: number);
  /** A random problem. */
  static generate(count: number, seed: number): Knapsack;
  readonly items: [weight: number, value1: number, value2: number][];
  readonly capacity: number;
  /** The negated values of the items that are taken, and the excess weight. */
  assess(take: boolean[]): { objectives: [number, number]; violation: number };
  free(): void;
}

/** A point in the plane. */
export type Point = [x: number, y: number];

/** Robots that cross an intersection. */
export interface IntersectionScene {
  /** The path that each robot would take alone, from its start to its goal. */
  robots: Point[][];
  /** Rectangular buildings. */
  blocks: { min: Point; max: Point }[];
  /** The smallest distance between two robots. */
  safety: number;
  /** The ranges of the two parameters of a robot. */
  parameterBounds: [Point, Point];
  /** The cost of one time step. */
  timeCost: number;
}

/** The coordination of robots, with two parameters per robot to optimize. */
export class Intersection {
  constructor(scene: IntersectionScene);
  /** One to eight robots that drive straight across. */
  static crossing(robots: number): Intersection;
  /** One to twelve robots, two thirds of which turn. */
  static turning(robots: number): Intersection;
  readonly scene: IntersectionScene;
  /** The range of every parameter. */
  readonly bounds: Bounds;
  /** The objective. */
  cost(x: number[]): number;
  /** The position of every robot at every time step; `undefined` if one finds no way. */
  plan(x: number[]): Point[][] | undefined;
  trajectoryCost(trajectory: Point[]): number;
  /** How often two robots are closer than `safety`. */
  collisions(trajectories: Point[][]): number;
  free(): void;
}
