// The package must offer everything the Rust crate does. These tests fail when the crate gets
// a public item, or the module a function, that is not covered.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import * as ep from "@sunsided/evolutionary-planning";
import { rustItems } from "./rust-items.js";

const read = (path) => readFileSync(new URL(path, import.meta.url), "utf8");

/**
 * The counterpart of each public Rust item, by module: an export, a type of index.d.ts, or in
 * quotes the string that chooses it in an option.
 */
const counterparts = {
  "": {
    Budget: "RunOptions",
    Event: "Event",
    Individual: "Individual",
    Limits: "RunOptions",
    MultiOutcome: "MultiOutcome",
    Outcome: "Outcome",
    SplitMix64: "Random",
    Stats: "Stats",
    Stop: "Stop",
    below: "Random",
    chance: "Random",
    standard_normal: "Random",
    uniform: "Random",
    unit_f64: "Random",
  },
  barrier: { Repair: "RepairOptions", Repaired: "repairPlan", violation: "barrierViolation" },
  budget: { Budget: "RunOptions", Limits: "RunOptions", Stats: "Stats", Stop: "Stop" },
  cmaes: {
    CmaEs: "CmaEs",
    Config: "CmaEsSettings",
    Ipop: "ipopCmaEs",
    Parameters: "CmaEsParameters",
    Termination: "Stop",
  },
  cost: { Individual: "Individual" },
  cr_fm_nes: { Config: "CrFmNesStart", CrFmNes: "CrFmNes" },
  de: {
    Config: "DifferentialEvolutionOptions",
    CrossoverKind: '"exponential"',
    De: "differentialEvolution",
    Initialization: '"latinHypercube"',
    Strategy: '"currentToBest1"',
    WarmStartLibrary: "WarmStartLibrary",
  },
  "de::rades": { Config: "RadesOptions", Rades: "rades" },
  diffusion: {
    Acceptance: '"localElitist"',
    Config: "DiffusionModelOptions",
    Diffusion: "diffusionModel",
  },
  es: {
    Config: "EvolutionStrategyOptions",
    Es: "evolutionStrategy",
    OnePlusOne: "onePlusOne",
    Recombination: '"discrete"',
    StepSizes: '"perCoordinate"',
    Survival: '"plus"',
  },
  ga: {
    Config: "GeneticAlgorithmOptions",
    Ga: "geneticAlgorithm",
    Operators: "OperatorOptions",
    Scheme: "Scheme",
  },
  gp: {
    Grammar: "ProgramSpace",
    PointMutation: '"point"',
    RampedHalfAndHalf: "ProgramSpace",
    SubtreeCrossover: "ProgramSpace",
    SubtreeMutation: '"subtree"',
    Symbol: "ProgramSpace",
    children: "programChildren",
    depth: "programDepth",
    is_valid: "isProgram",
    subtree_end: "subtreeEnd",
  },
  graph_path: {
    AdjacencyList: "EdgeGraph",
    CommonVertex: "PathSpace",
    Config: "evolvePath",
    Graph: "Graph",
    Grid: "GridGraph",
    PathLength: "pathCost",
    RandomPath: "PathSpace",
    RemoveLoops: "PathSpace",
    Reroute: '"reroute"',
    dijkstra: "shortestPath",
    path_cost: "pathCost",
    solve: "evolvePath",
  },
  hill_climb: { Config: "HillClimbOptions", HillClimber: "hillClimb" },
  map_elites: {
    Archive: "MapElitesOutcome",
    Config: "MapElitesOptions",
    Elite: "MapElitesOutcome",
    Grid: "MapElitesOptions",
    MapElites: "mapElites",
    QdOutcome: "MapElitesOutcome",
    QdProblem: "mapElites",
  },
  memetic: {
    Adaptive: '"adaptive"',
    HillClimb: '"hillClimb"',
    Levels: '"adaptive"',
    LocalSearch: "Memetic",
    Memetic: "Memetic",
    Rosenbrock: '"rosenbrock"',
    Schedule: '"fixed"',
  },
  moead: { Config: "MoeadOptions", Decomposition: '"tchebycheff"', Moead: "moead" },
  mppi: {
    Annealing: "MppiOptions",
    Config: "MppiOptions",
    Curvature: "MppiOptions",
    Guide: "MppiOptions",
    Model: "CostModel",
    ModelUse: '"proposal"',
    Mppi: "Mppi",
    Noise: '"lowPass"',
    Plan: "MppiPlan",
    Points: "MppiOptions",
    optimal_covariance: "optimalCovariance",
  },
  nsga2: { Config: "Nsga2Options", Nsga2: "nsga2" },
  nsga3: { Config: "Nsga3Options", Nsga3: "nsga3" },
  observer: { Event: "Event" },
  operators: {
    Crossover: "Crossover",
    Initializer: "Space",
    Mix: '"mix"',
    Mutation: "Mutation",
    NoCrossover: '"none"',
    NoMutation: '"none"',
    NoRepair: '"none"',
    Repair: "Repair",
    Seeded: "GeneticAlgorithmOptions",
    Selection: "Selection",
    Sometimes: '"sometimes"',
    Then: '"then"',
    Variation: "OperatorOptions",
    mix: '"mix"',
  },
  "operators::chain": {
    Action: "Action",
    ActionKind: "ChainSpace",
    ActionModel: "ChainSpace",
    ActionNewParams: '"actionNewParams"',
    CutAndSplice: '"cutAndSplice"',
    DeleteGene: '"deleteGene"',
    DeleteSegment: '"deleteSegment"',
    DuplicateGene: '"duplicateGene"',
    GeneShift: '"geneShift"',
    InsertGene: '"insertGene"',
    InsertSegment: '"insertSegment"',
    NPoint: '"nPoint"',
    ParamNewValue: '"paramNewValue"',
    ParamShift: '"paramShift"',
    ParamSpec: "ChainSpace",
    RandomChain: "ChainSpace",
    ReplaceGene: '"replaceGene"',
    SegmentExchange: '"segmentExchange"',
    SegmentInversion: '"segmentInversion"',
    SegmentShift: '"segmentShift"',
  },
  "operators::discrete": {
    BitFlip: '"bitFlip"',
    Creep: '"creep"',
    Domains: "IntegerSpace",
    RandomBits: "BitSpace",
    RandomReset: '"reset"',
  },
  "operators::permutation": {
    Cx: '"cx"',
    EdgeRecombination: '"edgeRecombination"',
    Insertion: '"insertion"',
    Inversion: '"inversion"',
    Ox: '"ox"',
    Pmx: '"pmx"',
    RandomPermutation: "PermutationSpace",
    Scramble: '"scramble"',
    Swap: '"swap"',
  },
  "operators::real": {
    Arithmetic: '"arithmetic"',
    Blx: '"blx"',
    Bounds: "Bounds",
    Clamp: '"clamp"',
    Gaussian: '"gaussian"',
    IsoLineDd: '"isoLine"',
    Polynomial: '"polynomial"',
    Reflect: '"reflect"',
    Sbx: '"sbx"',
    UniformReset: '"reset"',
    latin_hypercube: '"latinHypercube"',
  },
  "operators::selection": {
    LinearRanking: '"ranking"',
    Proportional: '"proportional"',
    Sampling: '"universal"',
    Selection: "Selection",
    Tournament: '"tournament"',
    Truncation: '"truncation"',
    Uniform: '"uniform"',
  },
  "operators::sequence": {
    OnePoint: '"onePoint"',
    TwoPoint: '"twoPoint"',
    UniformCrossover: '"uniform"',
  },
  pareto: {
    Evaluated: "Evaluated",
    ParetoArchive: "ParetoArchive",
    constrained_dominates: "constrainedDominates",
    crowding_distance: "crowdingDistance",
    das_dennis: "dasDennis",
    dominates: "dominates",
    hypervolume: "hypervolume",
    non_dominated: "nonDominated",
    non_dominated_sort: "nonDominatedSort",
    two_layer: "twoLayer",
  },
  "problems::intersection": {
    Block: "IntersectionScene",
    Intersection: "Intersection",
    Point: "Point",
    Robot: "IntersectionScene",
  },
  "problems::multi": {
    Dtlz: "dtlz",
    DtlzKind: "dtlz",
    Knapsack: "Knapsack",
    Lotz: "lotz",
    Schaffer: "schaffer",
    Zdt: "zdt",
  },
  "problems::single": {
    Tour: "Tour",
    ellipsoid: "ellipsoid",
    leading_ones: "leadingOnes",
    one_max: "oneMax",
    rastrigin: "rastrigin",
    rosenbrock: "rosenbrock",
    sphere: "sphere",
  },
  programmer: {
    GENOME_BITS: "decodePlanner",
    Instance: "PathProblem",
    MetaConfig: "evolvePlanner",
    PlannerConfig: "Planner",
    Programmer: "evolvePlanner",
    SelectionChoice: "Planner",
  },
  rhea: {
    Config: "RollingHorizonOptions",
    Decision: "Decision",
    ForwardModel: "ForwardModel",
    PointMutation: "RollingHorizonOptions",
    RollingHorizon: "RollingHorizon",
    Step: "ForwardModel",
    rollout: "rollout",
  },
  risk: {
    Ambiguity: "Ambiguity",
    Config: "RiskAverseOptions",
    Penalty: '"hinge"',
    RiskAverse: "RiskAverse",
    cvar: "cvar",
  },
  rng: {
    SplitMix64: "Random",
    below: "Random",
    chance: "Random",
    standard_normal: "Random",
    uniform: "Random",
    unit_f64: "Random",
  },
  sas: {
    ApplicableWalk: "evolvePlan",
    Config: "evolvePlan",
    Decoded: "decodePlan",
    Decoding: '"strict"',
    PlanObjective: "decodePlan",
    PlanOutcome: "PlanOutcome",
    PlanRepair: "evolvePlan",
    RandomOperator: "evolvePlan",
    RepairMode: '"replace"',
    solve: "evolvePlan",
  },
  stl: {
    FitConfig: "StlScoreOptions",
    Fitted: "stlFit",
    Formula: "Formula",
    fit: "stlFit",
    score: "stlScore",
    shield: "stlShield",
  },
  trajectory: {
    Config: "OnlineOptimizerOptions",
    OnlineOptimizer: "OnlineOptimizer",
    Replan: "Replan",
    WarmStart: '"shifted"',
  },
};

const isFunction = "a JavaScript function takes the place of this trait and its wrappers";
const sorting = "for writing algorithms in Rust; the results are sorted";
const custom = "Rust operators from a closure; a CustomSpace has JavaScript functions";
const drawing = "for writing operators in Rust";

/** Public Rust items without a counterpart, and why. */
const missing = {
  MultiObjective: isFunction,
  MultiObjectiveFn: isFunction,
  Objective: isFunction,
  Observer: isFunction,
  ObserverFn: isFunction,
  multi_objective_fn: isFunction,
  observer_fn: isFunction,
  ranking: sorting,
  sanitize: sorting,
  "cost::ranking": sorting,
  "cost::sanitize": sorting,
  "map_elites::Insertion": "the answer of an archive to one genome; mapElites fills the archive",
  "objective::MultiObjective": isFunction,
  "objective::MultiObjectiveFn": isFunction,
  "objective::Objective": isFunction,
  "objective::multi_objective_fn": isFunction,
  "observer::Observer": isFunction,
  "observer::ObserverFn": isFunction,
  "observer::observer_fn": isFunction,
  "operators::CrossoverFn": custom,
  "operators::InitializerFn": custom,
  "operators::MutationFn": custom,
  "operators::RepairFn": custom,
  "operators::crossover_fn": custom,
  "operators::initializer_fn": custom,
  "operators::mutation_fn": custom,
  "operators::repair_fn": custom,
  "operators::permutation::is_permutation": "a check for tests of Rust operators",
  "problems::multi::enumerate_bits": "a loop over all bit strings, for tests by brute force",
  "rng::distinct_indices": drawing,
  "rng::shuffle": drawing,
  "rng::two_sorted_indices": drawing,
};

/** All counterparts as `[Rust item, counterpart]`. */
const known = Object.entries(counterparts).flatMap(([module, items]) =>
  Object.entries(items).map(([item, name]) => [module ? `${module}::${item}` : item, name]),
);

const declarations = read("../index.d.ts");
const declared = [
  ...declarations.matchAll(/^export (function|class|type|interface) (\w+)/gm),
].map(([, kind, name]) => ({ kind, name }));

test("every public Rust item has a counterpart", () => {
  const items = rustItems();
  const covered = [...known.map(([item]) => item), ...Object.keys(missing)];
  assert.ok(items.length > 250, "the sources were read");
  assert.deepEqual(items.filter((item) => !covered.includes(item)), [], "not covered");
  assert.deepEqual(covered.filter((item) => !items.includes(item)), [], "not in the crate");
});

test("every counterpart exists", () => {
  const names = declared.map(({ name }) => name);
  const exists = (name) =>
    name.startsWith('"') ? declarations.includes(name) : names.includes(name);
  assert.deepEqual(known.filter(([, name]) => !exists(name)), []);
});

test("every value of an option is compared with Rust, or tested on its own", () => {
  const results = [
    ...["budget", "stagnation", "noEffectAxis", "noEffectCoord", "conditionCov"],
    ...["equalFunValues", "tolXUp", "tolFun", "tolX"],
    ...["generation", "improved", "restart", "cold", "shifted", "library"],
  ];
  const code = declarations.replaceAll(/\/\*\*.*?\*\//gs, "");
  const values = new Set([...code.matchAll(/"(\w+)"/g)].map(([, value]) => value));
  // The name of an option that some functions leave out.
  values.delete("onEvent");
  const tests = read("api.test.js") + read("../target/golden.json");
  assert.deepEqual(
    [...values].filter((value) => !results.includes(value) && !tests.includes(`"${value}"`)),
    [],
  );
});

test("the declarations match the exports", () => {
  const values = declared.filter(({ kind }) => kind === "function" || kind === "class");
  assert.deepEqual(values.map(({ name }) => name).sort(), Object.keys(ep).sort());
});

test("the declared members of the classes exist, and no others", () => {
  for (const [, name, body] of declarations.matchAll(/^export class (\w+)[^{]*\{\n(.*?)^\}/gms)) {
    const members = [...body.matchAll(/^  (static |readonly )?(\w+)(?:<\w+>)?[(:]/gm)];
    const of = (wanted) =>
      members.filter(([, kind]) => (kind === "static ") === wanted).map(([, , member]) => member);
    const internal = ["__destroy_into_raw", "prototype", "length", "name"];
    const actual = (object) =>
      Object.getOwnPropertyNames(object).filter((key) => !internal.includes(key)).sort();

    // `length` is also a property of every function, so only the prototype can show it.
    const own = Object.getOwnPropertyNames(ep[name].prototype);
    assert.equal(own.includes("length"), of(false).includes("length"), `${name}.length`);
    const wanted = of(false).filter((member) => member !== "length");
    if (!wanted.includes("constructor")) wanted.push("constructor");
    assert.deepEqual(actual(ep[name].prototype), wanted.sort(), name);
    assert.deepEqual(actual(ep[name]).filter((key) => !key.startsWith("__")), of(true).sort(), name);
  }
});

test("the package exports every function of the module", () => {
  const glue = read("../pkg/evolutionary_planning_wasm.js");
  const names = [...glue.matchAll(/^export (?:function|class) (\w+)/gm)].map(([, name]) => name);
  assert.deepEqual(
    names.filter((name) => !["initSync", "start"].includes(name) && !(name in ep)),
    [],
  );
});

test("every export is compared with Rust, or tested on its own", () => {
  const cases = JSON.parse(read("../target/golden.json")).map(({ name }) => name);
  const alone = ["ParetoArchive", "WarmStartLibrary", "constrainedDominates", "dominates"];
  const tests = read("api.test.js");
  assert.deepEqual(alone.filter((name) => !tests.includes(`ep.${name}(`)), []);
  assert.deepEqual(Object.keys(ep).filter((name) => ![...cases, ...alone].includes(name)), []);
});
