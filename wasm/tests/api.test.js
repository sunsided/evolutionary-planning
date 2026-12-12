// What the golden cases do not show: options of a run, functions of the caller, the state of the
// classes, and how the package treats wrong arguments.
import assert from "node:assert/strict";
import { test } from "node:test";
import * as ep from "@sunsided/evolutionary-planning";

const real = { type: "real", lower: [-5, -5], upper: [5, 5] };
const box = { lower: [-5, -5], upper: [5, 5] };
const bits = { type: "bits", length: 12 };
const order = { type: "permutation", length: 5 };
const chain = {
  type: "chain",
  actions: [{ params: [{ low: 0, high: 1 }] }, { params: [] }],
  minLength: 1,
  maxLength: 5,
};
const program = { type: "program", arities: [0, 2], minDepth: 1, maxDepth: 3, maxLength: 15 };
const grid = { type: "grid", rows: ["...", ".@.", "..."] };
const problem = { graph: grid, start: 0, goal: 8 };
const short = { maxEvaluations: 200 };

test("the examples of README.md do what they say", () => {
  const rosenbrock = ([x, y]) => 100 * (y - x * x) ** 2 + (1 - x) ** 2;
  const { best } = ep.cmaEs(rosenbrock, [-1, 2], { sigma: 0.5 });
  assert.ok(best.genome.every((value) => Math.abs(value - 1) < 1e-3), String(best.genome));

  const cities = [[0, 0], [3, 1], [1, 4], [5, 5], [4, 0], [0, 2]];
  const distance = ([a, b], [c, d]) => Math.hypot(a - c, b - d);
  const length = (order) =>
    order.reduce((sum, city, i) => sum + distance(cities[city], cities[order.at(i - 1)]), 0);
  const tour = ep.geneticAlgorithm({ type: "permutation", length: cities.length }, length, {
    maxEvaluations: 5000,
    seed: 1,
  });
  assert.ok(Math.abs(tour.best.cost - length([0, 1, 4, 3, 2, 5])) < 1e-9, String(tour.best.genome));

  const controller = new ep.Mppi({ steps: 20, sigma: [1], samples: 200, lambda: 0.1 });
  let position = 0;
  let speed = 0;
  for (let time = 0; time < 50; time += 1) {
    const { first } = controller.replan((controls) => {
      let [p, v] = [position, speed];
      let cost = 0;
      for (const force of controls) {
        v += 0.1 * force;
        p += 0.1 * v;
        cost += (p - 1) ** 2 + 0.1 * v ** 2;
      }
      return cost;
    });
    speed += 0.1 * first[0];
    position += 0.1 * speed;
  }
  assert.ok(Math.abs(position - 1) < 0.1, String(position));
});

test("a time limit stops a run", () => {
  const start = performance.now();
  const options = { timeoutMs: 50, maxEvaluations: Infinity };
  const result = ep.geneticAlgorithm(real, ep.sphere, options);
  const elapsed = performance.now() - start;
  assert.equal(result.stop, "budget");
  assert.ok(elapsed >= 45 && elapsed < 2000, `${elapsed} ms`);
});

test("the documented defaults are the defaults", () => {
  const integers = { type: "integers", sizes: [4, 4, 4, 4] };
  const sum = (genome) => genome.reduce((total, gene) => total + gene, 0);
  const size = (genome) => Math.abs(genome.length - 4);
  const ga = (space, objective) => [(options) => ep.geneticAlgorithm(space, objective, options)];
  const rows = [
    [
      ...ga(bits, ep.oneMax),
      {
        populationSize: 100,
        elitism: 1,
        crossoverRate: 0.9,
        mutationRate: 1,
        scheme: "generational",
        selection: { type: "tournament", size: 2 },
        crossover: { type: "uniform", swap: 0.5 },
        mutation: { type: "bitFlip", rate: 1 / 12 },
        repair: "none",
      },
    ],
    [
      ...ga(real, ep.sphere),
      {
        crossover: { type: "sbx", eta: 15 },
        mutation: { type: "polynomial", eta: 20, rate: 1 / 2 },
        repair: "clamp",
      },
    ],
    [
      ...ga(integers, sum),
      {
        crossover: { type: "uniform", swap: 0.5 },
        mutation: { type: "reset", rate: 1 / 4 },
        repair: "clamp",
      },
    ],
    [
      ...ga(order, (genome) => genome[0]),
      { crossover: { type: "ox" }, mutation: { type: "inversion" } },
    ],
    [...ga(chain, size), { crossover: { type: "cutAndSplice" } }],
    [...ga(program, size), { mutation: { type: "subtree", depth: 2 } }],
    [
      ...ga({ type: "path", ...problem }, (genome) => genome.length),
      { mutation: { type: "reroute", maxExpansions: 64 } },
    ],
    [
      (options) => ep.diffusionModel(real, ep.sphere, options),
      {
        populationSize: 60,
        demeSize: 9,
        offspring: 2,
        crossoverRate: 0.6,
        acceptance: "localElitist",
      },
    ],
    [(options) => ep.hillClimb(real, ep.sphere, options), { acceptEqual: true }],
    [
      (options) => ep.evolutionStrategy(ep.sphere, box, options),
      {
        mu: 15,
        rho: 2,
        lambda: 100,
        survival: "comma",
        stepSizes: "perCoordinate",
        recombination: "intermediate",
        initialSigma: 0.3,
      },
    ],
    [
      (options) => ep.differentialEvolution(ep.sphere, box, options),
      {
        populationSize: 40,
        f: 0.5,
        cr: 0.9,
        strategy: "rand1",
        crossover: "binomial",
        initialization: "latinHypercube",
      },
    ],
    [
      (options) => ep.rades(ep.sphere, box, options),
      { populationSize: 10, f: 0.7, cr: 0.5, stagnation: 128, beta: 2 },
    ],
    [
      (options) => ep.cmaEs(ep.sphere, [1, 1], { sigma: 1, ...options }),
      { lambda: 6, tolFun: 1e-12, tolX: 1e-12, tolXUp: 1e4, maxCondition: 1e14, penalty: 1 },
    ],
    [
      (options) => ep.ipopCmaEs(ep.rastrigin, box, options),
      { sigmaFraction: 0.3, factor: 2, maxRestarts: 9 },
    ],
  ];
  for (const [run, defaults] of rows) {
    for (const [name, value] of Object.entries(defaults)) {
      const options = { maxEvaluations: 2000, seed: 3 };
      assert.deepEqual(run({ ...options, [name]: value }), run(options), `${run}: ${name}`);
    }
  }

  const memetic = (schedule) =>
    ep.geneticAlgorithm(real, ep.sphere, {
      maxEvaluations: 5000,
      memetic: { local: { type: "hillClimb" }, ...schedule },
    });
  const adaptive = {
    type: "adaptive",
    intensities: [50, 100, 200, 400, 800],
    frequencies: [0.1, 0.25, 0.5, 1],
    window: 20,
    floor: 0.1,
  };
  assert.deepEqual(memetic({ schedule: adaptive, lamarckian: true }), memetic({}));

  const plan = (options) =>
    new ep.Mppi({ steps: 4, sigma: [1], ...options }).replan(ep.sphere).controls;
  const defaults = {
    samples: 256,
    lambda: 1,
    persistence: 0,
    exploration: 0.01,
    smoothing: 0,
    noise: { type: "white" },
    points: "random",
    elites: 0,
    seed: 0,
  };
  for (const [name, value] of Object.entries(defaults)) {
    assert.deepEqual(plan({ [name]: value }), plan({}), name);
  }
});

test("forks of a random generator", () => {
  const random = new ep.Random(7);
  const draw = (stream) => random.fork(stream).next();
  assert.equal(draw(1), draw(1));
  assert.notEqual(draw(1), draw(2));
});

test("a grid and the same graph as edges", () => {
  const edges = [];
  for (const [from, to] of [[0, 1], [1, 2], [0, 3], [3, 6], [6, 7], [7, 8], [2, 5], [5, 8]]) {
    edges.push([from, to, 1]);
  }
  const graph = { type: "edges", vertexCount: 9, edges, directed: false };
  for (const [start, goal] of [[0, 8], [8, 0], [6, 2]]) {
    const { cost } = ep.shortestPath({ graph, start, goal });
    assert.equal(cost, ep.shortestPath({ graph: grid, start, goal }).cost);
  }
  assert.ok(ep.shortestPath({ ...problem, graph: { ...graph, directed: true } }));
  assert.equal(
    ep.shortestPath({ graph: { ...graph, directed: true }, start: 8, goal: 0 }),
    undefined,
  );
});

test("limits and the target cost", () => {
  const { stats } = ep.geneticAlgorithm(bits, ep.oneMax, { maxEvaluations: 250 });
  assert.equal(stats.evaluations, 250);
  assert.equal(ep.geneticAlgorithm(bits, ep.oneMax, { maxGenerations: 3 }).stats.generations, 3);

  const solved = ep.geneticAlgorithm(bits, ep.oneMax, { targetCost: 0 });
  assert.equal(solved.stop, "budget");
  assert.equal(solved.best.cost, 0);
  assert.deepEqual(solved.best.genome, Array(12).fill(true));
});

test("the seed decides the result", () => {
  const run = (seed) => ep.differentialEvolution(ep.rastrigin, box, { ...short, seed });
  assert.deepEqual(run(1), run(1));
  assert.notDeepEqual(run(1), run(2));
});

test("events", () => {
  const events = [];
  const options = { ...short, onEvent: (event) => events.push(event) };
  const { stats } = ep.geneticAlgorithm(bits, ep.oneMax, options);
  const generations = events.filter(({ type }) => type === "generation");
  const improved = events.filter(({ type }) => type === "improved");
  assert.equal(generations.length, stats.generations);
  assert.equal(improved.at(-1).cost, stats.bestCost);
  assert.deepEqual(Object.keys(generations[0]).sort(), ["populationBest", "stats", "type"]);

  const restarts = [];
  ep.ipopCmaEs(ep.rastrigin, box, {
    maxEvaluations: 5000,
    onEvent: (event) => event.type === "restart" && restarts.push(event),
  });
  assert.equal(restarts[0]?.restart, 1);
  assert.ok(restarts[0].population > 6);
});

test("infinite costs reject candidates", () => {
  const right = (x) => (x[0] > 0 ? ep.sphere(x) : Infinity);
  assert.ok(ep.geneticAlgorithm(real, right, short).best.genome[0] > 0);
  const numbers = (x) => (x[0] > 0 ? ep.sphere(x) : NaN);
  assert.ok(ep.geneticAlgorithm(real, numbers, short).best.genome[0] > 0);
  assert.equal(ep.geneticAlgorithm(real, () => NaN, short).best.cost, Infinity);
});

test("a custom space works with any genome", () => {
  const target = "evolve";
  const letters = "abcdefghijklmnopqrstuvwxyz";
  const letter = (random) => letters[Math.floor(random() * letters.length)];
  const space = {
    type: "custom",
    create: (random) => ({ word: Array.from(target, () => letter(random)).join("") }),
    crossover: (a, b, random) => {
      const cut = Math.floor(random() * target.length);
      return [
        { word: a.word.slice(0, cut) + b.word.slice(cut) },
        { word: b.word.slice(0, cut) + a.word.slice(cut) },
      ];
    },
    mutate: ({ word }, random) => {
      const at = Math.floor(random() * word.length);
      return { word: word.slice(0, at) + letter(random) + word.slice(at + 1) };
    },
    repair: (genome) => ({ ...genome, repaired: true }),
  };
  const cost = ({ word }) => Array.from(word).filter((c, i) => c !== target[i]).length;
  const run = () => ep.geneticAlgorithm(space, cost, { targetCost: 0, maxEvaluations: 50_000 });
  assert.deepEqual(run().best.genome, { word: target, repaired: true });
  assert.deepEqual(run(), run());

  const seeds = [{ word: target }];
  const seeded = ep.geneticAlgorithm(space, cost, { ...short, seeds, targetCost: 0 });
  assert.equal(seeded.stats.evaluations, 1);
});

test("seeds and start points are used", () => {
  const seeds = [[0, 0]];
  const options = { ...short, seeds };
  assert.equal(ep.geneticAlgorithm(real, ep.sphere, options).best.cost, 0);
  assert.equal(ep.differentialEvolution(ep.sphere, box, options).best.cost, 0);
  assert.equal(ep.hillClimb(real, ep.sphere, { ...short, start: [0, 0] }).best.cost, 0);
});

test("several objectives with a constraint", () => {
  const evaluate = (x) => ({ objectives: ep.schaffer(x), violation: Math.max(1 - x[0], 0) });
  const options = { objectives: 2, maxEvaluations: 2000 };
  const { front } = ep.nsga2({ type: "real", lower: [-5], upper: [5] }, evaluate, options);
  assert.ok(front.length > 10);
  assert.ok(front.every(({ genome, violation }) => violation === 0 && genome[0] >= 1));
});

test("dominance", () => {
  assert.equal(ep.dominates([1, 2], [1, 3]), true);
  assert.equal(ep.dominates([1, 2], [2, 1]), false);
  assert.equal(ep.constrainedDominates([9, 9], 0, [1, 1], 0.5), true);
  assert.equal(ep.constrainedDominates([1, 1], 0.5, [9, 9], 0.6), true);
});

test("a Pareto archive", () => {
  const archive = new ep.ParetoArchive(2);
  assert.equal(archive.insert("a", [1, 3]), true);
  assert.equal(archive.insert("worse", [2, 4]), false);
  assert.equal(archive.insert("b", [3, 1]), true);
  assert.equal(archive.insert("infeasible", [0, 0], 1), false);
  assert.deepEqual(archive.members, [
    { genome: "a", objectives: [1, 3], violation: 0 },
    { genome: "b", objectives: [3, 1], violation: 0 },
  ]);
  assert.throws(() => archive.insert("c", [1]), /expected 2 objectives, got 1/);

  const unbounded = new ep.ParetoArchive();
  for (let i = 0; i < 50; i += 1) unbounded.insert(i, [i, -i]);
  assert.equal(unbounded.members.length, 50);
});

test("a library of solutions", () => {
  const library = new ep.WarmStartLibrary();
  library.insert([0, 0], [1]);
  library.insert([3, 4], [2]);
  assert.equal(library.length, 2);
  assert.deepEqual(library.nearest([3, 3], 2), { distance: 1, solution: [2] });
  assert.equal(library.nearest([9, 9], 2), undefined);
  assert.deepEqual(library.neighbours([0, 1], Infinity, 5), [[1], [2]]);

  const planner = new ep.OnlineOptimizer({ steps: 1, controls: 1, evaluations: 60 });
  planner.setLibrary(library);
  library.insert([9, 9], [3]);
  assert.equal(planner.library.length, 2, "it holds a copy");
  assert.equal(planner.replan(ep.sphere, [0, 0]).warmStart, "library");
  planner.remember([5, 5]);
  assert.equal(planner.library.length, 3);
});

test("candidates that the caller evaluates", () => {
  const search = new ep.CmaEs([3, 3], { sigma: 1, seed: 1 });
  let stop;
  while (stop === undefined) stop = search.tell(search.ask().map(ep.rosenbrock));
  assert.ok(ep.rosenbrock(search.mean) < 1e-9, stop);
  assert.throws(() => search.tell([1]), /ask|costs/);

  const controller = new ep.Mppi({ steps: 4, sigma: [1], samples: 32, lambda: 0.1 });
  const plan = controller.tell(controller.ask().map(ep.sphere));
  assert.deepEqual(controller.nominal, plan.controls);
  assert.throws(() => controller.tell([1]), /ask|costs/);
});

test("a controller survives candidates that all fail", () => {
  const controller = new ep.Mppi({ steps: 3, sigma: [1], samples: 8 });
  controller.setNominal([1, 2, 3]);
  const plan = controller.replan(() => NaN);
  assert.equal(plan.minCost, Infinity);
  assert.deepEqual(plan.controls, controller.nominal);
});

test("an error of the caller's function ends the call, and the object still works", () => {
  const fail = () => {
    throw new TypeError("mine");
  };
  const step = (state, action) => ({ state: state + action, cost: state, done: false });
  const search = new ep.CrFmNes([1, 1], { sigma: 1 });
  const controller = new ep.Mppi({ steps: 2, sigma: [1], samples: 8 });
  const planner = new ep.OnlineOptimizer({ steps: 2, controls: 1, evaluations: 40 });
  const horizon = new ep.RollingHorizon({ type: "discrete", count: 2 }, { evaluations: 20 });
  let broken = false;
  const averse = new ep.RiskAverse(
    ep.sphere,
    (x, random) => (broken ? fail() : [random() - x[0]]),
    { scenarios: 4 },
  );
  averse.evaluate([1]);
  broken = true;

  const custom = { type: "custom", create: () => 1 };
  const calls = [
    () => ep.geneticAlgorithm(real, fail),
    () => ep.geneticAlgorithm(real, ep.sphere, { onEvent: fail }),
    () => ep.geneticAlgorithm({ ...custom, create: fail }, () => 1),
    () => ep.geneticAlgorithm({ ...custom, mutate: fail }, () => 1),
    () => ep.geneticAlgorithm({ ...custom, crossover: fail }, () => 1),
    () => ep.geneticAlgorithm({ ...custom, repair: fail }, () => 1),
    () => ep.diffusionModel(real, fail, { memetic: { local: { type: "rosenbrock" } } }),
    () => ep.nsga2(real, fail, { objectives: 2 }),
    () => ep.mapElites(real, fail, { grid: { lower: [0], upper: [1], bins: [4] } }),
    () => ep.cmaEs(fail, [1], { sigma: 1 }),
    () => ep.stlShield({ type: "true" }, [1], fail),
    () => ep.repairPlan([1], fail),
    () => ep.estimateModel(fail, [1], [1], { pairs: 2 }),
    () => ep.rollout(fail, 0, [1]),
    () => controller.replan(fail),
    () => controller.repair(fail),
    () => planner.replan(fail),
    () => horizon.plan(fail, 0),
    () => averse.evaluate([1]),
  ];
  for (const call of calls) {
    assert.throws(call, (error) => error instanceof TypeError && error.message === "mine", String(call));
  }

  broken = false;
  assert.ok(Number.isFinite(averse.evaluate([1])));
  assert.ok(Number.isFinite(controller.replan(ep.sphere).minCost));
  assert.ok(Number.isFinite(planner.replan(ep.sphere).cost));
  assert.ok(Number.isFinite(horizon.plan(step, 0).cost));
  assert.equal(search.tell(search.ask().map(ep.sphere)), undefined);
});

test("a run inside the objective of another run", () => {
  const inner = (x) => ep.hillClimb(bits, ep.oneMax, { maxEvaluations: 5, start: Array(12).fill(x[0] > 0) }).best.cost;
  assert.equal(ep.geneticAlgorithm(real, inner, short).best.cost, 0);

  const controller = new ep.Mppi({ steps: 2, sigma: [1], samples: 8 });
  assert.throws(() => controller.replan(() => controller.lambda), Error);
  assert.equal(ep.sphere([2]), 4, "the module still works");
});

test("the random function only works during its call", () => {
  let kept;
  const space = { type: "custom", create: (random) => ((kept = random), random()) };
  ep.geneticAlgorithm(space, (x) => x, short);
  assert.throws(() => kept(), Error);
  assert.equal(ep.sphere([2]), 4, "the module still works");
});

test("a trace that lacks what the formula needs does not satisfy it", () => {
  const formula = { type: "atLeast", signal: 1, threshold: 1 };
  assert.equal(ep.stlRobustness(formula, [[5]]), -Infinity);
  assert.equal(ep.stlRobustness(formula, []), -Infinity);
  assert.deepEqual(ep.stlWithThresholds(formula, []), formula);
});

test("a scene and its trajectories", () => {
  const scene = ep.Intersection.crossing(2);
  assert.deepEqual(new ep.Intersection(scene.scene).scene, scene.scene);
  const { best } = ep.cmaEs((x) => scene.cost(x), scene.bounds.lower, {
    sigma: 0.3,
    bounds: scene.bounds,
    maxEvaluations: 300,
  });
  const clamped = best.genome.map((value, i) =>
    Math.min(Math.max(value, scene.bounds.lower[i]), scene.bounds.upper[i]),
  );
  assert.equal(scene.collisions(scene.plan(clamped)), 0);
});

test("wrong arguments throw an Error that names the problem", () => {
  const ga = (space, options) => ep.geneticAlgorithm(space, () => 1, { ...short, ...options });
  const mutation = (space, value) => ga(space, { mutation: value });
  const crossover = (space, value) => ga(space, { crossover: value });
  const selection = (value) => ga(real, { selection: value });
  const memetic = (value) => ga(real, { memetic: value });
  const de = (options) => ep.differentialEvolution(ep.sphere, box, options);
  const es = (options) => ep.evolutionStrategy(ep.sphere, box, options);
  const cma = (options, start = [1, 1]) => ep.cmaEs(ep.sphere, start, options);
  const mppi = (options) => new ep.Mppi({ steps: 2, sigma: [1], ...options });
  const elites = (cells) => ep.mapElites(real, () => ({ cost: 1, descriptor: [0] }), { grid: cells });
  const horizon = (options) => new ep.RollingHorizon({ type: "discrete", count: 2 }, options);
  const risk = (options) => new ep.RiskAverse(() => 1, () => [1], options);
  const path = (graph, more) => ep.shortestPath({ ...problem, ...more, graph });
  const edges = (list) => ({ type: "edges", vertexCount: 9, edges: list, directed: true });
  const scene = ep.Intersection.crossing(2).scene;
  const atLeast = { type: "atLeast", signal: 0, threshold: 1 };
  const unstable = () => {
    let count = 0;
    const averse = new ep.RiskAverse(() => 1, () => Array((count += 1)).fill(1), { scenarios: 2 });
    return averse.evaluate([1]);
  };

  const wrong = [
    [() => ep.geneticAlgorithm(), /space/],
    [() => ep.geneticAlgorithm(real), /objective/],
    [() => ep.geneticAlgorithm(real, () => "1"), /number/],
    [() => ga({ type: "line" }), /line/],
    [() => ga({ type: "real", lower: [0], upper: [1, 2] }), /as many lower as upper/],
    [() => ga({ type: "real", lower: [2], upper: [1] }), /lower bound is above/],
    [() => ga({ type: "real", lower: [], upper: [] }), /at least one dimension/],
    [() => ga({ type: "real", lower: [-Infinity], upper: [1] }), /"-Infinity", expected f64/],
    [() => ga({ type: "integers", sizes: [] }), /must not be empty/],
    [() => ga({ type: "integers", sizes: [2, 0] }), /size is zero/],
    [() => ga({ ...chain, actions: [] }), /actions must not be empty/],
    [() => ga({ ...chain, minLength: 9 }), /Length/],
    [() => ga({ ...chain, actions: [{ params: [{ low: 2, high: 1 }] }] }), /between 2 and 1|no parameter/],
    [() => ga({ ...program, arities: [2] }), /arity 0/],
    [() => ga({ ...program, minDepth: 9 }), /Depth/],
    [() => ga({ type: "path", graph: grid, start: 0, goal: 9 }), /vertex 9 is outside/],
    [() => ga({ type: "custom" }), /create/],
    [() => ga({ type: "custom", create: 3 }), /function/],
    [() => ga({ type: "custom", create: () => 1, crossover: () => 1 }), /crossover|array|two/],
    [() => ga(real, { populationsize: 5 }), /unknown field `populationsize`/],
    [() => ga(real, { populationSize: 0 }), /populationSize must be at least/],
    [() => ga(real, { populationSize: 2.5 }), /options, populationSize: .*floating point `2.5`/],
    [() => ga(real, { crossoverRate: 2 }), /crossoverRate must be between 0 and 1/],
    [() => ga(real, { scheme: "fast" }), /unknown variant `fast`/],
    [() => ga(real, { seed: -1 }), /seed/],
    [() => ga(real, { timeoutMs: -1 }), /timeoutMs/],
    [() => ga(real, { timeoutMs: NaN }), /timeoutMs/],
    [() => ga(real, { onEvent: 3 }), /onEvent/],
    [() => ga(real, { repair: "fix" }), /fix/],
    [() => ga(real, { seeds: [[9, 9]] }), /seeds: a genome is not in the space/],
    [() => ga(real, { seeds: [[0, 0]], memetic: { local: { type: "hillClimb" } } }), /seeds/],
    [() => ga(order, { seeds: [[0, 0, 1, 2, 3]] }), /not in the space/],
    [() => mutation(real, { type: "bitFlip" }), /mutation does not work on genomes of this space/],
    [() => mutation(real, { type: "gaussian" }), /sigma/],
    [() => mutation(real, { type: "gaussian", sigma: -1 }), /sigma/],
    [() => mutation(real, { type: "polynomial", eta: -1 }), /eta/],
    [() => mutation(real, { type: "reset", rate: 2 }), /rate must be between/],
    [() => mutation(real, { type: "mix", of: [] }), /positive weights/],
    [() => mutation(real, { type: "sometimes", probability: 2, mutation: { type: "none" } }), /probability/],
    [() => mutation({ type: "integers", sizes: [3] }, { type: "creep", maxStep: 0 }), /maxStep/],
    [() => mutation(program, { type: "swap" }), /mutation does not work/],
    [() => crossover(order, { type: "onePoint" }), /crossover does not work/],
    [() => crossover(program, { type: "onePoint" }), /onePoint|crossover/],
    [() => crossover(real, { type: "blx", alpha: -1 }), /alpha/],
    [() => crossover(chain, { type: "nPoint", points: 0 }), /points/],
    [() => selection({ type: "tournament", size: 0 }), /size must be at least/],
    [() => selection({ type: "truncation", fraction: 0 }), /fraction/],
    [() => selection({ type: "ranking", pressure: 3 }), /pressure/],
    [() => memetic({}), /local/],
    [() => memetic({ local: { type: "rosenbrock", alpha: 0.5 } }), /alpha must be above 1/],
    [() => memetic({ local: { type: "hillClimb" }, schedule: { type: "adaptive", window: 0 } }), /window/],
    [() => memetic({ local: { type: "hillClimb" }, schedule: { type: "adaptive", intensities: [] } }), /intensities/],
    [() => ga(bits, { memetic: { local: { type: "rosenbrock" } } }), /space of the type real/],
    [() => ep.diffusionModel(real, () => 1, { demeSize: 4 }), /odd/],
    [() => ep.diffusionModel(real, () => 1, { populationSize: 8 }), /populationSize/],
    [() => ep.hillClimb(real, () => 1, { start: [9, 9] }), /not in the space/],
    [() => ep.hillClimb(real, () => 1, { restartAfter: 0 }), /restartAfter must be at least 1/],
    [() => ep.nsga2(real, () => [1, 2]), /objectives/],
    [() => ep.nsga2(real, () => [1], { objectives: 2 }), /expected 2 objectives, got 1/],
    [() => ep.nsga3(real, () => [1, 2], { references: [] }), /references/],
    [() => ep.nsga3(real, () => [1, 2], { references: [[1], [1, 2]] }), /references/],
    [() => ep.moead(real, () => [1, 2], { weights: [[1, 0]] }), /weights/],
    [() => ep.moead(real, () => [1, 2], { weights: ep.dasDennis(2, 4), archive: 0 }), /archive/],
    [() => elites({ lower: [0], upper: [1, 2], bins: [4] }), /as many lower/],
    [() => elites({ lower: [0], upper: [0], bins: [4] }), /lower value below/],
    [() => elites({ lower: [0], upper: [1], bins: [0] }), /no cells/],
    [() => elites({ lower: [0], upper: [1], bins: [2 ** 32] }), /options, grid: .*`4294967296`/],
    [() => elites({ lower: [0, 0], upper: [1, 1], bins: [2, 2] }), /descriptor of 2 values, got 1/],
    [() => cma(), /sigma/],
    [() => cma({ sigma: 0 }), /sigma/],
    [() => cma({ sigma: 1 }, []), /at least one value/],
    [() => cma({ sigma: 1 }, [NaN]), /finite/],
    [() => cma({ sigma: 1, lambda: 1 }), /lambda/],
    [() => cma({ sigma: 1, covariance: [1] }), /2 x 2/],
    [() => cma({ sigma: 1, covariance: [1, 2, 3, 1] }), /symmetric/],
    [() => cma({ sigma: 1, covariance: [1, 2, 2, 1] }), /covariance must be positive definite/],
    [() => cma({ sigma: 1, bounds: { lower: [0], upper: [1] } }), /2 values, got 1/],
    [() => ep.ipopCmaEs(ep.sphere, { lower: [0], upper: [0] }), /width/],
    [() => ep.ipopCmaEs(ep.sphere, box, { factor: 0.5 }), /factor/],
    [() => ep.crFmNes(ep.sphere, [1], { sigma: 1, lambda: 5 }), /even/],
    [() => es({ mu: 20, lambda: 10 }), /at least mu/],
    [() => es({ rho: 0 }), /rho/],
    [() => ep.onePlusOne(ep.sphere, [1], {}), /sigma/],
    [() => de({ populationSize: 5 }), /at least 6/],
    [() => de({ cr: 2 }), /cr must be/],
    [() => de({ seeds: [[1]] }), /seeds must hold vectors of 2/],
    [() => ep.rades(ep.sphere, box, { beta: 1 }), /beta must be above 1/],
    [() => new ep.WarmStartLibrary().insert(1, [1]), /descriptor/],
    [() => mppi({ sigma: [0] }), /sigma/],
    [() => mppi({ steps: 0 }), /steps/],
    [() => mppi({ lambda: 0 }), /lambda/],
    [() => mppi({ noise: { type: "lowPass", cutoff: 1, order: 1 } }), /cutoff/],
    [() => mppi({ noise: { type: "colored", exponent: -1 } }), /exponent/],
    [() => mppi({ controlCorrelation: [2] }), /diagonal/],
    [() => mppi({ annealing: { stages: 0 } }), /stages/],
    [() => mppi({ guide: { step: 2 } }), /step/],
    [() => mppi({ guide: { deviations: [2, 1] } }), /deviations/],
    [() => mppi({ samples: 4, elites: 4 }), /elites/],
    [() => mppi({ weightRange: [5, 2] }), /weightRange/],
    [() => mppi({ varianceMomentum: 1 }), /below 1/],
    [() => mppi({ bounds: { lower: [0, 0], upper: [1, 1] } }), /1 values, got 2/],
    [() => mppi({ bounds: { lower: [-Infinity], upper: [1] } }), /options, bounds: .*"-Infinity"/],
    [() => mppi().setNominal([1]), /2 finite numbers/],
    [() => mppi().setSigma([-1]), /sigma must hold finite, positive/],
    [() => mppi().setCovariance([1, 2, 2, 1]), /positive definite/],
    [() => mppi().askWithModel({ center: [0], gradient: [0], hessian: [1] }), /2 values|2 finite/],
    [() => mppi().repair(() => 0, { bounds: box }), /bounds already/],
    [() => ep.optimalCovariance([1, 2], 1), /square/],
    [() => ep.optimalCovariance([1], 0), /deviation/],
    [() => ep.estimateModel(ep.sphere, [1], [1, 1], { pairs: 2 }), /one value for each/],
    [() => new ep.OnlineOptimizer({ steps: 0, controls: 1 }), /steps/],
    [() => new ep.OnlineOptimizer({ steps: 1, controls: 1, bounds: { lower: [0], upper: [Infinity] } }), /options, bounds: .*"Infinity"/],
    [() => new ep.OnlineOptimizer({ steps: 1, controls: 1 }).replan(3), /function/],
    [() => horizon({ discount: 0 }), /discount/],
    [() => horizon({ horizon: 0 }), /horizon/],
    [() => horizon().plan(() => 1, 0), /expected \{ state, cost, done \}/],
    [() => horizon({ mutate: () => [] }).plan((state) => ({ state, cost: 1, done: false }), 0), /actions, got 0/],
    [() => new ep.RollingHorizon({ type: "discrete", count: 0 }), /at least 1/],
    [() => ep.barrierViolation([1], 2), /decay/],
    [() => ep.repairPlan([NaN], ep.sphere), /finite/],
    [() => ep.cvar([], 0.5), /must not be empty/],
    [() => ep.cvar([1], 1), /below 1/],
    [() => ep.ambiguityMargin({ radius: 1, lipschitz: 1, order: 0 }, 0.5), /order/],
    [() => risk({ contrast: -1 }), /contrast/],
    [() => risk({ scenarios: 0 }), /scenarios/],
    [() => risk({ penalty: { type: "hinge", limit: 0, weight: -1 } }), /weight/],
    [unstable, /losses as in the scenario before/],
    [() => ep.stlRobustness({ type: "maybe" }, [[1]]), /maybe/],
    [() => ep.stlRobustness({ type: "always", from: 2, to: 1, formula: atLeast }, [[1]]), /ends before it starts/],
    [() => path({ type: "grid", rows: [] }), /at least one cell/],
    [() => path({ type: "grid", rows: ["..", "."] }), /row 1 has 1 cells/],
    [() => path({ type: "grid", rows: ["#"] }), /#/],
    [() => path(edges([[0, 9, 1]])), /outside 0\.\.9/],
    [() => path(edges([[0, 1, -1]])), /negative cost/],
    [() => path(grid, { goal: 9 }), /outside/],
    [() => ep.evolvePath(problem, { onEvent: () => {} }), /no events/],
    [() => ep.decodePlanner([true]), /18 bits, got 1/],
    [() => ep.runPlanner({}, problem), /selection|planner/],
    [() => ep.evolvePlan("begin_version"), /sas|line|version/i],
    [() => ep.programDepth([0, 2], [1, 0]), /not one complete tree/],
    [() => ep.subtreeEnd([0, 2], [1, 0, 0], 3), /no symbol 3/],
    [() => ep.nonDominatedSort([[1], [1, 2]]), /same number of objectives/],
    [() => ep.nonDominatedSort([[1]], []), /one number per point/],
    [() => ep.crowdingDistance([[1]], [1]), /indices/],
    [() => ep.hypervolume([[1, 2]], [3]), /one value per objective/],
    [() => ep.dasDennis(0, 3), /at least one objective/],
    [() => ep.dominates([1], [1, 2]), /same number/],
    [() => ep.zdt(4, [0, 0]), /no ZDT4/],
    [() => ep.dtlz(3, 2, [0, 0]), /no DTLZ3/],
    [() => ep.dtlz(1, 3, [0, 0]), /as many values/],
    [() => ep.schaffer([]), /at least one value/],
    [() => ep.Tour.circle(5).length([0, 1]), /every city once/],
    [() => ep.Knapsack.generate(3, 1).assess([true]), /one boolean per item/],
    [() => ep.Intersection.crossing(9), /one to eight/],
    [() => new ep.Intersection({ ...scene, robots: [] }), /no robots/],
    [() => new ep.Intersection({ ...scene, parameterBounds: [[0, 1], [0, 1]] }), /must be positive/],
    [() => new ep.Intersection(scene).cost([1]), /4 finite numbers/],
    [() => new ep.Random(1).below(0), /count must be at least 1/],
    [() => new ep.Random(-1), /seed/],
  ];
  const problems = [];
  for (const [call, message] of wrong) {
    try {
      call();
      problems.push(`no error: ${call}`);
    } catch (error) {
      if (!(error instanceof Error) || error instanceof WebAssembly.RuntimeError || !message.test(error.message)) {
        problems.push(`${call}: ${error}`);
      }
    }
  }
  assert.deepEqual(problems, []);
  assert.equal(ep.sphere([2]), 4, "the module still works");
});
