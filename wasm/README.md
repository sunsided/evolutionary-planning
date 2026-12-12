# @sunsided/evolutionary-planning

Evolutionary search and sampling-based control for JavaScript: CMA-ES, genetic algorithms,
differential evolution, NSGA-II, MAP-Elites, MPPI and more. Everything in the Rust crate
[`evolutionary-planning`](https://crates.io/crates/evolutionary-planning), compiled to
WebAssembly, with TypeScript declarations.

```js
import { cmaEs, geneticAlgorithm } from "@sunsided/evolutionary-planning";

// Minimize a function of numbers.
const rosenbrock = ([x, y]) => 100 * (y - x * x) ** 2 + (1 - x) ** 2;
const { best } = cmaEs(rosenbrock, [-1, 2], { sigma: 0.5 });
console.log(best.genome); // close to [1, 1]

// Or search any other space: the shortest tour through six cities.
const cities = [[0, 0], [3, 1], [1, 4], [5, 5], [4, 0], [0, 2]];
const distance = ([a, b], [c, d]) => Math.hypot(a - c, b - d);
const tour = geneticAlgorithm(
  { type: "permutation", length: cities.length },
  (order) =>
    order.reduce((sum, city, i) => sum + distance(cities[city], cities[order.at(i - 1)]), 0),
  { maxEvaluations: 5000, seed: 1 },
);
console.log(tour.best.genome, tour.best.cost);
```

## Installation

```sh
npm install @sunsided/evolutionary-planning
```

The same versions are on GitHub Packages. That registry needs a
[token](https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-npm-registry)
with the scope `read:packages`, even for public packages, and this in `.npmrc`:

```ini
@sunsided:registry=https://npm.pkg.github.com
```

The package has the version of the crate it was built from.

It works in browsers, Web Workers and Node 20 or newer, and with bundlers such as Vite,
webpack and esbuild without any setup. The module is embedded in the JavaScript: about 770 kB
with gzip.

## Algorithms

| Function or class | Algorithm | Searches |
| --- | --- | --- |
| `cmaEs`, `ipopCmaEs`, `CmaEs` | CMA-ES, with restarts, with your own loop | numbers |
| `crFmNes`, `CrFmNes` | CR-FM-NES, for hundreds of variables | numbers |
| `differentialEvolution`, `rades` | Differential evolution, RADES | numbers in a box |
| `evolutionStrategy`, `onePlusOne` | (μ/ρ +, λ) and (1+1) evolution strategies | numbers |
| `geneticAlgorithm` | Genetic algorithm, also memetic | any space |
| `diffusionModel` | GLEAM and HyGLEAM | any space |
| `hillClimb` | Random-mutation hill climbing | any space |
| `nsga2`, `nsga3`, `moead` | Several objectives: a Pareto front | any space |
| `mapElites` | MAP-Elites: the best solution of every kind | any space |
| `Mppi` | Model predictive path integral control and its variants: LP-MPPI, DIAL-MPC, SVG-MPPI, CoVO-MPC, dsMPPI | controls over time |
| `OnlineOptimizer` | Trajectories with warm-started CMA-ES | controls over time |
| `RollingHorizon` | Rolling horizon evolution with a model of the world | actions |
| `evolvePath`, `evolvePlanner` | Paths in graphs, and planners for them | paths |
| `evolvePlan` | Classical planning tasks in the SAS+ format | plans |

Not sure which one? Use `cmaEs` for up to about a hundred numbers, `geneticAlgorithm` for
everything else, and `Mppi` to control something that moves.

There are also building blocks:

- `RiskAverse`, `cvar` and `ambiguityMargin` for risk, `barrierViolation` and `repairPlan` for
  safety;
- `stlRobustness` and other functions for signal temporal logic;
- `nonDominatedSort`, `hypervolume`, `ParetoArchive` and `dasDennis` for several objectives;
- test problems such as `rastrigin`, `zdt`, `Tour` and `Intersection`.

## Spaces

| Space | Genome |
| --- | --- |
| `{ type: "real", lower, upper }` | an array of numbers |
| `{ type: "bits", length }` | an array of booleans |
| `{ type: "integers", sizes }` | an array of integers |
| `{ type: "permutation", length }` | an order of the numbers below `length` |
| `{ type: "chain", actions, minLength, maxLength }` | a list of actions with parameters |
| `{ type: "program", arities, minDepth, maxDepth, maxLength }` | a program, for genetic programming |
| `{ type: "path", graph, start, goal }` | a path in a graph |
| `{ type: "custom", create, crossover, mutate, repair }` | anything, with your own operators |

Every space has usual operators. The options `selection`, `crossover`, `mutation`, `repair` and
`memetic` choose others.

## Control

`Mppi` improves a plan by simulating random changes of it. It needs no gradients:

```js
import { Mppi } from "@sunsided/evolutionary-planning";

const controller = new Mppi({ steps: 20, sigma: [1], samples: 200, lambda: 0.1 });
let position = 0;
let speed = 0;
for (let time = 0; time < 50; time += 1) {
  // The cost of a plan: how far the cart is from 1 while it follows the plan.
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
console.log(position); // close to 1
```

## Limits

- Everything is minimized. Return `Infinity` to reject a candidate.
- A run blocks its thread until it returns. It stops after `maxEvaluations`, which is one
  million unless you set it, or at `maxGenerations`, `targetCost` or `timeoutMs`.
- The same `seed` gives the same result. With `timeoutMs` it depends on the machine.
- On a web page, call long runs in a Web Worker:

```js
// worker.js
import { rastrigin, differentialEvolution } from "@sunsided/evolutionary-planning";

onmessage = ({ data: { bounds, options } }) =>
  postMessage(differentialEvolution(rastrigin, bounds, options));
```

```js
// main.js
const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
worker.onmessage = ({ data }) => console.log(data.best);
worker.postMessage({
  bounds: { lower: [-5, -5], upper: [5, 5] },
  options: { maxEvaluations: 100_000 },
});
```

To show progress, pass `onEvent`. To run your own loop, for example one generation per frame or
with evaluations in parallel, use `ask` and `tell` of `CmaEs`, `CrFmNes` or `Mppi`.

A page with a Content Security Policy must allow `'wasm-unsafe-eval'` in `script-src`.

Wrong arguments, also misspelled options, throw an `Error` that names the problem.

## Differences to the Rust crate

- Operators of your own work on genomes of the space `custom`; they cannot be mixed with those
  of the package.
- `OnlineOptimizer.library` returns a copy. `setLibrary` changes the library.
- `mapElites` returns the filled cells as data, without the archive they came from.
- `evolvePath` and `evolvePlan` have no `onEvent`.

## License

MIT OR Apache-2.0
