// Checked by `tsc`, never run: the declarations accept the intended use and nothing else. The
// functions of `functions.js` have their types here, since target/golden.ts leaves them out.
import * as ep from "@sunsided/evolutionary-planning";
import {
  cmaEs,
  differentialEvolution,
  geneticAlgorithm,
  mapElites,
  Mppi,
  nsga2,
  ParetoArchive,
  RiskAverse,
  RollingHorizon,
  type Action,
  type Formula,
  type Space,
} from "@sunsided/evolutionary-planning";

const box = { lower: [-5, -5], upper: [5, 5] };
const tour = ep.Tour.circle(9);

// The genome has the type of the space.
const vector: number[] | undefined = geneticAlgorithm({ type: "real", ...box }, ep.sphere, {
  crossover: { type: "sbx", eta: 10 },
  mutation: {
    type: "mix",
    of: [
      { weight: 1, mutation: { type: "gaussian", sigma: 0.1 } },
      { weight: 2, mutation: { type: "sometimes", probability: 0.5, mutation: { type: "reset" } } },
    ],
  },
  repair: "reflect",
  memetic: { local: { type: "rosenbrock" } },
}).best?.genome;
const bits: boolean[] | undefined = geneticAlgorithm({ type: "bits", length: 5 }, ep.oneMax).best
  ?.genome;
const order = geneticAlgorithm({ type: "permutation", length: 9 }, (cities) => tour.length(cities), {
  crossover: { type: "edgeRecombination" },
  onEvent: (event) => {
    if (event.type === "generation") {
      const best: number = event.populationBest;
      void best;
    }
  },
});
const chain: Action[] | undefined = ep.diffusionModel(
  { type: "chain", actions: [{ params: [{ low: 0, high: 1 }] }], minLength: 1, maxLength: 5 },
  (actions) => actions.length + (actions[0]?.params[0] ?? 0),
  { mutation: { type: "segmentShift", maxSegment: 2 } },
).best?.genome;
const word: { text: string } | undefined = geneticAlgorithm(
  { type: "custom", create: (random) => ({ text: String(random()) }) },
  (genome) => genome.text.length,
  { seeds: [{ text: "a" }] },
).best?.genome;
void [vector, bits, order, chain, word];

// Several objectives, with and without constraints.
nsga2({ type: "real", ...box }, ep.schaffer, { objectives: 2 });
const knapsack = ep.Knapsack.generate(5, 1);
const taken: boolean[][] = nsga2({ type: "bits", length: 5 }, (take) => knapsack.assess(take), {
  objectives: 2,
}).front.map(({ genome }) => genome);
const elites: number[][] = mapElites(
  { type: "real", ...box },
  (x) => ({ cost: ep.rastrigin(x), descriptor: x.slice(0, 1) }),
  { grid: { lower: [-5], upper: [5], bins: [10] } },
).elites.map(({ descriptor }) => descriptor);
const archive = new ParetoArchive<string>();
archive.insert("a", [1, 2]);
const name: string | undefined = archive.members[0]?.genome;
void [taken, elites, name];

// Control.
const averse = new RiskAverse(
  (plan) => ep.sphere(plan),
  (plan, random) => plan.map((value) => random() - value),
  { penalty: { type: "jump", limit: 0, weight: 10 } },
);
const plan: number[] = new Mppi({ steps: 5, sigma: [1] }).replan((x) => averse.evaluate(x)).first;
const horizon = new RollingHorizon({ type: "discrete", count: 3 });
const action: number = horizon.plan(
  (state: { x: number }, move, random) => ({
    state: { x: state.x + move + random() },
    cost: state.x,
    done: false,
  }),
  { x: 0 },
).action;
const moves = new RollingHorizon<"left" | "right">((random) => (random() < 0.5 ? "left" : "right"));
const move: "left" | "right" = moves.plan(
  (state: number, side) => ({ state: state + (side === "left" ? -1 : 1), cost: state, done: false }),
  0,
).action;
const formula: Formula = {
  type: "always",
  from: 0,
  to: 5,
  formula: { type: "not", formula: { type: "atMost", signal: 0, threshold: 1 } },
};
const shielded: number | undefined = ep.stlShield(formula, ["a", "b"], (text) => [[text.length]])
  ?.index;
void [plan, action, move, shielded];

// A space whose kind is only known at run time.
const anySpace = (space: Space) => geneticAlgorithm(space, () => 0);
void anySpace;

// @ts-expect-error: the initial step size is required.
cmaEs(ep.sphere, [1], {});
// @ts-expect-error: a typo in an option.
differentialEvolution(ep.sphere, box, { populationsize: 20 });
// @ts-expect-error: numbers cannot flip.
geneticAlgorithm({ type: "real", ...box }, ep.sphere, { mutation: { type: "bitFlip" } });
// @ts-expect-error: this crossover would repeat values of a permutation.
geneticAlgorithm({ type: "permutation", length: 3 }, () => 0, { crossover: { type: "onePoint" } });
// @ts-expect-error: the objective gets booleans, not numbers.
geneticAlgorithm({ type: "bits", length: 3 }, ep.sphere);
// @ts-expect-error: the best genome can be missing.
geneticAlgorithm({ type: "bits", length: 3 }, ep.oneMax).best.cost;
// @ts-expect-error: the number of objectives is required.
nsga2({ type: "real", ...box }, ep.schaffer);
// @ts-expect-error: a window needs its end.
ep.stlViolation({ type: "always", from: 0, formula: { type: "true" } }, [[1]]);
