// The functions that `examples/golden` names, since JSON cannot hold them. Every one does the
// same as its Rust counterpart, operation by operation, so that the results are equal.
import * as ep from "@sunsided/evolutionary-planning";

const tour = ep.Tour.circle(9);
const knapsack = ep.Knapsack.generate(12, 5);
const grid = {
  type: "grid",
  rows: [".....", ".@@..", "...@.", ".@...", "...@."],
  diagonal: true,
};

/** @type {Record<string, (...args: any[]) => any>} */
export const functions = {
  sphere: ep.sphere,
  ellipsoid: ep.ellipsoid,
  rosenbrock: ep.rosenbrock,
  rastrigin: ep.rastrigin,
  oneMax: ep.oneMax,
  sum: (genome) => genome.reduce((sum, gene) => sum + gene, 0),
  tour: (order) => tour.length(order),
  zdt1: (x) => ep.zdt(1, x),
  zdt2: (x) => ep.zdt(2, x),
  dtlz2: (x) => ep.dtlz(2, 3, x),
  knapsack: (take) => knapsack.assess(take),
  behaviour: (x) => ({ cost: ep.rastrigin(x), descriptor: x.slice(0, 2) }),
  pathLength: (path) =>
    path[0] === 0 && path.at(-1) === 24 ? (ep.pathCost(grid, path) ?? Infinity) : Infinity,

  chainCost: (chain) => {
    let cost = 0;
    for (const [i, kind] of [2, 1, 0, 1, 2, 0].entries()) {
      cost += chain[i] === undefined ? 3 : chain[i].kind === kind ? 0 : 1;
    }
    for (const param of chain.flatMap(({ params }) => params)) {
      cost += (param - 0.5) * (param - 0.5);
    }

    return cost;
  },

  programCost: (program) => {
    const sum = program.reduce((total, symbol) => total + symbol, 0);

    return Math.abs(program.length - 11) + Math.abs(sum - 20);
  },

  trackCost: (controls) => {
    let position = 0;
    let cost = 0;
    for (const control of controls) {
      position += control;
      cost += (position - 1) * (position - 1);
    }

    return cost;
  },

  beyond: (controls) => {
    let position = 0;
    const values = [0.8];
    for (const control of controls) {
      position += control;
      values.push(0.8 - position);
    }

    return ep.barrierViolation(values, 0.5);
  },

  corridor: (cell, action, random) => {
    const slips = random() < 0.2;
    const state = slips ? cell : action === 0 ? cell - 1 : cell + 1;

    return { state, cost: Math.abs(4 - state), done: state === 4 };
  },

  shortfalls: (controls, random) => {
    const push = random();

    return controls.map((control) => push * 0.5 - control);
  },

  accelerate: (speed) => [[speed], [speed + 1]],
};
