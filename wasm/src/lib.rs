//! WebAssembly bindings of [`evolutionary_planning`], published as the npm package
//! `@sunsided/evolutionary-planning`.
//!
//! Options cross the border as JSON and are checked in [`options`]; costs and genomes cross it
//! as numbers, since JSON has no infinity ([`bridge`]). What an algorithm asks the caller for
//! (costs, a model, custom operators) are JavaScript functions ([`callback`]). Their
//! TypeScript declarations are written by hand in `index.d.ts`.
//!
//! A panic would leave the module in an undefined state, so every precondition of
//! [`evolutionary_planning`] is checked first and reported as a JavaScript `Error`.

pub mod barrier;
pub mod bridge;
pub mod callback;
pub mod cmaes;
pub mod cr_fm_nes;
pub mod custom;
pub mod evolve;
pub mod genome;
pub mod graph;
pub mod memetic;
pub mod mppi;
pub mod multi;
pub mod online;
pub mod operators;
pub mod options;
pub mod output;
pub mod pareto;
pub mod paths;
pub mod problems;
pub mod programs;
pub mod random;
pub mod real;
pub mod risk;
pub mod rolling;
pub mod run;
pub mod stl;
pub mod tasks;
