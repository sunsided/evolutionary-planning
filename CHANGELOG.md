# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.7](https://github.com/sunsided/evolutionary-planning/compare/v0.1.6...v0.1.7) - 2026-12-28

### Changed

- bump typescript from 7.0.2 to 7.1.2 in /wasm in the npm-minor-patch group ([#44](https://github.com/sunsided/evolutionary-planning/pull/44))
- Update fcmaes-core requirement from 0.5 to 0.6 in /crosscheck in the cargo-major group across 1 directory ([#43](https://github.com/sunsided/evolutionary-planning/pull/43))
- Point the homepage to planningandsearch.rs

## [0.1.6](https://github.com/sunsided/evolutionary-planning/compare/v0.1.5...v0.1.6) - 2026-12-13

### Changed

- Count the price of effort when a guide moves the plan

## [0.1.5](https://github.com/sunsided/evolutionary-planning/compare/v0.1.4...v0.1.5) - 2026-12-13

### Changed

- Stop raising MPPI's temperature when it cannot help

### Fixed

- Fix MPPI's price of effort under smooth noise

## [0.1.4](https://github.com/sunsided/evolutionary-planning/compare/v0.1.3...v0.1.4) - 2026-12-12

### Added

- Add JavaScript bindings compiled to WebAssembly
- Add an intersection scene with turning robots

### Changed

- Reject two settings that the bindings let through
- Publish the JavaScript bindings with each release
- Check and build the JavaScript bindings in CI
- Name every algorithm in the README
- Check the routes of the turning robots in a test

## [0.1.3](https://github.com/sunsided/evolutionary-planning/compare/v0.1.2...v0.1.3) - 2026-12-12

### Added

- Add CR-FM-NES for problems with many variables
- Add risk-averse objectives and barrier repair for planning
- Add deterministic samples and adaptation within a period to MPPI
- Add annealed updates and smooth noise to MPPI

### Changed

- Stop CR-FM-NES when the step size diverges
- Keep the cost of points inside the bounds under an infinite penalty
- Decompose the covariance of CMA-ES several times faster ([#31](https://github.com/sunsided/evolutionary-planning/pull/31))
- Decompose the covariance of CMA-ES several times faster
- Build the library for a bare-metal target in CI ([#28](https://github.com/sunsided/evolutionary-planning/pull/28))
- Rotate the cross-check ellipsoid around its start
- Compare CMA-ES with independent implementations
- Build the library for a bare-metal target in CI
- Clarify which rollouts count for MPPI's best plan
- Accept extreme noise parameters without panicking
- Keep the adapted MPPI temperature usable
- Compare the MPPI variants and document when each helps
- Let guide particles pick one mode before MPPI averages
- Let MPPI use quadratic models of the rollout cost
- Let MPPI sample from any Gaussian around any base plan

## [0.1.2](https://github.com/sunsided/evolutionary-planning/compare/v0.1.1...v0.1.2) - 2026-12-12

### Added

- Add model predictive path integral control (MPPI)

## [0.1.1](https://github.com/sunsided/evolutionary-planning/compare/v0.1.0...v0.1.1) - 2026-11-22

### Changed

- Link the crate to its page on the planning and search site

## [0.1.0](https://github.com/sunsided/evolutionary-planning/releases/tag/v0.1.0) - 2026-11-21

### Added

- Add range property tests for the random helpers and real operators
- Add the strict lint table, clippy.toml and rustfmt.toml
- Add dormant release automation with release-plz
- Add CONTRIBUTING.md
- Add git hooks and Copilot review instructions
- Add README badges, installation and license sections
- Add fuzz targets and Pareto property tests
- Add REUSE licensing metadata
- Add cargo-deny, Dependabot and typos
- Add the Codecov configuration
- Add the Taskfile and CI workflows
- Add tree-based genetic programming over an operator language
- Add the intersection example and more benchmarks; cap function length
- Add integration tests and correct the design document
- Add benchmarks, speed up hot paths and update the README
- Add an evolutionary programmer that evolves path-planning GAs
- Add the multi-robot intersection benchmark after Parque (2024)
- Add memetic hybrids with HyGLEAM adaptation and GLEAM's diffusion model
- Add online trajectory optimisation with warm-started CMA-ES
- Add finite-trace STL robustness, an STL shield and threshold fitting
- Add genetic path planning on graphs and grids
- Add rolling-horizon evolutionary planning with RMHC
- Add MAP-Elites and iso+line variation
- Add the SAS+ plan GA with plan repair (feature sas-plus)
- Add Pareto tools, NSGA-II, NSGA-III and MOEA/D
- Add differential evolution, a warm-start library and RADES
- Add CMA-ES exactly per Hansen's tutorial, with IPOP restarts
- Add the core, the operator library, GA, RMHC and evolution strategies
- Add the design document and the dependencies

### Changed

- Treat NaN objectives as worst in non_dominated_sort
- Set the crate version to 0.1.0 for the first release
- Describe the released scope and audience in the README
- Pin taiki-e/install-action to v2.90.7
- Render mermaid on docs.rs and doctest the README
- Depend on search-core and sas-plus from crates.io
- Require search-core 0.3
- Require search-core 0.2
- Require search-core 0.1
- Accept search-core 0.0 and 0.1 during the 0.1.0 release
- Tighten RHEA budgets, trajectory carry-over and HyGLEAM adaptation
- Make genotypic SAS+ repair optional and phenotypic by default
- Price time in the intersection objective
- Document the module map, deviations and open questions
- Reserve the crate name with a 0.0.0 placeholder

### Fixed

- Fix full elitism, add the missed OnePlusOne doctest, document the crossing optimum

### Removed

- Drop pre-release wording from the docs and CI comments
