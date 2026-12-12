//! A multi-robot intersection benchmark after Parque (2024): every robot crosses a four-way
//! intersection on a lattice roadmap built around its reference path, the lattice of robot
//! `i` is parameterised by its base `b_i` and height `h_i`, and the cost of a parameter
//! vector `x = (b_1, h_1, …, b_N, h_N)` is the total length of the coordinated, collision-free
//! paths (equation (1) of the paper) plus a price per time step (see below), so any
//! gradient-free optimiser (RADES, DE, CMA-ES) can search the roadmap configurations.
//!
//! The paper coordinates the robots with dRRT* in the composite roadmap. This benchmark uses
//! prioritised space-time search instead: robots plan in index order on their own roadmaps,
//! each avoiding the already planned ones (positions at every time step and edge midpoint
//! at least `safety` apart; a robot leaves the scene at its goal). One roadmap edge takes one
//! time step and waiting in place is allowed. Every step, moving or waiting, also costs
//! [`Intersection::time_cost`]: with length alone the straight middle row plus waits would
//! make nearly every configuration cost the same, whereas with a price on time a coarse
//! lattice (large `b_i`, fewer and faster steps) pays off unless it causes conflicts that
//! need waits or detours.
//! A robot that finds no plan adds a penalty of `1000` plus its straight-line distance, so
//! infeasible configurations still compare.
//!
//! In the [`Intersection::crossing`] scene the robots drive straight, and the coarsest
//! lattice (`b_i = 6` for all) happens to be conflict-free, so the optimum sits at that corner
//! of the box (cost 412 for eight robots) and the heights `h_i` only matter for
//! configurations that need detours. It is a smoke benchmark for the optimisers rather than
//! a hard coordination problem.
//!
//! [`Intersection::turning`] is the harder scene: robots turn left and right, arrive one after the
//! other and keep a larger distance. Cutting a bend well takes a height between the bounds, and the
//! best lattice of a robot depends on those of the others. With eight robots the coarsest lattice
//! costs about 5 % more than the best plan found, and the lattices that are best for every robot
//! alone about 3 % more.
//!
//! ```
//! use evolutionary_planning::de::rades::{Config, Rades};
//! use evolutionary_planning::problems::intersection::Intersection;
//! use evolutionary_planning::{Limits, SplitMix64};
//!
//! let mut scene = Intersection::crossing(4);
//! let mut rades = Rades::new(Config::default(), scene.bounds());
//! // The paper's budget: 300 function evaluations.
//! let outcome = rades.run(&mut scene, &mut Limits::evaluations(300), &mut (), &mut SplitMix64::new(1));
//! let plan = scene.plan(outcome.best_genome().expect("evaluated")).expect("feasible");
//! assert_eq!(scene.collisions(&plan), 0);
//! ```

use alloc::collections::BinaryHeap;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::Objective;
use crate::operators::real::Bounds;

/// A point in the plane.
pub type Point = (f64, f64);

/// One robot: where it enters and where it leaves, and its reference path (a polyline from
/// start to goal through the intersection).
#[derive(Debug, Clone, PartialEq)]
pub struct Robot {
    /// The reference polyline; its first point is the start, its last the goal.
    pub reference: Vec<Point>,
}

/// An axis-aligned rectangular obstacle `[x0, x1] × [y0, y1]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Block {
    /// The lower-left corner.
    pub min: Point,
    /// The upper-right corner.
    pub max: Point,
}

impl Block {
    /// Whether the segment `a → b` touches the block (sampled densely; the blocks are large
    /// compared to the sampling step).
    fn hits(&self, from: Point, to: Point) -> bool {
        (0..=32).any(|k| {
            let t = f64::from(k) / 32.0;
            let (x, y) = (from.0 + t * (to.0 - from.0), from.1 + t * (to.1 - from.1));
            (self.min.0..=self.max.0).contains(&x) && (self.min.1..=self.max.1).contains(&y)
        })
    }
}

/// The intersection scene.
#[derive(Debug, Clone, PartialEq)]
pub struct Intersection {
    /// The robots, in planning priority order.
    pub robots: Vec<Robot>,
    /// The buildings at the corners.
    pub blocks: Vec<Block>,
    /// The minimum distance between two robots.
    pub safety: f64,
    /// The bounds of each `(b_i, h_i)` pair: the paper's `b ∈ [1, 6]`, `h ∈ [0.5, 5]`.
    pub parameter_bounds: [(f64, f64); 2],
    /// The cost of one time step, moving or waiting, in length units. Default `1`.
    pub time_cost: f64,
}

/// A roadmap: vertex positions and forward edges.
struct Roadmap {
    /// The vertex positions; vertex `0` is the start, vertex `1` the goal.
    points: Vec<Point>,
    /// The out-edges of every vertex: `(target, length)`.
    edges: Vec<Vec<(usize, f64)>>,
}

impl Intersection {
    /// A four-way crossing of roads 8 wide with buildings at the corners and up to eight
    /// robots driving straight across on the right-hand lanes: robots 0–3 come from the west,
    /// east, south and north; robots 4–7 follow them on the same lanes, 8 units behind.
    ///
    /// # Panics
    ///
    /// Panics if `robots` is not in `1..=8`.
    #[must_use]
    pub fn crossing(robots: usize) -> Self {
        assert!(
            (1..=8).contains(&robots),
            "the crossing scene has one to eight robots"
        );

        let lanes: [(Point, Point); 4] = [
            ((-18.0, -2.0), (18.0, -2.0)),
            ((18.0, 2.0), (-18.0, 2.0)),
            ((2.0, -18.0), (2.0, 18.0)),
            ((-2.0, 18.0), (-2.0, -18.0)),
        ];
        let robots = (0..robots)
            .map(|i| {
                let (start, goal) = lanes[i % 4];
                let behind = if i < 4 { 0.0 } else { 8.0 };
                let direction = unit((goal.0 - start.0, goal.1 - start.1));
                let shift = |p: Point, d: f64| (p.0 - d * direction.0, p.1 - d * direction.1);
                Robot {
                    reference: alloc::vec![shift(start, behind), shift(goal, -behind)],
                }
            })
            .collect();

        Self::scene(robots, 1.5)
    }

    /// The crossing of [`Intersection::crossing`] with up to twelve robots, two thirds of which
    /// turn. Robots 0–3 turn left, 4–7 turn right and 8–11 drive straight; in each group they come
    /// from the west, south, east and north. Every group starts 4 units behind the one before, and
    /// within a group every robot starts 2 units farther away than the one before, as arrivals from
    /// the four roads are not synchronised. The safety distance is `3.2`, the length of the robots
    /// of the paper.
    ///
    /// The robots only get in each other's way from the second group on: use at least eight for a
    /// coordination problem. A scene with fewer robots has the first ones of the full scene.
    ///
    /// # Panics
    ///
    /// Panics if `robots` is not in `1..=12`.
    #[must_use]
    pub fn turning(robots: usize) -> Self {
        assert!(
            (1..=12).contains(&robots),
            "the turning scene has one to twelve robots"
        );

        let routes = [0.0, 4.0, 8.0].into_iter().enumerate();
        let robots = routes
            .flat_map(|(group, behind)| {
                let roads = [0.0, 2.0, 4.0, 6.0].into_iter().enumerate();
                roads.map(move |(road, late)| turning_robot(group, road, 18.0 + behind + late))
            })
            .take(robots)
            .collect();

        Self::scene(robots, 3.2)
    }

    /// The four-way crossing with buildings at the corners, the bounds of the paper and the given
    /// robots.
    fn scene(robots: Vec<Robot>, safety: f64) -> Self {
        let corner = |sx: f64, sy: f64| Block {
            min: (
                if sx > 0.0 { 4.0 } else { -40.0 },
                if sy > 0.0 { 4.0 } else { -40.0 },
            ),
            max: (
                if sx > 0.0 { 40.0 } else { -4.0 },
                if sy > 0.0 { 40.0 } else { -4.0 },
            ),
        };

        Self {
            robots,
            blocks: alloc::vec![
                corner(1.0, 1.0),
                corner(-1.0, 1.0),
                corner(1.0, -1.0),
                corner(-1.0, -1.0)
            ],
            safety,
            parameter_bounds: [(1.0, 6.0), (0.5, 5.0)],
            time_cost: 1.0,
        }
    }

    /// The search box of the parameter vector `(b_1, h_1, …, b_N, h_N)`.
    #[must_use]
    pub fn bounds(&self) -> Bounds {
        let [(b0, b1), (h0, h1)] = self.parameter_bounds;
        let lower = self.robots.iter().flat_map(|_| [b0, h0]).collect();
        let upper = self.robots.iter().flat_map(|_| [b1, h1]).collect();

        Bounds::new(lower, upper)
    }

    /// The coordinated trajectories (one position per time step, until each robot's goal)
    /// for parameters `x`, or `None` if some robot found no collision-free plan.
    #[must_use]
    pub fn plan(&self, x: &[f64]) -> Option<Vec<Vec<Point>>> {
        let mut planned: Vec<Vec<Point>> = Vec::with_capacity(self.robots.len());
        for (i, robot) in self.robots.iter().enumerate() {
            let roadmap = self.roadmap(
                robot,
                self.parameter(x, 2 * i, 0),
                self.parameter(x, 2 * i + 1, 1),
            );
            planned.push(self.space_time(&roadmap, &planned)?);
        }

        Some(planned)
    }

    /// The cost of one trajectory: its length plus [`Intersection::time_cost`] per step.
    #[must_use]
    pub fn trajectory_cost(&self, trajectory: &[Point]) -> f64 {
        trajectory
            .windows(2)
            .map(|w| distance(w[0], w[1]) + self.time_cost)
            .sum()
    }

    /// The number of time steps (and midpoints) at which two robots are closer than `safety`.
    #[must_use]
    pub fn collisions(&self, trajectories: &[Vec<Point>]) -> usize {
        let horizon = trajectories.iter().map(Vec::len).max().unwrap_or(0);
        let mut count = 0;
        for t in 0..horizon {
            for (i, a) in trajectories.iter().enumerate() {
                for b in &trajectories[i + 1..] {
                    count += usize::from(conflict(a, b, t, self.safety));
                }
            }
        }

        count
    }

    /// Reads parameter `index` of `x`, clamped to its bounds (`kind` 0: base, 1: height).
    fn parameter(&self, x: &[f64], index: usize, kind: usize) -> f64 {
        let (low, high) = self.parameter_bounds[kind];

        x.get(index).copied().unwrap_or(low).clamp(low, high)
    }

    /// The lattice roadmap of `robot` with base `base` and height `height`: points on the
    /// reference path every `base` units and offset by `±height`, with the forward edges of
    /// the paper's equation (4) that avoid the buildings.
    fn roadmap(&self, robot: &Robot, base: f64, height: f64) -> Roadmap {
        let middle = resample(&robot.reference, base);
        let r = middle.len();
        let mut points = Vec::with_capacity(3 * r);
        // Vertex 0 is the start and 1 the goal; then the interior middle points and both rows.
        points.push(middle[0]);
        points.push(middle[r - 1]);
        let mut index = alloc::vec![[usize::MAX; 3]; r];
        index[0][0] = 0;
        index[r - 1][0] = 1;
        for j in 0..r {
            let normal = normal_at(&middle, j);
            for (row, offset) in [(0, 0.0), (1, height), (2, -height)] {
                if index[j][row] != usize::MAX || ((j == 0 || j == r - 1) && row != 0) {
                    continue;
                }
                index[j][row] = points.len();
                points.push((
                    middle[j].0 + offset * normal.0,
                    middle[j].1 + offset * normal.1,
                ));
            }
        }

        let mut edges = alloc::vec![Vec::new(); points.len()];
        let mut connect = |from: usize, to: usize, points: &[Point]| {
            if from == usize::MAX || to == usize::MAX {
                return;
            }
            let (a, b) = (points[from], points[to]);
            if !self.blocks.iter().any(|block| block.hits(a, b)) {
                edges[from].push((to, distance(a, b)));
            }
        };
        for j in 0..r {
            let [q, p, s] = index[j];
            connect(q, p, &points);
            connect(q, s, &points);
            if j + 1 < r {
                let [q1, p1, s1] = index[j + 1];
                for (from, to) in [
                    (q, q1),
                    (p, q1),
                    (s, q1),
                    (p, p1),
                    (s, s1),
                    (q, p1),
                    (q, s1),
                ] {
                    connect(from, to, &points);
                }
            }
        }

        Roadmap { points, edges }
    }

    /// Prioritised space-time Dijkstra on `roadmap` avoiding the `planned` trajectories;
    /// minimises path length plus [`Intersection::time_cost`] per step.
    fn space_time(&self, roadmap: &Roadmap, planned: &[Vec<Point>]) -> Option<Vec<Point>> {
        /// A search entry ordered by smallest cost first.
        #[derive(PartialEq)]
        struct Entry(f64, usize, usize);
        impl Eq for Entry {}
        impl PartialOrd for Entry {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                Some(self.cmp(other))
            }
        }
        impl Ord for Entry {
            fn cmp(&self, other: &Self) -> Ordering {
                other
                    .0
                    .total_cmp(&self.0)
                    .then(other.2.cmp(&self.2))
                    .then(other.1.cmp(&self.1))
            }
        }

        let horizon = 2 * roadmap.points.len() + planned.iter().map(Vec::len).max().unwrap_or(0);
        let n = roadmap.points.len();
        let mut best = alloc::vec![f64::INFINITY; n * (horizon + 1)];
        let mut parent = alloc::vec![usize::MAX; n * (horizon + 1)];
        let mut heap = BinaryHeap::new();
        if !self.free(roadmap.points[0], roadmap.points[0], 0, planned) {
            return None;
        }

        best[0] = 0.0;
        heap.push(Entry(0.0, 0, 0));
        while let Some(Entry(cost, v, t)) = heap.pop() {
            if v == 1 {
                return Some(trace(&roadmap.points, &parent, n, v, t));
            }
            if cost > best[t * n + v] || t == horizon {
                continue;
            }

            let wait = core::iter::once((v, 0.0));
            for (w, length) in wait.chain(roadmap.edges[v].iter().copied()) {
                let next = (t + 1) * n + w;
                let total = cost + length + self.time_cost;
                if total < best[next]
                    && self.free(roadmap.points[v], roadmap.points[w], t + 1, planned)
                {
                    best[next] = total;
                    parent[next] = t * n + v;
                    heap.push(Entry(total, w, t + 1));
                }
            }
        }

        None
    }

    /// Whether moving `from → to` arriving at time `t` keeps the safety distance to every planned
    /// robot still in the scene (at `t` and at the midpoint of the move).
    fn free(&self, from: Point, to: Point, t: usize, planned: &[Vec<Point>]) -> bool {
        let middle = midpoint(from, to);
        planned.iter().all(|other| {
            let at = |time: usize| other.get(time).copied();
            let clear =
                |p: Point, q: Option<Point>| q.is_none_or(|q| distance(p, q) >= self.safety);
            let previous = t.checked_sub(1).and_then(at);
            let midpoint = match (previous, at(t)) {
                (Some(before), Some(now)) => Some(midpoint(before, now)),
                _ => None,
            };
            clear(to, at(t)) && clear(middle, midpoint)
        })
    }
}

impl Objective<Vec<f64>> for Intersection {
    /// The total cost of the coordinated plan: path length plus [`Intersection::time_cost`]
    /// per step; failed robots add `1000` plus their straight-line distance.
    fn evaluate(&mut self, x: &Vec<f64>) -> f64 {
        let mut planned: Vec<Vec<Point>> = Vec::with_capacity(self.robots.len());
        let mut cost = 0.0;
        for (i, robot) in self.robots.iter().enumerate() {
            let roadmap = self.roadmap(
                robot,
                self.parameter(x, 2 * i, 0),
                self.parameter(x, 2 * i + 1, 1),
            );
            if let Some(path) = self.space_time(&roadmap, &planned) {
                cost += self.trajectory_cost(&path);
                planned.push(path);
            } else {
                let (start, goal) = (
                    robot.reference[0],
                    robot.reference[robot.reference.len() - 1],
                );
                cost += 1000.0 + distance(start, goal);
            }
        }

        cost
    }
}

/// A robot of [`Intersection::turning`] that starts and ends `far` from the centre: `group` 0 turns
/// left, 1 turns right, 2 drives straight. It comes from the west, turned by `road` quarters
/// counter-clockwise.
fn turning_robot(group: usize, road: usize, far: f64) -> Robot {
    let start = (-far, -2.0);
    let from_west = match group {
        0 => alloc::vec![start, (2.0, -2.0), (2.0, far)],
        1 => alloc::vec![start, (-2.0, -2.0), (-2.0, -far)],
        _ => alloc::vec![start, (far, -2.0)],
    };
    let quarter_turns = |point| (0..road).fold(point, |(x, y): Point, _| (-y, x));

    Robot {
        reference: from_west.into_iter().map(quarter_turns).collect(),
    }
}

/// Whether trajectories `a` and `b` are closer than `safety` at time `t` or at the midpoint of
/// the step into `t`.
fn conflict(a: &[Point], b: &[Point], t: usize, safety: f64) -> bool {
    let (Some(&pa), Some(&pb)) = (a.get(t), b.get(t)) else {
        return false;
    };
    if distance(pa, pb) < safety {
        return true;
    }

    match (
        t.checked_sub(1).and_then(|s| a.get(s)),
        t.checked_sub(1).and_then(|s| b.get(s)),
    ) {
        (Some(&qa), Some(&qb)) => distance(midpoint(pa, qa), midpoint(pb, qb)) < safety,
        _ => false,
    }
}

/// The midpoint of two points.
fn midpoint(a: Point, b: Point) -> Point {
    (f64::midpoint(a.0, b.0), f64::midpoint(a.1, b.1))
}

/// Follows the parent pointers back from `(v, t)`.
fn trace(points: &[Point], parent: &[usize], n: usize, v: usize, t: usize) -> Vec<Point> {
    let mut states = alloc::vec![t * n + v];
    while parent[*states.last().expect("non-empty")] != usize::MAX {
        states.push(parent[*states.last().expect("non-empty")]);
    }
    states.reverse();

    states.into_iter().map(|s| points[s % n]).collect()
}

/// Points along `polyline` every `step` units of arc length, both ends included (the last
/// interval may be shorter): `R = 1 + ⌈L / b⌉` points, the paper's (2) rounded up.
fn resample(polyline: &[Point], step: f64) -> Vec<Point> {
    let mut points = alloc::vec![polyline[0]];
    let mut carried = 0.0;
    for w in polyline.windows(2) {
        let length = distance(w[0], w[1]);
        let mut s = step - carried;
        while s < length - 1e-9 {
            let t = s / length;
            points.push((
                w[0].0 + t * (w[1].0 - w[0].0),
                w[0].1 + t * (w[1].1 - w[0].1),
            ));
            s += step;
        }
        carried = length - (s - step);
    }

    points.push(polyline[polyline.len() - 1]);
    points
}

/// The left normal of the path at point `j` (from the neighbouring points).
fn normal_at(points: &[Point], j: usize) -> Point {
    let a = points[j.saturating_sub(1)];
    let b = points[(j + 1).min(points.len() - 1)];
    let (dx, dy) = unit((b.0 - a.0, b.1 - a.1));

    (-dy, dx)
}

/// The unit vector of `v` (zero stays zero).
fn unit(v: Point) -> Point {
    let length = libm::hypot(v.0, v.1);
    if length > 0.0 {
        (v.0 / length, v.1 / length)
    } else {
        (0.0, 0.0)
    }
}

/// The Euclidean distance.
fn distance(a: Point, b: Point) -> f64 {
    libm::hypot(a.0 - b.0, a.1 - b.1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cmaes::{CmaEs, Config as CmaConfig};
    use crate::de::rades::{Config, Rades};
    use crate::de::{Config as DeConfig, De};
    use crate::{Limits, SplitMix64};

    /// Every optimiser finds a collision-free coordinated plan for four robots (RADES also
    /// for eight), and the reported cost equals the cost of the planned trajectories.
    #[test]
    fn coordinated_plans_are_collision_free() {
        for robots in [4, 8] {
            let mut scene = Intersection::crossing(robots);
            let bounds = scene.bounds();
            let mut rng = SplitMix64::new(3);
            let budget = if robots == 4 { 300 } else { 100 };
            let mut outcomes = alloc::vec![Rades::new(Config::default(), bounds.clone()).run(
                &mut scene,
                &mut Limits::evaluations(budget),
                &mut (),
                &mut rng
            )];
            if robots == 4 {
                outcomes.push(
                    De::new(
                        DeConfig {
                            population_size: 10,
                            ..DeConfig::default()
                        },
                        bounds.clone(),
                    )
                    .run(
                        &mut scene,
                        &mut Limits::evaluations(300),
                        &mut (),
                        &mut rng,
                    ),
                );
                outcomes.push(
                    CmaEs::new(
                        bounds.center(),
                        1.0,
                        CmaConfig {
                            bounds: Some(bounds.clone()),
                            ..CmaConfig::default()
                        },
                    )
                    .minimize(
                        &mut scene,
                        &mut Limits::evaluations(300),
                        &mut (),
                        &mut rng,
                    ),
                );
            }
            for outcome in outcomes {
                let x = outcome.best_genome().expect("evaluated");
                let plan = scene.plan(x).expect("feasible");
                let cost: f64 = plan.iter().map(|p| scene.trajectory_cost(p)).sum();
                assert_eq!(scene.collisions(&plan), 0, "{robots} robots");
                assert!((cost - outcome.best_cost()).abs() < 1e-9);
                assert!(
                    plan.iter()
                        .zip(&scene.robots)
                        .all(|(p, r)| p[p.len() - 1] == r.reference[r.reference.len() - 1])
                );
            }
        }
    }

    /// The objective is not flat: random configurations differ, and RADES with the paper's
    /// 300 evaluations beats the median random configuration.
    #[test]
    fn configurations_matter() {
        let mut scene = Intersection::crossing(4);
        let mut bounds = scene.bounds();
        let mut rng = SplitMix64::new(11);
        let mut costs: alloc::vec::Vec<f64> = (0..40)
            .map(|_| {
                let x = crate::operators::Initializer::initialize(&mut bounds, &mut rng);
                scene.evaluate(&x)
            })
            .collect();
        costs.sort_by(f64::total_cmp);
        let outcome = Rades::new(Config::default(), scene.bounds()).run(
            &mut scene,
            &mut Limits::evaluations(300),
            &mut (),
            &mut rng,
        );

        assert!(costs[39] - costs[0] > 1.0, "flat objective: {costs:?}");
        assert!(
            outcome.best_cost() < costs[20],
            "{} vs median {}",
            outcome.best_cost(),
            costs[20]
        );
    }

    /// In the straight-crossing scene the coarsest lattice is conflict-free and optimal
    /// (documented in the module docs): `b_i = 6` costs 412 for eight robots whatever `h_i`.
    #[test]
    fn coarsest_lattice_is_optimal_in_the_crossing() {
        let mut scene = Intersection::crossing(8);
        let bounds = scene.bounds();
        let upper = bounds.upper().to_vec();
        let mut low_heights = upper.clone();
        for k in (1..low_heights.len()).step_by(2) {
            low_heights[k] = bounds.lower()[k];
        }

        assert!((scene.evaluate(&upper) - 412.0).abs() < 1e-9);
        assert!((scene.evaluate(&low_heights) - 412.0).abs() < 1e-9);
        assert!(scene.evaluate(&bounds.lower().to_vec()) > 412.0);
    }

    /// The turning scene has four robots that turn left, then four that turn right, then four that
    /// drive straight. All enter and leave on the right-hand lane, and a smaller scene is the
    /// beginning of the full one.
    #[test]
    fn turning_robots_take_their_routes() {
        let scene = Intersection::turning(12);
        let cross = |a: Point, b: Point| a.0 * b.1 - a.1 * b.0;
        let heading = |from: Point, to: Point| unit((to.0 - from.0, to.1 - from.1));

        for (i, robot) in scene.robots.iter().enumerate() {
            let path = &robot.reference;
            let last = path.len() - 1;
            let (entering, leaving) = (
                heading(path[0], path[1]),
                heading(path[last - 1], path[last]),
            );

            // The y axis points up, so a positive cross product is a turn to the left.
            let turn = [1.0, -1.0, 0.0][i / 4];
            assert!((cross(entering, leaving) - turn).abs() < 1e-9, "robot {i}");
            for (direction, point) in [(entering, path[0]), (leaving, path[last])] {
                // The centre of the road is 2 units to the left.
                assert!((cross(direction, point) + 2.0).abs() < 1e-9, "robot {i}");
            }
        }

        for n in 1..=12 {
            assert_eq!(Intersection::turning(n).robots, scene.robots[..n]);
        }
    }

    /// Every robot of the turning scene reaches its goal alone at every corner of the parameter box,
    /// also where the lattice cuts the bend.
    #[test]
    fn turning_robots_reach_their_goals() {
        let scene = Intersection::turning(12);
        for (i, robot) in scene.robots.iter().enumerate() {
            let goal = *robot.reference.last().expect("a goal");
            let alone = Intersection {
                robots: alloc::vec![robot.clone()],
                ..scene.clone()
            };
            for x in [[1.0, 0.5], [1.0, 5.0], [6.0, 0.5], [6.0, 5.0]] {
                let plan = alone.plan(&x).expect("no building in the way");
                assert_eq!(plan[0].last(), Some(&goal), "robot {i}");
            }
        }
    }

    /// The parameters of every robot that are best if it were alone in `scene`, on a grid.
    fn tuned_alone(scene: &Intersection) -> Vec<f64> {
        let tune = |robot: &Robot| {
            let mut alone = Intersection {
                robots: alloc::vec![robot.clone()],
                ..scene.clone()
            };

            (0..=50_u32)
                .flat_map(|b| (0..=18_u32).map(move |h| (b, h)))
                .map(|(b, h)| alloc::vec![1.0 + 0.1 * f64::from(b), 0.5 + 0.25 * f64::from(h)])
                .map(|x| (alone.evaluate(&x), x))
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .map(|(_, x)| x)
                .expect("a grid")
        };

        scene.robots.iter().flat_map(tune).collect()
    }

    /// What makes the turning scene harder than the straight one: neither the coarsest lattice nor
    /// tuning every robot alone is optimal, and the heights matter.
    #[test]
    fn turning_needs_coordination() {
        let mut scene = Intersection::turning(8);
        let bounds = scene.bounds();
        let config = CmaConfig {
            bounds: Some(bounds.clone()),
            ..CmaConfig::default()
        };
        let outcome = CmaEs::new(bounds.center(), 1.0, config).minimize(
            &mut scene,
            &mut Limits::evaluations(1_000),
            &mut (),
            &mut SplitMix64::new(1),
        );
        let best = outcome.best_genome().expect("evaluated");
        let cost = outcome.best_cost();
        let plan = scene.plan(best).expect("feasible");
        assert_eq!(scene.collisions(&plan), 0);

        let coarsest = scene.evaluate(&bounds.upper().to_vec());
        assert!(coarsest > 1.03 * cost, "{coarsest} vs {cost}");
        let alone = scene.evaluate(&tuned_alone(&scene));
        assert!(alone > 1.01 * cost, "{alone} vs {cost}");

        let mut low = best.clone();
        for height in low.iter_mut().skip(1).step_by(2) {
            *height = 0.5;
        }
        let low = scene.evaluate(&low);
        assert!(low > 1.01 * cost, "{low} vs {cost}");
    }

    /// Lattice resampling and roadmap structure.
    #[test]
    fn lattice_structure() {
        let points = resample(&[(0.0, 0.0), (10.0, 0.0)], 3.0);
        assert_eq!(
            points,
            [(0.0, 0.0), (3.0, 0.0), (6.0, 0.0), (9.0, 0.0), (10.0, 0.0)]
        );

        let scene = Intersection::crossing(1);
        let roadmap = scene.roadmap(&scene.robots[0], 4.0, 1.0);
        // The straight middle row is always available: the start reaches the goal.
        assert!(roadmap.edges[0].iter().any(|&(w, _)| w >= 2));
        assert!(roadmap.edges.iter().flatten().all(|&(_, l)| l > 0.0));
    }
}
