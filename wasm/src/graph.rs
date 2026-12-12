//! Graphs given as data, for path planning.

use std::rc::Rc;

use evolutionary_planning::graph_path::{AdjacencyList, Graph, Grid};
use serde::Deserialize;

use crate::bridge::ensure;

/// The JSON form of a graph.
#[derive(Debug, Clone, Deserialize)]
#[serde(
    tag = "type",
    rename_all = "camelCase",
    rename_all_fields = "camelCase",
    deny_unknown_fields
)]
pub enum GraphInput {
    /// A grid with blocked cells.
    Grid {
        /// The rows from top to bottom: `.` is free, `@` is blocked.
        rows: Vec<String>,
        /// Whether diagonal moves are allowed.
        #[serde(default)]
        diagonal: bool,
    },
    /// Any graph, by its edges.
    Edges {
        /// The number of vertices.
        vertex_count: usize,
        /// The edges with their costs.
        edges: Vec<(usize, usize, f64)>,
        /// Whether the edges go one way only.
        directed: bool,
    },
}

/// A checked graph. Clones share it.
#[derive(Debug, Clone)]
pub enum AnyGraph {
    /// A grid.
    Grid(Rc<Grid>),
    /// Any graph.
    Edges(Rc<AdjacencyList>),
}

impl Graph for AnyGraph {
    fn node_count(&self) -> usize {
        match self {
            Self::Grid(graph) => graph.node_count(),
            Self::Edges(graph) => graph.node_count(),
        }
    }

    fn neighbours(&self, node: usize, out: &mut Vec<(usize, f64)>) {
        match self {
            Self::Grid(graph) => graph.neighbours(node, out),
            Self::Edges(graph) => graph.neighbours(node, out),
        }
    }

    fn edge_cost(&self, from: usize, to: usize) -> Option<f64> {
        match self {
            Self::Grid(graph) => graph.edge_cost(from, to),
            Self::Edges(graph) => graph.edge_cost(from, to),
        }
    }
}

impl AnyGraph {
    /// Checks that `node` is a vertex.
    ///
    /// # Errors
    ///
    /// Returns a message that names the vertex otherwise.
    pub fn check_vertex(&self, node: usize) -> Result<(), String> {
        let count = self.node_count();

        ensure(
            node < count,
            &format!("vertex {node} is outside the graph, which has {count}"),
        )
    }
}

impl TryFrom<GraphInput> for AnyGraph {
    type Error = String;

    fn try_from(input: GraphInput) -> Result<Self, String> {
        match input {
            GraphInput::Grid { rows, diagonal } => grid(&rows, diagonal),
            GraphInput::Edges {
                vertex_count,
                edges,
                directed,
            } => adjacency(vertex_count, edges, directed),
        }
    }
}

/// Builds a grid from its rows.
fn grid(rows: &[String], diagonal: bool) -> Result<AnyGraph, String> {
    let width = rows.first().map_or(0, |row| row.chars().count());
    ensure(width > 0, "a grid needs at least one cell")?;

    let mut grid = Grid::open(width, rows.len(), diagonal);
    for (y, row) in rows.iter().enumerate() {
        let cells = row.chars().count();
        ensure(
            cells == width,
            &format!("row {y} has {cells} cells instead of {width}"),
        )?;
        for (x, cell) in row.chars().enumerate() {
            match cell {
                '.' => {}
                '@' => grid.block(x, y),
                other => return Err(format!("unknown cell {other:?} in row {y}")),
            }
        }
    }

    Ok(AnyGraph::Grid(Rc::new(grid)))
}

/// Builds a graph from its edges.
fn adjacency(
    vertex_count: usize,
    edges: Vec<(usize, usize, f64)>,
    directed: bool,
) -> Result<AnyGraph, String> {
    let mut lists = vec![Vec::new(); vertex_count];
    for (from, to, cost) in edges {
        ensure(
            from < vertex_count && to < vertex_count,
            &format!("edge [{from}, {to}] is outside 0..{vertex_count}"),
        )?;
        ensure(
            cost >= 0.0,
            &format!("edge [{from}, {to}] has a negative cost"),
        )?;
        lists[from].push((to, cost));
        if !directed {
            lists[to].push((from, cost));
        }
    }

    Ok(AnyGraph::Edges(Rc::new(AdjacencyList { edges: lists })))
}
