//! Reading the programs of genetic programming: trees in prefix order.

use evolutionary_planning::gp::{
    Grammar, Symbol, children, depth, is_valid, subtree_end as subtree_end_of,
};
use wasm_bindgen::prelude::*;

use crate::bridge::{ensure, raise, read, write};
use crate::genome::grammar;

/// A complete program in its language.
#[derive(Debug, Clone)]
struct Program {
    /// The language.
    grammar: Grammar,
    /// The symbols.
    symbols: Vec<Symbol>,
}

impl Program {
    /// Reads the arguments `arities` and `program`.
    fn read(arities: &JsValue, program: &JsValue) -> Result<Self, JsValue> {
        let program = Self {
            grammar: grammar(read("arities", arities)?).map_err(raise)?,
            symbols: read("program", program)?,
        };
        ensure(
            is_valid(&program.grammar, &program.symbols),
            "program is not one complete tree",
        )
        .map_err(raise)?;

        Ok(program)
    }

    /// Checks that `at` is one of the symbols.
    fn check(&self, at: usize) -> Result<(), JsValue> {
        ensure(
            at < self.symbols.len(),
            &format!("there is no symbol {at} in the program"),
        )
        .map_err(raise)
    }
}

/// See [`is_valid`].
///
/// # Errors
///
/// Throws if the arities are not a language or the program is not an array of symbols.
#[wasm_bindgen(js_name = isProgram, skip_typescript)]
pub fn is_program(arities: &JsValue, program: &JsValue) -> Result<bool, JsValue> {
    let grammar = grammar(read("arities", arities)?).map_err(raise)?;

    Ok(is_valid(
        &grammar,
        &read::<Vec<Symbol>>("program", program)?,
    ))
}

/// See [`depth`].
///
/// # Errors
///
/// Throws if an argument is invalid.
#[wasm_bindgen(js_name = programDepth, skip_typescript)]
pub fn program_depth(arities: &JsValue, program: &JsValue) -> Result<usize, JsValue> {
    let Program { grammar, symbols } = Program::read(arities, program)?;

    Ok(depth(&grammar, &symbols))
}

/// See [`children`].
///
/// # Errors
///
/// Throws if an argument is invalid.
#[wasm_bindgen(js_name = programChildren, skip_typescript)]
pub fn program_children(
    arities: &JsValue,
    program: &JsValue,
    at: usize,
) -> Result<JsValue, JsValue> {
    let program = Program::read(arities, program)?;
    program.check(at)?;

    write(&children(&program.grammar, &program.symbols, at))
}

/// See [`subtree_end_of`].
///
/// # Errors
///
/// Throws if an argument is invalid.
#[wasm_bindgen(js_name = subtreeEnd, skip_typescript)]
pub fn subtree_end(arities: &JsValue, program: &JsValue, at: usize) -> Result<usize, JsValue> {
    let program = Program::read(arities, program)?;
    program.check(at)?;

    Ok(subtree_end_of(&program.grammar, &program.symbols, at))
}
