// The public items of the Rust crate, read from its sources.
import { existsSync, readFileSync } from "node:fs";

const source = new URL("../../src/", import.meta.url);

/** What the private module `name` of `path` declares and `path` exports again. */
function reexports(path, text) {
  const uses = [...text.matchAll(/^pub use ([\w:]+)::(?:\{([^}]*)\}|(\w+));/gm)];

  return uses
    .flatMap(([, , list, single]) => (list ?? single).split(","))
    .map((name) => name.trim())
    .filter(Boolean)
    .map((name) => (path ? `${path}::${name}` : name));
}

/** The items of the module `path` and of the public modules in it, as `module::Item`. */
export function rustItems(path = "") {
  const file = new URL(path ? `${path.replaceAll("::", "/")}.rs` : "lib.rs", source);
  if (!existsSync(file)) {
    throw new Error(`${path} has no file of its own; teach rust-items.js where it is`);
  }

  const text = readFileSync(file, "utf8");
  const inside = (name) => (path ? `${path}::${name}` : name);
  const declared = [
    ...text.matchAll(/^pub (?:const fn|fn|struct|enum|trait|type|const|static) (\w+)/gm),
  ].map(([, name]) => inside(name));
  const modules = [...text.matchAll(/^pub mod (\w+);/gm)].map(([, name]) => inside(name));

  return [...new Set([...declared, ...reexports(path, text), ...modules.flatMap(rustItems)])];
}
