// The package must return exactly what the Rust crate returns natively.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import * as ep from "@sunsided/evolutionary-planning";
import { functions } from "./functions.js";

const cases = JSON.parse(readFileSync(new URL("../target/golden.json", import.meta.url)));

/** Puts the functions in the places where the cases name one. */
const revive = (args) => args.map((arg) => (arg?.$function ? functions[arg.$function] : arg));

/** JSON turns infinities into `null`, in the cases as well as here. */
const plain = (value) => JSON.parse(JSON.stringify(value ?? null));

for (const [index, { name, arguments: args, expected, calls }] of cases.entries()) {
  test(`${index}: ${name}`, () => {
    if (!calls) {
      assert.deepEqual(plain(ep[name](...revive(args))), plain(expected));
      return;
    }

    const object = new ep[name](...revive(args));
    for (const [step, [method, methodArgs, result]] of calls.entries()) {
      const actual = methodArgs ? object[method](...revive(methodArgs)) : object[method];
      assert.deepEqual(plain(actual), plain(result), `call ${step}: ${method}`);
    }
    object.free();
  });
}
