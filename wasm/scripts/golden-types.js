// Writes target/golden.ts from target/golden.json: every case as a typed call and a typed
// result, so that `tsc` fails when index.d.ts does not describe what the package takes and
// returns.
import { readFileSync, writeFileSync } from "node:fs";

const target = new URL("../target/", import.meta.url);
const cases = JSON.parse(readFileSync(new URL("golden.json", target)));

// JSON holds only the names of the functions, and tests/types.ts checks their types.
const argument = (value) => (value?.$function ? "null as never" : JSON.stringify(value));
const list = (values) => values.map(argument).join(", ");

/** The call `code` and its result. JSON turned infinities and `undefined` into `null`. */
const typed = (code, expected) =>
  expected === null
    ? `${code};`
    : `{ let result = ${code}; result = ${JSON.stringify(expected).replaceAll("null", "Infinity")}; }`;

const lines = cases.map(({ name, arguments: args, expected, calls }) => {
  if (!calls) {
    return typed(`ep.${name}(${list(args)})`, expected);
  }

  const steps = calls.map(([method, methodArgs, result]) =>
    methodArgs
      ? typed(`object.${method}(${list(methodArgs)})`, result)
      : `{ const result: typeof object.${method} = ${JSON.stringify(result)}; void result; }`,
  );

  return `{ const object = new ep.${name}(${list(args)}); ${steps.join(" ")} }`;
});

writeFileSync(
  new URL("golden.ts", target),
  `import * as ep from "@sunsided/evolutionary-planning";\n${lines.join("\n")}\n`,
);
