#!/usr/bin/env node
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const module = await WebAssembly.compile(readFileSync(process.argv[2]));
const imports = WebAssembly.Module.imports(module);
const exported = WebAssembly.Module.exports(module).map((entry) => entry.name);

let memory = null;
const batches = [];
const reports = [];
const logged = [];
const decode = (pointer, size) => new TextDecoder().decode(new Uint8Array(memory.buffer, pointer, size));
const answers = {
  submit: (pointer, size) => batches.push(...JSON.parse(decode(pointer, size))),
  report_error: (pointer, size) => reports.push(decode(pointer, size)),
  report_panic: (pointer, size) => reports.push(decode(pointer, size)),
  log: (level, pointer, size) => logged.push({ level, text: decode(pointer, size) }),
  measure_text: (_, __, pointer, size) => decode(pointer, size).length * 8,
};
const page = {};
for (const { name } of imports) {
  page[name] = answers[name] ?? (() => 0);
}

const { exports } = await WebAssembly.instantiate(module, { nsh: page });
memory = exports.memory;

const pump = () => {
  for (let round = 0; round < 4; round++) {
    exports.nsh_pump();
  }
};

const screen = () => {
  const parents = new Map();
  const texts = new Map();
  const frames = new Map();
  const values = new Map();
  for (const item of batches) {
    if (item[0] === "i") parents.set(item[2], item[1]);
    if (item[0] === "r" || item[0] === "d") parents.delete(item[1]);
    if (item[0] === "t") texts.set(item[1], item[6].map((run) => run[2]).join(""));
    if (item[0] === "f") frames.set(item[1], item.slice(2, 6));
    if (item[0] === "iv") values.set(item[1], item[2]);
  }
  const attached = (id) => {
    for (let at = id; at !== undefined; at = parents.get(at)) {
      if (at === 1) return true;
    }
    return false;
  };
  const shown = [...texts].filter(([id]) => attached(id));
  return {
    shows: (text) => shown.some(([, content]) => content === text),
    textsContaining: (part) => shown.map(([, content]) => content).filter((content) => content.includes(part)),
    textsStartingWith: (prefix) =>
      shown
        .map(([, content]) => content)
        .filter((content) => content.startsWith(prefix))
        .sort(),
    parentOf: (text) => parents.get(shown.find(([, content]) => content === text)?.[0]),
    width: (id) => frames.get(id)?.[2],
    values: () => [...values].filter(([id]) => attached(id)).map(([, value]) => value),
  };
};

const failures = (what) =>
  logged.filter((line) => line.level === 1 && line.text === `a callback failed: nsh failed (rei.nsh): ${what} gave up`);

const press = (label) => {
  const strings = ["onPress", JSON.stringify({ position: { x: 1, y: 1 }, pagePosition: { x: 1, y: 1 }, clicks: 1 })];
  const placed = strings.map((value) => {
    const bytes = new TextEncoder().encode(value);
    const pointer = exports.nsh_alloc(bytes.length);
    new Uint8Array(memory.buffer, pointer, bytes.length).set(bytes);
    return [pointer, bytes.length];
  });
  exports.nsh_event(screen().parentOf(label), ...placed.flat());
  pump();
};

for (const name of exported.filter((name) => /^nsh_(part|std|feature|ui_set)_/.test(name))) {
  exports[name]();
}
exports.nsh_app_init();
exports.nsh_start_rust(400, 600, 0, 1);
pump();

let now = screen();
const classed = now.parentOf("classes");
const styled = now.parentOf("styled");
assert.ok(now.shows("effect made"));
assert.ok(now.shows("the shortcut was refused"), "a refused shortcut is the item's failure, and the module lives on");
assert.ok(now.shows("text 0"));
assert.ok(now.shows("branch kept"));
assert.ok(now.shows("lone branch kept"));
assert.deepEqual(now.textsStartingWith("row "), ["row a", "row b", "row x"]);
assert.ok(now.shows("dynamic 0"));
assert.equal(now.width(classed), 40);
assert.equal(now.width(styled), 30);
assert.deepEqual(now.values(), ["value 0"]);
assert.ok(now.shows("first otherwise"), "a condition that fails on its first run is false");
assert.ok(!now.shows("first then"));
assert.equal(failures("a first condition").length, 1);
assert.ok(failures("a row").length >= 1, "a failing row is logged");
assert.ok(failures("a guarded view").length >= 1, "a failing view under catch_error is logged");
assert.ok(!now.shows("fallback shown"), "catch_error shows no fallback for a C++ failure on the web");

press("next");
now = screen();
assert.ok(now.shows("text 0"), "a bound text keeps its last value");
assert.equal(failures("a bound text").length, 1);
assert.ok(now.shows("branch kept"), "a condition keeps its last answer");
assert.ok(!now.shows("branch dropped"));
assert.equal(failures("a condition").length, 1);
assert.ok(now.shows("lone branch kept"), "a condition without an otherwise keeps its last answer");
assert.equal(failures("a lone condition").length, 1);
assert.deepEqual(now.textsStartingWith("row "), ["row a", "row b", "row x"], "a list keeps its rows");
assert.equal(failures("a list").length, 1);
assert.deepEqual(now.textsStartingWith("dynamic "), [], "a failing builder shows an empty view");
assert.deepEqual(now.textsContaining("gave up"), [], "no failure shows as a text");
assert.equal(failures("a builder").length, 1);
assert.equal(now.width(classed), 40, "bound classes keep their last value");
assert.equal(failures("bound classes").length, 1);
assert.equal(now.width(styled), 30, "a bound style keeps its last value");
assert.equal(failures("a bound style").length, 1);
assert.deepEqual(now.values(), ["value 0"], "a bound prop keeps its last value");
assert.equal(failures("a bound value").length, 1);
assert.equal(failures("an effect").length, 1);

press("next");
now = screen();
assert.ok(now.shows("text 2"));
assert.deepEqual(now.textsStartingWith("row "), ["row a", "row b", "row c", "row x"]);
assert.ok(now.shows("dynamic 2"));
assert.equal(now.width(classed), 80);
assert.equal(now.width(styled), 60);
assert.deepEqual(now.values(), ["value 2"]);

press("fail");
assert.equal(failures("a listener").length, 1);
assert.ok(screen().shows("the handler heard the listener"), "on_error hears a failed listener on the web");
press("next");
assert.ok(screen().shows("text 3"), "the app goes on after a failed listener");
assert.ok(!screen().shows("row y"));
assert.deepEqual(reports, []);
