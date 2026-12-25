#!/usr/bin/env node
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const module = await WebAssembly.compile(readFileSync(process.argv[2]));
const imports = WebAssembly.Module.imports(module);
const exported = WebAssembly.Module.exports(module).map((entry) => entry.name);

assert.deepEqual([...new Set(imports.map((entry) => entry.module))], ["nsh"]);
for (const name of ["memory", "nsh_alloc", "nsh_app_init", "nsh_start_rust", "nsh_pump", "nsh_event"]) {
  assert.ok(exported.includes(name), `the module exports ${name}`);
}

let memory = null;
const batches = [];
const reports = [];
const logged = [];
const decode = (pointer, size) => new TextDecoder().decode(new Uint8Array(memory.buffer, pointer, size));
const answers = {
  submit: (pointer, size) => batches.push(JSON.parse(decode(pointer, size))),
  report_error: (pointer, size) => reports.push(decode(pointer, size)),
  report_panic: (pointer, size) => reports.push(decode(pointer, size)),
  log: (level, pointer, size) => logged.push({ level, text: decode(pointer, size) }),
  measure_text: (_, __, pointer, size) => decode(pointer, size).length * 8,
  date_now_ms: () => Date.now(),
  now_ms: () => performance.now(),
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

const texts = () =>
  batches.flat().flatMap((item) => (item[0] === "t" ? [[item[1], item[6].map((run) => run[2]).join("")]] : []));

const shown = (text) => texts().some(([, content]) => content === text);

const pressable = (label) => {
  const items = batches.flat();
  const [labelled] = texts().find(([, content]) => content === label) ?? [];
  const parent = items.find((item) => item[0] === "i" && item[2] === labelled)?.[1];
  assert.ok(
    items.some((item) => item[0] === "e" && item[1] === parent && item[2].includes("onPress")),
    `"${label}" sits in a view that listens to presses`,
  );
  return parent;
};

const placed = (value) => {
  const bytes = new TextEncoder().encode(value);
  const pointer = exports.nsh_alloc(bytes.length);
  new Uint8Array(memory.buffer, pointer, bytes.length).set(bytes);
  return [pointer, bytes.length];
};

const send = (id, name, payload) => {
  exports.nsh_event(id, ...placed(name), ...placed(JSON.stringify(payload)));
  pump();
};

const press = (label, details = {}) =>
  send(pressable(label), "onPress", {
    position: { x: 1, y: 1 },
    pagePosition: { x: 1, y: 1 },
    clicks: 1,
    ...details,
  });

const root = 1;

const commands = (name) =>
  batches
    .flat()
    .filter((item) => item[0] === "cmd" && item[1] === root && item[2] === name)
    .map((item) => item.slice(3));

for (const name of exported.filter((name) => /^nsh_(part|std|feature|ui_set)_/.test(name))) {
  exports[name]();
}
exports.nsh_app_init();
exports.nsh_environment(...placed(JSON.stringify({ audio: true })));
exports.nsh_start_rust(4000, 600, 0, 1);
pump();

assert.deepEqual(reports, []);
assert.ok(shown("count 0"), "the C++ root shows its bound text");
assert.ok(shown("add 1"), "a C++ global made at start-up has its value");
assert.ok(shown("run_app refused with no_backend and 0 roots alive"), "run_app is refused and frees its root");
assert.ok(shown("nothing posted"), "the posting part is there");
assert.ok(shown("the clock reads the page's time"), "the C library's clock");
assert.deepEqual(
  logged
    .filter(({ level, text }) => level === 2 && text.includes("(smoke.cpp:"))
    .map(({ text }) => text.replace(/^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d{3} (.*) \(smoke\.cpp:\d+\)$/, "$1")),
  ["info     smoke: a logger's line with 1 field", "warning  a free function's line"],
  "rei::log's lines go to the page",
);
assert.ok(
  batches.flat().some((item) => item[0] === "cmd" && item[2] === "setTitle" && item[3] === "rei::nsh smoke"),
  "the app's title goes to the page",
);

press("add 1", {
  position: { x: 3, y: 4 },
  pagePosition: { x: 5, y: 6 },
  clicks: 2,
  modifiers: { control: true, alt: false, shift: true, platform: false },
});
assert.ok(shown("count 1"), "a press runs the C++ listener and the text follows");
assert.ok(
  shown("pressed at 3,4 on the page at 5,6 with 2 clicks and ctrl true alt false shift true cmd false alt_graph false"),
  "every field of a press event crosses",
);
press("add 1", { modifiers: { control: false, alt: true, shift: true, platform: false } });
assert.ok(
  shown("pressed at 1,1 on the page at 1,1 with 1 clicks and ctrl false alt true shift true cmd false alt_graph false"),
);

press("post");
assert.ok(shown("posted from a callback"), "a posted callable runs on the page's thread");
assert.ok(shown("a nested run_app was refused with on_engine_thread"));
assert.deepEqual(reports, []);

const [[click, clicked, , longest]] = commands("audioLoadUrl");
const [[song, ...opened]] = commands("playerOpen");
assert.deepEqual([clicked, longest], ["asset:/click.wav", 5], "a sound's text reaches the page unchanged, as an asset");
assert.deepEqual(opened, ["asset:/song.mp3", 0.5, 1, false], "a player opens with its settings");
assert.ok(shown("no click yet"));
assert.ok(shown("song state 0 at 0 of 0 ns, no error"));

press("play");
assert.deepEqual(commands("audioPlay"), [], "a sound waits for its load");
assert.deepEqual(commands("playerResume"), [[song]]);
assert.ok(shown("song state 1 at 0 of 0 ns, no error"), "a player asked to play is loading");
send(root, "onAudio", { id: click, event: "loaded", duration: 0.25, bytes: 1000, truncated: false });
assert.ok(shown("a click of 250000000 ns"), "a bound text shows the length once the sound is loaded");
assert.deepEqual(commands("audioPlay"), [[click, 1, 2]], "the play that waited plays once");

const failures = [
  ["not-allowed", "not allowed"],
  ["network", "the network failed"],
  ["decode", "the sound cannot be decoded"],
  ["not-supported", "not supported"],
  ["quota-exceeded", "limit exceeded"],
  ["unavailable", "nothing plays sound here"],
  ["failed", "nsh failed"],
];
for (const [error, said] of failures) {
  send(root, "onAudio", { id: song, event: "failed", error, message: "the page's words" });
  assert.ok(shown(`song state 5 at 0 of 0 ns, ${said}`), `the page's ${error} is the player's error`);
}
press("play");
assert.equal(commands("playerOpen").length, 1, "a player the page knows is not opened again");
assert.equal(commands("playerResume").length, 2);
send(root, "onAudio", { id: song, event: "load", duration: 2 });
send(root, "onAudio", { id: song, event: "playing" });
send(root, "onAudio", { id: song, event: "progress", position: 0.5 });
assert.ok(shown("song state 2 at 500000000 of 2000000000 ns, no error"), "play() clears the error, and progress keeps the duration");
send(root, "onAudio", { id: song, event: "buffer", buffering: true });
assert.ok(shown("song state 1 at 500000000 of 2000000000 ns, no error"), "a player that waits for data is loading");
send(root, "onAudio", { id: song, event: "ended" });
assert.ok(shown("song state 4 at 2000000000 of 2000000000 ns, no error"), "a player that ended is at its duration");
assert.deepEqual(reports, []);
