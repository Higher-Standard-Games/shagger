// Golden vectors for SHAG's day and night: DayCycle's `curveAt`,
// `dayCycleMix` and `sunDirectionAt`, `parseLightmapSets` over synthetic
// sidecars, LightmapMixer's `setMix` (state and revision) and `sampleGrid`
// over synthetic set grids, TileNeighbours' tile names and the grid round a
// tile, and `Math.acos`. Run by generate.mjs:
//
//   node --experimental-transform-types --no-warnings --import ./ts-register.mjs day_night.mjs <shag> <out dir> <shag commit>
//
// Needs SHAG's node_modules (@babylonjs/core). Numbers are f64 bit patterns
// in hex; bytes in hex.
import { writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

const [shagArg, outArg, shagCommit] = process.argv.slice(2);
const shag = resolve(shagArg);
const load = (path) => import(pathToFileURL(resolve(shag, path)).href);
const { NullEngine } = await load("node_modules/@babylonjs/core/Engines/nullEngine.js");
const { Scene } = await load("node_modules/@babylonjs/core/scene.js");
const { Vector3 } = await load("node_modules/@babylonjs/core/Maths/math.vector.js");
const { DEFAULT_DAY_CURVES, curveAt, dayCycleMix, sunDirectionAt } = await load("src/engine/lighting/DayCycle.ts");
const { LightmapMixer, parseLightmapSets } = await load("src/engine/lighting/LightmapMixer.ts");
const { TileNeighbours, parseTileName, tileName } = await load("src/engine/loader/bsp/TileNeighbours.ts");
console.log = () => {};
console.warn = () => {};

let seed = 0x2545f491;
function random() {
  seed ^= seed << 13;
  seed ^= seed >>> 17;
  seed ^= seed << 5;
  return (seed >>> 0) / 0x1_0000_0000;
}
const range = (a, b) => a + random() * (b - a);
const int = (a, b) => Math.floor(range(a, b + 1));
const pick = (xs) => xs[Math.floor(random() * xs.length)];

function num(x) {
  if (Number.isNaN(x)) return "nan";
  const v = new DataView(new ArrayBuffer(8));
  v.setFloat64(0, x);
  return v.getBigUint64(0).toString(16).padStart(16, "0");
}
const nums = (xs) => Array.from(xs, num);
const hex = (bytes) => Buffer.from(bytes).toString("hex");
const f32hex = (array) => Buffer.from(new Float32Array(array).buffer).toString("hex");

const engine = new NullEngine();
const scene = new Scene(engine);

// --- Math.acos
const acos = [];
for (let i = 0; i < 4000; i++) {
  const x = pick([range(-1, 1), range(-0.5, 0.5), range(0.5, 1), range(-1, -0.5), range(-1e-17, 1e-17), -1, 1, 0, -0, 0.5, -0.5, range(1, 2), range(-1e-3, 1e-3)]);
  acos.push(nums([x, Math.acos(x)]));
}

// --- curveAt
const randomCurve = () => {
  const keys = [];
  let h = pick([0, range(0, 3)]);
  for (let k = int(1, 8); k > 0; k--) {
    keys.push([h, range(0, 2), range(0, 2), range(0, 2)]);
    h += pick([0, range(0, 6)]);
  }
  return keys;
};
const curves = [];
for (let i = 0; i < 300; i++) {
  const curve = pick([DEFAULT_DAY_CURVES.sun, DEFAULT_DAY_CURVES.sky, DEFAULT_DAY_CURVES.moon, DEFAULT_DAY_CURVES.lamps, randomCurve()]);
  const samples = [];
  for (let j = 0; j < 10; j++) {
    const hour = pick([range(0, 24), range(-100, 100), int(0, 24), 24, 6, 18, -0]);
    const c = curveAt(curve, hour);
    samples.push(nums([hour, c.r, c.g, c.b]));
  }
  curves.push({ curve: curve.map((k) => nums(k)), samples });
}

// --- dayCycleMix
const KINDS = ["sky", "lamps", "sun", "moon"];
const mixes = [];
for (let i = 0; i < 1500; i++) {
  const sets = [];
  for (let k = int(0, 8); k > 0; k--) {
    const kind = pick(KINDS);
    sets.push({ name: `s${k}`, kind, hour: pick([int(5, 19), range(4, 20), 12]), toSun: [0, 0, 1] });
  }
  const custom = random() < 0.3;
  const dayCurves = custom ? { sun: randomCurve(), sky: randomCurve(), moon: randomCurve(), lamps: randomCurve() } : DEFAULT_DAY_CURVES;
  const hour = pick([range(0, 24), range(-50, 50), int(0, 24)]);
  const moon = pick([1, range(0, 2)]);
  const weather = random() < 0.4 ? undefined : { overcast: range(-0.5, 1.5), flash: pick([0, range(-1, 3)]) };
  const slots = dayCycleMix(sets, hour, moon, dayCurves, weather);
  mixes.push({
    sets: sets.map((s) => [s.kind, num(s.hour)]),
    curves: custom ? Object.fromEntries(Object.entries(dayCurves).map(([k, c]) => [k, c.map((key) => nums(key))])) : null,
    hour: num(hour),
    moon: num(moon),
    weather: weather ? nums([weather.overcast, weather.flash]) : null,
    slots: slots.map((s) => ({ set: s.set, tint: nums(s.tint) })),
  });
}

// --- sunDirectionAt
const suns = [];
for (let i = 0; i < 2000; i++) {
  const noon = pick([
    new Vector3(range(-1, 1), range(-1, 0), range(-1, 1)),
    new Vector3(0, -1, 0),
    new Vector3(range(-1e-7, 1e-7), -1, range(-1e-7, 1e-7)),
    new Vector3(range(-5, 5), range(-5, 5), range(-5, 5)),
    new Vector3(0, 0, 0),
  ]);
  const hour = pick([range(0, 24), range(-50, 50), int(0, 24), 6, 18, 12]);
  const d = sunDirectionAt(noon, hour);
  suns.push(nums([noon.x, noon.y, noon.z, hour, d.x, d.y, d.z]));
}

// --- parseLightmapSets over synthetic sidecars
function sidecar() {
  const pageSize = int(1, 4);
  const pageCount = int(0, 3);
  const setCount = int(0, 4);
  const deluxe = random() < 0.4;
  const pageBytes = pageSize * pageSize * 3;
  const body = [];
  let offset = 0;
  const blob = (length) => {
    const at = offset;
    for (let b = 0; b < length; b++) body.push(int(0, 255));
    offset += length;
    return [at, length];
  };
  const sets = [];
  for (let s = 0; s < setCount; s++) {
    const set = {
      name: `set${s}`,
      kind: pick(KINDS),
      hour: pick([int(5, 19), range(4, 20)]),
      toSun: [range(-1, 1), range(-1, 1), range(-1, 1)],
      lightmaps: blob(pick([pageCount * pageBytes, pageCount * pageBytes, int(0, pageCount * pageBytes + 5)])),
      grid: blob(int(0, 3) * 8),
    };
    if (deluxe && (random() < 0.9 || s > 0)) set.directions = blob(pageCount * pageBytes);
    if (random() < 0.05) set.lightmaps = [offset + 100, 10];
    sets.push(set);
  }
  const header = {
    version: random() < 0.05 ? 2 : 1,
    pageSize,
    pageCount,
    moon: pick([1, range(0, 2)]),
    grid: { origin: [range(-500, 0), range(-500, 0), range(-100, 0)], size: [64, 64, 128], count: [int(1, 5), int(1, 5), int(1, 5)] },
    sets,
  };
  const json = new TextEncoder().encode(JSON.stringify(header));
  const start = Math.ceil((8 + json.length) / 4) * 4;
  const bytes = new Uint8Array(start + body.length);
  bytes.set(new TextEncoder().encode(random() < 0.03 ? "DCYX" : "DCYC"), 0);
  new DataView(bytes.buffer).setUint32(4, json.length, true);
  bytes.set(json, 8);
  bytes.set(body, start);
  return bytes;
}
const sidecars = [];
for (let i = 0; i < 200; i++) {
  const bytes = sidecar();
  const sets = parseLightmapSets(bytes.buffer);
  sidecars.push({
    bytes: hex(bytes),
    sets: sets && {
      pageSize: sets.pageSize,
      pageCount: sets.pageCount,
      moon: num(sets.moon),
      grid: [...sets.grid.origin, ...sets.grid.size, ...sets.grid.count].map(num),
      sets: sets.sets.map((s) => ({ name: s.name, kind: s.kind, hour: num(s.hour), toSun: nums(s.toSun) })),
      pages: sets.pages.map((pages) => pages.map(hex)),
      directions: sets.directions ? sets.directions.map((pages) => pages.map(hex)) : null,
      grids: sets.grids.map(hex),
    },
  });
}

// --- LightmapMixer: setMix and sampleGrid over synthetic set grids
const mixers = [];
for (let i = 0; i < 60; i++) {
  const setCount = int(1, 6);
  const size = [int(1, 5), int(1, 5), int(1, 4)];
  const count = size[0] * size[1] * size[2];
  const grids = [];
  for (let s = 0; s < setCount; s++) {
    const g = new Uint8Array(count * 8);
    for (let b = 0; b < g.length; b++) g[b] = random() < 0.2 ? 0 : int(0, 255);
    grids.push(g);
  }
  const sets = {
    pageSize: 1,
    pageCount: 0,
    moon: 1,
    grid: { origin: [0, 0, 0], size: [64, 64, 128], count: size },
    sets: Array.from({ length: setCount }, (_, s) => ({ name: `s${s}`, kind: pick(KINDS), hour: 12, toSun: [0, 0, 1] })),
    pages: Array.from({ length: setCount }, () => []),
    grids,
  };
  const origin = [range(-300, 300), range(-300, 300), range(-100, 100)];
  const step = [pick([64, range(16, 128)]), pick([64, range(16, 128)]), pick([128, range(16, 256)])];
  const bsp = {
    lightVols: Array.from({ length: random() < 0.1 ? count + 1 : count }, () => ({ ambient: [0, 0, 0], directional: [0, 0, 0], direction: [0, 0] })),
    lightGridOrigin: origin,
    lightGridSize: size,
    lightGridStep: step,
  };
  const mixer = new LightmapMixer(scene, sets);
  const used = mixer.useGrids(bsp);
  const frames = [];
  for (let f = 0; f < 12; f++) {
    const slots = [];
    for (let k = int(0, 6); k > 0; k--)
      slots.push({ set: int(-1, setCount + 1), tint: [pick([0, range(0, 2), 1e-5]), pick([0, range(0, 2)]), pick([0, range(0, 2)])] });
    if (random() < 0.2 && frames.length) {
      // the same mix again
      slots.length = 0;
      slots.push(...frames[frames.length - 1].slotsRaw);
    }
    mixer.setMix(slots);
    const samples = [];
    // SHAG's sampleGrid reads the slots unclamped: a set past the sets throws
    const inRange = slots.slice(0, 4).every((s) => s.set >= 0 && s.set < setCount);
    for (let p = 0; p < (inRange ? 6 : 0); p++) {
      const at = {
        x: origin[0] + range(-80, step[0] * size[0] + 80),
        y: origin[2] + range(-80, step[2] * size[2] + 80),
        z: origin[1] + range(-80, step[1] * size[1] + 80),
      };
      const out = { ambient: [0, 0, 0], directional: [0, 0, 0], direction: [7, 9] };
      const got = mixer.sampleGrid(at, out);
      samples.push({ at: nums([at.x, at.y, at.z]), got: got && { ambient: nums(got.ambient), directional: nums(got.directional), direction: got.direction } });
    }
    frames.push({
      slotsRaw: slots,
      slots: slots.map((s) => ({ set: s.set, tint: nums(s.tint) })),
      sets: f32hex(mixer.state.sets),
      tints: f32hex(mixer.state.tints),
      revision: mixer.revision,
      samples,
    });
  }
  mixers.push({
    setCount,
    size,
    origin: nums(origin),
    step: nums(step),
    lightVols: bsp.lightVols.length,
    grids: grids.map(hex),
    used,
    frames: frames.map(({ slotsRaw, ...rest }) => rest),
  });
}

// --- TileNeighbours: names and the grid round a tile
const names = [];
const NAME_PARTS = ["city", "a_b", "x", "", "district_7", "Ünï", "a\nb"];
for (let i = 0; i < 600; i++) {
  const name = pick([
    `${pick(NAME_PARTS)}_${int(0, 30)}_${int(0, 30)}`,
    `${pick(NAME_PARTS)}_${pick(["007", "12", "", "x", "1e3", "٣"])}_${pick(["0", "3", "", "-1", "99999999999999999999"])}`,
    pick(["city", "city_3", "_1_2", "city_1_2_", "a_1_2_3", "q3dm17"]),
  ]);
  const parsed = parseTileName(name);
  const rings = pick([undefined, 0, 1, 2, range(-1, 3)]);
  const wanted = new TileNeighbours(scene, { tileSize: 4096, rings }).wanted(name);
  names.push({
    name,
    parsed: parsed && { stem: parsed.stem, row: num(parsed.row), col: num(parsed.col), name: tileName(parsed) },
    rings: rings === undefined ? null : num(rings),
    wanted: wanted.map((t) => [t.name, t.rows, t.cols]),
  });
}

writeFileSync(
  resolve(outArg, "day_night.json"),
  `${JSON.stringify({ shagCommit, acos, curves, mixes, suns, sidecars, mixers, names })}\n`,
);
