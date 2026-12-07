// Golden vectors for SHAG's generated sound (SHAG staging): RetroSfx and
// RetroAmbience run on a fake AudioContext that records every call (nodes
// made, types, buffers and curves by hash, connections, param values and
// automation, starts and stops) with a scripted Math.random and clock, and
// MusicDirector's choices over random catalogs. Run by generate.mjs:
//
//   node --experimental-transform-types --no-warnings --import ./ts-register.mjs retro_audio.mjs <shag> <out dir> <shag commit>
//
// The random numbers come from a xorshift32 seeded per case (the Rust test
// runs the same one). Numbers are f64 bit patterns in hex. The sound itself
// is checked against Chromium by web_audio.mjs.
import { writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

const [shagArg, outArg, shagCommit] = process.argv.slice(2);
const shag = resolve(shagArg);
const load = (path, query = "") => import(pathToFileURL(resolve(shag, path)).href + query);

function xorshift(start) {
  let seed = start;
  return () => {
    seed ^= seed << 13;
    seed ^= seed >>> 17;
    seed ^= seed << 5;
    return (seed >>> 0) / 0x1_0000_0000;
  };
}

function num(x) {
  const v = new DataView(new ArrayBuffer(8));
  v.setFloat64(0, x);
  return v.getBigUint64(0).toString(16).padStart(16, "0");
}

function fnv(f32) {
  const bytes = new Uint8Array(f32.buffer, f32.byteOffset, f32.byteLength);
  let h = 0xcbf29ce484222325n;
  for (const b of bytes) {
    h ^= BigInt(b);
    h = (h * 0x100000001b3n) & 0xffffffffffffffffn;
  }
  return h.toString(16).padStart(16, "0");
}

// --- The recording AudioContext ------------------------------------------------
let trace = [];
const RATE = 48000;

class FakeParam {
  constructor(node, name, value) {
    this.node = node;
    this.name = name;
    this.v = value;
  }
  get value() {
    return this.v;
  }
  set value(v) {
    this.v = v;
    trace.push(`value ${this.node.id}.${this.name} ${num(v)}`);
  }
  setValueAtTime(v, t) {
    trace.push(`set ${this.node.id}.${this.name} ${num(v)} ${num(t)}`);
    return this;
  }
  linearRampToValueAtTime(v, t) {
    trace.push(`linear ${this.node.id}.${this.name} ${num(v)} ${num(t)}`);
    return this;
  }
  exponentialRampToValueAtTime(v, t) {
    trace.push(`exp ${this.node.id}.${this.name} ${num(v)} ${num(t)}`);
    return this;
  }
  setTargetAtTime(v, t, c) {
    trace.push(`target ${this.node.id}.${this.name} ${num(v)} ${num(t)} ${num(c)}`);
    return this;
  }
}

class FakeNode {
  constructor(ctx, kind, params = {}) {
    this.id = ctx.serial++;
    if (kind !== "destination") trace.push(`new ${this.id} ${kind}`);
    for (const [name, value] of Object.entries(params)) this[name] = new FakeParam(this, name, value);
  }
  connect(dest) {
    if (dest instanceof FakeParam) trace.push(`connect ${this.id} ${dest.node.id}.${dest.name}`);
    else trace.push(`connect ${this.id} ${dest.id}`);
    return dest;
  }
  start(t = 0) {
    trace.push(`start ${this.id} ${num(t)}`);
  }
  stop(t = 0) {
    trace.push(`stop ${this.id} ${num(t)}`);
  }
}

class Typed extends FakeNode {
  set type(v) {
    trace.push(`type ${this.id} ${v}`);
  }
}

class Source extends FakeNode {
  set buffer(b) {
    trace.push(`buffer ${this.id} ${b.numberOfChannels} ${b.length} ${num(b.sampleRate)} ${fnv(b.data[0])}`);
  }
  set loop(v) {
    trace.push(`loop ${this.id} ${v}`);
  }
}

class Shaper extends FakeNode {
  set curve(c) {
    trace.push(`curve ${this.id} ${c.length} ${fnv(c)}`);
  }
}

class FakeContext {
  constructor() {
    this.serial = 0;
    this.sampleRate = RATE;
    this.currentTime = clock.time;
    this.state = "running";
    this.destination = new FakeNode(this, "destination");
    contexts.push(this);
  }
  resume() {
    trace.push("resume");
    return Promise.resolve();
  }
  close() {
    return Promise.resolve();
  }
  createOscillator() {
    return new Typed(this, "oscillator", { frequency: 440, detune: 0 });
  }
  createGain() {
    return new FakeNode(this, "gain", { gain: 1 });
  }
  createBiquadFilter() {
    return new Typed(this, "biquad", { frequency: 350, detune: 0, Q: 1, gain: 0 });
  }
  createBufferSource() {
    return new Source(this, "buffer_source", { playbackRate: 1, detune: 0 });
  }
  createStereoPanner() {
    return new FakeNode(this, "stereo_panner", { pan: 0 });
  }
  createWaveShaper() {
    return new Shaper(this, "wave_shaper");
  }
  createBuffer(channels, length, sampleRate) {
    const data = Array.from({ length: channels }, () => new Float32Array(length));
    return { numberOfChannels: channels, length, sampleRate, data, getChannelData: (i) => data[i] };
  }
}

const clock = { time: 0 };
let contexts = [];
const setClock = (frame) => {
  clock.time = frame / RATE;
  for (const c of contexts) c.currentTime = clock.time;
};
globalThis.AudioContext = FakeContext;
globalThis.window = { AudioContext: FakeContext };
globalThis.setInterval = () => 1;
globalThis.clearInterval = () => {};

const out = { comment: `generated by tools/golden/retro_audio.mjs from SHAG ${shagCommit}, node ${process.version}` };
const mathRandom = Math.random;

// --- RetroSfx ------------------------------------------------------------------
const levels = [1, 0.5, 0, 0.25, 2, -1, Number.NaN, Number.POSITIVE_INFINITY, 0.8];
out.sfx = [];
for (const [c, seed] of [0x5f1a, 0xb0057, 0xc11c4].entries()) {
  const sfx = await load("src/engine/audio/RetroSfx.ts", `?case=${c}`);
  const random = xorshift(seed);
  const script = xorshift(seed ^ 0xabcdef);
  trace = [];
  contexts = [];
  setClock(0);
  Math.random = random;
  const steps = [];
  let frame = 0;
  let level = 1;
  sfx.setRetroSfxLevel(() => level);
  for (let i = 0; i < 40; i++) {
    if (i > 0) frame += 128 * Math.floor(script() * 400);
    setClock(frame);
    if (script() < 0.3) level = levels[Math.floor(script() * levels.length)];
    const kinds = ["power_down", "burst", "click", "whistle", "crank_siren", "horn"];
    const call = kinds[Math.floor(script() * kinds.length)];
    let args = [];
    const defaults = script() < 0.4;
    if (call === "burst" && !defaults) args = [0.01 + script() * 0.3, script(), 200 + script() * 4000];
    if ((call === "whistle" || call === "crank_siren" || call === "horn") && !defaults) args = [script() * 0.2];
    const fn = {
      power_down: sfx.sfxPowerDown,
      burst: sfx.sfxBurst,
      click: sfx.sfxClick,
      whistle: sfx.sfxWhistle,
      crank_siren: sfx.sfxCrankSiren,
      horn: sfx.sfxHorn,
    }[call];
    fn(...args);
    steps.push({ frame, level: num(level), call, args: args.map(num) });
  }
  Math.random = mathRandom;
  out.sfx.push({ seed, steps, trace });
}

// --- RetroAmbience -------------------------------------------------------------
const { RetroAmbience } = await load("src/engine/audio/RetroAmbience.ts");
out.ambience = [];
for (const seed of [0xa3b1e, 0x17c3, 0xfeed5, 0x2b2b2]) {
  const random = xorshift(seed);
  const script = xorshift(seed ^ 0x13579b);
  trace = [];
  contexts = [];
  setClock(0);
  Math.random = random;
  const amb = new RetroAmbience();
  const steps = [];
  let frame = 0;
  const pick = (xs) => xs[Math.floor(script() * xs.length)];
  const kinds = ["generator", "fire", "water"];
  const run = (step) => {
    steps.push(step);
    switch (step.kind) {
      case "start":
        amb.start();
        break;
      case "hum":
        amb.humLevel = step.value;
        break;
      case "set": {
        const patch = {};
        for (const k of ["hour", "wind", "rain", "volume"]) if (k in step.patch) patch[k] = step.patch[k];
        amb.set(patch);
        break;
      }
      case "spot":
        amb.addSpot(step.spot, step.x, step.y, step.z);
        break;
      case "clear":
        amb.clearSpots();
        break;
      case "listener":
        amb.setListener(...step.args);
        break;
      case "tick":
        frame = step.frame;
        setClock(frame);
        amb.tick();
        break;
      case "bells":
        amb.bells(step.bell, step.strikes, step.level, step.pan, step.far);
        break;
      case "siren":
        amb.siren(step.siren, step.level, step.pan, step.far);
        break;
      case "dispose":
        amb.dispose();
        break;
    }
  };
  const enc = (step) => {
    const e = { ...step };
    for (const [k, v] of Object.entries(step)) if (typeof v === "number") e[k] = num(v);
    if (step.patch) e.patch = Object.fromEntries(Object.entries(step.patch).map(([k, v]) => [k, v === null ? null : num(v)]));
    if (step.args) e.args = step.args.map(num);
    return e;
  };
  // Ticks before start do nothing; then a long evening.
  run({ kind: "tick", frame: 0 });
  if (seed === 0x17c3) run({ kind: "hum", value: 0.03 });
  run({ kind: "start" });
  for (let i = 0; i < 25; i++) {
    const x = (script() - 0.5) * 2000;
    const z = (script() - 0.5) * 2000;
    run({ kind: "spot", spot: pick(kinds), x, y: script() * 50, z });
  }
  let hour = seed === 0xfeed5 ? null : script() * 24;
  for (let i = 0; i < 900; i++) {
    const r = script();
    if (r < 0.06) {
      const patch = {};
      if (script() < 0.5) {
        hour = script() < 0.15 ? null : script() * 24;
        patch.hour = hour;
      }
      if (script() < 0.5) patch.wind = script();
      if (script() < 0.5) patch.rain = script() < 0.4 ? 0 : script();
      if (script() < 0.3) patch.volume = pick([0, 0.0005, 0.3, 0.5, 1, 1.5, -0.2]);
      run({ kind: "set", patch });
    } else if (r < 0.1) {
      const a = script() * Math.PI * 2;
      run({
        kind: "listener",
        args: [(script() - 0.5) * 1500, script() * 300, (script() - 0.5) * 1500, Math.cos(a), Math.sin(a), 0.2 + script()],
      });
    } else if (r < 0.11) {
      run({ kind: "spot", spot: pick(kinds), x: (script() - 0.5) * 2000, y: 0, z: (script() - 0.5) * 2000 });
    } else if (r < 0.112) {
      run({ kind: "clear" });
    } else if (r < 0.12) {
      run({
        kind: "bells",
        bell: pick(["toll", "chimes"]),
        strikes: pick([0, 1, 3, 12, 2.5]),
        level: pick([0, -0.1, 0.05, 0.2, 1]),
        pan: (script() - 0.5) * 3,
        far: script() < 0.5,
      });
    } else if (r < 0.125) {
      run({
        kind: "siren",
        siren: pick(["curfew", "clear"]),
        level: pick([0, 0.04, 0.3]),
        pan: (script() - 0.5) * 3,
        far: script() < 0.5,
      });
    } else if (r < 0.1265 && seed === 0x2b2b2) {
      run({ kind: "dispose" });
      run({ kind: "tick", frame: frame + 128 });
      run({ kind: "start" });
    } else {
      // Mostly the 100 ms interval, sometimes a long wait
      const jump = script() < 0.03 ? 128 * Math.floor(script() * 20000) : 128 * (37 + Math.floor(script() * 3));
      run({ kind: "tick", frame: frame + jump });
    }
  }
  Math.random = mathRandom;
  out.ambience.push({ seed, steps: steps.map(enc), trace });
}

// --- MusicDirector -------------------------------------------------------------
const { MusicDirector, chooseRule, isNight, generatedTitle, allTracks, playlistTracks } = await load(
  "src/engine/audio/music/MusicDirector.ts",
);
const styles = ["swing", "ballad", "jazz", "tango", "waltz", "drift", "tension"];
const media = ["clean", "record", "tape", "radio"];
const words = ["view", "city", "zone", "mission", "place"];
out.music = [];
for (const seed of [0x30051c, 0x77, 0xd1ec7, 0x5eed]) {
  const r = xorshift(seed);
  const pick = (xs) => xs[Math.floor(r() * xs.length)];
  const some = (xs, n) => Array.from({ length: n }, () => pick(xs));
  const moodNames = ["calm", "tense", "sad", "warm", "dark", "lively"];
  const values = {
    view: ["city", "area", "side", "fight", "bar", "room", "menu"],
    city: ["north", "south", "port"],
    zone: ["ward", "dark", "contested"],
    mission: ["ch01_intro", "ch09_end", "ch09_mid", "side_a"],
    place: ["bar_1", "room_2", "dock"],
  };
  const catalog = {
    moods: Object.fromEntries(moodNames.map((m) => [m, `${m} music`])),
    tracks: Array.from({ length: 3 + Math.floor(r() * 6) }, (_, i) => {
      const t = { id: `t${i}`, title: `Track ${i}`, style: pick(styles), seed: Math.floor(r() * 1000), moods: some(moodNames, 1 + Math.floor(r() * 2)) };
      if (r() < 0.3) t.city = pick(values.city);
      return t;
    }),
    generators: Array.from({ length: Math.floor(r() * 3) }, () => {
      const s0 = Math.floor(r() * 50);
      const g = { style: pick(styles), seeds: [s0, s0 + Math.floor(r() * 8) - 1], moods: some(moodNames, 1 + Math.floor(r() * 2)) };
      if (r() < 0.3) g.city = pick(values.city);
      if (r() < 0.5) g.prefix = pick(["gen", "night", "äö"]);
      return g;
    }),
    playlists: {},
    rules: [],
  };
  if (r() < 0.7) catalog.titleWords = { a: ["Blue", "Late", "Rain", "Neon"], b: ["Street", "Hours", "Smoke"] };
  for (let i = 0; i < 4; i++) {
    const p = { title: `List ${i}`, moods: some(moodNames, 1 + Math.floor(r() * 3)), medium: pick(media) };
    if (r() < 0.4) p.styles = some(styles, 1 + Math.floor(r() * 3));
    if (r() < 0.5) p.local = r() < 0.7;
    if (r() < 0.5) p.gap = Math.floor(r() * 30);
    catalog.playlists[`p${i}`] = p;
  }
  for (let i = 0; i < 8; i++) {
    const rule = { playlist: r() < 0.9 ? `p${Math.floor(r() * 4)}` : "missing" };
    for (const w of words) {
      if (r() < 0.25) {
        const vs = w === "mission" ? [...values.mission, "ch09_*"] : values[w];
        rule[w] = r() < 0.5 ? pick(vs) : some(vs, 1 + Math.floor(r() * 2));
      }
    }
    if (r() < 0.3) rule.night = r() < 0.5;
    if (r() < 0.3) rule.note = "a note";
    catalog.rules.push(rule);
  }
  if (r() < 0.8) catalog.rules.push({ playlist: "p0" });
  const contexts = Array.from({ length: 40 }, () => {
    const ctx = {};
    for (const w of words) if (r() < 0.6) ctx[w] = pick(values[w]);
    if (r() < 0.7) ctx.hour = pick([0, 5.99, 6, 12, 19.99, 20, 23.5, r() * 24]);
    return ctx;
  });
  const directorSeed = pick([0, 1, 12345, 2 ** 32 + 7, -5, 1700000000123]);
  const director = new MusicDirector(catalog, directorSeed);
  const tracks = allTracks(catalog);
  const cases = contexts.map((ctx) => {
    const rule = chooseRule(catalog.rules, ctx);
    const chosen = director.playlistFor(ctx);
    const list = chosen ? playlistTracks(chosen.playlist, tracks, ctx).map((t) => t.id) : null;
    const picks = [];
    for (let k = 0; k < 3; k++) {
      const n = director.next(ctx);
      picks.push(n ? [n.track.id, n.playlistId] : null);
    }
    return {
      ctx: { ...ctx, hour: ctx.hour === undefined ? undefined : num(ctx.hour) },
      night: isNight(ctx.hour),
      rule: rule ? catalog.rules.indexOf(rule) : -1,
      playlist: chosen ? chosen.id : null,
      list,
      picks,
    };
  });
  // A long run in one context, past the 400-song memory.
  const ctx = contexts[0];
  const long = [];
  for (let k = 0; k < 500; k++) {
    const n = director.next(ctx);
    long.push(n ? n.track.id : null);
  }
  out.music.push({
    catalog,
    seed: num(directorSeed),
    tracks: tracks.map((t) => [t.id, t.title, t.style, num(t.seed), t.moods, t.city ?? null]),
    titles: ["", "a", "ä€😀", "swing_1", "gen_42"].map((id) => [id, generatedTitle(catalog.titleWords, id)]),
    cases,
    long,
  });
}

writeFileSync(resolve(outArg, "retro_audio.json"), `${JSON.stringify(out)}\n`);
