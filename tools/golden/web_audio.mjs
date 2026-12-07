// Reference renders for SHAGGER's Web Audio stand-in (crates/shagger/src/audio/synth):
// Chromium's OfflineAudioContext, driven headless through Playwright, renders
// 1. small node graphs (every oscillator type and pitch range, ramps, a
//    param driven by a node, gains with every automation, every biquad type,
//    looping buffers at another rate, stereo panning, the quantiser curve,
//    channel mixing), written as op lists the Rust test replays;
// 2. SHAG's own RetroSfx sounds and two RetroAmbience scenes (bundled from
//    the TypeScript with SHAG's esbuild, Math.random scripted, the ambience
//    ticked at suspend points).
// Browsers' DSP is not bit for bit with anything, so the Rust test compares
// with tolerances (crates/shagger/tests/web_audio_reference.rs).
//
//   node web_audio.mjs <shag> <out dir> <shag commit>
//
// Needs Playwright and its Chromium (NODE_PATH pointing at a global
// node_modules that has `playwright`, PLAYWRIGHT_BROWSERS_PATH at the
// browsers). generate.mjs skips it, keeping the checked-in file, when
// Playwright cannot be loaded.
import { createRequire } from "node:module";
import { writeFileSync } from "node:fs";
import { resolve } from "node:path";

const [shagArg, outArg, shagCommit] = process.argv.slice(2);
const shag = resolve(shagArg);
const require = createRequire(import.meta.url);
const { chromium } = require("playwright");
const esbuild = require(resolve(shag, "node_modules/esbuild"));

const bundle = esbuild.buildSync({
  stdin: {
    contents:
      'export * from "./src/engine/audio/RetroSfx.ts";\nexport { RetroAmbience } from "./src/engine/audio/RetroAmbience.ts";\n',
    resolveDir: shag,
    loader: "ts",
  },
  bundle: true,
  format: "iife",
  globalName: "Retro",
  write: false,
}).outputFiles[0].text;

// --- The node cases -------------------------------------------------------------
const nodes = [];
const add = (name, rate, frames, ops) => nodes.push({ name, rate, frames, ops });
const types = ["sine", "square", "sawtooth", "triangle"];
for (const type of types) {
  for (const f of [46, 440, 4300, 12000]) {
    add(`osc ${type} ${f}`, 48000, 1024, [
      ["osc", 1],
      ["type", 1, type],
      ["value", 1, "frequency", f],
      ["connect", 1, 0],
      ["start", 1, 10.3 / 48000],
      ["stop", 1, 900.5 / 48000],
    ]);
  }
}
add("osc sawtooth 22050 rate", 22050, 1024, [
  ["osc", 1], ["type", 1, "sawtooth"], ["value", 1, "frequency", 330], ["connect", 1, 0], ["start", 1, 0],
]);
add("osc square exp sweep", 48000, 4096, [
  ["osc", 1], ["type", 1, "square"],
  ["set", 1, "frequency", 140, 0], ["exp", 1, "frequency", 50, 0.06],
  ["connect", 1, 0], ["start", 1, 0],
]);
add("osc sawtooth exp sweep", 48000, 4096, [
  ["osc", 1], ["type", 1, "sawtooth"],
  ["set", 1, "frequency", 120, 0], ["exp", 1, "frequency", 28, 0.07],
  ["connect", 1, 0], ["start", 1, 0],
]);
add("osc triangle linear sweep", 48000, 4096, [
  ["osc", 1], ["type", 1, "triangle"],
  ["set", 1, "frequency", 520, 0.01], ["linear", 1, "frequency", 7600, 0.08],
  ["connect", 1, 0], ["start", 1, 0],
]);
add("osc detune", 48000, 2048, [
  ["osc", 1], ["type", 1, "sawtooth"], ["value", 1, "frequency", 300], ["value", 1, "detune", 700],
  ["connect", 1, 0], ["start", 1, 0],
]);
add("osc frequency from a node", 48000, 4096, [
  ["osc", 1], ["osc", 2], ["gain", 3], ["type", 1, "square"],
  ["value", 1, "frequency", 2400], ["value", 2, "frequency", 28], ["value", 3, "gain", 260],
  ["connect", 2, 3], ["connectParam", 3, 1, "frequency"], ["connect", 1, 0],
  ["start", 1, 0], ["start", 2, 0],
]);
for (const [name, lfoStart] of [["late", 0.3], ["early", 0]]) {
  add(`osc frequency from a node, started late, lfo ${name}`, 22050, 1024, [
    ["osc", 1], ["osc", 2], ["gain", 3], ["type", 1, "square"],
    ["value", 1, "frequency", 2400], ["value", 2, "frequency", 28], ["value", 3, "gain", 260],
    ["connect", 2, 3], ["connectParam", 3, 1, "frequency"], ["connect", 1, 0],
    ["start", 1, 0.3 - 6400 / 22050], ["start", 2, lfoStart - (lfoStart ? 6400 / 22050 : 0)],
  ]);
}
add("gain automation", 48000, 4096, [
  ["osc", 1], ["value", 1, "frequency", 440], ["gain", 2],
  ["set", 2, "gain", 0, 0.001], ["linear", 2, "gain", 0.8, 0.01], ["exp", 2, "gain", 0.01, 0.04],
  ["set", 2, "gain", 0.5, 0.05], ["target", 2, "gain", 0, 0.06, 0.005], ["target", 2, "gain", 0.9, 0.075, 0.002],
  ["connect", 1, 2], ["connect", 2, 0], ["start", 1, 0],
]);
add("gain from a node", 48000, 4096, [
  ["osc", 1], ["value", 1, "frequency", 46], ["type", 1, "square"], ["gain", 2], ["value", 2, "gain", 0.6],
  ["osc", 3], ["value", 3, "frequency", 7.5], ["gain", 4], ["value", 4, "gain", 0.4],
  ["connect", 3, 4], ["connectParam", 4, 2, "gain"], ["connect", 1, 2], ["connect", 2, 0],
  ["start", 1, 0], ["start", 3, 0],
]);
const biquads = ["lowpass", "highpass", "bandpass", "lowshelf", "highshelf", "peaking", "notch", "allpass"];
for (const type of biquads) {
  for (const f of [220, 1800, 4800]) {
    add(`biquad ${type} ${f}`, 48000, 2048, [
      ["noise", 1, 0x1234, 4096, 48000], ["source", 2], ["buffer", 2, 1],
      ["biquad", 3], ["type", 3, type], ["value", 3, "frequency", f], ["value", 3, "Q", 1.2], ["value", 3, "gain", 6],
      ["connect", 2, 3], ["connect", 3, 0], ["start", 2, 0],
    ]);
  }
}
add("biquad lowpass at 0 and nyquist", 48000, 1024, [
  ["noise", 1, 0x99, 4096, 48000], ["source", 2], ["buffer", 2, 1],
  ["biquad", 3], ["set", 3, "frequency", 0, 0], ["set", 3, "frequency", 24000, 512 / 48000],
  ["connect", 2, 3], ["connect", 3, 0], ["start", 2, 0],
]);
add("biquad bandpass wandering", 48000, 4096, [
  ["noise", 1, 0x77, 11025 * 2, 11025], ["source", 2], ["buffer", 2, 1], ["loop", 2, true],
  ["biquad", 3], ["type", 3, "bandpass"], ["value", 3, "frequency", 500], ["value", 3, "Q", 1.2],
  ["target", 3, "frequency", 900, 0.01, 0.4], ["target", 3, "frequency", 300, 0.05, 0.4],
  ["connect", 2, 3], ["connect", 3, 0], ["start", 2, 0],
]);
for (const rate of [1, 1.37, 0.61]) {
  add(`buffer loop at 11025 x${rate}`, 48000, 4096, [
    ["noise", 1, 0x51, 300, 11025], ["source", 2], ["buffer", 2, 1], ["loop", 2, true],
    ["value", 2, "playbackRate", rate], ["connect", 2, 0], ["start", 2, 3.7 / 48000],
  ]);
}
add("buffer one-shot ends", 48000, 1024, [
  ["noise", 1, 0x52, 700, 48000], ["source", 2], ["buffer", 2, 1], ["connect", 2, 0], ["start", 2, 0.002],
]);
add("panner", 48000, 4096, [
  ["noise", 1, 0x61, 4096, 48000], ["source", 2], ["buffer", 2, 1],
  ["panner", 3], ["value", 3, "pan", -0.3], ["target", 3, "pan", 0.9, 0.02, 0.01], ["set", 3, "pan", -1, 3365.5 / 48000],
  ["connect", 2, 3], ["connect", 3, 0], ["start", 2, 0],
]);
add("panner of stereo", 48000, 2048, [
  ["noise", 1, 0x62, 4096, 48000], ["source", 2], ["buffer", 2, 1],
  ["panner", 3], ["value", 3, "pan", 0.7], ["panner", 4], ["value", 4, "pan", -0.4], ["panner", 5], ["value", 5, "pan", 0.35],
  ["connect", 2, 3], ["connect", 3, 4], ["connect", 4, 0], ["connect", 3, 5], ["connect", 5, 0], ["start", 2, 0],
]);
add("quantiser", 48000, 4096, [
  ["osc", 1], ["set", 1, "frequency", 30, 0], ["exp", 1, "frequency", 900, 0.08],
  ["gain", 2], ["set", 2, "gain", 0.02, 0], ["linear", 2, "gain", 1.2, 0.08],
  ["shaper", 3], ["curve", 3],
  ["connect", 1, 2], ["connect", 2, 3], ["connect", 3, 0], ["start", 1, 0],
]);
add("mono and stereo mixed", 48000, 1024, [
  ["osc", 1], ["value", 1, "frequency", 300], ["panner", 2], ["value", 2, "pan", 0.5], ["gain", 3], ["value", 3, "gain", 0.5],
  ["osc", 4], ["value", 4, "frequency", 1234], ["type", 4, "triangle"],
  ["connect", 1, 2], ["connect", 2, 3], ["connect", 4, 3], ["connect", 3, 0], ["start", 1, 0], ["start", 4, 0],
]);

// --- The whole sounds -------------------------------------------------------------
const sfxRate = 22050;
const sfx = [
  { call: "sfxPowerDown", args: [], seconds: 1.1 },
  { call: "sfxBurst", args: [], seconds: 0.12 },
  { call: "sfxBurst", args: [0.3, 0.5, 400], seconds: 0.35 },
  { call: "sfxClick", args: [], seconds: 0.2 },
  { call: "sfxWhistle", args: [], seconds: 0.8 },
  { call: "sfxCrankSiren", args: [], seconds: 2.55 },
  { call: "sfxHorn", args: [], seconds: 0.6 },
].map((s, i) => ({ ...s, seed: 0x5f00 + i, rate: sfxRate, frames: Math.ceil((s.seconds * sfxRate) / 128) * 128 }));

const ambRate = 22050;
const tickFrames = 17 * 128;
function scene(name, seed, seconds, setup, extra) {
  const frames = Math.ceil((seconds * ambRate) / 128) * 128;
  const steps = [];
  for (let f = tickFrames; f < frames; f += tickFrames) steps.push({ frame: f, calls: [...(extra[f / tickFrames] ?? []), ["tick"]] });
  return { name, seed, rate: ambRate, frames, setup, steps };
}
const scenes = [
  scene(
    "night, wind, spots, bells and siren",
    0xa3b1e,
    5,
    [
      ["set", { hour: 22.5, wind: 0.6, rain: 0, volume: 0.8 }],
      ["spot", "generator", 120, 0, -40],
      ["spot", "fire", -60, 0, 30],
      ["spot", "fire", -90, 0, 80],
      ["spot", "water", 300, 0, 300],
      ["listener", 0, 40, 0, 1, 0, 1],
    ],
    {
      3: [["bells", "chimes", 2, 0.4, -0.5, false]],
      20: [["siren", "curfew", 0.2, 0.6, true]],
      30: [["listener", 50, 40, -20, 0.6, 0.8, 0.7]],
    },
  ),
  scene(
    "day in the rain",
    0x17c3,
    5,
    [
      ["set", { hour: 9, wind: 0.2, rain: 0.6, volume: 0.6 }],
      ["spot", "water", -100, 0, 0],
    ],
    {
      10: [["set", { rain: 0.15 }]],
      25: [["bells", "toll", 3, 0.3, 0.2, true], ["siren", "clear", 0.1, -0.2, false]],
    },
  ),
];

// --- Render in Chromium -------------------------------------------------------------
const browser = await chromium.launch();
const page = await browser.newPage();
page.on("pageerror", (e) => console.error("page:", e.message));
const result = await page.evaluate(
  async ({ nodes, sfx, scenes, bundle }) => {
    const xorshift = (start) => {
      let seed = start;
      return () => {
        seed ^= seed << 13;
        seed ^= seed >>> 17;
        seed ^= seed << 5;
        return (seed >>> 0) / 0x1_0000_0000;
      };
    };
    const b64 = (f32) => {
      const bytes = new Uint8Array(f32.buffer, f32.byteOffset, f32.byteLength);
      let s = "";
      for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
      return btoa(s);
    };
    const channels = (buffer) => {
      const l = buffer.getChannelData(0);
      const r = buffer.getChannelData(1);
      const same = l.every((v, i) => Object.is(v, r[i]));
      return same ? [b64(l)] : [b64(l), b64(r)];
    };
    const quantiser = () => {
      const curve = new Float32Array(1024);
      for (let i = 0; i < curve.length; i++) {
        const x = (i / (curve.length - 1)) * 2 - 1;
        curve[i] = Math.round(x * 64) / 64;
      }
      return curve;
    };
    const out = { nodes: [], sfx: [], scenes: [] };
    for (const c of nodes) {
      const ctx = new OfflineAudioContext(2, c.frames, c.rate);
      const n = { 0: ctx.destination };
      const bufs = {};
      for (const op of c.ops) {
        const [k, a, b, v, t, tau] = op;
        switch (k) {
          case "osc": n[a] = ctx.createOscillator(); break;
          case "gain": n[a] = ctx.createGain(); break;
          case "biquad": n[a] = ctx.createBiquadFilter(); break;
          case "source": n[a] = ctx.createBufferSource(); break;
          case "panner": n[a] = ctx.createStereoPanner(); break;
          case "shaper": n[a] = ctx.createWaveShaper(); break;
          case "type": n[a].type = b; break;
          case "value": n[a][b].value = v; break;
          case "set": n[a][b].setValueAtTime(v, t); break;
          case "linear": n[a][b].linearRampToValueAtTime(v, t); break;
          case "exp": n[a][b].exponentialRampToValueAtTime(v, t); break;
          case "target": n[a][b].setTargetAtTime(v, t, tau); break;
          case "connect": n[a].connect(n[b]); break;
          case "connectParam": n[a].connect(n[b][v]); break;
          case "start": n[a].start(b); break;
          case "stop": n[a].stop(b); break;
          case "noise": {
            const [, id, seed, length, rate] = op;
            const r = xorshift(seed);
            const buf = ctx.createBuffer(1, length, rate);
            const d = buf.getChannelData(0);
            for (let i = 0; i < length; i++) d[i] = r() * 2 - 1;
            bufs[id] = buf;
            break;
          }
          case "buffer": n[a].buffer = bufs[b]; break;
          case "loop": n[a].loop = b; break;
          case "curve": n[a].curve = quantiser(); break;
          default: throw new Error(`op ${k}`);
        }
      }
      out.nodes.push(channels(await ctx.startRendering()));
    }
    const mathRandom = Math.random;
    window.setInterval = () => 0;
    window.clearInterval = () => {};
    for (const s of sfx) {
      const Retro = new Function(`${bundle}; return Retro;`)();
      const ctx = new OfflineAudioContext(2, s.frames, s.rate);
      window.AudioContext = function () {
        return ctx;
      };
      Math.random = xorshift(s.seed);
      Retro[s.call](...s.args);
      Math.random = mathRandom;
      out.sfx.push(channels(await ctx.startRendering()));
    }
    for (const s of scenes) {
      const Retro = new Function(`${bundle}; return Retro;`)();
      const ctx = new OfflineAudioContext(2, s.frames, s.rate);
      window.AudioContext = function () {
        return ctx;
      };
      Math.random = xorshift(s.seed);
      const amb = new Retro.RetroAmbience();
      const apply = (call) => {
        const [k, ...a] = call;
        if (k === "set") amb.set(a[0]);
        else if (k === "spot") amb.addSpot(...a);
        else if (k === "listener") amb.setListener(...a);
        else if (k === "bells") amb.bells(...a);
        else if (k === "siren") amb.siren(...a);
        else if (k === "tick") amb.tick();
      };
      for (const call of s.setup) apply(call);
      amb.start();
      for (const step of s.steps) {
        ctx.suspend(step.frame / s.rate).then(() => {
          for (const call of step.calls) apply(call);
          ctx.resume();
        });
      }
      const rendered = await ctx.startRendering();
      Math.random = mathRandom;
      out.scenes.push(channels(rendered));
    }
    out.ua = navigator.userAgent;
    return out;
  },
  { nodes, sfx, scenes, bundle },
);
await browser.close();

const doc = {
  comment: `generated by tools/golden/web_audio.mjs from SHAG ${shagCommit}, ${result.ua}; samples are base64 of little-endian f32, one channel when both are the same`,
  nodes: nodes.map((c, i) => ({ ...c, channels: result.nodes[i] })),
  sfx: sfx.map((s, i) => ({ ...s, channels: result.sfx[i] })),
  scenes: scenes.map((s, i) => ({ ...s, channels: result.scenes[i] })),
};
writeFileSync(resolve(outArg, "web_audio.json"), `${JSON.stringify(doc)}\n`);
