// Golden vectors for SHAG's HD-2D full-screen passes (SHAG staging): the
// GradeMixer and lutStrip (GradeProfiles), the uniforms DioramaPostProcess
// (with PixelConeLight), KuwaharaPostProcess and InkPostProcess set on a
// Babylon NullEngine, and Math.tan (the passes' field of view). Run by
// generate.mjs:
//
//   node --experimental-transform-types --no-warnings --import ./ts-register.mjs diorama.mjs <shag> <out dir> <shag commit>
//
// Needs SHAG's node_modules (@babylonjs/core). Each pass's onApply observers
// are called with a recording stand-in for Babylon's Effect. Numbers are f64
// bit patterns in hex; matrices and textures are left out (the engine builds its
// matrices from its own camera).
import { writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

const [shagArg, outArg, shagCommit] = process.argv.slice(2);
const shag = resolve(shagArg);
const load = (path) => import(pathToFileURL(resolve(shag, path)).href);
const { NullEngine } = await load("node_modules/@babylonjs/core/Engines/nullEngine.js");
const { Scene } = await load("node_modules/@babylonjs/core/scene.js");
const { FreeCamera } = await load("node_modules/@babylonjs/core/Cameras/freeCamera.js");
const { Vector3 } = await load("node_modules/@babylonjs/core/Maths/math.vector.js");
const { Color3 } = await load("node_modules/@babylonjs/core/Maths/math.color.js");
const { GradeMixer, blend, lutStrip, BUILT_IN_GRADES } = await load("src/engine/effects/GradeProfiles.ts");
const { DioramaPostProcess, DEFAULT_PASS_SETTINGS } = await load("src/engine/effects/DioramaPostProcess.ts");
const { KuwaharaPostProcess } = await load("src/engine/effects/KuwaharaPostProcess.ts");
const { InkPostProcess } = await load("src/engine/effects/InkPostProcess.ts");
console.log = () => {};
console.warn = () => {};

let seed = 0x6a09e667;
function random() {
  seed ^= seed << 13;
  seed ^= seed >>> 17;
  seed ^= seed << 5;
  return (seed >>> 0) / 0x1_0000_0000;
}
const range = (a, b) => a + random() * (b - a);
const pick = (xs) => xs[Math.floor(random() * xs.length)];

function num(x) {
  if (Number.isNaN(x)) return "nan";
  const v = new DataView(new ArrayBuffer(8));
  v.setFloat64(0, x);
  return v.getBigUint64(0).toString(16).padStart(16, "0");
}
const nums = (xs) => Array.from(xs, num);

// --- Math.tan
const tan = [];
for (let i = 0; i < 4000; i++) {
  const x =
    i < 1000 ? range(-0.8, 0.8) : i < 2000 ? range(0, 3.2) : i < 3000 ? range(-1e4, 1e4) : range(-1, 1) * 10 ** range(-12, 12);
  tan.push([num(x), num(Math.tan(x))]);
}
for (const x of [0, -0, 1e-300, Math.PI / 4, Math.PI / 2, 0.6744, 0.67434, 1e22, Infinity, NaN]) tan.push([num(x), num(Math.tan(x))]);

// --- Grade profiles
const rgb = (lo, hi) => [range(lo, hi), range(lo, hi), range(lo, hi)];
function randomProfile() {
  const p = {};
  if (random() < 0.4) p.matrix = Array.from({ length: 9 }, () => range(-0.3, 1.3));
  if (random() < 0.5) p.lift = rgb(-0.05, 0.05);
  if (random() < 0.4) p.gamma = rgb(0.6, 1.4);
  if (random() < 0.5) p.gain = rgb(0.5, 1.4);
  if (random() < 0.3) p.tint = rgb(0.7, 1.2);
  if (random() < 0.5) p.saturation = range(0, 2);
  if (random() < 0.5) p.contrast = range(0.5, 1.6);
  if (random() < 0.4) p.exposure = range(-2, 2);
  if (random() < 0.5) p.vignette = range(0, 1);
  if (random() < 0.3) p.vignetteColor = rgb(0, 1);
  if (random() < 0.4) p.lut = pick(["a.png", "b.png", "c.png", "d.png"]);
  if (random() < 0.3) p.lutAmount = range(0, 1.5);
  return p;
}
const plain = (p) => ({
  matrix: p.matrix && nums(p.matrix),
  lift: p.lift && nums(p.lift),
  gamma: p.gamma && nums(p.gamma),
  gain: p.gain && nums(p.gain),
  tint: p.tint && nums(p.tint),
  saturation: p.saturation === undefined ? undefined : num(p.saturation),
  contrast: p.contrast === undefined ? undefined : num(p.contrast),
  exposure: p.exposure === undefined ? undefined : num(p.exposure),
  vignette: p.vignette === undefined ? undefined : num(p.vignette),
  vignetteColor: p.vignetteColor && nums(p.vignetteColor),
  lut: p.lut,
  lutAmount: p.lutAmount === undefined ? undefined : num(p.lutAmount),
});
const state = (g) => ({
  matrix: nums(g.matrix),
  lift: nums(g.lift),
  gamma: nums(g.gamma),
  gain: nums(g.gain),
  tint: nums(g.tint),
  saturation: num(g.saturation),
  contrast: num(g.contrast),
  exposure: num(g.exposure),
  vignette: num(g.vignette),
  vignetteColor: nums(g.vignetteColor),
  luts: g.luts.map((l) => ({ lut: l.lut, amount: num(l.amount) })),
});

const blends = [];
const builtIn = Object.entries(BUILT_IN_GRADES);
for (let i = 0; i < 300; i++) {
  const sources = [];
  const n = Math.floor(random() * 5);
  for (let j = 0; j < n; j++) {
    const [name, profile] = random() < 0.4 ? pick(builtIn) : [null, randomProfile()];
    sources.push({ name, profile, weight: random() < 0.1 ? 1 : range(0, 1) });
  }
  blends.push({
    sources: sources.map((s) => ({ builtIn: s.name, profile: s.name ? undefined : plain(s.profile), weight: num(s.weight) })),
    out: state(blend(sources.map((s) => ({ profile: s.profile, weight: s.weight })))),
  });
}

// A mixer driven by a script of commands, its state after each update.
const mixers = [];
for (let run = 0; run < 12; run++) {
  const mixer = new GradeMixer();
  const steps = [];
  const names = ["neutral", "golden", "burning", "night", "cold", "memory", "custom1", "custom2", "missing"];
  for (let i = 0; i < 80; i++) {
    const r = random();
    let step;
    if (r < 0.1) {
      const name = pick(["custom1", "custom2", "golden"]);
      const profile = randomProfile();
      mixer.define(name, profile);
      step = { op: "define", name, profile: plain(profile) };
    } else if (r < 0.3) {
      const name = pick(names);
      const fade = random() < 0.2 ? undefined : pick([0, range(0, 3)]);
      const weight = random() < 0.4 ? undefined : range(0, 1.4);
      mixer.push(name, { fade, weight });
      step = { op: "push", name, fade: fade === undefined ? undefined : num(fade), weight: weight === undefined ? undefined : num(weight) };
    } else if (r < 0.42) {
      const name = random() < 0.4 ? undefined : pick(names);
      const fade = random() < 0.3 ? undefined : pick([0, range(0, 2)]);
      mixer.pop(name, { fade });
      step = { op: "pop", name, fade: fade === undefined ? undefined : num(fade) };
    } else if (r < 0.44) {
      mixer.clear();
      step = { op: "clear" };
    } else if (r < 0.5) {
      const zones = Array.from({ length: Math.floor(random() * 4) }, () => ({
        profile: pick(names),
        x: range(-500, 500),
        y: range(-100, 100),
        z: range(-500, 500),
        radius: range(0, 300),
        falloff: range(0, 400),
        strength: random() < 0.5 ? undefined : range(0, 1.5),
      }));
      mixer.setZones(zones);
      step = {
        op: "zones",
        zones: zones.map((z) => ({ ...z, x: num(z.x), y: num(z.y), z: num(z.z), radius: num(z.radius), falloff: num(z.falloff), strength: z.strength === undefined ? undefined : num(z.strength) })),
      };
    } else {
      const dt = pick([0, NaN, -0.1, range(0, 0.1), range(0, 0.1), range(0, 1)]);
      const base = pick(["neutral", "golden", "night", "custom1", "missing"]);
      const point = random() < 0.3 ? null : { x: range(-700, 700), y: range(-150, 150), z: range(-700, 700) };
      const out = mixer.update(dt, base, point);
      step = {
        op: "update",
        dt: num(dt),
        base,
        point: point && nums([point.x, point.y, point.z]),
        out: state(out),
        weights: Object.entries(mixer.weights).map(([k, v]) => [k, num(v)]),
      };
    }
    steps.push(step);
  }
  mixers.push({ steps, names: mixer.names });
}

const strip = Buffer.from(
  lutStrip(([r, g, b]) => [r * 1.2 - 0.05, g * g, Math.sqrt(b) * 0.9 + r * 0.1]),
).toString("hex");

// --- The passes' uniforms, through their onApply with a recording effect
const engine = new NullEngine({ renderWidth: 1280, renderHeight: 720, textureSize: 512, deterministicLockstep: false, lockstepMaxSteps: 1 });
const scene = new Scene(engine);
const camera = new FreeCamera("camera", new Vector3(0, 100, -300), scene);
scene.activeCamera = camera;

function recorder() {
  const out = {};
  const put = (name, values) => (out[name] = nums(values));
  return {
    out,
    effect: {
      setFloat: (n, a) => put(n, [a]),
      setFloat2: (n, a, b) => put(n, [a, b]),
      setFloat3: (n, a, b, c) => put(n, [a, b, c]),
      setFloat4: (n, a, b, c, d) => put(n, [a, b, c, d]),
      setColor3: (n, c) => put(n, [c.r, c.g, c.b]),
      setMatrix: () => {},
      setTexture: () => {},
    },
  };
}
// A pass's size, as Babylon sets it when the pass first runs (NullEngine leaves -1)
const SIZES = [[1280, 720], [1920, 1080], [427, 240], [853, 480], [640, 360]];
function size(pass) {
  const [w, h] = pick(SIZES);
  pass.width = w;
  pass.height = h;
  return [w, h];
}
const texture = (ready) => ({ isReady: () => ready, getSize: () => ({ width: 640, height: 360 }) });
const color = (lo, hi) => new Color3(range(lo, hi), range(lo, hi), range(lo, hi));
const vec = (lo, hi) => new Vector3(range(lo, hi), range(lo, hi), range(lo, hi));
const plainColor = (c) => nums([c.r, c.g, c.b]);
const plainVec = (v) => nums([v.x, v.y, v.z]);
const plainAny = (v) =>
  v === undefined ? undefined : typeof v === "number" ? num(v) : v instanceof Color3 ? plainColor(v) : plainVec(v);

function randomGradeState() {
  const mixer = new GradeMixer();
  mixer.define("x", randomProfile());
  mixer.push("x", { fade: 0 });
  if (random() < 0.5) mixer.push(pick(["burning", "night", "memory"]), { fade: 0, weight: range(0, 1) });
  return mixer.update(0, pick(["neutral", "golden"]), null);
}

const diorama = [];
let focus = 300;
const dp = new DioramaPostProcess(scene, camera, () => focus);
dp.enable();
for (let i = 0; i < 160; i++) {
  const s = i === 0 ? {} : {
    blur: pick([0, range(0, 12)]),
    taps: pick([4, 16, 32, range(0, 40)]),
    focusBand: range(0, 0.2),
    falloff: range(0, 1),
    mistDensity: range(-0.2, 2),
    mistStart: range(0, 2),
    mistMax: range(-0.2, 1.3),
    mistColor: color(0, 1),
    skyMist: range(-0.5, 1.5),
    saturation: range(0, 2),
    splitTone: range(0, 1),
    contrast: range(0, 2),
    nearBlur: range(-1, 3),
    shadowTint: color(0.8, 1.2),
    highlightTint: color(0.8, 1.2),
    hazeAmount: range(-0.2, 1),
    hazeBase: range(-100, 100),
    hazeHeight: range(0, 200),
    hazeDistance: range(-0.5, 3),
    hazeColor: color(0, 1),
    sunDirection: random() < 0.1 ? new Vector3(0, 0, 0) : random() < 0.1 ? new Vector3(0, -1, 0) : vec(-1, 1),
    sunGlow: range(-0.5, 3),
    lens: pick([1, 0, range(0, 3)]),
    grain: range(-0.1, 0.3),
    sharpen: range(-0.2, 1),
    grade: random() < 0.3 ? undefined : randomGradeState(),
    lutTextures: random() < 0.5 ? undefined : [random() < 0.5 ? null : texture(random() < 0.7), random() < 0.5 ? null : texture(random() < 0.7)],
    vignette: range(-0.2, 1),
    vignetteInner: range(0, 1),
    vignetteOuter: range(1, 2),
    vignetteRoundness: range(0, 1),
    vignetteColor: color(0, 1),
    edgeBlur: range(-0.2, 1),
    spot: range(-0.5, 1.5),
    spotCentre: vec(-500, 500),
    spotHalfX: range(0, 400),
    spotHalfZ: range(0, 400),
    spotSoft: range(0, 200),
    spotTop: range(-100, 1000),
    spotTopSoft: range(0, 200),
    spotDim: range(0, 1),
    spotSaturation: range(0, 1),
    spotBlur: range(-0.5, 1),
    spotGain: range(-0.5, 2),
    spotTint: color(0.5, 1.2),
    shade: range(-0.5, 1.5),
    shadeMap: random() < 0.3 ? null : texture(random() < 0.8),
    shadeOriginX: range(-500, 500),
    shadeOriginZ: range(-500, 500),
    shadeSizeX: range(0, 1000),
    shadeSizeZ: range(0, 1000),
    shadeTop: range(-100, 1000),
    shadeDark: range(0, 1),
    shadeDarkTint: color(0, 1),
    shadeFog: range(0, 0.2),
    shadeFogSaturation: range(0, 1),
    cone: {
      strength: range(-0.5, 1.5),
      position: vec(-500, 500),
      direction: random() < 0.1 ? new Vector3(0, 0, 0) : random() < 0.1 ? new Vector3(0, 0, 1) : vec(-1, 1),
      range: range(0, 800),
      inner: range(-0.2, 0.8),
      outer: range(-0.2, 0.9),
      bands: range(-1, 8),
      pixel: range(-1, 6),
      coreColor: color(0, 1.5),
      edgeColor: color(0, 1.5),
      gain: range(-1, 30),
      lift: range(-0.1, 0.3),
      bright: range(-0.1, 1),
      shadow: range(-0.2, 1.2),
      thickness: range(0, 100),
      spill: range(-10, 150),
      spillStrength: range(-0.1, 0.5),
      flare: range(-1, 10),
      clearance: range(-10, 80),
      debug: random() < 0.7 ? undefined : Math.floor(random() * 4),
    },
  };
  focus = pick([0, range(0, 2000), range(50, 600)]);
  camera.fov = pick([0, 0.8, range(0.2, 2)]);
  camera.maxZ = pick([0, 10000, range(100, 1e5)]);
  const extra = random() < 0.3;
  dp.extraDepth = extra ? () => texture(true) : random() < 0.5 ? () => null : null;
  // Each case sets every setting from the defaults
  dp.set({ ...DEFAULT_PASS_SETTINGS, lutTextures: undefined, grade: undefined, shadeMap: null, ...s });
  const [w, h] = size(dp.postProcess);
  const r = recorder();
  dp.postProcess.onApplyObservable.notifyObservers(r.effect);
  const cs = dp.current.cone;
  diorama.push({
    settings: Object.fromEntries(
      Object.entries(dp.current)
        .filter(([k]) => !["grade", "lutTextures", "shadeMap", "cone"].includes(k))
        .map(([k, v]) => [k, plainAny(v)]),
    ),
    grade: dp.current.grade ? state(dp.current.grade) : null,
    lutsReady: [0, 1].map((j) => !!dp.current.lutTextures?.[j]?.isReady()),
    shadeReady: !!dp.current.shadeMap?.isReady(),
    cone: Object.fromEntries(
      Object.entries(cs).map(([k, v]) => [k, plainAny(v)]),
    ),
    focus: num(focus),
    fov: num(camera.fov),
    far: num(camera.maxZ),
    extraDepth: extra,
    width: num(w),
    height: num(h),
    uniforms: r.out,
  });
}
dp.disable();

const kuwahara = [];
const kp = new KuwaharaPostProcess(scene, camera);
for (let i = 0; i < 200; i++) {
  kp.radius = pick([0, 1, 2, 3, range(-1, 5)]);
  kp.levels = pick([0, 1, 2, range(-1, 9)]);
  kp.cell = pick([1, 2, range(-1, 6)]);
  const changed = kp.update();
  const on = !!kp.pass;
  const [w, h] = on ? size(kp.pass) : [0, 0];
  const r = recorder();
  if (on) kp.pass.onApplyObservable.notifyObservers(r.effect);
  kuwahara.push({ radius: num(kp.radius), levels: num(kp.levels), cell: num(kp.cell), changed, on, width: num(w), height: num(h), uniforms: on ? r.out : null });
}
kp.dispose();

const ink = [];
let depthBound = true;
let extraBound = false;
let precision = 1e-6;
const ip = new InkPostProcess(scene, camera, () => (depthBound ? texture(true) : null), () => (extraBound ? texture(true) : null), () => precision);
ip.enabled = true;
ip.update();
for (let i = 0; i < 160; i++) {
  const s = ip.settings;
  s.step = range(-1, 20);
  s.crease = range(-0.2, 2);
  s.style = pick([0, 1, 2, range(-1, 4)]);
  s.markedStyle = pick([-1, 0, 1, 2, range(-2, 4)]);
  s.markedWidth = pick([0, range(-1, 6)]);
  s.width = range(0, 6);
  s.opacity = range(-0.5, 1.5);
  s.wobble = range(-1, 5);
  s.grain = range(-0.5, 1.5);
  s.color = color(0, 1);
  depthBound = random() < 0.8;
  extraBound = random() < 0.3;
  precision = pick([1e-6, 1 / 1024, 1 / 255, range(-0.01, 0.01)]);
  camera.fov = pick([0, 0.8, range(0.2, 2)]);
  camera.maxZ = pick([0, 10000, range(100, 1e5)]);
  ip.marked = random() < 0.3 ? () => true : null;
  const [w, h] = size(ip.mask);
  ip.lines.width = w;
  ip.lines.height = h;
  const mask = recorder();
  ip.mask.onApplyObservable.notifyObservers(mask.effect);
  const lines = recorder();
  ip.lines.onApplyObservable.notifyObservers(lines.effect);
  ink.push({
    settings: {
      step: num(s.step),
      crease: num(s.crease),
      style: num(s.style),
      markedStyle: num(s.markedStyle),
      markedWidth: num(s.markedWidth),
      width: num(s.width),
      opacity: num(s.opacity),
      wobble: num(s.wobble),
      grain: num(s.grain),
      color: plainColor(s.color),
    },
    depth: depthBound,
    extra: extraBound,
    mark: !!ip.marked,
    precision: num(precision),
    fov: num(camera.fov),
    far: num(camera.maxZ),
    // The depth stand-in is 640x360; the pass takes the render size where it has none
    depthWidth: num(depthBound ? 640 : engine.getRenderWidth()),
    depthHeight: num(depthBound ? 360 : engine.getRenderHeight()),
    width: num(w),
    height: num(h),
    mask: mask.out,
    lines: lines.out,
  });
}
ip.dispose();

writeFileSync(
  resolve(outArg, "diorama.json"),
  `${JSON.stringify({ shag: shagCommit, tan, blends, mixers, strip, diorama, kuwahara, ink })}\n`,
);
