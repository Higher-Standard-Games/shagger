// Golden vectors for SHAG's HD-2D sprites (SHAG staging): fitSpriteLight,
// LitSprite (light, facing, edges, planar shadow, glow), LitSpriteBatch's
// instance buffers and ScatterSprites' mesh and re-lighting, on a Babylon
// NullEngine. Run by generate.mjs:
//
//   node --experimental-transform-types --no-warnings --import ./ts-register.mjs sprites.mjs <shag> <out dir> <shag commit>
//
// Needs SHAG's node_modules (@babylonjs/core). The light grid, occlusion
// and Math.random answers are scripted and recorded with the probe each was
// asked at, so the Rust test can give the same answers. Numbers are f64 bit
// patterns in hex; f32 buffers are hex of their little-endian bytes.
import { writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

const [shagArg, outArg, shagCommit] = process.argv.slice(2);
const shag = resolve(shagArg);
const load = (path) => import(pathToFileURL(resolve(shag, path)).href);
const { NullEngine } = await load("node_modules/@babylonjs/core/Engines/nullEngine.js");
const { Scene } = await load("node_modules/@babylonjs/core/scene.js");
const { Vector3 } = await load("node_modules/@babylonjs/core/Maths/math.vector.js");
const { LitSprite, fitSpriteLight } = await load("src/engine/sprites/LitSprite.ts");
const { LitSpriteBatch } = await load("src/engine/sprites/LitSpriteBatch.ts");
const { ScatterSprites } = await load("src/engine/sprites/ScatterSprites.ts");
console.log = () => {};
console.warn = () => {};

let seed = 0x510e527f;
function random() {
  seed ^= seed << 13;
  seed ^= seed >>> 17;
  seed ^= seed << 5;
  return (seed >>> 0) / 0x1_0000_0000;
}

function num(x) {
  if (Number.isNaN(x)) return "nan";
  const v = new DataView(new ArrayBuffer(8));
  v.setFloat64(0, x);
  return v.getBigUint64(0).toString(16).padStart(16, "0");
}
const nums = (xs) => Array.from(xs, num);
const hex = (array) => Buffer.from(new Uint8Array(array.buffer, array.byteOffset, array.byteLength)).toString("hex");
const f32hex = (xs) => hex(Float32Array.from(xs));

const engine = new NullEngine();
const scene = new Scene(engine);
let dtMs = 16;
engine.getDeltaTime = () => dtMs;

// A sheet texture stand-in: the sprites only read and switch its sampling.
function sheetTexture() {
  return {
    hasAlpha: false,
    samplingMode: 3,
    updateSamplingMode(mode) {
      this.samplingMode = mode;
    },
    getClassName: () => "Texture",
    isReady: () => true,
    getScene: () => scene,
    isRenderTarget: false,
    isCube: false,
  };
}

// Scripted answers, logged with their questions.
let log = null;
function gridAnswer(probe, out) {
  const r = random();
  const answer =
    r < 0.15
      ? null
      : {
          ambient: [random() * 120, random() * 120, random() * 120],
          directional: [random() * 255, random() * 255, random() * 255],
          direction: [Math.floor(random() * 256), Math.floor(random() * 256)],
        };
  log.grid.push({ probe: nums([probe.x, probe.y, probe.z]), answer: answer && { a: nums(answer.ambient), d: nums(answer.directional), dir: answer.direction } });
  if (!answer) return null;
  out.ambient = answer.ambient;
  out.directional = answer.directional;
  out.direction = answer.direction;
  return out;
}
function occlusionAnswer(probe) {
  const answer = random() * 1.4 - 0.2;
  log.occlusion.push({ probe: nums([probe.x, probe.y, probe.z]), answer: num(answer) });
  return answer;
}
// The sprites' own Math.random calls are scripted and logged; Babylon's
// (mesh ids) are not.
let idSeed = 1;
Math.random = () => {
  const caller = new Error().stack.split("\n")[2] ?? "";
  if (!/LitSprite(Batch)?\.ts/.test(caller)) {
    idSeed = (idSeed * 48271) % 2147483647;
    return idSeed / 2147483647;
  }
  const value = random();
  log.random.push(num(value));
  return value;
};
function beginLog() {
  log = { grid: [], occlusion: [], random: [] };
}

const out = { commit: shagCommit };

// --- fitSpriteLight
out.fit = [];
for (let i = 0; i < 200; i++) {
  const keepHue = i % 2 === 0;
  const rgb = [random() * 2.5, random() * 2.5, random() * 2.5];
  if (i % 7 === 0) rgb[i % 3] = 1;
  LitSprite.keepHue = keepHue;
  const res = { r: 0, g: 0, b: 0 };
  fitSpriteLight(rgb[0], rgb[1], rgb[2], res);
  out.fit.push({ keepHue, rgb: nums(rgb), out: nums([res.r, res.g, res.b]) });
}
LitSprite.keepHue = false;

// --- LitSprite
const vec = (a) => new Vector3(a[0], a[1], a[2]);
function randomOp(sprite) {
  const r = random();
  if (r < 0.15) return ["position", (random() - 0.5) * 600, (random() - 0.5) * 80, (random() - 0.5) * 600];
  if (r < 0.22) return ["flip", random() < 0.5];
  if (r < 0.3) return ["frame", Math.floor(random() * sprite.sheet.columns), Math.floor(random() * sprite.sheet.rows)];
  if (r < 0.37) return ["outline", random() < 0.3 ? 0 : random() * 1.2];
  if (r < 0.45) return ["rim", random() < 0.3 ? 0 : random() * 2];
  if (r < 0.5) return ["rimFront", random()];
  if (r < 0.55) return ["pixelAA", random() < 0.5];
  if (r < 0.63) {
    if (random() < 0.15) return ["shadowDir", null];
    return ["shadowDir", (random() - 0.5) * 2, -random() * 1.2 + 0.1, (random() - 0.5) * 2];
  }
  if (r < 0.68) return ["exposure", 0.5 + random() * 1.5];
  if (r < 0.72) return ["wrap", random()];
  if (r < 0.76) return ["keepHue", random() < 0.5];
  if (r < 0.84)
    return [
      "glow",
      {
        color: nums([random(), random(), random()]),
        opacity: num(random() * 1.2),
        size: num(random() * 6 - 1),
        blur: num(random() * 8),
        offsetX: num(Math.floor(random() * 5) - 2),
        offsetY: num(Math.floor(random() * 5) - 2),
        pulse: num(random() < 0.5 ? 0 : random()),
        pulseRate: num(random() * 3),
      },
    ];
  if (r < 0.86) return ["noGlow"];
  if (r < 0.9) return ["visible", random() < 0.8];
  if (r < 0.94) return ["shadowOpacity", random()];
  return ["sunLevel", 0.2 + random()];
}
const unhex = (h) => {
  const v = new DataView(new ArrayBuffer(8));
  v.setBigUint64(0, BigInt(`0x${h}`));
  return v.getFloat64(0);
};
function applyOp(sprite, op) {
  const [name, ...a] = op;
  switch (name) {
    case "position":
      sprite.position.set(a[0], a[1], a[2]);
      break;
    case "flip":
      sprite.setFlipped(a[0]);
      break;
    case "frame":
      sprite.setFrame(a[0], a[1]);
      break;
    case "shadowDir":
      sprite.shadowDirection = a[0] === null ? null : new Vector3(a[0], a[1], a[2]);
      break;
    case "keepHue":
      LitSprite.keepHue = a[0];
      break;
    case "glow": {
      const s = a[0];
      sprite.setGlow({
        color: { r: unhex(s.color[0]), g: unhex(s.color[1]), b: unhex(s.color[2]) },
        opacity: unhex(s.opacity),
        size: unhex(s.size),
        blur: unhex(s.blur),
        offsetX: unhex(s.offsetX),
        offsetY: unhex(s.offsetY),
        pulse: unhex(s.pulse),
        pulseRate: unhex(s.pulseRate),
      });
      break;
    }
    case "noGlow":
      sprite.setGlow(null);
      break;
    case "visible":
      sprite.mesh.isVisible = a[0];
      break;
    default:
      sprite[name] = a[0];
  }
}
const encodeOp = (op) => op.map((v) => (typeof v === "number" ? num(v) : v));

out.litSprites = [];
const spriteCases = [
  { sheet: [16, 24, 4, 2], options: { unitsPerPixel: 2 }, occlusion: false },
  { sheet: [32, 32, 8, 4], options: { unitsPerPixel: 1.5, gridScale: 2 / 255, exposure: 1.3, wrap: 0.3, fallback: [0.4, 0.5, 0.6], shadow: { opacity: 0.6 } }, occlusion: true },
  { sheet: [12, 20, 3, 3], options: { unitsPerPixel: 3, shadow: { opacity: 0.45, sunLevel: 0.8 } }, occlusion: true },
  { sheet: [24, 32, 5, 1], options: { unitsPerPixel: 2.5, shadow: { opacity: 0.5 } }, occlusion: false },
];
for (const [n, c] of spriteCases.entries()) {
  const [frameWidth, frameHeight, columns, rows] = c.sheet;
  const sheet = { texture: sheetTexture(), frameWidth, frameHeight, columns, rows };
  const options = { ...c.options };
  if (options.fallback) options.fallback = { r: options.fallback[0], g: options.fallback[1], b: options.fallback[2] };
  const sprite = new LitSprite(`sprite${n}`, sheet, scene, options);
  LitSprite.gridSource = gridAnswer;
  LitSprite.occlusion = c.occlusion ? occlusionAnswer : null;
  LitSprite.keepHue = false;
  const steps = [];
  for (let step = 0; step < 60; step++) {
    const ops = [];
    const count = step === 0 ? 3 : Math.floor(random() * 3);
    for (let k = 0; k < count; k++) {
      const op = randomOp(sprite);
      applyOp(sprite, op);
      ops.push(encodeOp(op));
    }
    // Small moves too, so occlusion is sometimes not asked again.
    if (random() < 0.4) {
      const op = ["position", sprite.position.x + random() * 2, sprite.position.y, sprite.position.z - random() * 2];
      applyOp(sprite, op);
      ops.push(encodeOp(op));
    }
    dtMs = random() < 0.1 ? 250 : 5 + random() * 40;
    const eye = [(random() - 0.5) * 900, 50 + random() * 400, (random() - 0.5) * 900];
    beginLog();
    sprite.updateLighting({ globalPosition: vec(eye) });
    const glow = sprite.glow;
    const edges = sprite.edges?.state;
    steps.push({
      ops,
      eye: nums(eye),
      dt: num(dtMs / 1000),
      calls: log,
      rotationY: num(sprite.mesh.rotation.y),
      light: nums([sprite.light.r, sprite.light.g, sprite.light.b]),
      emissive: nums([sprite.material.emissiveColor.r, sprite.material.emissiveColor.g, sprite.material.emissiveColor.b]),
      world: hex(sprite.mesh.computeWorldMatrix(true).m),
      uvs: hex(sprite.uvs),
      lightDirection: sprite.lightDirection ? nums([sprite.lightDirection.x, sprite.lightDirection.y, sprite.lightDirection.z]) : null,
      edges: edges
        ? nums([edges.outline, edges.texelU, edges.texelV, edges.rimR, edges.rimG, edges.rimB, edges.dirU, edges.dirV]).concat([edges.pixelAA])
        : null,
      shadow: sprite.shadowMesh
        ? { visible: sprite.shadowMesh.isVisible, alpha: num(sprite.shadowMaterial.alpha), positions: hex(sprite.shadowPositions) }
        : null,
      glow: glow
        ? {
            positions: hex(glow.mesh.getVerticesData("position")),
            uvs: hex(glow.mesh.getVerticesData("uv")),
            glow: nums([glow.glow.x, glow.glow.y, glow.glow.z, glow.glow.w]),
            frame: nums([glow.frame.x, glow.frame.y, glow.frame.z, glow.frame.w]),
            visible: glow.mesh.isVisible,
          }
        : null,
    });
    log = null;
  }
  out.litSprites.push({ sheet: c.sheet, options: c.options, occlusion: c.occlusion, steps });
  sprite.dispose();
}
LitSprite.keepHue = false;

// --- LitSpriteBatch
out.batches = [];
const batchCases = [
  { sheet: [16, 32, 4, 2], options: { unitsPerPixel: 2 }, occlusion: false, sprites: 30 },
  { sheet: [24, 24, 3, 3], options: { unitsPerPixel: 1.5, gridScale: 2 / 255, shadow: { opacity: 0.5 }, relightEvery: 3 }, occlusion: true, sprites: 40 },
  { sheet: [8, 16, 2, 2], options: { unitsPerPixel: 4, fallback: [0.7, 0.6, 0.5], shadow: { opacity: 0.4, sunLevel: 0.9 }, relightEvery: 1 }, occlusion: true, sprites: 12 },
];
for (const [n, c] of batchCases.entries()) {
  const [frameWidth, frameHeight, columns, rows] = c.sheet;
  const sheet = { texture: sheetTexture(), frameWidth, frameHeight, columns, rows };
  const options = { ...c.options };
  if (options.fallback) options.fallback = { r: options.fallback[0], g: options.fallback[1], b: options.fallback[2] };
  const batch = new LitSpriteBatch(`batch${n}`, sheet, scene, options);
  const entries = [];
  for (let i = 0; i < c.sprites; i++) {
    const entry = {
      position: [(random() - 0.5) * 800, (random() - 0.5) * 60, (random() - 0.5) * 800],
      column: Math.floor(random() * columns),
      row: Math.floor(random() * rows),
      flipped: random() < 0.4,
      scale: random() < 0.3 ? undefined : 0.5 + random(),
    };
    entries.push({ ...entry, position: nums(entry.position), scale: entry.scale === undefined ? null : num(entry.scale) });
    batch.add({ ...entry, position: vec(entry.position) });
  }
  LitSprite.gridSource = gridAnswer;
  LitSprite.occlusion = c.occlusion ? occlusionAnswer : null;
  LitSprite.keepHue = n === 2;
  const steps = [];
  for (let step = 0; step < 24; step++) {
    const ops = [];
    const count = step === 0 ? 3 : Math.floor(random() * 3);
    for (let k = 0; k < count; k++) {
      const r = random();
      let op;
      if (r < 0.15) op = ["lean", Math.floor(random() * c.sprites), (random() - 0.5) * 0.6];
      else if (r < 0.3) op = ["outline", random()];
      else if (r < 0.5) op = ["rim", random() < 0.3 ? 0 : random() * 2];
      else if (r < 0.6) op = ["pixelAA", random() < 0.5];
      else if (r < 0.75) op = random() < 0.15 ? ["shadowDir", null] : ["shadowDir", (random() - 0.5) * 2, -random() * 1.2 + 0.1, (random() - 0.5) * 2];
      else if (r < 0.85) op = ["revision", random() < 0.3 ? null : Math.floor(random() * 4)];
      else if (r < 0.92) op = ["exposure", 0.5 + random()];
      else op = ["wrap", random()];
      const [name, ...a] = op;
      if (name === "lean") batch.setLean(a[0], a[1]);
      else if (name === "shadowDir") batch.shadowDirection = a[0] === null ? null : vec(a);
      else if (name === "revision") batch.lightRevision = a[0];
      else batch[name] = a[0];
      ops.push(name === "lean" || name === "revision" ? [name, ...a.map((v, i) => (i === 0 || v === null ? v : num(v)))] : encodeOp(op));
    }
    dtMs = 5 + random() * 40;
    const eye = [(random() - 0.5) * 900, 50 + random() * 400, (random() - 0.5) * 900];
    beginLog();
    batch.update({ globalPosition: vec(eye) });
    const e = batch.edges.state;
    steps.push({
      ops,
      eye: nums(eye),
      dt: num(dtMs / 1000),
      calls: log,
      edges: nums([e.outline, e.texelU, e.texelV]).concat([e.pixelAA]),
      kinds: batch.kinds.map((kind) => ({
        name: kind.mesh.name,
        count: kind.count,
        matrices: hex(kind.matrices),
        colors: hex(kind.colors),
        rims: hex(kind.rims),
        rimDirs: hex(kind.rimDirs),
        shadowMatrices: kind.shadowMatrices ? hex(kind.shadowMatrices) : null,
        shadowColors: kind.shadowColors ? hex(kind.shadowColors) : null,
        shadowVisible: kind.shadow ? kind.shadow.isVisible : null,
      })),
    });
    log = null;
  }
  out.batches.push({ sheet: c.sheet, options: c.options, occlusion: c.occlusion, keepHue: n === 2, entries, steps });
  batch.dispose();
}
LitSprite.gridSource = null;
LitSprite.occlusion = null;
LitSprite.keepHue = false;

// --- ScatterSprites
out.scatter = [];
for (const [n, sheetSize] of [
  [16, 16, 4, 4],
  [8, 12, 6, 2],
].entries()) {
  const [frameWidth, frameHeight, columns, rows] = sheetSize;
  const sheet = { texture: sheetTexture(), frameWidth, frameHeight, columns, rows };
  const lightAt = (probe, sample) => {
    const ok = random() < 0.85;
    const answer = [random() * 1.5, random() * 1.5, random() * 1.5];
    log.light.push({ probe: nums([probe.x, probe.y, probe.z]), answer: ok ? nums(answer) : null });
    if (!ok) return false;
    sample[0] = answer[0];
    sample[1] = answer[1];
    sample[2] = answer[2];
    return true;
  };
  const scatter = new ScatterSprites(scene, sheet, lightAt);
  scatter.relightPerFrame = 7 + n * 5;
  const items = [];
  for (let i = 0; i < 40; i++) {
    const item = {
      position: [(random() - 0.5) * 500, (random() - 0.5) * 30, (random() - 0.5) * 500],
      frame: Math.floor(random() * columns * rows * 1.5),
      unitsPerPixel: 0.5 + random() * 2,
      flat: random() < 0.4,
      angle: random() < 0.3 ? undefined : random() * Math.PI * 2,
      flip: random() < 0.5,
    };
    items.push({ ...item, position: nums(item.position), unitsPerPixel: num(item.unitsPerPixel), angle: item.angle === undefined ? null : num(item.angle), _item: { ...item, position: vec(item.position) } });
  }
  log = { light: [] };
  scatter.build(items.map((i) => i._item));
  const built = scatter.mesh;
  const buildOut = {
    calls: log,
    positions: hex(built.getVerticesData("position")),
    uvs: hex(built.getVerticesData("uv")),
    corners: hex(built.getVerticesData("corner")),
    indices: hex(Uint32Array.from(built.getIndices())),
    lights: hex(scatter.lights),
  };
  const frames = [];
  for (let f = 0; f < 12; f++) {
    const revision = f < 4 ? null : f < 8 ? 1 : f < 10 ? 2 : 2;
    scatter.lightRevision = revision;
    log = { light: [] };
    scene.onBeforeRenderObservable.notifyObservers(scene);
    frames.push({ revision, calls: log, lights: hex(scatter.lights) });
  }
  out.scatter.push({
    sheet: sheetSize,
    relightPerFrame: scatter.relightPerFrame,
    items: items.map(({ _item, ...rest }) => rest),
    build: buildOut,
    frames,
  });
  scatter.dispose();
}
log = null;

writeFileSync(resolve(outArg, "sprites.json"), `${JSON.stringify(out)}\n`);
console.error(`wrote sprite vectors from SHAG ${shagCommit}`);
