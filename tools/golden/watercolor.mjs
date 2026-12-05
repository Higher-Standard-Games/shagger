// Golden vectors for SHAG's watercolour (SHAG staging): the paper
// (WatercolorPaper), the texture-space painter (WatercolorTexturePainter:
// paperHeight, paintLayer, rasterise, dilate, paintLightmap) and the
// pass's CPU parts (pigmentAbsorbance, ViewAngles). Run by generate.mjs:
//
//   node --experimental-transform-types --no-warnings --import ./ts-register.mjs watercolor.mjs <shag> <out dir> <shag commit>
//
// Needs SHAG's node_modules (@babylonjs/core). Big buffers are given as
// FNV-1a 32 of their bytes (little-endian for floats); inputs and small
// outputs as hex bytes; numbers as f64 bit patterns in hex.
import { writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

const [shagArg, outArg, shagCommit] = process.argv.slice(2);
const shag = resolve(shagArg);
const load = (path) => import(pathToFileURL(resolve(shag, path)).href);
const { RawTexture } = await load("node_modules/@babylonjs/core/Materials/Textures/rawTexture.js");
// createPaperTexture hands its bytes to Babylon: keep them instead.
RawTexture.CreateRGBATexture = (data) => ({ data });
const paperModule = await load("src/engine/effects/WatercolorPaper.ts");
const painter = await load("src/engine/effects/WatercolorTexturePainter.ts");
const { pigmentAbsorbance, ViewAngles } = await load("src/engine/effects/WatercolorPostProcess.ts");
console.log = () => {};

let seed = 0x3c6ef372;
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

function bytesOf(array) {
  return new Uint8Array(array.buffer, array.byteOffset, array.byteLength);
}

function hex(array) {
  return Buffer.from(bytesOf(array)).toString("hex");
}

function fnv(array) {
  let h = 0x811c9dc5;
  for (const b of bytesOf(array)) {
    h ^= b;
    h = Math.imul(h, 0x01000193);
  }
  return (h >>> 0).toString(16).padStart(8, "0");
}

const out = { commit: shagCommit };

// --- paper
out.paperHeight = fnv(paperModule.makePaperHeight());
out.paperRgba = fnv(paperModule.createPaperTexture(null).data);

// --- pigment, view angles
out.absorbance = [];
const papers = [[0.957, 0.937, 0.89], [1, 1, 1], [0.5, 0.6, 0.7]];
const pigments = [[0.43, 0.53, 0.79], [0.957, 0.937, 0.89], [0, 0, 0], [1, 1, 1], [0.2, 0.9, 0.4]];
for (let i = 0; i < 20; i++) pigments.push([random(), random(), random()]);
for (const paper of papers) {
  for (const pigment of pigments) {
    out.absorbance.push([pigment.map(num), paper.map(num), pigmentAbsorbance(pigment, paper).map(num)]);
  }
}
out.view = [];
const view = new ViewAngles();
let yaw = 0.3;
let pitch = 0.1;
for (let i = 0; i < 200; i++) {
  yaw += (random() - 0.5) * 1.5;
  pitch = Math.max(-1.6, Math.min(1.6, pitch + (random() - 0.5) * 0.4));
  const forward = { x: Math.sin(yaw) * Math.cos(pitch), y: Math.sin(pitch) * 1.01, z: Math.cos(yaw) * Math.cos(pitch) };
  view.update(forward);
  const height = 200 + Math.floor(random() * 1000);
  const fov = random() < 0.1 ? 0 : random() * 2;
  out.view.push([[forward.x, forward.y, forward.z].map(num), num(height), num(fov), num(view.yaw), num(view.pitch), view.paperOffset(height, fov).map(num)]);
}

// --- painter
out.paperHeights = [];
for (const [size, per, s] of [[32, 4, 102], [48, 9.5, 7], [64, 30, -3]]) {
  out.paperHeights.push([size, num(per), num(s), fnv(painter.paperHeight(size, per, s))]);
}

/** A synthetic chart set: a few triangles over `size` texels with world positions. */
function surfaces(count) {
  const list = [];
  for (let s = 0; s < count; s++) {
    const verts = 4 + Math.floor(random() * 5);
    const positions = new Float32Array(verts * 3);
    const uvs = new Float32Array(verts * 2);
    const ox = random() * 2000 - 1000;
    const oy = random() * 500;
    const oz = random() * 2000 - 1000;
    const cu = random() * 0.7;
    const cv = random() * 0.7;
    for (let v = 0; v < verts; v++) {
      const u = cu + random() * 0.3;
      const w = cv + random() * 0.3;
      uvs[v * 2] = u;
      uvs[v * 2 + 1] = w;
      positions[v * 3] = ox + u * 900;
      positions[v * 3 + 1] = oy + random() * 40;
      positions[v * 3 + 2] = oz + w * 900;
    }
    const indices = [];
    for (let v = 1; v + 1 < verts; v++) indices.push(0, v, v + 1);
    indices.push(0, 0, 1);
    list.push({ positions, uvs, indices: Uint32Array.from(indices) });
  }
  return list;
}

const surfaceJson = (s) => ({ positions: hex(s.positions), uvs: hex(s.uvs), indices: Array.from(s.indices) });

out.rasterise = [];
for (const size of [8, 24]) {
  for (const s of surfaces(3)) {
    const normals = new Float32Array(s.positions.length).map(() => random() * 2 - 1);
    const colors = new Float32Array((s.positions.length / 3) * 4).map(() => random());
    const withAll = painter.rasterise({ ...s, normals, colors }, size);
    const bare = painter.rasterise({ ...s, normals: null, colors: null }, size);
    out.rasterise.push({
      size,
      surface: surfaceJson(s),
      normals: hex(normals),
      colors: hex(colors),
      all: [hex(withAll.mask), fnv(withAll.pos), fnv(withAll.nrm), fnv(withAll.col)],
      bare: [hex(bare.mask), fnv(bare.pos), fnv(bare.nrm), fnv(bare.col)],
    });
  }
}

out.dilate = [];
for (let c = 0; c < 4; c++) {
  const size = 12;
  const mask = new Uint8Array(size * size).map(() => (random() < 0.3 ? 1 : 0));
  const rgb = new Float32Array(size * size * 3).map(() => random() * 3);
  const passes = c;
  const before = hex(rgb);
  painter.dilate(size, mask, rgb, passes);
  out.dilate.push({ size, mask: hex(mask), rgb: before, passes, out: hex(rgb) });
}

const paramSets = [
  {},
  { steps: 0 },
  { seed: 7, spacing: 6, flowScale: 96, grain: 0.2, dabLength: 3.5, dabWidth: 2 },
  { seed: 99, spacing: 2, steps: 12, edgeEvaporate: 0.2, seep: 0.9, tooth: 1, glaze: 0.8 },
];
const paramJson = (p) => Object.fromEntries(Object.entries({ ...painter.DEFAULT_PAINT, ...p }).map(([k, v]) => [k, num(v)]));

out.paintLayer = [];
for (const params of paramSets) {
  const size = 32;
  const n = size * size;
  const mask = new Uint8Array(n).map(() => (random() < 0.85 ? 1 : 0));
  const pos = new Float32Array(n * 3).map(() => random() * 600 - 300);
  const target = new Float32Array(n * 3).map(() => (random() < 0.05 ? 0 : random() * 2));
  const result = painter.paintLayer({ size, mask, pos, target }, params);
  out.paintLayer.push({ size, mask: hex(mask), pos: hex(pos), target: hex(target), params: paramJson(params), out: fnv(result) });
}

out.paintLightmap = [];
const tones = { tones: [0.38, 0.6, 0.95], cuts: [0.3, 0.62], fullLight: 1.5, softness: 0.03, uneven: 0.35, blotch: 64 };
const cases = [
  [16, 1, 1, {}, tones],
  [16, 2, 2.5, { steps: 6 }, tones],
  [12, 3.4, 1, paramSets[2], { ...tones, softness: 0, uneven: 1.2, blotch: 8 }],
  [8, 0.4, 4, paramSets[3], { ...tones, tones: [0.1, 1, 1.8], cuts: [0.1, 1.4], fullLight: 3 }],
];
for (const [size, scale, level, paint, settings] of cases) {
  const pixels = new Uint8Array(size * size * 4).map(() => Math.floor(random() * 256));
  const list = surfaces(4);
  const input = { size, pixels, level, scale, surfaces: list };
  const result = painter.paintLightmap(input, { ...settings, paint });
  out.paintLightmap.push({
    size,
    scale: num(scale),
    level: num(level),
    pixels: hex(pixels),
    surfaces: list.map(surfaceJson),
    tones: settings.tones.map(num),
    cuts: settings.cuts.map(num),
    fullLight: num(settings.fullLight),
    softness: num(settings.softness),
    uneven: num(settings.uneven),
    blotch: num(settings.blotch),
    paint: paramJson(paint),
    out: hex(result),
  });
}

// --- the Math functions the painter and the pass call (V8's fdlibm ports)
const specials = [0, -0, 1, -1, 0.5, 2, 1e-300, -1e-300, 5e-324, 1e300, 709.7, 709.79, -745.1, -746, Infinity, -Infinity, NaN, Math.LN2, 0.34657359027997264];
const sample = (scale) => (random() - 0.5) * 2 * 10 ** Math.floor(random() * scale - scale / 2);
out.math = { exp: [], log: [], cube: [], asin: [] };
for (const x of [...specials, ...Array.from({ length: 800 }, () => sample(6))]) out.math.exp.push([num(x), num(Math.exp(x))]);
for (const x of [...specials, ...Array.from({ length: 800 }, () => Math.abs(sample(12)))]) out.math.log.push([num(x), num(Math.log(x))]);
for (const x of [...specials, ...Array.from({ length: 800 }, () => sample(4))]) out.math.cube.push([num(x), num(Math.abs(x) ** 3)]);
for (const x of [...specials, ...Array.from({ length: 800 }, () => random() * 2 - 1)]) out.math.asin.push([num(x), num(Math.asin(x))]);

writeFileSync(resolve(outArg, "watercolor.json"), `${JSON.stringify(out)}\n`);
