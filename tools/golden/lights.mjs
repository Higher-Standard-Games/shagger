// Golden vectors for SHAG's lights over baked light (SHAG staging):
// FlickerLights and SwitchedLights stepped frame by frame, GridLitMeshes
// lighting meshes from a scripted light grid, and the numbers
// BspCasterShadowPlugin binds each draw, on a Babylon NullEngine. Run by
// generate.mjs:
//
//   node --experimental-transform-types --no-warnings --import ./ts-register.mjs lights.mjs <shag> <out dir> <shag commit>
//
// Needs SHAG's node_modules (@babylonjs/core). Numbers are f64 bit patterns
// in hex; Float32Array data as f32 bit patterns.
import { writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

const [shagArg, outArg, shagCommit] = process.argv.slice(2);
const shag = resolve(shagArg);
const load = (path) => import(pathToFileURL(resolve(shag, path)).href);
const { NullEngine } = await load("node_modules/@babylonjs/core/Engines/nullEngine.js");
const { Scene } = await load("node_modules/@babylonjs/core/scene.js");
const { Vector3, Matrix } = await load("node_modules/@babylonjs/core/Maths/math.vector.js");
const { MeshBuilder } = await load("node_modules/@babylonjs/core/Meshes/meshBuilder.js");
const { StandardMaterial } = await load("node_modules/@babylonjs/core/Materials/standardMaterial.js");
const { VertexBuffer } = await load("node_modules/@babylonjs/core/Buffers/buffer.js");
const { FlickerLights } = await load("src/engine/lighting/FlickerLights.ts");
const { SwitchedLights, warmCurve } = await load("src/engine/lighting/SwitchedLights.ts");
const { GridLitMeshes } = await load("src/engine/lighting/GridLitMeshes.ts");
const { BspCasterShadowPlugin } = await load("src/engine/loader/bsp/BspCasterShadowPlugin.ts");
const { ReflectionVolumes } = await load("src/engine/lighting/ReflectionVolumes.ts");
console.log = () => {};
console.warn = () => {};

let seed = 0x510e527f;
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
const f32hex = (array) => Buffer.from(new Float32Array(array).buffer).toString("hex");

const engine = new NullEngine({ renderWidth: 640, renderHeight: 360, textureSize: 512, deterministicLockstep: false, lockstepMaxSteps: 1 });
let delta = 16;
engine.getDeltaTime = () => delta;
const scene = new Scene(engine);

// --- warmCurve
const warm = [];
for (let i = 0; i < 2000; i++) {
  const level = pick([0, 1, 1.2, range(0, 1), range(-0.5, 1.5)]);
  const time = pick([0, range(0, 10), range(0, 1e4)]);
  const s = pick([0, range(0, 50)]);
  warm.push(nums([level, time, s, warmCurve(level, time, s)]));
}

// --- FlickerLights
const flicker = [];
for (let run = 0; run < 12; run++) {
  const lights = new FlickerLights(scene);
  const specs = Array.from({ length: int(0, 9) }, () => ({
    origin: new Vector3(range(-500, 500), range(0, 300), range(-500, 500)),
    color: [range(0, 1), range(0, 1), range(0, 1)],
    radius: range(50, 600),
    amount: pick([0, 1, range(-0.5, 1.5)]),
  }));
  const count = lights.build(specs);
  const frames = [];
  for (let i = 0; i < 80; i++) {
    if (random() < 0.1) lights.strength = range(0, 2);
    if (random() < 0.1) lights.speed = range(0, 3);
    delta = pick([16, 16.666, 33.3, 0, range(0, 100)]);
    scene.onBeforeRenderObservable.notifyObservers(scene);
    frames.push({
      delta: num(delta),
      strength: num(lights.strength),
      speed: num(lights.speed),
      intensity: lights.lights.map((l) => num(l.light.intensity)),
    });
  }
  flicker.push({
    specs: specs.map((s) => ({ origin: nums([s.origin.x, s.origin.y, s.origin.z]), color: nums(s.color), radius: num(s.radius), amount: num(s.amount) })),
    count,
    frames,
  });
  lights.dispose();
}

// --- SwitchedLights
const switched = [];
const KEYS = ["generator", "fuse", "dawn", "bar"];
for (let run = 0; run < 12; run++) {
  const lights = new SwitchedLights(scene);
  if (random() < 0.3) lights.warm = pick([0, range(0, 4)]);
  const specs = Array.from({ length: int(0, 8) }, () => ({
    origin: new Vector3(range(-500, 500), range(0, 300), range(-500, 500)),
    color: [range(0, 1), range(0, 1), range(0, 1)],
    radius: range(50, 600),
    intensity: range(0, 3),
    key: pick(KEYS),
  }));
  let on = new Set(KEYS.filter(() => random() < 0.3));
  const initial = [...on];
  const count = lights.build(specs, (k) => on.has(k));
  const frames = [];
  for (let i = 0; i < 100; i++) {
    if (random() < 0.1) on = new Set(KEYS.filter(() => random() < 0.5));
    const dt = pick([1 / 60, 0, range(0, 0.2), range(0, 1)]);
    lights.update(dt, (k) => on.has(k));
    frames.push({
      dt: num(dt),
      on: [...on],
      intensity: lights.lights.map((l) => num(l.light.intensity)),
      enabled: lights.lights.map((l) => l.light.isEnabled(false)),
    });
  }
  switched.push({
    warm: num(lights.warm),
    specs: specs.map((s) => ({ origin: nums([s.origin.x, s.origin.y, s.origin.z]), color: nums(s.color), radius: num(s.radius), intensity: num(s.intensity), key: s.key })),
    initial,
    count,
    frames,
  });
  lights.dispose();
}

// --- GridLitMeshes, over a light grid both sides compute from the point
function grid(p, out) {
  if (p.x > 300 && p.z > 300) return null;
  const a = Math.abs(p.x * 0.37 + p.y * 0.11 + p.z * 0.23);
  out.ambient = [Math.floor(a) % 256, Math.floor(a * 1.7) % 256, Math.floor(a * 0.3) % 256];
  out.directional = [Math.floor(a * 2.3) % 256, Math.floor(a * 0.9) % 256, Math.floor(a * 1.1) % 256];
  out.direction = [Math.floor(Math.abs(p.x)) % 256, Math.floor(Math.abs(p.z)) % 256];
  return out;
}
const gridLit = [];
for (let run = 0; run < 10; run++) {
  let sampler = random() < 0.15 ? null : grid;
  const lit = new GridLitMeshes(() => sampler);
  const meshes = [];
  for (let i = 0; i < int(1, 4); i++) {
    const kind = pick(["box", "sphere", "cylinder"]);
    const mesh =
      kind === "box"
        ? MeshBuilder.CreateBox(`b${i}`, { width: range(5, 60), height: range(5, 60), depth: range(5, 60) }, scene)
        : kind === "sphere"
          ? MeshBuilder.CreateSphere(`s${i}`, { diameter: range(5, 60), segments: 4 }, scene)
          : MeshBuilder.CreateCylinder(`c${i}`, { height: range(5, 60), diameter: range(5, 40), tessellation: 6 }, scene);
    mesh.material = new StandardMaterial(`m${i}`, scene);
    mesh.position.set(range(-500, 500), range(-50, 200), range(-500, 500));
    mesh.rotation.set(range(-3, 3), range(-3, 3), range(-3, 3));
    mesh.scaling.set(range(0.3, 3), pick([1, range(0.3, 3)]), range(0.3, 3));
    const world = mesh.computeWorldMatrix(true);
    meshes.push({
      mesh,
      // MeshBuilder's data are plain numbers (f64)
      positions: nums(mesh.getVerticesData(VertexBuffer.PositionKind)),
      normals: nums(mesh.getVerticesData(VertexBuffer.NormalKind)),
      world: f32hex(world.m),
    });
  }
  lit.add(meshes.map((m) => m.mesh));
  lit.meshes.forEach((entry, j) => {
    meshes[j].worldPositions = f32hex(entry.positions);
    meshes[j].worldNormals = f32hex(entry.normals);
  });
  if (random() < 0.5) lit.wrap = range(0, 1);
  if (random() < 0.3) lit.fallback = [range(0, 2), range(0, 2), range(0, 2)];
  const steps = [];
  for (let i = 0; i < 30; i++) {
    const r = random();
    if (r < 0.1) lit.exposure = pick([lit.exposure + 0.0001, range(0, 3)]);
    else if (r < 0.15) lit.wrap = range(0, 1);
    else if (r < 0.2) sampler = sampler ? null : grid;
    const dt = pick([1 / 60, 0.1, 0.3, 0]);
    const before = meshes.map((m) => f32hex(m.mesh.getVerticesData(VertexBuffer.ColorKind)));
    lit.update(dt);
    const after = meshes.map((m) => f32hex(m.mesh.getVerticesData(VertexBuffer.ColorKind)));
    steps.push({
      dt: num(dt),
      exposure: num(lit.exposure),
      wrap: num(lit.wrap),
      sampler: !!sampler,
      changed: after.some((c, j) => c !== before[j]),
      colors: after,
    });
  }
  gridLit.push({
    meshes: meshes.map(({ positions, normals, world, worldPositions, worldNormals }) => ({ positions, normals, world, worldPositions, worldNormals })),
    fallback: nums(lit.fallback),
    steps,
  });
  lit.restore();
  for (const m of meshes) m.mesh.dispose();
}

// --- BspCasterShadowPlugin's bound numbers
const caster = [];
const material = new StandardMaterial("caster", scene);
for (let i = 0; i < 300; i++) {
  const opt = (p, f) => (random() < p ? undefined : f());
  const settings = {
    strength: range(-0.5, 1.5),
    bias: range(0, 10),
    softness: range(-1, 4),
    clouds: opt(0.4, () => range(-0.5, 1.5)),
    cloudScale: opt(0.4, () => pick([0, range(0, 2000)])),
    cloudOffset: opt(0.4, () => ({ x: range(-50, 50), y: range(-50, 50) })),
    cloudCover: opt(0.4, () => range(-0.5, 1.5)),
    cloudSoftness: opt(0.4, () => range(-0.5, 1.5)),
    relief: opt(0.4, () => range(-0.5, 2)),
    pixel: opt(0.4, () => range(-2, 8)),
  };
  const sun = new Vector3(range(-1, 1), range(-1, -0.05), range(-1, 1)).normalize();
  const map = { matrix: Matrix.Identity(), depthPerUnit: 1 / pick([7999, range(100, 10000)]), size: pick([2048, 1024, 512, int(1, 4096)]), sunDirection: sun, texture: null };
  const plugin = new BspCasterShadowPlugin(material, map, settings);
  const out = {};
  plugin.hardBindForSubMesh(
    {
      updateMatrix: () => {},
      updateFloat4: (n, a, b, c, d) => (out[n] = nums([a, b, c, d])),
      setTexture: () => {},
    },
    scene,
    engine,
    null,
  );
  plugin.dispose();
  caster.push({
    settings: Object.fromEntries(
      Object.entries(settings)
        .filter(([, v]) => v !== undefined)
        .map(([k, v]) => [k, typeof v === "number" ? num(v) : nums([v.x, v.y])]),
    ),
    depthPerUnit: num(map.depthPerUnit),
    size: map.size,
    sun: nums([sun.x, sun.y, sun.z]),
    out,
  });
}

// --- ReflectionVolumes.build and BspReflectionPlugin's bound numbers. The
// NullEngine cannot make SHAG's grey placeholder cube: stub it.
engine.createRawCubeTexture = () => ({ isReady: true, dispose() {}, incrementReferences() {}, _references: 1 });
const reflection = [];
const FACE_NAMES = ["all", "floors", "walls"];
for (let i = 0; i < 200; i++) {
  const opt = (p, f) => (random() < p ? undefined : f());
  const vec = (a, b) => new Vector3(range(a, b), range(a, b), range(a, b));
  const specs = [];
  for (let k = int(0, 6); k > 0; k--) {
    specs.push({
      min: vec(-2000, 2000),
      max: vec(-2000, 2000),
      probe: opt(0.7, () => vec(-2000, 2000)),
      probeHeight: opt(0.5, () => range(-20, 200)),
      strength: opt(0.4, () => range(-0.5, 2)),
      tint: opt(0.5, () => [range(0, 1.5), range(0, 1.5), range(0, 1.5)]),
      faces: opt(0.4, () => pick(FACE_NAMES)),
      puddles: opt(0.4, () => range(-0.5, 1.5)),
      reach: opt(0.4, () => range(-50, 600)),
    });
  }
  const volumes = new ReflectionVolumes(scene);
  volumes.globals.strength = pick([1, range(-0.5, 2)]);
  volumes.globals.blur = pick([1.5, range(-1, 6)]);
  volumes.globals.darken = pick([0.4, range(-0.5, 1.5)]);
  volumes.globals.capturing = random() < 0.2;
  volumes.update(vec(-2000, 2000));
  const material = new StandardMaterial(`reflect${i}`, scene);
  const count = volumes.build(specs, [material], () => false);
  const out = {};
  const plugin = material.pluginManager?.getPlugin("BspReflection");
  plugin?.hardBindForSubMesh(
    { updateFloat4: (n, a, b, c, d) => (out[n] = nums([a, b, c, d])), setTexture: () => {} },
    scene,
    engine,
    null,
  );
  reflection.push({
    specs: specs.map((s) =>
      Object.fromEntries(
        Object.entries(s)
          .filter(([, v]) => v !== undefined)
          .map(([k, v]) => [k, typeof v === "number" ? num(v) : typeof v === "string" ? v : v instanceof Vector3 ? nums([v.x, v.y, v.z]) : nums(v)]),
      ),
    ),
    globals: {
      strength: num(volumes.globals.strength),
      blur: num(volumes.globals.blur),
      darken: num(volumes.globals.darken),
      eye: nums([volumes.globals.eye.x, volumes.globals.eye.y, volumes.globals.eye.z]),
      capturing: volumes.globals.capturing,
    },
    count,
    inverted: volumes.volumes[0]?.cube.coordinatesMode === 6,
    volumes: volumes.volumes.map((v) => ({
      min: nums([v.min.x, v.min.y, v.min.z]),
      max: nums([v.max.x, v.max.y, v.max.z]),
      probe: nums([v.probe.x, v.probe.y, v.probe.z]),
      strength: num(v.strength),
      tint: nums(v.tint),
      faces: v.faces,
      puddles: num(v.puddles),
      reach: num(v.reach),
    })),
    out,
  });
  volumes.dispose();
  material.dispose();
}

writeFileSync(resolve(outArg, "lights.json"), `${JSON.stringify({ shagCommit, warm, flicker, switched, gridLit, caster, reflection })}\n`);
