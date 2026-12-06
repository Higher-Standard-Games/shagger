// Golden vectors for SHAG's pixel layer and see-through (SHAG staging):
// SeeThroughBlockers on synthetic BSP brushes (fromBsp/addBsp, update,
// onBuilding), SeeThrough's per-frame cut state, `cuts` and its ink
// uniforms, and the PixelLayer composite's uniforms, on a Babylon
// NullEngine. Run by generate.mjs:
//
//   node --experimental-transform-types --no-warnings --import ./ts-register.mjs see_through.mjs <shag> <out dir> <shag commit>
//
// Needs SHAG's node_modules (@babylonjs/core). Numbers are f64 bit patterns
// in hex; the view transform is recorded as Babylon computed it (the engine
// builds its own from its camera).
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
const { SeeThrough } = await load("src/engine/rendering/SeeThrough.ts");
const { SeeThroughBlockers } = await load("src/engine/rendering/SeeThroughBlockers.ts");
const { PixelLayer } = await load("src/engine/rendering/PixelLayer.ts");
console.log = () => {};
console.warn = () => {};

let seed = 0x3c6ef372;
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
const plainVec = (v) => nums([v.x, v.y, v.z]);
const plainColor = (c) => nums([c.r, c.g, c.b]);

// --- SeeThroughBlockers on synthetic maps -------------------------------------
// Quake axes, z up. Textures: 0 solid, 1 not solid, 2 sky, 3 solid with other flags.
const TEXTURES = [
  { name: "solid", surfaceFlags: 0, contentFlags: 1 },
  { name: "clip", surfaceFlags: 0, contentFlags: 0 },
  { name: "sky", surfaceFlags: 4, contentFlags: 1 },
  { name: "detail", surfaceFlags: 0x10, contentFlags: 0x8000001 },
];

function makeMap(terrain) {
  const planes = [];
  const brushSides = [];
  const brushes = [];
  const plane = (normal, dist) => {
    planes.push({ normal: normal.map(Math.fround), dist: Math.fround(dist) });
    return planes.length - 1;
  };
  const brush = (min, max, { texture = 0, slope = false, open = false } = {}) => {
    const sides = [
      [[1, 0, 0], max[0]],
      [[-1, 0, 0], -min[0]],
      [[0, 1, 0], max[1]],
      [[0, -1, 0], -min[1]],
      [[0, 0, 1], max[2]],
      [[0, 0, -1], -min[2]],
    ];
    if (open) sides.splice(int(0, 5), 1);
    if (slope) sides.push([[0.6, 0, 0.8], 0.6 * max[0] + 0.8 * max[2] - range(0, 20)]);
    if (random() < 0.5) sides.reverse();
    const firstSide = brushSides.length;
    for (const [n, d] of sides) brushSides.push({ planeIndex: plane(n, d), shaderIndex: texture });
    brushes.push({ firstSide, numSides: sides.length, shaderIndex: texture });
  };
  const half = (x) => Math.round(x * 2) / 2;
  const box = (x, y, z, w, d, h, options) => brush([half(x), half(y), half(z)], [half(x + w), half(y + d), half(z + h)], options);

  // Detail that is not a building: entity clip, sky, a missing texture
  box(-3000, -3000, -64, 6000, 32, 1200, { texture: 2 });
  box(range(-800, 800), range(-800, 800), 0, 40, 40, 200, { texture: 1 });
  brushes.push({ firstSide: 0, numSides: 6, shaderIndex: 99 });
  box(range(-800, 800), range(-800, 800), 0, 60, 60, 300, { open: true });

  // The street, or a hilly floor
  const groundTops = [];
  if (terrain) {
    for (let gx = -4; gx < 4; gx++)
      for (let gy = -4; gy < 4; gy++) {
        const top = pick([0, 0, 16, 48, 96, 128]);
        groundTops.push({ gx, gy, top });
        box(gx * 250, gy * 250, -64, 250, 250, top + 64, { slope: random() < 0.2 });
      }
  } else {
    box(-1000, -1000, -32, 2000, 2000, 32);
    // Pavements at their own height
    for (let i = 0; i < 6; i++) box(range(-1000, 800), range(-1000, 800), 0, range(40, 200), range(16, 40), 8);
  }
  const groundAt = (x, y) => {
    if (!terrain) return 0;
    const g = groundTops.find((t) => t.gx === Math.floor(x / 250) && t.gy === Math.floor(y / 250));
    return g ? g.top : 0;
  };

  const count = int(6, 16);
  for (let i = 0; i < count; i++) {
    const x = range(-900, 700);
    const y = range(-900, 700);
    const w = pick([range(20, 40), range(30, 300)]);
    const d = pick([range(20, 40), range(30, 300)]);
    const base = groundAt(x + w / 2, y + d / 2) + pick([0, 0, 0, -8, range(-80, 40)]);
    const h = pick([range(40, 120), range(60, 500)]);
    box(x, y, base, w, d, h, { texture: random() < 0.15 ? 3 : 0 });
    const kind = random();
    if (kind < 0.2) {
      // A terrace: the next house against this one
      box(x + w, y + range(-20, 20), base, range(40, 200), d, range(60, 400));
    } else if (kind < 0.35) {
      // Parapet and chimney on the roof
      box(x, y, base + h, w, 4, 12);
      box(x + w / 3, y + d / 3, base + h, 12, 12, 30);
    } else if (kind < 0.45) {
      // A roof room bigger than the roof (stays out) and a sign beside it
      box(x - 20, y - 20, base + h, w + 40, d + 40, 40);
    } else if (kind < 0.55) {
      // A fence beside it at street level, and a pole
      box(x + w + 1, y, base, 4, d, 40);
      box(x - 6, y - 6, base, 6, 6, 160);
    } else if (kind < 0.65) {
      // A bridge deck to the next block, with a pier
      const deck = base + range(60, 200);
      box(x + w, y, deck, range(100, 400), range(30, 80), range(8, 24));
      box(x + w + 40, y, base, 20, 20, deck - base);
    } else if (kind < 0.7) {
      // A balcony stack off the facade (small, above the street)
      for (let f = 1; f < 4; f++) box(x - 12, y + 10, base + f * 64, 12, 30, 4);
    }
  }
  const models = [{ firstBrush: 0, numBrushes: brushes.length }];
  // An empty second model, as maps have doors and platforms
  models.push({ firstBrush: brushes.length, numBrushes: 0 });
  return { textures: TEXTURES, planes, brushSides, brushes, models };
}

const plainMap = (m) => ({
  textures: m.textures,
  planes: m.planes.map((p) => ({ normal: nums(p.normal), dist: num(p.dist) })),
  brushSides: m.brushSides,
  brushes: m.brushes,
  models: m.models,
});

const blockers = [];
for (let run = 0; run < 16; run++) {
  const terrain = run % 3 === 2;
  const maps = [makeMap(terrain)];
  const filter = random() < 0.4 ? {} : { minWidth: range(16, 48), minHeight: range(32, 96), minTop: range(24, 72), pad: pick([0, 6, range(0, 12)]) };
  const finder = SeeThroughBlockers.fromBsp(maps[0], filter);
  const adds = [];
  if (random() < 0.25) {
    const map = makeMap(terrain);
    const offset = [pick([2048, -2048, 0]), pick([2048, 0]), pick([0, 64])];
    finder.addBsp(map, offset, filter);
    maps.push(map);
    adds.push(offset);
  }
  finder.fadeSeconds = pick([0.25, 0, range(0, 1)]);
  finder.reach = pick([0, 0, range(0, 48)]);
  const onBuilding = [];
  for (let i = 0; i < 120; i++) {
    const p = new Vector3(range(-1100, 1100), range(-40, 520), range(-1100, 1100));
    const foot = random() < 0.5 ? undefined : range(0, 40);
    const reach = random() < 0.5 ? undefined : range(0, 30);
    onBuilding.push({ point: plainVec(p), foot: foot === undefined ? undefined : num(foot), reach: reach === undefined ? undefined : num(reach), out: finder.onBuilding(p, foot, reach) });
  }
  const frames = [];
  let target = new Vector3(range(-800, 800), terrain ? range(0, 130) : 0, range(-800, 800));
  let eye = target.add(new Vector3(range(-500, 500), range(150, 600), range(-500, 500)));
  for (let i = 0; i < 60; i++) {
    if (random() < 0.2) target = new Vector3(range(-800, 800), terrain ? range(0, 130) : 0, range(-800, 800));
    else target = target.add(new Vector3(range(-30, 30), 0, range(-30, 30)));
    eye = random() < 0.1 ? target.add(new Vector3(range(-500, 500), range(100, 600), range(-500, 500))) : eye.add(new Vector3(range(-20, 20), range(-5, 5), range(-20, 20)));
    const side = new Vector3(range(-20, 20), 0, range(-20, 20));
    const points = [target.add(new Vector3(0, 28, 0)), target.add(new Vector3(0, 4, 0)), target.add(new Vector3(0, 56, 0)), target.add(side), target.subtract(side)].slice(0, int(1, 5));
    const dt = pick([1 / 60, range(0, 0.1), range(0, 0.5), 0]);
    const out = finder.update(eye, points, dt);
    frames.push({
      eye: plainVec(eye),
      points: points.map(plainVec),
      dt: num(dt),
      out: out.map((b) => ({ min: plainVec(b.min), max: plainVec(b.max), fade: num(b.fade) })),
    });
  }
  blockers.push({
    maps: maps.map(plainMap),
    adds: adds,
    filter: Object.fromEntries(Object.entries(filter).map(([k, v]) => [k, num(v)])),
    fadeSeconds: num(finder.fadeSeconds),
    reach: num(finder.reach),
    count: finder.count,
    onBuilding,
    frames,
  });
}

// --- SeeThrough and PixelLayer on a NullEngine --------------------------------
const engine = new NullEngine({ renderWidth: 1280, renderHeight: 720, textureSize: 512, deterministicLockstep: false, lockstepMaxSteps: 1 });
let renderSize = [1280, 720];
engine.getRenderWidth = () => renderSize[0];
engine.getRenderHeight = () => renderSize[1];
const scene = new Scene(engine);
const camera = new FreeCamera("camera", new Vector3(0, 300, -300), scene);
scene.activeCamera = camera;
const SIZES = [[1280, 720], [1920, 1080], [427, 240], [853, 480], [640, 360], [1, 1], [333, 777]];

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

function placeCamera() {
  renderSize = pick(SIZES);
  const at = new Vector3(range(-500, 500), range(-20, 100), range(-500, 500));
  camera.position = at.add(new Vector3(range(-600, 600), range(50, 700), range(-600, 600)));
  camera.setTarget(at.add(new Vector3(range(-40, 40), range(-40, 40), range(-40, 40))));
  camera.fov = range(0.3, 1.4);
  camera.minZ = pick([1, 4, range(0.1, 10)]);
  camera.maxZ = pick([10000, range(1000, 20000)]);
  camera.computeWorldMatrix(true);
  scene.setTransformMatrix(camera.getViewMatrix(true), camera.getProjectionMatrix(true));
  return at;
}

const see = new SeeThrough(scene, camera);
see.enabled = true;
const seeThrough = [];
for (let i = 0; i < 200; i++) {
  const at = placeCamera();
  const s = see.settings;
  if (i > 0) {
    s.radius = range(0, 0.6);
    s.softness = range(0, 1);
    s.lift = pick([12, range(0, 40)]);
    s.margin = pick([24, range(-20, 80)]);
    s.lineOpacity = range(0, 1);
    s.washOpacity = range(0, 0.5);
    s.inkColor = new Color3(range(0, 1), range(0, 1), range(0, 1));
    s.step = range(1, 60);
    s.crease = range(0, 0.02);
    s.depthScale = pick([0.5, 1, 0.25, range(0, 1.2)]);
    s.cap = random() < 0.5;
    s.capColor = new Color3(range(0, 1), range(0, 1), range(0, 1));
    s.outlines = random() < 0.8;
    s.keep = range(0, 1);
  }
  see.target = random() < 0.15 ? null : at.clone();
  const r = random();
  see.blockers =
    r < 0.4
      ? null
      : r < 0.5
        ? []
        : Array.from({ length: int(1, 11) }, () => {
            const min = at.add(new Vector3(range(-300, 200), range(-50, 200), range(-300, 200)));
            return { min, max: min.add(new Vector3(range(0, 300), range(0, 400), range(0, 300))), fade: pick([1, range(0, 1)]) };
          });
  scene.onBeforeRenderObservable.notifyObservers(scene);
  const st = see.state;
  const cuts = [];
  for (let j = 0; j < 40; j++) {
    const p =
      j < 25
        ? at.add(new Vector3(range(-200, 200), range(-30, 200), range(-200, 200)))
        : camera.position.add(at.subtract(camera.position).scale(range(0, 1.2))).add(new Vector3(range(-60, 60), range(-60, 60), range(-60, 60)));
    cuts.push({ point: plainVec(p), out: see.cuts(p) });
  }
  const ink = recorder();
  see.inkPass.onApplyObservable.notifyObservers(ink.effect);
  const ghost = see.ghost.getSize();
  seeThrough.push({
    settings: {
      radius: num(s.radius),
      softness: num(s.softness),
      lift: num(s.lift),
      margin: num(s.margin),
      lineOpacity: num(s.lineOpacity),
      washOpacity: num(s.washOpacity),
      inkColor: plainColor(s.inkColor),
      step: num(s.step),
      crease: num(s.crease),
      depthScale: num(s.depthScale),
      cap: s.cap,
      capColor: plainColor(s.capColor),
      outlines: s.outlines,
      keep: num(s.keep),
    },
    target: see.target && plainVec(see.target),
    blockers: see.blockers && see.blockers.map((b) => ({ min: plainVec(b.min), max: plainVec(b.max), fade: num(b.fade) })),
    eye: plainVec(camera.globalPosition),
    transform: nums(scene.getTransformMatrix().m),
    size: renderSize,
    halfZ: !!engine.isNDCHalfZRange,
    state: {
      target: nums([st.target.x, st.target.y, st.target.z, st.target.w]),
      circle: plainVec(st.circle),
      height: num(st.height),
      params: plainVec(st.params),
      cap: nums([st.cap.x, st.cap.y, st.cap.z, st.cap.w]),
      mode: nums([st.mode.x, st.mode.y, st.mode.z, st.mode.w]),
      boxes: st.boxes.map((b) => nums([b.x, b.y, b.z, b.w])),
    },
    cuts,
    ghost: [ghost.width, ghost.height],
    ink: ink.out,
  });
}

const layer = new PixelLayer(scene, camera);
const pixelLayer = [];
for (let i = 0; i < 120; i++) {
  layer.settings.pixelSize = 0;
  layer.update();
  placeCamera();
  const s = layer.settings;
  s.pixelSize = pick([0, 1, 1.4, 1.6, 2, 3, 4, 4.6, 8, -3, range(0, 12)]);
  s.outline = range(-0.2, 1);
  s.outlineColor = new Color3(range(0, 1), range(0, 1), range(0, 1));
  s.levels = pick([0, 2, 4, range(-2, 9)]);
  s.depthTolerance = range(0, 0.02);
  s.edges = range(-0.2, 1);
  s.edgeDepth = range(0, 0.3);
  s.edgeNormal = range(0, 1);
  s.clean = pick([0, 1, 2, range(-1, 5)]);
  layer.update();
  const out = { active: layer.active };
  if (layer.active) {
    const rec = recorder();
    layer.composite.onApplyObservable.notifyObservers(rec.effect);
    const cells = layer.color.getSize();
    out.cells = [cells.width, cells.height];
    out.uniforms = rec.out;
  }
  pixelLayer.push({
    settings: {
      pixelSize: num(s.pixelSize),
      outline: num(s.outline),
      outlineColor: plainColor(s.outlineColor),
      levels: num(s.levels),
      depthTolerance: num(s.depthTolerance),
      edges: num(s.edges),
      edgeDepth: num(s.edgeDepth),
      edgeNormal: num(s.edgeNormal),
      clean: num(s.clean),
    },
    size: renderSize,
    fov: num(camera.fov),
    ...out,
  });
}

writeFileSync(
  resolve(outArg, "see_through.json"),
  `${JSON.stringify({ shagCommit, blockers, seeThrough, pixelLayer })}\n`,
);
