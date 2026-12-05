// Golden vectors for the game modules from SHAG's research game (SHAG
// staging, changelog v1.0.7): Random, Color, ArcadeCar, SideWalk,
// GroundPath over a synthetic probe, and GroundWalker with TiledCollision
// over synthetic maps through SHAG's SweepCollisionBackend. Run by
// generate.mjs:
//
//   node --experimental-transform-types --no-warnings --import ./ts-register.mjs game_modules.mjs <shag> <out dir> <shag commit>
//
// Needs SHAG's node_modules (@babylonjs/core) for the walker. Floats are
// f64 bit patterns in hex.
import { writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { mapBuilder } from "./maps.mjs";

const [shagArg, outArg, shagCommit] = process.argv.slice(2);
const shag = resolve(shagArg);
const load = (path) => import(pathToFileURL(resolve(shag, path)).href);
const { seededRandom, hash01, placeHash01 } = await load("src/engine/core/Random.ts");
const { hexRgb, clampByte, shadeRgb, mixRgb } = await load("src/engine/core/Color.ts");
const { ArcadeCar } = await load("src/engine/movement/ArcadeCar.ts");
const { SideWalkMap, SideWalker, SideLift } = await load("src/engine/movement/SideWalk.ts");
const { GroundPath } = await load("src/engine/movement/GroundPath.ts");
const { GroundWalker } = await load("src/engine/movement/GroundWalker.ts");
const { TiledCollision } = await load("src/engine/physics/TiledCollision.ts");
const { BspLoader } = await load("src/engine/loader/bsp/BspLoader.ts");
const { SweepCollisionBackend } = await load("src/engine/physics/SweepCollisionBackend.ts");
const { Vector3 } = await load("node_modules/@babylonjs/core/Maths/math.vector.js");
console.warn = () => {};
console.log = () => {};
console.info = () => {};
console.debug = () => {};

let seed = 0x6a09e667;
function random() {
  seed ^= seed << 13;
  seed ^= seed >>> 17;
  seed ^= seed << 5;
  return (seed >>> 0) / 0x1_0000_0000;
}
const int = (n) => Math.floor(random() * n);
const pick = (list) => list[int(list.length)];
const chance = (p) => random() < p;
const span = (lo, hi) => lo + random() * (hi - lo);

const view = new DataView(new ArrayBuffer(8));
function num(x) {
  if (Number.isNaN(x)) return "nan";
  view.setFloat64(0, x, true);
  return view.getBigUint64(0, true).toString(16).padStart(16, "0");
}
const nums = (list) => list.map(num);
const vec = (v) => (v ? [num(v.x), num(v.y), num(v.z)] : null);

// --- Random and Color -----------------------------------------------------------
const special = [0, -0, 0.5, -0.5, 1.5, -2.5, 1e9, -1e9, 4294967296.5, 2 ** 53, -(2 ** 31), NaN, Infinity, -Infinity, 1e300];
const randomOut = { seeds: [], hash: [], place: [] };
for (const s of [...special, ...Array.from({ length: 30 }, () => Math.floor(span(-1e10, 1e10)) + pick([0, 0.25, 0.5]))]) {
  const next = seededRandom(s);
  randomOut.seeds.push([num(s), Array.from({ length: 16 }, () => num(next()))]);
}
for (const x of [...special, ...Array.from({ length: 300 }, () => span(-1e6, 1e6) * 10 ** int(4))]) {
  randomOut.hash.push([num(x), num(hash01(x))]);
}
for (let i = 0; i < 300; i++) {
  const x = chance(0.1) ? pick(special) : span(-1e7, 1e7) / 10 ** int(5);
  const y = chance(0.1) ? pick(special) : span(-1e7, 1e7) / 10 ** int(5);
  randomOut.place.push([num(x), num(y), num(placeHash01(x, y))]);
}
const colorOut = { hex: [], clamp: [], shade: [], mix: [] };
const hexes = ["#ff8000", "102030", "#FFF", "", "#", "0x1f2f3f", "  #a1b2c3", "-12", "zz", "#12345678", "##123456", "+abc", "1e5"];
for (let i = 0; i < 40; i++) hexes.push(`#${Math.floor(random() * 0xffffff).toString(16).padStart(6, "0")}`);
for (const h of hexes) colorOut.hex.push([h, hexRgb(h)]);
for (const v of [...special, ...Array.from({ length: 100 }, () => span(-100, 400))]) colorOut.clamp.push([num(v), num(clampByte(v))]);
const rgb = () => [span(-20, 280), span(0, 255), int(256)];
for (let i = 0; i < 100; i++) {
  const c = rgb();
  const k = chance(0.1) ? pick(special) : span(0, 2);
  colorOut.shade.push([nums(c), num(k), nums(shadeRgb(c, k))]);
  const d = rgb();
  const t = chance(0.1) ? pick(special) : span(-0.5, 1.5);
  colorOut.mix.push([nums(c), nums(d), num(t), nums(mixRgb(c, d, t))]);
}

// --- ArcadeCar --------------------------------------------------------------------
const cars = [];
for (let c = 0; c < 12; c++) {
  const spec = chance(0.5)
    ? {}
    : { maxSpeed: span(100, 600), maxReverse: span(50, 200), accel: span(100, 400), brake: span(300, 900), roll: span(40, 200), turn: span(1, 3), turnHalf: span(20, 120) };
  const car = new ArcadeCar(spec);
  const steps = [];
  for (let s = 0; s < 150; s++) {
    if (chance(0.02)) car.dead = !car.dead;
    const op = { dead: car.dead };
    if (chance(0.03)) {
      const bounce = chance(0.5) ? 0.25 : span(0, 1);
      op.hit = [num(bounce), num(car.hit(bounce))];
    }
    const input = { throttle: pick([1, -1, 0, 0.5, span(-1.5, 1.5)]), steer: pick([0, 1, -1, span(-1.5, 1.5)]), handbrake: chance(0.15) };
    const dt = pick([1 / 60, 1 / 30, 0.1, span(0, 0.05)]);
    const move = car.step(dt, input);
    Object.assign(op, { dt: num(dt), throttle: num(input.throttle), steer: num(input.steer), handbrake: input.handbrake, move: nums(move), heading: num(car.heading), speed: num(car.speed) });
    steps.push(op);
  }
  cars.push({ spec: nums([car.spec.maxSpeed, car.spec.maxReverse, car.spec.accel, car.spec.brake, car.spec.roll, car.spec.turn, car.spec.turnHalf]), steps });
}

// --- SideWalk ----------------------------------------------------------------------
const legOut = (leg) => (leg.kind === "walk" ? ["walk", leg.floor, num(leg.x)] : leg.kind === "stairs" ? ["stairs", leg.stairs, leg.reverse] : ["lift", leg.lift, num(leg.from), num(leg.to)]);
const sideMaps = [];
for (let m = 0; m < 12; m++) {
  const map = new SideWalkMap();
  if (chance(0.3)) map.liftCost = span(0.5, 3);
  const storeys = 2 + int(4);
  const floorsIn = [];
  for (let s = 0; s < storeys; s++) {
    for (let n = 1 + int(2); n > 0; n--) {
      const x0 = Math.round(span(-600, 200));
      const floor = { x0: chance(0.2) ? x0 + 500 : x0, x1: chance(0.2) ? x0 : x0 + Math.round(span(100, 700)), z: s * 120 + pick([0, 0, 4, -4]), y: pick([0, 16, 32]) };
      floorsIn.push(floor);
      map.addFloor(floor);
    }
  }
  const stairsIn = [];
  for (let n = int(5); n > 0; n--) {
    const a = pick(map.floors);
    const b = pick(map.floors);
    const path = [[span(a.x0, a.x1), a.y, a.z]];
    for (let k = int(3); k > 0; k--) path.push([span(-600, 600), span(0, 80), span(a.z, b.z)]);
    path.push([span(b.x0, b.x1), b.y, b.z]);
    stairsIn.push(path);
    map.addStairs(path);
  }
  const liftsIn = [];
  for (let n = int(3); n > 0; n--) {
    const stops = [];
    for (let s = 0; s < storeys; s++) if (chance(0.7)) stops.push(s * 120 + pick([0, 0, 2]));
    if (stops.length < 2) stops.push(0, 120);
    if (chance(0.5)) stops.reverse();
    const lift = { x: span(-500, 500), y: pick([40, 60]), stops, speed: span(40, 160), half: span(16, 60) };
    liftsIn.push(lift);
    map.addLift(lift);
  }
  const queries = [];
  for (let q = 0; q < 40; q++) {
    const x = span(-800, 800);
    const z = span(-40, storeys * 120);
    const slack = pick([0, 1, span(0, 30)]);
    const near = map.nearestFloor(x, z);
    const from = int(map.floors.length);
    const to = int(map.floors.length);
    const tx = span(-800, 800);
    const route = map.route(from, x, to, tx);
    const fa = map.floorAt(x, z, slack);
    queries.push([num(x), num(z), num(slack), fa, near ? [near.floor, num(near.x)] : null, from, to, num(tx), route ? route.map(legOut) : null]);
  }
  const lifts = map.lifts.map((spec) => new SideLift(spec));
  const startFloor = int(map.floors.length);
  const sf = map.floors[startFloor];
  const startX = span(sf.x0, sf.x1);
  const walker = new SideWalker(map, lifts, startFloor, startX);
  if (chance(0.3)) walker.speed = span(30, 140);
  if (chance(0.3)) walker.stairSpeed = span(20, 90);
  const ops = [];
  for (let s = 0; s < 300; s++) {
    const op = {};
    const r = random();
    if (r < 0.04) {
      const f = int(map.floors.length);
      const x = span(-800, 800);
      op.goTo = [f, num(x), walker.goTo(f, x)];
    } else if (r < 0.1) {
      const dir = pick([1, -1, 0, span(-1, 1)]);
      const dt = pick([1 / 60, 0.05]);
      walker.steer(dir, dt);
      op.steer = [num(dir), num(dt)];
    } else if (r < 0.13) {
      const dir = pick([1, -1]);
      const reach = chance(0.5) ? 40 : span(10, 200);
      const leg = walker.nearbyLink(dir, reach);
      op.link = [dir, num(reach), leg ? legOut(leg) : null];
      if (leg && chance(0.7)) {
        walker.take(leg);
        op.taken = true;
      }
    }
    const dt = pick([1 / 60, 1 / 30, 0.1]);
    for (const lift of lifts) lift.update(dt);
    walker.update(dt);
    op.dt = num(dt);
    op.out = [nums(walker.position), walker.floor, walker.state, walker.facing, num(walker.stride), walker.busy, walker.committed, lifts.map((l) => [num(l.z), l.moving])];
    ops.push(op);
  }
  sideMaps.push({
    liftCost: num(map.liftCost),
    floors: floorsIn.map((f) => nums([f.x0, f.x1, f.z, f.y])),
    stairs: stairsIn.map((p) => p.map(nums)),
    lifts: liftsIn.map((l) => [num(l.x), num(l.y), nums(l.stops), num(l.speed), num(l.half)]),
    queries,
    walker: { floor: startFloor, x: num(startX), speed: num(walker.speed), stairSpeed: num(walker.stairSpeed), ops },
  });
}

// --- GroundPath over a synthetic probe ----------------------------------------------
// The Rust test builds the same probe: a 41 by 41 grid of 16-unit cells round
// the origin, each a height or blocked.
function gridProbe(heights, blocked) {
  const at = (x, z) => {
    const i = Math.round(x / 16) + 20;
    const k = Math.round(z / 16) + 20;
    if (i < 0 || k < 0 || i > 40 || k > 40) return null;
    return blocked[i * 41 + k] ? null : heights[i * 41 + k];
  };
  return {
    ground(x, z, nearY) {
      const h = at(x, z);
      return h === null || Math.abs(h - nearY) > 30 ? null : h;
    },
    passable(a, b) {
      const d = Math.hypot(b.x - a.x, b.z - a.z);
      const n = Math.ceil(d / 8);
      let last = at(a.x, a.z);
      if (last === null) return false;
      for (let s = 1; s <= n; s++) {
        const t = s / n;
        const h = at(a.x + (b.x - a.x) * t, a.z + (b.z - a.z) * t);
        if (h === null || Math.abs(h - last) > 20) return false;
        last = h;
      }
      return true;
    },
  };
}
const paths = [];
for (let g = 0; g < 16; g++) {
  const heights = [];
  const blocked = [];
  const base = pick([0, 0, 8, -12.5]);
  for (let i = 0; i < 41 * 41; i++) {
    heights.push(base + pick([0, 0, 0, 0, 8, 16, span(0, 40), -8]));
    blocked.push(chance(pick([0.05, 0.15, 0.3])));
  }
  const probe = gridProbe(heights, blocked);
  const options = chance(0.3) ? {} : { cell: pick([16, 24, 32]), maxNodes: pick([3000, 200, 50]), band: pick([40, 20]), maxSkip: pick([12, 4, 1]) };
  const search = new GroundPath(probe, options);
  const finds = [];
  for (let q = 0; q < 12; q++) {
    const p = () => ({ x: span(-320, 320), y: span(-12, 40), z: span(-320, 320) });
    const from = p();
    const to = chance(0.1) ? { ...from } : p();
    const result = search.find(from, to);
    finds.push([vec(from), vec(to), result ? [result.points.map(vec), result.reached, result.expanded] : null]);
  }
  const o = search.options;
  paths.push({ heights: nums(heights), blocked: blocked.map((b) => (b ? 1 : 0)), options: [num(o.cell), o.maxNodes, num(o.band), o.maxSkip], finds });
}

// --- GroundWalker and TiledCollision over synthetic maps ---------------------------------
const { buildMap } = mapBuilder({ random, int, pick, chance, span });
const hex = (bytes) => Buffer.from(bytes).toString("hex");
const walkers = [];
for (let w = 0; w < 14; w++) {
  const tiled = chance(0.35);
  const maps = [];
  let backend;
  if (tiled) {
    backend = new TiledCollision();
    for (let t = 0; t < 2; t++) {
      const map = buildMap();
      const offset = new Vector3(t * 2048, 0, 0);
      const name = `tile${t}`;
      const bsp = BspLoader.loadCollision(map.bytes.buffer.slice(0));
      await backend.addBsp(name, bsp, offset, 1024);
      maps.push({ bytes: hex(map.bytes), offset: vec(offset), half: num(1024), name });
    }
  } else {
    const map = buildMap();
    backend = new SweepCollisionBackend();
    await backend.init(BspLoader.loadCollision(map.bytes.buffer.slice(0)));
    maps.push({ bytes: hex(map.bytes) });
  }
  const point = () => new Vector3(span(-650, tiled ? 2600 : 650), span(-10, 80), span(-650, 650));
  const options = {
    speed: pick([120, span(60, 300)]),
    reach: pick([6, span(2, 20)]),
    body: chance(0.6) ? { radius: 14, height: 56, drop: 40 } : { radius: span(4, 20), height: span(24, 72), drop: span(8, 60) },
    path: { cell: pick([24, 32]), maxNodes: pick([600, 150]), band: 40, maxSkip: pick([12, 6]) },
  };
  const start = point();
  const walker = new GroundWalker(backend, start, options);
  const falls = [];
  walker.onFall = (at, back) => falls.push([vec(at), vec(back)]);
  const ops = [];
  const state = () => [vec(walker.position), vec(walker.heading), walker.mode, num(walker.stride), walker.moving, walker.hopping, num(walker.hopShare), walker.path.length, falls.splice(0)];
  for (let s = 0; s < 220; s++) {
    const op = {};
    const r = random();
    if (r < 0.03) {
      const p = point();
      op.goTo = [vec(p), walker.goTo(p), walker.path.map(vec)];
    } else if (r < 0.05) {
      const p = point();
      walker.steer(p);
      op.steer = vec(p);
    } else if (r < 0.06) {
      walker.stop();
      op.stop = true;
    } else if (r < 0.08) {
      const m = new Vector3(span(-40, 40), 0, span(-40, 40));
      walker.shove(m);
      op.shove = vec(m);
    } else if (r < 0.1) {
      const d = new Vector3(span(-1, 1), 0, chance(0.1) ? 0 : span(-1, 1));
      const hop = chance(0.5) ? {} : { up: span(16, 80), reach: span(16, 96), seconds: span(0.2, 0.6) };
      const full = { up: 48, reach: 56, seconds: 0.42, ...hop };
      op.jump = [vec(d), nums([full.up, full.reach, full.seconds]), walker.jump(d, hop)];
    } else if (r < 0.105) {
      const p = point();
      walker.place(p);
      op.place = vec(p);
    } else if (r < 0.13) {
      const x = span(-650, 650);
      const z = span(-650, 650);
      const floor = span(-10, 60);
      const reach = chance(0.5) ? 160 : span(20, 300);
      op.obstacle = [num(x), num(z), num(floor), num(reach), num(walker.probe.obstacleTop(x, z, floor, reach))];
    } else if (r < 0.16) {
      const x = span(-650, 650);
      const z = span(-650, 650);
      const near = span(-10, 60);
      const g = walker.probe.ground(x, z, near);
      const a = { x: span(-650, 650), y: span(-10, 60), z: span(-650, 650) };
      const b = { x: a.x + span(-120, 120), y: span(-10, 60), z: a.z + span(-120, 120) };
      op.probe = [num(x), num(z), num(near), g === null ? null : num(g), vec(a), vec(b), walker.probe.passable(a, b)];
    }
    const dt = pick([1 / 60, 1 / 30, 0.2, span(0, 0.05)]);
    walker.update(dt);
    op.dt = num(dt);
    op.out = state();
    ops.push(op);
  }
  walkers.push({
    maps,
    tiled,
    options: [num(options.speed), num(options.reach), nums([options.body.radius, options.body.height, options.body.drop]), [num(options.path.cell), options.path.maxNodes, num(options.path.band), options.path.maxSkip]],
    start: vec(start),
    ops,
  });
}

const out = {
  comment: `generated by tools/golden/game_modules.mjs from SHAG ${shagCommit}, node ${process.version}`,
  random: randomOut,
  color: colorOut,
  cars,
  sideMaps,
  paths,
  walkers,
};
writeFileSync(resolve(outArg, "game_modules.json"), `${JSON.stringify(out)}\n`);
