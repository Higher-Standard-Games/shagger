// Golden vectors for SHAG's GameClock (src/engine/core/GameClock.ts):
// scripted runs of init, update, setTime, setDay, scheduled events, pause,
// speed changes, reset and save data, recording every event the clock emits,
// every scheduled callback and the clock's readings after each step. Run by
// generate.mjs:
//
//   node --experimental-transform-types --no-warnings --import ./ts-register.mjs game_clock.mjs <shag> <out dir> <shag commit>
//
// Numbers are f64 bit patterns in hex.
import { writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

const [shagArg, outArg, shagCommit] = process.argv.slice(2);
const shag = resolve(shagArg);
const load = (path) => import(pathToFileURL(resolve(shag, path)).href);
const { GameClock } = await load("src/engine/core/GameClock.ts");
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
const int = (a, b) => Math.floor(range(a, b + 1));
const pick = (xs) => xs[Math.floor(random() * xs.length)];

function num(x) {
  if (Number.isNaN(x)) return "nan";
  const v = new DataView(new ArrayBuffer(8));
  v.setFloat64(0, x);
  return v.getBigUint64(0).toString(16).padStart(16, "0");
}

const time = (t) => [num(t.hour), num(t.minute), num(t.totalMinutes), num(t.normalized), t.period, num(t.periodProgress)];

function eventData(name, data) {
  switch (name) {
    case "day_changed":
      return [num(data.day)];
    case "period_changed":
      return [data.from, data.to, time(data.time)];
    case "time_update":
    case "time_set":
      return time(data);
    case "speed_changed":
      return [num(data.dayLengthSeconds)];
    default:
      return [];
  }
}

const runs = [];
for (let r = 0; r < 40; r++) {
  // A fresh clock, as getInstance makes the first one
  const clock = new GameClock();
  const log = [];
  clock.on((name, data) => log.push([name, eventData(name, data)]));
  const steps = [];
  const record = (op) => {
    const s = clock.getSaveData();
    steps.push({
      op,
      log: log.splice(0),
      time: time(clock.getTimeOfDay()),
      day: num(clock.getCurrentDay()),
      text: [clock.formatTime(), clock.formatTime12h()],
      flags: [clock.isDaytime(), clock.isNighttime(), clock.isPausedState()],
      sun: num(clock.getSunPosition()),
      moon: num(clock.getMoonPosition()),
      speed: num(clock.getTimeSpeed()),
      length: num(clock.getDayLengthSeconds()),
      save: [num(s.currentTimeNormalized), num(s.currentDay), num(s.dayLengthSeconds)],
    });
  };
  const config = { dayLengthSeconds: pick([180, 60, range(1, 600), 24, 1440]) };
  if (random() < 0.7) config.startHour = pick([int(0, 23), range(0, 24), 0, 5, 12, 23.99]);
  if (random() < 0.5) config.startDay = int(1, 9);
  const preserve = random() < 0.1;
  clock.init(config, preserve);
  record(["init", preserve, num(config.dayLengthSeconds), config.startHour === undefined ? null : num(config.startHour), config.startDay === undefined ? null : num(config.startDay)]);
  let eventId = 0;
  for (let k = 0; k < 50; k++) {
    const what = random();
    if (what < 0.55) {
      const dt = pick([1 / 60, range(0, 0.1), range(0, 5), range(0, 60), 0, config.dayLengthSeconds / 2]);
      clock.update(dt);
      record(["update", num(dt)]);
    } else if (what < 0.62) {
      const hour = pick([int(0, 23), range(0, 24), range(-3, 30)]);
      const minute = pick([0, int(0, 59), range(0, 60)]);
      clock.setTime(hour, minute);
      record(["setTime", num(hour), num(minute)]);
    } else if (what < 0.65) {
      const day = int(1, 50);
      clock.setDay(day);
      record(["setDay", num(day)]);
    } else if (what < 0.77) {
      const id = `e${pick([eventId++, int(0, eventId)])}`;
      const hour = pick([int(0, 23), range(0, 24)]);
      const minute = random() < 0.5 ? undefined : pick([0, int(0, 59), range(0, 60)]);
      const recurring = random() < 0.5;
      clock.scheduleEvent({ id, hour, minute, recurring, callback: () => log.push(["callback", [id]]) });
      record(["schedule", id, num(hour), minute === undefined ? null : num(minute), recurring]);
    } else if (what < 0.8) {
      const id = `e${int(0, eventId)}`;
      clock.removeScheduledEvent(id);
      record(["remove", id]);
    } else if (what < 0.84) {
      clock.pause();
      record(["pause"]);
    } else if (what < 0.89) {
      clock.resume();
      record(["resume"]);
    } else if (what < 0.93) {
      const seconds = pick([range(1, 600), 60, 180]);
      clock.setDayLengthSeconds(seconds);
      record(["speed", num(seconds)]);
    } else if (what < 0.95) {
      clock.reset();
      record(["reset"]);
    } else {
      const data = { currentTimeNormalized: range(0, 1), currentDay: int(1, 30) };
      const length = pick([undefined, 0, range(1, 600)]);
      if (length !== undefined) data.dayLengthSeconds = length;
      clock.loadSaveData(data);
      record(["load", num(data.currentTimeNormalized), num(data.currentDay), length === undefined ? null : num(length)]);
    }
  }
  runs.push(steps);
}

const out = {
  comment: `generated by tools/golden/game_clock.mjs from SHAG ${shagCommit}, node ${process.version}`,
  runs,
};
writeFileSync(resolve(outArg, "game_clock.json"), `${JSON.stringify(out)}\n`);
