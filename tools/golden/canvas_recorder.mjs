// A recording CanvasRenderingContext2D for the pixel UI golden scripts
// (pixel_ui.mjs, ui_cards.mjs, ui_maps.mjs): Node has no canvas and jsdom's
// getContext returns null, so SHAG's own drawing code is run against this
// stand-in, which keeps every call and property set as
// [name, ...args] with numbers as f64 bit patterns in hex. SHAGGER's
// ui::canvas2d::Canvas2d keeps the same log when recording, so a test
// compares what a module draws where, call for call and bit for bit.
//
// - Images are named by their size ("img:WxH", naturalWidth for images).
// - putImageData is named by its data ("data:WxH:<FNV-1a of the bytes>").
// - Gradients are named when set as a style ("linear,x0,y0,x1,y1|o,colour|...").
// - measureText is the shared stand-in for a font's metrics: the text's
//   length (UTF-16 units) times the font's pixel size times 0.55; the Rust
//   tests measure with the same sum (Canvas2d::set_text_measure).
// - getImageData returns transparent black, except for one pixel after a
//   fillRect, where it returns the fill colour (SpeechBubbles reads a CSS
//   colour back that way; opaque colours only).

export function num(x) {
  if (Number.isNaN(x)) return "nan";
  const v = new DataView(new ArrayBuffer(8));
  v.setFloat64(0, x);
  return v.getBigUint64(0).toString(16).padStart(16, "0");
}

export function fnv1a(bytes) {
  let h = 0x811c9dc5;
  for (const b of bytes) {
    h ^= b;
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h.toString(16).padStart(8, "0");
}

/** The text width the Rust tests use too. */
export function measure(text, font) {
  const m = /(\d+(?:\.\d+)?)px/.exec(font);
  const size = m ? Number.parseFloat(m[1]) : 10;
  return text.length * size * 0.55;
}

/** An opaque CSS colour (#rgb, #rrggbb, rgb()) as RGBA bytes. */
function cssBytes(color) {
  const c = color.trim().toLowerCase();
  let m = /^#([0-9a-f]{3})$/.exec(c);
  if (m) return [...m[1]].map((d) => Number.parseInt(d + d, 16)).concat(255);
  m = /^#([0-9a-f]{6})$/.exec(c);
  if (m) return [0, 2, 4].map((i) => Number.parseInt(m[1].slice(i, i + 2), 16)).concat(255);
  m = /^rgba?\(([^)]*)\)$/.exec(c);
  if (m) return m[1].split(/[ ,]+/).slice(0, 3).map((v) => Math.round(Number(v))).concat(255);
  return [0, 0, 0, 255];
}

function imageLabel(img) {
  const w = "naturalWidth" in img ? img.naturalWidth : img.width;
  const h = "naturalHeight" in img ? img.naturalHeight : img.height;
  return `img:${w}x${h}`;
}

function gradient(kind, args) {
  const g = {
    kind,
    args,
    stops: [],
    addColorStop(offset, color) {
      g.stops.push([offset, color]);
    },
    describe() {
      return [`${kind}${args.map((a) => `,${num(a)}`).join("")}`, ...g.stops.map(([o, c]) => `${num(o)},${c}`)].join(
        "|",
      );
    },
  };
  return g;
}

function arg(a) {
  if (typeof a === "number") return num(a);
  if (typeof a === "boolean") return String(a);
  if (typeof a === "string") return a;
  if (a && typeof a.describe === "function") return a.describe();
  if (a && typeof a === "object" && "width" in a) return imageLabel(a);
  return String(a);
}

/** A context for `canvas` whose log is `ctx.calls` (also `canvas.calls`). */
export function recordingContext(canvas) {
  const calls = [];
  let font = "10px sans-serif";
  let fill = "#000";
  let filled = false;
  const rec = (name, args) => calls.push([name, ...args.map(arg)]);
  const target = {
    calls,
    canvas,
    measureText(text) {
      rec("measureText", [text]);
      return { width: measure(text, font) };
    },
    createLinearGradient: (...a) => gradient("linear", a),
    createRadialGradient: (...a) => gradient("radial", a),
    createImageData: (w, h) => ({ width: w, height: h, data: new Uint8ClampedArray(w * h * 4) }),
    getImageData(x, y, w, h) {
      rec("getImageData", [x, y, w, h]);
      const data = new Uint8ClampedArray(w * h * 4);
      if (filled && w === 1 && h === 1) data.set(cssBytes(fill));
      return { width: w, height: h, data };
    },
    fillRect(...args) {
      rec("fillRect", args);
      filled = true;
    },
    putImageData(img, x, y) {
      calls.push(["putImageData", `data:${img.width}x${img.height}:${fnv1a(img.data)}`, num(x), num(y)]);
    },
    setLineDash(list) {
      calls.push(["setLineDash", ...list.map(num)]);
    },
    drawImage(img, ...rest) {
      calls.push(["drawImage", imageLabel(img), ...rest.map(num)]);
    },
  };
  return new Proxy(target, {
    get(t, key) {
      if (key in t) return t[key];
      if (typeof key !== "string") return undefined;
      return (...args) => rec(key, args);
    },
    set(t, key, value) {
      if (key === "font") font = value;
      if (key === "fillStyle" && typeof value === "string") fill = value;
      rec(key, [value]);
      return true;
    },
  });
}

/** Make every canvas jsdom creates answer getContext("2d") with a recording context. */
export function installRecordingCanvas(window) {
  window.HTMLCanvasElement.prototype.getContext = function getContext() {
    if (!this.__ctx) this.__ctx = recordingContext(this);
    return this.__ctx;
  };
  window.HTMLCanvasElement.prototype.toDataURL = function toDataURL() {
    return `data:image/png;base64,${this.width}x${this.height}`;
  };
}

/** Put jsdom's window on globalThis as a browser page has it. */
export function installGlobals(window) {
  for (const key of [
    "window",
    "document",
    "HTMLElement",
    "HTMLCanvasElement",
    "HTMLImageElement",
    "Image",
    "Element",
    "Node",
    "getComputedStyle",
    "CSS",
  ]) {
    globalThis[key] = key === "window" ? window : window[key];
  }
}
