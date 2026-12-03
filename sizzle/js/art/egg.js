// Ported from egg.py and cook.py.
//
// Ivy: "can we make every egg different like the pancakes? like the yoke slides
// around and the white spills around until the white sets a little" then:
// "study the original egg animation. Spare no part of it. i want nothing
// missing just procedural"
//
// egg.py is level one's egg with its hand-drawn outline taken out and a
// generated one put in its place. Everything the original (cook.py) did is
// still done here, off a `depth` field -- the distance transform of the white,
// 0 at the lacy rim and 1 at the thickest middle. From it fall out: the
// setting front (rim -> middle), translucency, the two browning maps, the
// gloss (its gradient IS the surface normal), the meniscus, bubble sites and
// steam vents.
//
// SCOPE NOTE on cook.py: its RAW/gloss/meniscus/browning pipeline was written
// for ONE fixed PNG-derived mask at one size (absolute pixel constants: d/6.0,
// d/3.2, d<1.7). egg.py re-derives the identical formulas as FRACTIONS of the
// normalized depth field (FACE_REACH/RIM_REACH/MENISCUS below) so they work at
// any egg's own size -- that generalization is strictly more capable and is
// what `Egg._fields`/`Egg.render` implement. Porting cook.py's fixed-mask
// version as a second parallel pipeline would just be the same formula twice,
// so it isn't duplicated here. What cook.py has that egg.py does NOT is the
// public `white_at`/`full_at` API and its "derive brownness from setness"
// default -- those two are ported standalone below (`whiteAt`/`fullAt`/
// `defaultBrownness`), generalized to take pre-baked depth/colour fields
// instead of the literal PNG globals (`layers.py`'s assets are not part of
// this port).
//
// SCOPE NOTE on steam.py: `Egg._fields` needs `vents_from_mask` (tiny, mask-
// only) to find its own vent roots, so that one function is inlined below as
// `ventsFromMask`. The actual plume COMPOSITING (`steam.plume`) is a bigger,
// separate feature (steam.py) not assigned to this port; `Egg#steam` calls
// into it only if something has registered one via `Egg.setPlume(fn)`, and is
// a documented no-op otherwise so this module has no hard dependency on a file
// it wasn't given.

import { makeBuf, setPx, getPx, rng, clamp } from '../buf.js';

// Measured off the original hand-drawn egg so the look ports instead of being
// re-guessed. Its dmax was 10.20 px; cook.py's constants were absolute, which
// only ever worked at that one size.
export const FACE_REACH = 0.588; // cook.py  d / 6.0
export const RIM_REACH = 0.314; // cook.py  d / 3.2
export const MENISCUS = 0.167; // cook.py  d < 1.7

export const TINT = [196.0, 206.0, 214.0]; // raw white: cool and glassy (the painted sprite; sky baked in)
// LOCAL COLOUR HAS NO SKY IN IT. Ivy, Aug 27 2026: "why is the first still
// pink?" -- TINT under the warm hood lamp came out magenta, because a
// blue-grey albedo lit orange is magenta. A raw white is a clear, faintly
// milky film; its coolness on the pan is the dome's, not its own.
export const RAW_CLOUD = [232.0, 231.0, 226.0];
export const SET_W = [255.0, 237.0, 208.0]; // the warm opaque white it becomes
export const SET_HI = [255.0, 255.0, 255.0];
export const TOAST_COL = [176.0, 112.0, 60.0];
export const GLOSS = [
  [150.0, 162.0, 182.0],
  [214.0, 222.0, 236.0],
  [248.0, 252.0, 255.0],
];
export const MENI = [
  [172.0, 184.0, 206.0],
  [222.0, 230.0, 246.0],
  [244.0, 248.0, 255.0],
];
export const YOLK = [255.0, 163.0, 0.0];
export const YOLK_HI = [255.0, 194.0, 28.0];
export const YOLK_TOP = [255.0, 236.0, 39.0];
export const YOLK_D = [194.0, 94.0, 0.0];
export const BUBBLE = [
  [255.0, 255.0, 255.0],
  [255.0, 241.0, 232.0],
  [255.0, 237.0, 208.0],
];
export const STEAM = [
  [88.0, 92.0, 116.0],
  [60.0, 64.0, 84.0],
  [42.0, 45.0, 60.0],
];

function norm3(v) {
  const n = Math.hypot(v[0], v[1], v[2]) || 1.0;
  return [v[0] / n, v[1] / n, v[2] / n];
}
const LIGHT = norm3([-0.55, -0.62, 0.56]);
const HV = norm3([LIGHT[0], LIGHT[1], LIGHT[2] + 1.0]);

// ---- small array/raster helpers (no numpy here -- flat row-major fields) --

/** One closed outline in unit coordinates.
 *
 * Low harmonics plus a few `runs` -- localised bulges where the white found a
 * channel and went further. Without the runs it is a wobbly circle, and a
 * wobbly circle reads as a pancake, not as something that spilled. Amplitude
 * falls with harmonic number the way real noise does; run the high ones at
 * full strength and the outline comes out SPIKY, a star rather than a spill.
 *
 * Uses the SEEDED rng from buf.js, not numpy's PCG64 -- per PORT_CONTRACT this
 * does not and need not reproduce numpy bit for bit, only be internally
 * reproducible and match the Python's statistics (same ranges, same shape of
 * the formula).
 */
export function lobe(seed, n, harm, ampRange, runs) {
  const r = rng(seed);
  const ph = harm.map(() => r() * 6.28);
  const a = harm.map(
    (h) => (ampRange[0] + r() * (ampRange[1] - ampRange[0])) / (1.0 + 0.55 * (h - 2))
  );
  const run = [];
  for (let i = 0; i < runs; i++) {
    run.push([r() * 6.28, 0.16 + r() * (0.42 - 0.16), 0.5 + r() * (1.3 - 0.5)]);
  }
  const pts = [];
  for (let i = 0; i < n; i++) {
    const t = (i / n) * 2 * Math.PI;
    let rad = 1.0;
    for (let k = 0; k < harm.length; k++) rad += a[k] * Math.sin(harm[k] * t + ph[k]);
    for (const [th, mag, wid] of run) {
      const dd = Math.abs(Math.atan2(Math.sin(t - th), Math.cos(t - th)));
      rad += mag * Math.exp(-((dd / wid) ** 2));
    }
    pts.push([Math.cos(t) * rad, Math.sin(t) * rad]);
  }
  return pts;
}

/** Toasting TINTS and DARKENS. Only tinting gives a tan sticker; the 8%
 * knock-down is what lets a browned face sit behind a pale one. */
export function toastPixel(rgb, amt, k) {
  const out = [0, 0, 0];
  for (let c = 0; c < 3; c++) {
    let v = rgb[c] * (1 - amt * k) + TOAST_COL[c] * (amt * k);
    v *= 1 - 0.08 * k;
    out[c] = clamp(v, 0, 255);
  }
  return out;
}

/** Same toast, applied in place over a flat (n*3) RGB field with a per-pixel
 * amount field (length n). */
function toastFieldFlat(rgb, amt, k, n) {
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < 3; c++) {
      let v = rgb[i * 3 + c] * (1 - amt[i] * k) + TOAST_COL[c] * (amt[i] * k);
      v *= 1 - 0.08 * k;
      rgb[i * 3 + c] = v;
    }
  }
}
export const toastField = toastFieldFlat;

function setRGB(out, i, col) {
  out[i * 3] = col[0];
  out[i * 3 + 1] = col[1];
  out[i * 3 + 2] = col[2];
}

// Even-odd scanline polygon fill, PIL.ImageDraw.polygon's job but not its
// exact pixels (PORT_CONTRACT: test shape, not bit-for-bit rasterisation).
export function fillPolygon(mask, W, H, points) {
  let minY = Infinity;
  let maxY = -Infinity;
  for (const [, y] of points) {
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  minY = Math.max(0, Math.floor(minY));
  maxY = Math.min(H - 1, Math.ceil(maxY));
  const n = points.length;
  for (let y = minY; y <= maxY; y++) {
    const yc = y + 0.5;
    const xs = [];
    for (let i = 0; i < n; i++) {
      const [x1, y1] = points[i];
      const [x2, y2] = points[(i + 1) % n];
      if ((y1 <= yc && y2 > yc) || (y2 <= yc && y1 > yc)) {
        const t = (yc - y1) / (y2 - y1);
        xs.push(x1 + t * (x2 - x1));
      }
    }
    xs.sort((a, b) => a - b);
    for (let i = 0; i + 1 < xs.length; i += 2) {
      const xStart = Math.max(0, Math.round(xs[i]));
      const xEnd = Math.min(W - 1, Math.round(xs[i + 1]) - 1);
      for (let x = xStart; x <= xEnd; x++) mask[y * W + x] = 1;
    }
  }
}

export function fillEllipse(mask, W, H, cx, cy, rx, ry) {
  if (rx <= 0 || ry <= 0) return;
  const y0 = Math.max(0, Math.floor(cy - ry));
  const y1 = Math.min(H - 1, Math.ceil(cy + ry));
  const x0 = Math.max(0, Math.floor(cx - rx));
  const x1 = Math.min(W - 1, Math.ceil(cx + rx));
  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      const nx = (x + 0.5 - cx) / rx;
      const ny = (y + 0.5 - cy) / ry;
      if (nx * nx + ny * ny <= 1.0) mask[y * W + x] = 1;
    }
  }
}

// 4-connected binary erosion, border treated as background (scipy's default
// border_value=0 for binary_erosion).
export function erode(mask, W, H, iterations = 1) {
  let src = mask;
  for (let it = 0; it < iterations; it++) {
    const out = new Uint8Array(W * H);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        if (!src[i]) continue;
        const up = y > 0 ? src[i - W] : 0;
        const down = y < H - 1 ? src[i + W] : 0;
        const left = x > 0 ? src[i - 1] : 0;
        const right = x < W - 1 ? src[i + 1] : 0;
        out[i] = up && down && left && right ? 1 : 0;
      }
    }
    src = out;
  }
  return src;
}

// Exact squared-EDT via the Felzenszwalt & Huttenlocher lower-envelope method,
// two 1-D passes. distance_transform_edt(mask): 0 at background, distance to
// nearest background pixel at every foreground pixel. INF kept finite (1e6)
// so foreground-vs-foreground comparisons never hit Infinity-Infinity (NaN);
// at this module's image sizes it costs no real precision.
const EDT_INF = 1e6;
function dt1d(f, n) {
  const d = new Float64Array(n);
  const v = new Int32Array(n);
  const z = new Float64Array(n + 1);
  let k = 0;
  v[0] = 0;
  z[0] = -Infinity;
  z[1] = Infinity;
  for (let q = 1; q < n; q++) {
    let s;
    for (;;) {
      s = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
      if (s <= z[k]) {
        k--;
        if (k < 0) {
          k = 0;
          break;
        }
      } else break;
    }
    k++;
    v[k] = q;
    z[k] = s;
    z[k + 1] = Infinity;
  }
  k = 0;
  for (let q = 0; q < n; q++) {
    while (z[k + 1] < q) k++;
    d[q] = (q - v[k]) * (q - v[k]) + f[v[k]];
  }
  return d;
}
export function edt(mask, W, H) {
  const g = new Float64Array(W * H);
  for (let i = 0; i < W * H; i++) g[i] = mask[i] ? EDT_INF : 0;
  const col = new Float64Array(H);
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) col[y] = g[y * W + x];
    const d = dt1d(col, H);
    for (let y = 0; y < H; y++) g[y * W + x] = d[y];
  }
  const row = new Float64Array(W);
  const out = new Float64Array(W * H);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) row[x] = g[y * W + x];
    const d = dt1d(row, W);
    for (let x = 0; x < W; x++) out[y * W + x] = Math.sqrt(d[x]);
  }
  return out;
}

function gaussianKernel(sigma) {
  const radius = Math.max(1, Math.ceil(sigma * 4));
  const size = radius * 2 + 1;
  const k = new Float64Array(size);
  let sum = 0;
  for (let i = -radius; i <= radius; i++) {
    const v = Math.exp(-(i * i) / (2 * sigma * sigma));
    k[i + radius] = v;
    sum += v;
  }
  for (let i = 0; i < size; i++) k[i] /= sum;
  return { k, radius };
}
export function gaussianBlur(field, W, H, sigma) {
  const { k, radius } = gaussianKernel(sigma);
  const tmp = new Float64Array(W * H);
  const out = new Float64Array(W * H);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      let acc = 0;
      for (let i = -radius; i <= radius; i++) {
        let xx = x + i;
        if (xx < 0) xx = 0;
        else if (xx >= W) xx = W - 1;
        acc += field[y * W + xx] * k[i + radius];
      }
      tmp[y * W + x] = acc;
    }
  }
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      let acc = 0;
      for (let i = -radius; i <= radius; i++) {
        let yy = y + i;
        if (yy < 0) yy = 0;
        else if (yy >= H) yy = H - 1;
        acc += tmp[yy * W + x] * k[i + radius];
      }
      out[y * W + x] = acc;
    }
  }
  return out;
}

export function gradient(field, W, H) {
  const gy = new Float64Array(W * H);
  const gx = new Float64Array(W * H);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = y * W + x;
      gy[i] =
        H === 1
          ? 0
          : y === 0
          ? field[i + W] - field[i]
          : y === H - 1
          ? field[i] - field[i - W]
          : (field[i + W] - field[i - W]) / 2;
      gx[i] =
        W === 1
          ? 0
          : x === 0
          ? field[i + 1] - field[i]
          : x === W - 1
          ? field[i] - field[i - 1]
          : (field[i + 1] - field[i - 1]) / 2;
    }
  }
  return [gy, gx];
}

export function percentile(values, ps) {
  const arr = Array.from(values).sort((a, b) => a - b);
  const n = arr.length;
  if (n === 0) return ps.map(() => 0);
  return ps.map((p) => {
    const idx = (p / 100) * (n - 1);
    const lo = Math.floor(idx);
    const hi = Math.ceil(idx);
    if (lo === hi) return arr[lo];
    const frac = idx - lo;
    return arr[lo] * (1 - frac) + arr[hi] * frac;
  });
}

export function normalize01(field) {
  let mn = Infinity;
  let mx = -Infinity;
  for (const v of field) {
    if (v < mn) mn = v;
    if (v > mx) mx = v;
  }
  const ptp = mx - mn;
  const out = new Float64Array(field.length);
  for (let i = 0; i < field.length; i++) out[i] = (field[i] - mn) / (ptp + 1e-9);
  return out;
}

function randomField(seed, W, H) {
  const r = rng(seed);
  const out = new Float64Array(W * H);
  for (let i = 0; i < W * H; i++) out[i] = r();
  return out;
}

/** Pick plume roots along the TOP edge of a silhouette (steam.py's
 * `vents_from_mask`, inlined -- steam.py itself is a separate port). The top
 * edge specifically: steam leaves the surface you can see, so a vent picked
 * anywhere inside the mask would start its plume underneath the food. */
export function ventsFromMask(mask, W, H, n, seed) {
  const cols = [];
  for (let x = 0; x < W; x++) {
    let any = false;
    for (let y = 0; y < H; y++) {
      if (mask[y * W + x]) {
        any = true;
        break;
      }
    }
    if (any) cols.push(x);
  }
  if (!cols.length) return [];
  const r = rng(seed);
  const pool = cols.slice();
  const picks = [];
  const count = Math.min(n, pool.length);
  for (let k = 0; k < count; k++) {
    const j = Math.floor(r() * pool.length);
    picks.push(pool[j]);
    pool.splice(j, 1);
  }
  return picks.map((x) => {
    let minY = H;
    for (let y = 0; y < H; y++) {
      if (mask[y * W + x]) {
        minY = y;
        break;
      }
    }
    return [x, minY, r() * 6.28];
  });
}

// ---- cook.py's public API, generalized off pre-baked fields ---------------
// (see the SCOPE NOTE at the top of this file for why this isn't the literal
// PNG-bound cook.py globals.)

/** cook.py: `brownness = max(0, (setness - 0.74) / 0.26)` when none is given
 * -- a face only starts visibly toasting in the last quarter of doneness. */
export function defaultBrownness(setness) {
  return Math.max(0.0, (setness - 0.74) / 0.26);
}

/** cook.py's `white_at`, generalized: `fields` carries `depth` (Float64Array,
 * length n), `raw`/`cooked` (flat n*3 RGB, the see-through and set colours for
 * this mask), `amtFace`/`amtRim` (per-pixel toast amounts) and `n` (pixel
 * count) -- the same shapes `layers.py` baked once from the PNGs, just not
 * tied to those specific PNGs. `ramp` is cook.py's fixed 0.30; egg.py widens
 * it to 0.42 for its two-layer depth field (see Egg.render). */
export function whiteAt(fields, setness, brownness = null, rimBrown = 0.0, ramp = 0.3) {
  const { depth, raw, cooked, amtFace, amtRim, n } = fields;
  if (brownness === null || brownness === undefined) brownness = defaultBrownness(setness);
  const img = new Float64Array(n * 3);
  for (let i = 0; i < n; i++) {
    const setting = clamp((setness * 1.3 - depth[i]) / ramp, 0, 1);
    for (let c = 0; c < 3; c++) {
      img[i * 3 + c] = raw[i * 3 + c] * (1 - setting) + cooked[i * 3 + c] * setting;
    }
  }
  const b = clamp(brownness, 0, 1);
  if (b > 0) toastFieldFlat(img, amtFace, 0.86 * b, n);
  const r = clamp(rimBrown, 0, 1);
  if (r > 0) toastFieldFlat(img, amtRim, 0.9 * r, n);
  for (let i = 0; i < n * 3; i++) img[i] = clamp(img[i], 0, 255);
  return img;
}

/** cook.py's `full_at`: same, but the yolk does not brown and barely sets, so
 * its pixels are pasted straight from the pre-baked `full` image. */
export function fullAt(fields, setness, brownness = null, rimBrown = 0.0, ramp = 0.3) {
  const img = whiteAt(fields, setness, brownness, rimBrown, ramp);
  const { full, yolkMask, n } = fields;
  for (let i = 0; i < n; i++) {
    if (yolkMask[i]) {
      img[i * 3] = full[i * 3];
      img[i * 3 + 1] = full[i * 3 + 1];
      img[i * 3 + 2] = full[i * 3 + 2];
    }
  }
  return img;
}

function sameKey(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}
const round1 = (v) => Math.round(v * 10) / 10;
const round2 = (v) => Math.round(v * 100) / 100;

// ---- the egg ---------------------------------------------------------------

/** One egg's own shape, its own yolk, and everything derived from them. */
export class Egg {
  static LOCK = 0.55; // setness at which the white has gelled
  static SPREAD_MAX = 1.34;
  static _plume = null; // see `setPlume` / `steam` below

  /** Wire in steam.py's `plume` once that module exists, so `Egg#steam` can
   * actually composite. Not required for the egg's own shape/physics/render,
   * which is everything this port is responsible for. */
  static setPlume(fn) {
    Egg._plume = fn;
  }

  constructor(seed) {
    this.seed = seed | 0;
    const r = rng(this.seed);
    // NOTE: draw order below mirrors the Python's (skirt runs count, then the
    // body lobe on its own seed+991 stream, then body_k/yx0/yy0/yr/squat off
    // the SAME `r`) so the shape of the randomness matches -- but this is a
    // different RNG algorithm (mulberry32, not numpy's PCG64), and per
    // PORT_CONTRACT that's fine: a port need not reproduce numpy bit for
    // bit, only be internally reproducible and match its statistics.
    const skirtRuns = 2 + Math.floor(r() * 2); // r.integers(2, 4) -> 2 or 3
    // the thin skirt: wide, ragged, with two or three runs in it
    this.skirt = lobe(this.seed, 132, [2, 3, 5, 7, 11], [0.04, 0.15], skirtRuns);
    // the thick white: smaller, its own lopsidedness. Albumen is two liquids,
    // not one -- a thick gel that stays piled up round the yolk, and a thin
    // watery layer that escapes much further. One blob can never look like an
    // egg, because the step between those two layers IS the egg.
    this.body = lobe(this.seed + 991, 96, [2, 3], [0.05, 0.14], 1);
    this.bodyK = 0.62 + r() * (0.76 - 0.62);
    this.yx0 = -0.2 + r() * 0.4; // the yolk lands off-centre
    this.yy0 = -0.16 + r() * 0.3;
    // measured off the original: the yolk is about a third of the egg's
    // width. Smaller and it stops being the subject of the picture.
    this.yr = 0.4 + r() * 0.08;
    this.squat = 0.8 + r() * 0.14;
    // live state
    this.spread = 0.34;
    this.yx = 0.0;
    this.yy = 0.0;
    this.yvx = 0.0;
    this.yvy = 0.0;
    this._cache = null;
    // A BROKEN YOLK. Ivy: "i think you should be allowed to go for the flip
    // but if its too soon you break the yolk." Refusing the flip was the
    // cowardly version -- it made the pan the authority and the player a
    // petitioner. Letting it happen and charging for it is the game.
    this.broken = 0.0; // 0 whole, 1 fully run out and set
    this.bleed = null; // the ragged outline it becomes
    this.bdir = [0.0, 0.0]; // which way it ran when it went
    this._bub = new Float64Array(28 * 3);
    this._blive = new Uint8Array(28);
    this._brng = rng(this.seed + 12);
  }

  // ---- physics -------------------------------------------------------------
  _breakStep(dt) {
    if (this.broken > 0 && this.broken < 1.0) {
      this.broken = Math.min(1.0, this.broken + dt * 0.55);
    }
  }

  /** The white runs until it sets; the yolk follows the white, late.
   *
   * The yolk is NEVER pushed directly -- it is dragged by the white, which is
   * itself dragged by the pan. Three masses in a chain (see `Motion` in
   * sizzle.py), and the lag between them is most of why it reads as food
   * rather than a sprite being translated.
   *
   * Setness ends all of it: the albumen gelling stops the spreading AND traps
   * the yolk, so one number drives both.
   */
  step(dt, setness, wx = 0.0, wy = 0.0) {
    this._breakStep(dt);
    const lock = clamp(setness / Egg.LOCK, 0, 1);
    if (this.spread < 1.0) {
      this.spread = Math.min(1.0, this.spread + dt * 0.85 * (1.0 - lock));
      this._cache = null;
    }
    const k = 24.0 + 260.0 * lock ** 2; // set white grips the yolk hard
    const c = 3.4 + 52.0 * lock ** 2;
    // SUBSTEP BY THE STIFFNESS, not by a fixed number.
    //
    // Ivy: "it rubberbands like crazy if its almost cooked but right on the
    // line and the guy shakes it" -- an exact description of a marginally
    // stable integrator. c climbs with setness and peaks right as the white
    // gels; explicit integration of damping needs h < 2/c. Sitting just
    // inside that limit is the ringing regime: stable enough not to explode,
    // unstable enough that one good shove sets the yolk oscillating. So the
    // step size follows the spring instead of the clock, with a safety
    // factor -- three substeps at the stiffest, one when it is loose.
    const hMax = 0.4 * Math.min(2.0 / Math.max(c, 1e-6), 2.0 / Math.max(Math.sqrt(k), 1e-6));
    const n = Math.max(1, Math.ceil(dt / hMax));
    const h = dt / n;
    for (let i = 0; i < n; i++) {
      this.yvx += (k * (wx - this.yx) - c * this.yvx) * h;
      this.yvy += (k * (wy - this.yy) - c * this.yvy) * h;
      this.yx = clamp(this.yx + this.yvx * h, -6.0, 6.0);
      this.yy = clamp(this.yy + this.yvy * h, -6.0, 6.0);
    }
  }

  /** Shove the pan while the white is still liquid and it RUNS.
   *
   * Ivy: "if the guy jiggles egg thats white it should spread". A shove can
   * push spread PAST the 1.0 the timer stops at, and only a shove can -- so
   * an egg's final size is a record of how hard the music was hitting while
   * it was still raw. Nothing happens once it has gelled; that is the whole
   * point of gelling.
   */
  jostle(strength, setness) {
    const loose = 1.0 - clamp(setness / Egg.LOCK, 0, 1);
    if (loose <= 0.02) return;
    // Sized against the real shove rate: the white stays loose for the better
    // part of forty seconds, and the kick lands a couple of times a second in
    // that window. At 0.055 a shove even a quiet track pinned it to the cap
    // inside a bar, which is the same as having no coupling at all.
    const add = 0.0042 * clamp(strength, 0, 1.5) * loose;
    if (add < 1e-4) return;
    this.spread = Math.min(Egg.SPREAD_MAX, this.spread + add);
    this._cache = null;
  }

  /** The membrane goes. There is no putting it back.
   *
   * A broken yolk is not a smaller yolk -- it is a DIFFERENT SHAPE: the sac
   * holds liquid under slight pressure, so it runs downhill and in whatever
   * direction the pan was thrown. It also sets FAST once it is out -- it was
   * insulated inside its own sac, and a thin film of it on hot iron has
   * nowhere to hide.
   */
  breakYolk(dx = 0.0, dy = -1.0, seedBump = 0) {
    if (this.broken > 0) return false;
    this.broken = 1e-3;
    const n = Math.hypot(dx, dy) || 1.0;
    this.bdir = [dx / n, dy / n];
    // a spill outline, not a circle: more runs than the white gets, because
    // this came out under pressure through one hole
    this.bleed = lobe(this.seed + 4441 + seedBump, 84, [2, 3, 5], [0.1, 0.3], 3);
    return true;
  }

  /** How far the yolk is sitting off the middle of its own white.
   *
   * Relative, because it slides IN the white and not across the pan; and the
   * vertical is exaggerated 1.5x, as in the original, because a yolk rolling
   * toward you shows more travel than the flat geometry gives.
   */
  yolkSlip(wx = 0.0, wy = 0.0) {
    return [this.yx - wx, (this.yy - wy) * 1.5];
  }

  // ---- everything derived from the shape ------------------------------------
  _fields(H, W, cx, cy, rx, ry, container = null) {
    const key = [
      H,
      W,
      round1(cx),
      round1(cy),
      round2(rx),
      round2(ry),
      round2(this.spread),
      container,
    ];
    if (this._cache && sameKey(this._cache[0], key)) return this._cache[1];
    const s = Math.max(0.06, this.spread);
    const toPx = (pts, k) => pts.map(([x, y]) => [cx + x * k * rx, cy + y * k * ry]);

    const mask = new Uint8Array(W * H);
    fillPolygon(mask, W, H, toPx(this.skirt, s));
    // THE PAN IS A BOUNDARY CONDITION ON THE SPILL. Ivy: "the egg isn't
    // always staying believably in the pan" -- measured, it was over the rim
    // in 40% of frames, and NOT because of the slide: the generated outline
    // is simply bigger than the opening for a good fraction of seeds.
    // Clipping is the honest fix rather than shrinking every egg to fit the
    // unluckiest one, and because every field below is derived from THIS
    // mask, the clipped edge then laces and browns on its own.
    if (container) {
      for (let i = 0; i < W * H; i++) mask[i] = mask[i] && container[i] ? 1 : 0;
    }
    const f = { mask };
    if (!mask.some((v) => v)) {
      this._cache = [key, f];
      return f;
    }

    const body = new Uint8Array(W * H);
    fillPolygon(body, W, H, toPx(this.body, s * this.bodyK));
    for (let i = 0; i < W * H; i++) body[i] = body[i] && mask[i] ? 1 : 0;

    // THICKNESS. The original took a plain distance transform because its
    // egg was one layer. This one has two, so the thick middle is a PLATEAU
    // rather than a smooth cone -- which is what a real fried egg is.
    const d1 = edt(mask, W, H);
    const d2 = edt(body, W, H);
    let d1max = 0;
    for (const v of d1) if (v > d1max) d1max = v;
    let d2max = 0;
    for (const v of d2) if (v > d2max) d2max = v;
    const d = new Float64Array(W * H);
    for (let i = 0; i < W * H; i++) {
      let v = (d1[i] / (d1max + 1e-9)) * 0.7;
      if (d2max > 0) v += (d2[i] / (d2max + 1e-9)) * 0.3;
      d[i] = v;
    }
    let dmax = 0;
    for (const v of d) if (v > dmax) dmax = v;
    const depth = new Float64Array(W * H); // 0 at the lace, 1 at the thickest
    for (let i = 0; i < W * H; i++) depth[i] = d[i] / Math.max(dmax, 1e-9);
    f.body = body;
    f.depth = depth;

    // GLOSS. The gradient of the thickness IS the surface normal, and raw
    // white is wet, so the highlight is most of what you see of it.
    const smRaw = gaussianBlur(d1, W, H, 1.1);
    const sm = new Float64Array(W * H);
    for (let i = 0; i < W * H; i++) sm[i] = smRaw[i] * 4.0;
    const [gy, gx] = gradient(sm, W, H);
    const spec = new Float64Array(W * H);
    for (let i = 0; i < W * H; i++) {
      const nn = Math.sqrt(gx[i] * gx[i] + gy[i] * gy[i] + 1.0);
      const v = (-gx[i] / nn) * HV[0] + (-gy[i] / nn) * HV[1] + (1.0 / nn) * HV[2];
      spec[i] = clamp(v, 0, 1);
    }
    // Inside a distance field the gradient has constant magnitude pointing
    // inward, so a percentile cut on the flat middle slices it into one big
    // smooth wedge that reads as a smudge, not gloss. Weight the highlight
    // toward the rim, where a wet meniscus actually shines and the surface is
    // genuinely curving.
    for (let i = 0; i < W * H; i++) {
      const w = clamp(1.0 - depth[i] / 0.55, 0, 1);
      spec[i] *= w ** 0.6;
    }
    f.spec = spec;
    const specMasked = [];
    for (let i = 0; i < W * H; i++) if (mask[i]) specMasked.push(spec[i]);
    // gloss thresholded by PERCENTILE inside the egg, not a fixed exponent --
    // a nearly-flat surface has a tiny slope range and a fixed exponent kills
    // the highlight entirely.
    f.sp = percentile(specMasked, [80, 92, 97]);

    // the lace: smoothed noise, this egg's own, in this egg's own places
    f.lace = normalize01(gaussianBlur(randomField(this.seed + 3, W, H), W, H, 1.4));
    f.rn = normalize01(gaussianBlur(randomField(this.seed + 17, W, H), W, H, 1.0));

    // the two browning maps, on the ratios measured off the original
    const amtFace = new Float64Array(W * H);
    const amtRim = new Float64Array(W * H);
    const meniscus = new Uint8Array(W * H);
    for (let i = 0; i < W * H; i++) {
      const ef = clamp(1.0 - depth[i] / FACE_REACH, 0, 1) ** 0.85;
      amtFace[i] = clamp(ef * 1.15 + f.lace[i] * 0.3 - 0.1, 0, 1);
      const er = clamp(1.0 - depth[i] / RIM_REACH, 0, 1) ** 1.4;
      amtRim[i] = clamp(er * 1.25 + f.lace[i] * 0.22 - 0.3, 0, 1);
      meniscus[i] = mask[i] && depth[i] > 0 && depth[i] < MENISCUS ? 1 : 0;
    }
    f.amtFace = amtFace;
    f.amtRim = amtRim;
    f.meniscus = meniscus;

    // bubble sites: the lace edge, where a real one actually bubbles
    const eroded = erode(mask, W, H, 1);
    const edgeXY = [];
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        if (mask[i] && !eroded[i]) edgeXY.push([x, y]);
      }
    }
    f.edgeXY = edgeXY;

    // steam vents on the egg's OWN top edge, five of them, each with a phase
    f.vents = ventsFromMask(mask, W, H, 5, this.seed + 5);

    this._cache = [key, f];
    return f;
  }

  /** The yolk's centre in canvas space, clamped so it never leaves its own
   * white -- extracted out of `render` (which is where the Python inlines
   * this) so it can also be used by `_rasterYolk` and tested directly. */
  _yolkGeometry(cx, cy, rx, ry, ydx = 0.0, ydy = 0.0) {
    const s = Math.max(0.06, this.spread);
    let yx = cx + this.yx0 * rx * s * this.bodyK + ydx;
    let yy = cy + this.yy0 * ry * s * this.bodyK + ydy;
    const yrx = rx * s * this.yr;
    const yry = (ry * s * this.yr) / Math.max(this.squat, 0.4) * 0.78;
    // KEEP THE YOLK IN ITS WHITE. Ivy: "the yolk just glitched out... maybe a
    // one off". Not a one-off: the slide is clamped in pixels, and the pans
    // got half again bigger, so on a hard shove the yolk could travel far
    // enough to sit on the white's edge or clear of it altogether.
    const limX = rx * s * this.bodyK * 0.55;
    const limY = ry * s * this.bodyK * 0.55;
    yx = clamp(yx, cx - limX, cx + limX);
    yy = clamp(yy, cy - limY, cy + limY);
    return { yx, yy, yrx, yry };
  }

  /** Rasterize just the yolk (whole or broken) as its own mask, honoring the
   * same clipping (`container`, and never leaving the white it lives in) as
   * `render`. Split out of `render` for testability -- Python inlines this. */
  _rasterYolk(H, W, cx, cy, rx, ry, mask, ydx = 0.0, ydy = 0.0, container = null) {
    const { yx, yy, yrx, yry } = this._yolkGeometry(cx, cy, rx, ry, ydx, ydy);
    if (this.broken > 0 && this.bleed !== null) {
      // IT RAN. The pool grows and flattens as it goes, offset along the
      // direction of the throw, drawn from the spill outline rather than an
      // ellipse -- a broken yolk with a clean edge would read as a small
      // whole one.
      const bk = clamp(this.broken, 0, 1);
      const gx_ = 1.0 + 1.35 * bk; // spreads
      const gy_ = 1.0 + 0.85 * bk; // ...but flatter than wide
      const ox = this.bdir[0] * yrx * 0.55 * bk;
      const oy = this.bdir[1] * yry * 0.55 * bk;
      const pr = this.bleed.map(([x, y]) => [
        yx + ox + x * yrx * gx_,
        yy + oy + y * yry * gy_,
      ]);
      const ym = new Uint8Array(W * H);
      fillPolygon(ym, W, H, pr);
      if (container) for (let i = 0; i < W * H; i++) ym[i] = ym[i] && container[i] ? 1 : 0;
      for (let i = 0; i < W * H; i++) ym[i] = ym[i] && mask[i] ? 1 : 0; // cannot leave its own white
      return { ym, kind: 'broken', yx, yy, yrx, yry, bk };
    }
    if (yrx > 0.9 && yry > 0.9) {
      const ym = new Uint8Array(W * H);
      fillEllipse(ym, W, H, yx, yy, yrx, yry);
      if (container) for (let i = 0; i < W * H; i++) ym[i] = ym[i] && container[i] ? 1 : 0;
      return { ym, kind: 'whole', yx, yy, yrx, yry };
    }
    return { ym: new Uint8Array(W * H), kind: 'none', yx, yy, yrx, yry };
  }

  // ---- drawing ---------------------------------------------------------------
  /** The egg as its own sprite. `behind` is what is under it -- the pan --
   * and it matters, because raw white is see-through. Returns
   * `{ buf, mask }`: `buf` is a buf.js RGBA buffer (transparent outside the
   * egg's own footprint), `mask` is that footprint (food mask OR the yolk),
   * or null if nothing rendered.
   */
  /** THE EGG AS A MATERIAL -- what it IS, with no light on it.
   *
   * Ivy: "why aren't we giving it a local color and then lighting it with our
   * light? ... Everything gets every quality in a matrix." render() paints a
   * finished picture: gloss by percentile, a dome highlight on the yolk, the
   * yolk's own shadow. Those are LIGHT, and the engine has light. This returns
   * only the matrix's columns for every pixel of the egg:
   *
   *   albedo  raw white is a translucent tint over the pan's steel (opacity
   *           from depth, as render() does), the set white is SET_W, browning
   *           is toastFieldFlat -- a change of material -- the meniscus MENI,
   *           the yolk YOLK. Nothing brighter for being lit.
   *   normal  the depth field's gradient -- "its gradient IS the surface
   *           normal" (egg.py) -- plus a dome for a whole yolk.
   *   height  depth, scaled to a real egg's thickness in plate pixels.
   *   rough   wet is glossy (0.12), set is matte (0.55), browned matter (0.7);
   *           the yolk stays wet.
   *
   * -> {alb, nrm, hgt: Uint8ClampedArray RGBA W*H*4, mask, lo, hi}
   */
  material(H, W, cx, cy, rx, ry, setness, brownness, rim = 0.0, ydx = 0.0, ydy = 0.0,
           container = null, panAlbedo = [140, 142, 146], total = 165) {
    const f = this._fields(H, W, cx, cy, rx, ry, container);
    const mask = f.mask;
    if (!mask.some((v) => v)) return null;
    const depth = f.depth;
    const cook = clamp(setness, 0, 1), brn = clamp(brownness, 0, 1), rimb = clamp(rim, 0, 1);
    const N = H * W;
    const alb = new Float64Array(N * 3);
    // THE CONTACT FACE SETS FIRST. Albumen denatures at ~62 C, and the film
    // touching 180 C steel is there within seconds -- a raw white goes milky
    // from BELOW long before its top sets. So the clear film (RAW_CLOUD) gets
    // an opaque-white floor that arrives over the first ~8 s on the heat.
    const contact = clamp((setness * total) / 8.0, 0, 1);
    for (let i = 0; i < N; i++) {
      const a = clamp(0.08 + 0.34 * depth[i], 0, 1);          // raw: see the pan through it
      const b = 0.6 * contact * clamp(depth[i] * 2.0, 0, 1);  // the set underside showing through
      const p = Math.max(0, 1 - a - b);
      for (let c = 0; c < 3; c++) alb[i * 3 + c] = panAlbedo[c] * p + RAW_CLOUD[c] * a + SET_W[c] * b;
    }
    const men = f.meniscus, rn = f.rn;
    for (let i = 0; i < N; i++) if (men[i] && rn[i] > 0.34) setRGB(alb, i, MENI[0]);
    for (let i = 0; i < N; i++) if (men[i] && rn[i] > 0.62) setRGB(alb, i, MENI[1]);
    const setting = new Float64Array(N);
    for (let i = 0; i < N; i++) setting[i] = clamp((cook * 1.3 - depth[i]) / 0.42, 0, 1);
    for (let i = 0; i < N; i++) for (let c = 0; c < 3; c++)
      alb[i * 3 + c] = alb[i * 3 + c] * (1 - setting[i]) + SET_W[c] * setting[i];
    if (brn > 0) toastFieldFlat(alb, f.amtFace, 0.86 * brn, N);
    if (rimb > 0) toastFieldFlat(alb, f.amtRim, 0.9 * rimb, N);
    // the yolk: its colour, and a DOME for its normal
    const { ym, kind, bk } = this._rasterYolk(H, W, cx, cy, rx, ry, mask, ydx, ydy, container);
    let outMask = mask;
    const yolkCol = kind === 'broken'
      ? [0, 1, 2].map((c) => YOLK[c] * (1 - 0.22 * bk) + [236.0, 196.0, 92.0][c] * (0.22 * bk))
      : YOLK;
    if (ym.some((v) => v)) {
      for (let i = 0; i < N; i++) if (ym[i]) setRGB(alb, i, yolkCol);
      outMask = new Uint8Array(N);
      for (let i = 0; i < N; i++) outMask[i] = mask[i] || ym[i] ? 1 : 0;
    }
    // HEIGHT: a large fried egg's white is ~4 mm at the thick middle, the
    // whole yolk ~12 mm; at 10 px per inch that is 1.6 and 4.7 plate px.
    const hgt = new Float64Array(N);
    for (let i = 0; i < N; i++) hgt[i] = outMask[i] ? depth[i] * 1.6 : 0;
    if (kind === 'whole' && ym.some((v) => v)) {
      const geo = this._yolkGeometry(cx, cy, rx, ry, ydx, ydy);
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
        const i = y * W + x; if (!ym[i]) continue;
        const u = (x - geo.yx) / Math.max(geo.yrx, 1e-3), v = (y - geo.yy) / Math.max(geo.yry, 1e-3);
        const d2 = Math.min(1, u * u + v * v);
        hgt[i] = 1.6 + 4.7 * Math.sqrt(1 - d2);              // a dome
      }
    }
    // NORMAL from the height gradient (central differences), screen-space
    // x right, y toward the camera; z up.
    const nrm = new Uint8ClampedArray(N * 4);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const i = y * W + x;
      if (!outMask[i]) continue;
      const hx = ((x + 1 < W ? hgt[i + 1] : hgt[i]) - (x > 0 ? hgt[i - 1] : hgt[i])) * 0.5;
      const hy = ((y + 1 < H ? hgt[i + W] : hgt[i]) - (y > 0 ? hgt[i - W] : hgt[i])) * 0.5;
      // screen y grows toward the camera; world Y grows away, at 0.58 per px
      let nx = -hx, ny = hy / 0.58, nz = 1.0;
      const m = Math.hypot(nx, ny, nz); nx /= m; ny /= m; nz /= m;
      nrm[i * 4] = (nx * 0.5 + 0.5) * 255; nrm[i * 4 + 1] = (ny * 0.5 + 0.5) * 255;
      nrm[i * 4 + 2] = (nz * 0.5 + 0.5) * 255; nrm[i * 4 + 3] = 255;
    }
    let lo = 1e9, hi = -1e9;
    for (let i = 0; i < N; i++) if (outMask[i]) { if (hgt[i] < lo) lo = hgt[i]; if (hgt[i] > hi) hi = hgt[i]; }
    if (!(hi > lo)) { lo = 0; hi = 1; }
    const hg = new Uint8ClampedArray(N * 4);
    const ab = new Uint8ClampedArray(N * 4);
    for (let i = 0; i < N; i++) {
      if (!outMask[i]) continue;
      hg[i * 4] = (hgt[i] - lo) / (hi - lo) * 255; hg[i * 4 + 1] = 255; hg[i * 4 + 2] = 255; hg[i * 4 + 3] = 255;
      ab[i * 4] = alb[i * 3]; ab[i * 4 + 1] = alb[i * 3 + 1]; ab[i * 4 + 2] = alb[i * 3 + 2]; ab[i * 4 + 3] = 255;
    }
    // roughness: one number for the sprite today (the matrix wants it per
    // pixel; gM is per sprite for now) -- wet glossy, set matte, browned rougher
    const rough = 0.12 + 0.43 * cook + 0.15 * brn;
    return { alb: ab, nrm, hgt: hg, mask: outMask, lo, hi, rough, metal: 0.0 };
  }

  render(
    H,
    W,
    cx,
    cy,
    rx,
    ry,
    setness,
    brownness,
    rim = 0.0,
    behind = null,
    ydx = 0.0,
    ydy = 0.0,
    container = null
  ) {
    const f = this._fields(H, W, cx, cy, rx, ry, container);
    const mask = f.mask;
    const result = makeBuf(W, H);
    if (!mask.some((v) => v)) return { buf: result, mask: null };

    const depth = f.depth;
    const cook = clamp(setness, 0, 1);
    const brn = clamp(brownness, 0, 1);
    const rimb = clamp(rim, 0, 1);

    // --- RAW: translucent. You see the pan through it.
    const beh = new Float64Array(H * W * 3);
    if (behind) {
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          const [r, g, b] = getPx(behind, x, y);
          const i = (y * W + x) * 3;
          beh[i] = r;
          beh[i + 1] = g;
          beh[i + 2] = b;
        }
      }
    } else {
      beh.fill(26.0);
    }
    // Thin stays glassy, which is the part that matters; the thick middle
    // (which sets last) goes properly milky instead of showing black steel
    // through it and reading as a smudge round the yolk.
    const out = new Float64Array(H * W * 3);
    for (let i = 0; i < H * W; i++) {
      const alpha = clamp(0.1 + 0.52 * depth[i], 0, 1);
      for (let c = 0; c < 3; c++) out[i * 3 + c] = beh[i * 3 + c] * (1 - alpha) + TINT[c] * alpha;
    }
    // wet, and very shiny. Percentile thresholds, so the gloss survives
    // however flat this particular egg happens to be.
    const [p70, p88, p96] = f.sp;
    const spec = f.spec;
    for (let i = 0; i < H * W; i++) if (mask[i] && spec[i] > p70) setRGB(out, i, GLOSS[0]);
    for (let i = 0; i < H * W; i++) if (mask[i] && spec[i] > p88) setRGB(out, i, GLOSS[1]);
    for (let i = 0; i < H * W; i++) if (mask[i] && spec[i] > p96) setRGB(out, i, GLOSS[2]);
    // the thick meniscus at the rim, BROKEN -- a traced border is a sticker
    const men = f.meniscus;
    const rn = f.rn;
    for (let i = 0; i < H * W; i++) if (men[i] && rn[i] > 0.34) setRGB(out, i, MENI[0]);
    for (let i = 0; i < H * W; i++) if (men[i] && rn[i] > 0.62) setRGB(out, i, MENI[1]);
    for (let i = 0; i < H * W; i++) if (men[i] && spec[i] > p88) setRGB(out, i, MENI[2]);

    // --- the setting front sweeps from the thin rim inward. A wider ramp
    // than cook.py's 0.30, because a plateau of even thickness makes the
    // front SNAP across the body instead of sweeping.
    const setting = new Float64Array(H * W);
    for (let i = 0; i < H * W; i++) setting[i] = clamp((cook * 1.3 - depth[i]) / 0.42, 0, 1);
    for (let i = 0; i < H * W; i++) {
      for (let c = 0; c < 3; c++) {
        out[i * 3 + c] = out[i * 3 + c] * (1 - setting[i]) + SET_W[c] * setting[i];
      }
    }

    // --- browning: two maps, two causes
    if (brn > 0) toastFieldFlat(out, f.amtFace, 0.86 * brn, H * W);
    if (rimb > 0) toastFieldFlat(out, f.amtRim, 0.9 * rimb, H * W);

    // a set white catches light along the top of its own dome
    if (cook > 0.3) {
      for (let i = 0; i < H * W; i++) {
        if (f.body[i] && spec[i] > p88 && setting[i] > 0.5) {
          for (let c = 0; c < 3; c++) out[i * 3 + c] = out[i * 3 + c] * 0.35 + SET_HI[c] * 0.65;
        }
      }
    }

    // --- the yolk. It does not brown and it barely sets.
    let outMask = mask;
    const { ym, kind, yx, yy, bk } = this._rasterYolk(H, W, cx, cy, rx, ry, mask, ydx, ydy, container);
    if (kind === 'broken' && ym.some((v) => v)) {
      // thinner, so paler and more orange than a whole yolk, and it skins
      // over quickly because a film of it is right on the iron
      const runCol = [0, 1, 2].map(
        (c) => YOLK[c] * (1 - 0.22 * bk) + [236.0, 196.0, 92.0][c] * (0.22 * bk)
      );
      for (let i = 0; i < H * W; i++) if (ym[i]) setRGB(out, i, runCol);
      // no dome. That absence IS the read -- the highlight is what made it
      // look round, so losing it is losing the yolk.
      const ymEroded = erode(ym, W, H, 1);
      for (let i = 0; i < H * W; i++) {
        if (ym[i] && !ymEroded[i]) {
          for (let c = 0; c < 3; c++) out[i * 3 + c] = out[i * 3 + c] * 0.8 + YOLK_D[c] * 0.2;
        }
      }
      const sk = clamp((bk - 0.35) / 0.65, 0, 1) * Math.max(brn, bk * 0.5);
      if (sk > 0.02) {
        for (let i = 0; i < H * W; i++) {
          if (ym[i]) {
            for (let c = 0; c < 3; c++) out[i * 3 + c] = out[i * 3 + c] * (1 - 0.55 * sk) + TOAST_COL[c] * (0.55 * sk);
          }
        }
      }
      outMask = new Uint8Array(H * W);
      for (let i = 0; i < H * W; i++) outMask[i] = mask[i] || ym[i] ? 1 : 0;
    } else if (kind === 'whole') {
      for (let i = 0; i < H * W; i++) if (ym[i]) setRGB(out, i, YOLK);
      // a yolk is a DOME. Two tighter ellipses up and left of centre is the
      // whole read; without them it is an orange sticker.
      const geo = this._yolkGeometry(cx, cy, rx, ry, ydx, ydy);
      for (const [k, col] of [
        [0.66, YOLK_HI],
        [0.34, YOLK_TOP],
      ]) {
        const ecx = geo.yx - geo.yrx * 0.16;
        const ecy = geo.yy - geo.yry * 0.24;
        const y2 = new Uint8Array(H * W);
        fillEllipse(y2, W, H, ecx, ecy, geo.yrx * k, geo.yry * k);
        for (let i = 0; i < H * W; i++) if (y2[i] && ym[i]) setRGB(out, i, col);
      }
      // it sits IN the white, so its near side is in its own shadow
      const ymEroded = erode(ym, W, H, 1);
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          const i = y * W + x;
          if (ym[i] && !ymEroded[i] && y > yy) setRGB(out, i, YOLK_D);
        }
      }
      if (brn > 0.45) {
        // overcooked, it skins over
        const a = (brn - 0.45) / 0.55;
        for (let i = 0; i < H * W; i++) {
          if (ym[i]) {
            for (let c = 0; c < 3; c++) out[i * 3 + c] = out[i * 3 + c] * (1 - 0.5 * a) + TOAST_COL[c] * (0.5 * a);
          }
        }
      }
      outMask = new Uint8Array(H * W);
      for (let i = 0; i < H * W; i++) outMask[i] = mask[i] || ym[i] ? 1 : 0;
    }

    for (let i = 0; i < H * W * 3; i++) out[i] = clamp(out[i], 0, 255);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        if (!outMask[i]) continue;
        setPx(result, x, y, out[i * 3], out[i * 3 + 1], out[i * 3 + 2], 255);
      }
    }
    return { buf: result, mask: outMask };
  }

  // ---- the small life of it ---------------------------------------------------
  /** Hats and cymbals pop bubbles along the lace edge. Not a metaphor: a
   * cymbal and a frying pan make the same sound, broadband high noise. */
  pop(strength, H, W, cx, cy, rx, ry, container = null) {
    const f = this._fields(H, W, cx, cy, rx, ry, container);
    const edgeXY = f.edgeXY || [];
    if (!edgeXY.length) return;
    const free = [];
    for (let i = 0; i < 28; i++) if (!this._blive[i]) free.push(i);
    const count = Math.min(free.length, Math.floor(1 + 6 * strength));
    for (let k = 0; k < count; k++) {
      const i = free[k];
      const j = Math.floor(this._brng() * edgeXY.length);
      const [ex, ey] = edgeXY[j];
      this._bub[i * 3] = ex;
      this._bub[i * 3 + 1] = ey;
      this._bub[i * 3 + 2] = 0.0;
      this._blive[i] = 1;
    }
  }

  /** Draw live bubbles onto a buf.js buffer at screen offset (dx, dy). */
  bubbles(dt, buf, dx, dy) {
    for (let i = 0; i < 28; i++) {
      if (!this._blive[i]) continue;
      this._bub[i * 3 + 2] += dt;
      if (this._bub[i * 3 + 2] >= 0.34) this._blive[i] = 0;
    }
    for (let i = 0; i < 28; i++) {
      if (!this._blive[i]) continue;
      const x = Math.trunc(this._bub[i * 3]) + dx;
      const y = Math.trunc(this._bub[i * 3 + 1]) + dy;
      if (x < 0 || y < 0 || x >= buf.w || y >= buf.h) continue;
      const fr = this._bub[i * 3 + 2] / 0.34;
      const col = fr < 0.35 ? BUBBLE[0] : fr < 0.7 ? BUBBLE[1] : BUBBLE[2];
      setPx(buf, x, y, col[0], col[1], col[2], 255);
    }
  }

  /** Deferred to steam.js (steam.py's `plume`), so the stove and the egg
   * cannot drift apart -- wire one in via `Egg.setPlume`. An egg is very wet
   * and stays wet a long time (the white is mostly water and does not
   * crisp), so it keeps plumbing well past the point where a rasher gives
   * up: `wet` only falls to 0.45 even at setness 1.
   */
  steam(buf, t, dx, dy, smid, blocked, cx, cy, rx, ry, setness = 0.0, trail = null, container = null,
        wetOverride = null) {
    const H = buf.h;
    const W = buf.w;
    const f = this._fields(H, W, cx, cy, rx, ry, container);
    // `1 - 0.55 * setness` is LEVEL ONE's rule for one egg. The stove has a
    // moisture system now -- steam.WATER / wetness(item, setness, brownness),
    // "steam is water leaving", measured per food -- and diner.py:2682 feeds
    // it to every pan. The dish passes it in; this fallback is the old egg.
    // Ivy, on the phone: "This is the old steam we made a new steam and
    // moisture system."
    const wet = wetOverride !== null ? wetOverride : 1.0 - 0.55 * clamp(setness, 0, 1);
    if (typeof Egg._plume === 'function') {
      Egg._plume(buf, f.vents || [], t, dx, dy, smid, blocked, {
        wet,
        rise: 26.0,
        density: 1.0,
        trail,
      });
    }
  }

  /** SMOKE, WHICHEVER WAY UP THE BURNT SIDE IS. Ivy, in diner.py:511: "smoke
   * should happen whether the burnt side is face up or not."
   *
   * Carbon on hot iron smokes regardless of which face is pointing at you, and
   * that is the whole reason an egg you never turn can still be read as burning
   * -- the char itself is hidden under it, so the smoke is doing the telling.
   * Driven by `burnAny` for exactly that reason.
   *
   * Same plume, different material: it goes up FASTER and HIGHER than steam,
   * because this is hot gas off a fire rather than water leaving a wet surface.
   * The colours are the caller's to supply -- geometry lives here, materials
   * live with the dish. */
  smoke(buf, t, dx, dy, smid, blocked, cx, cy, rx, ry, amount,
        veil, alphas, trail = null, container = null) {
    if (!(amount > 0.02) || typeof Egg._plume !== 'function') return;
    const f = this._fields(buf.h, buf.w, cx, cy, rx, ry, container);
    Egg._plume(buf, f.vents || [], t, dx, dy, smid, blocked, {
      wet: Math.min(1.0, 0.30 + 0.70 * amount),
      rise: 40.0 + 26.0 * amount,
      density: 0.7 + 0.8 * amount,
      trail, veil, alphas,
    });
  }
}
