// Ported from burnt.py -- past done. What carbon looks like, measured off
// photographs. Read the Python's own docstring for the full k-means/HSV case;
// condensed here:
//
// 1. Saturation is a HUMP, not a ramp -- colour intensifies as food browns and
//    COLLAPSES as it chars. A straight lerp to black misses the deep orange
//    ring a cook actually watches for. That's why char() below is two lerps
//    (toward SCORCH, then toward CHAR), not one.
// 2. Char lands in the same place no matter what the food was -- one colour,
//    CHAR, works for every food.
// 3. The burn is a PATCH that grows from wherever the heat is, mottled with
//    noise so the edge is speckled, never clean.
//
// And from the calling site (diner.py): the susceptibility field is computed
// ONCE per food item and then SHIFTED to track the food's position each
// frame -- that's what makes char travel WITH the food instead of reading as
// a shadow burned into the pan. This module only owns field() and char();
// the shifting is the caller's job, same as in Python.
//
// Randomness note: field() uses a seeded RNG (buf.js's mulberry32), not
// numpy's PCG64, so its noise draws will never numerically match the Python's.
// Per PORT_CONTRACT that's fine -- what's asserted about field() is its
// deterministic edge case (mottle=0, where the noise term is multiplied by
// zero and drops out entirely) and its statistical shape, not the noise
// itself. char() is pure arithmetic with no randomness and matches exactly.

import { rng, clamp } from '../buf.js';

// the average of the three measured chars. One colour, because carbon is carbon.
export const CHAR = [26.0, 21.0, 22.0];
// the top of the saturation arch: deep, red, still bright enough to have a hue.
export const SCORCH = [128.0, 66.0, 31.0];
// where along the burn the arch peaks. Before this the food is getting redder
// and more intense; after it, the light is going out of it.
export const PEAK = 0.42;

function linspace(lo, hi, n) {
  const out = new Float64Array(n);
  if (n <= 1) { out[0] = lo; return out; }
  for (let i = 0; i < n; i++) out[i] = lo + (hi - lo) * i / (n - 1);
  return out;
}

/**
 * How readily each pixel chars. Low = burns first.
 *
 * `heat` is a flat, row-major Float64Array/Array of length w*h -- the
 * burner's own field, so the pattern isn't invented: the part of the pan
 * that chars first is the part that is hottest, and the margins survive.
 * Two noise scales on top -- a coarse one so the patch has a shape, a fine
 * one so its edge is ragged and it speckles.
 *
 * Returns a Float64Array of length w*h, susceptibility in [0,1].
 */
export function field(heat, w, h, seed, mottle = 0.55) {
  let mn = Infinity, mx = -Infinity;
  for (let i = 0; i < heat.length; i++) {
    if (heat[i] < mn) mn = heat[i];
    if (heat[i] > mx) mx = heat[i];
  }
  const ptp = Math.max(mx - mn, 1e-6);
  const hn = new Float64Array(w * h);
  for (let i = 0; i < heat.length; i++) hn[i] = (heat[i] - mn) / ptp;

  const rnd = rng(seed >>> 0);
  // BILINEAR, not repeat -- see the Python: block-repeating a coarse field
  // gave the burn patch square corners and a dead-straight edge. A burn
  // front is curved everywhere.
  const ch = Math.max(2, Math.floor(h / 8)) + 1;
  const cw = Math.max(2, Math.floor(w / 8)) + 1;
  const small = new Float64Array(ch * cw);
  for (let i = 0; i < small.length; i++) small[i] = rnd();
  const fine = new Float64Array(w * h);
  for (let i = 0; i < fine.length; i++) fine[i] = rnd();

  const gy = linspace(0, ch - 1, h);
  const gx = linspace(0, cw - 1, w);

  const out = new Float64Array(w * h);
  for (let y = 0; y < h; y++) {
    let y0 = Math.floor(gy[y]);
    if (y0 > ch - 2) y0 = ch - 2;
    if (y0 < 0) y0 = 0;
    const fy = gy[y] - y0;
    for (let x = 0; x < w; x++) {
      let x0 = Math.floor(gx[x]);
      if (x0 > cw - 2) x0 = cw - 2;
      if (x0 < 0) x0 = 0;
      const fx = gx[x] - x0;
      const s00 = small[y0 * cw + x0];
      const s10 = small[(y0 + 1) * cw + x0];
      const s01 = small[y0 * cw + (x0 + 1)];
      const s11 = small[(y0 + 1) * cw + (x0 + 1)];
      const coarse = s00 * (1 - fy) * (1 - fx) + s10 * fy * (1 - fx)
                   + s01 * (1 - fy) * fx + s11 * fy * fx;
      const i = y * w + x;
      const n = 0.72 * coarse + 0.28 * fine[i];
      // hot pixels get a LOW threshold, so they cross first
      const f = (1.0 - hn[i]) * (1.0 - mottle) + n * mottle;
      out[i] = clamp(f * 1.35 - 0.12, 0.0, 1.0);
    }
  }
  return out;
}

/**
 * Lay carbon over whatever was there.
 *
 * Per-pixel, because a burn has a front. `amount` is how far the burn has
 * got overall; `sus` (from field()) is how much each pixel resists. A pixel
 * starts changing when the burn reaches it and not before, which is what
 * makes this read as a dark patch spreading rather than the whole pan being
 * turned down.
 *
 * `buf` is the standard {w,h,px:Uint8ClampedArray} pixel buffer. `mask` is a
 * flat truthy array of length w*h -- only masked pixels are touched, and
 * only they are clipped (the Python has a whole comment about a sentinel-
 * value bug from clipping the WHOLE buffer; here we simply never touch
 * anything outside mask, so that bug has no way to happen).
 */
export function char(buf, mask, amount, sus) {
  const a = clamp(amount, 0, 1);
  if (a <= 0.005) return buf;
  let any = false;
  for (let i = 0; i < mask.length; i++) { if (mask[i]) { any = true; break; } }
  if (!any) return buf;

  const { w, h, px } = buf;
  const n = w * h;
  for (let i = 0; i < n; i++) {
    if (!mask[i]) continue;
    const f = clamp((a - sus[i]) / 0.55, 0.0, 1.0);
    if (f <= 0) continue;
    // THE ARCH. Below PEAK the colour intensifies toward SCORCH; above it,
    // the light goes out and everything converges on carbon.
    const up = clamp(f / PEAK, 0, 1);
    const dn = clamp((f - PEAK) / (1 - PEAK), 0, 1);
    const p = i * 4;
    let r = px[p], g = px[p + 1], b = px[p + 2];
    const upk = up * 0.88;
    r = r * (1 - upk) + SCORCH[0] * upk;
    g = g * (1 - upk) + SCORCH[1] * upk;
    b = b * (1 - upk) + SCORCH[2] * upk;
    r = r * (1 - dn) + CHAR[0] * dn;
    g = g * (1 - dn) + CHAR[1] * dn;
    b = b * (1 - dn) + CHAR[2] * dn;
    px[p] = clamp(r, 0, 255);
    px[p + 1] = clamp(g, 0, 255);
    px[p + 2] = clamp(b, 0, 255);
  }
  return buf;
}
