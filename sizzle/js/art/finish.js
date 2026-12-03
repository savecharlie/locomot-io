// Ported from finish.py -- the banding pass. Turns a correctly-lit render
// into a drawing. See the Python's docstring for the full diagnosis (609
// colours in 5,376 pixels, 40% orphan pixels); condensed here:
//
// 1. BAND PER MATERIAL, NOT GLOBALLY -- caller passes one mask per surface so
//    each keeps its own value family (this file just operates on whatever
//    mask it's given).
// 2. HUE-SHIFT THE RAMPS -- dark bands pushed cool (room's blue evening
//    ambient), light bands pushed warm (the fire). Not stylisation, it's
//    where the light actually is.
// 3. RIM -- dark objects need a rim light or they vanish into a dark ground.
// 4. CONFINE THE DITHER AND KILL THE ORPHANS -- dither only in a narrow
//    window either side of a band boundary (nowhere else -- see band()'s own
//    comment about the failure this fixes), then snap any pixel that matches
//    no neighbour to the local majority.
//
// All four functions here are pure arithmetic with no randomness, so unlike
// burnt.js's field(), these are expected to match the Python numerically
// (band() uses numpy's round-half-to-even, matched below with npRound so the
// two don't diverge at a tie).

import { clamp } from '../buf.js';

// 4x4 Bayer, the standard ordered matrix
export const STEP = 14.0;        // chroma lattice: how coarse the surviving colour is

export const BAYER = [
  [0, 8, 2, 10],
  [12, 4, 14, 6],
  [3, 11, 1, 9],
  [15, 7, 13, 5],
].map(row => row.map(v => v / 16));

// numpy's np.round is round-half-to-even; JS's Math.round is round-half-up.
// The two functions here (band's `t` quantisation and its STEP rounding)
// both use np.round in the Python, so this keeps ties from drifting.
function npRound(x) {
  const f = Math.floor(x);
  const d = x - f;
  if (d < 0.5) return f;
  if (d > 0.5) return f + 1;
  return (f % 2 === 0) ? f : f + 1;
}

/**
 * n colours from `lo` to `hi` ([r,g,b] arrays), shifted COOL at the dark end
 * and WARM at the light end rather than merely interpolated.
 *
 * This is the single biggest difference between a posterised photo and a
 * painted ramp: straight interpolation between two browns gives five browns;
 * pulling the dark end toward the room's blue and the light end toward the
 * fire's amber gives a ramp that reads as a lit object.
 */
export function ramp(lo, hi, n, warm = [1.06, 0.98, 0.86], cool = [0.86, 0.92, 1.14]) {
  const out = [];
  for (let i = 0; i < n; i++) {
    const t = i / Math.max(n - 1, 1);
    const c = [0, 1, 2].map(k => lo[k] * (1 - t) + hi[k] * t);
    const k = [0, 1, 2].map(j => cool[j] * (1 - t) + warm[j] * t);
    out.push(c.map((v, j) => clamp(v * k[j], 0, 255)));
  }
  return out;
}

/**
 * Quantise VALUE into n steps while KEEPING each pixel's own hue.
 *
 * The first attempt mapped luminance onto a hand-picked ramp, which threw
 * every hue away. What this needs instead is to quantise the LIGHT and leave
 * the material's own colour where it is: find the value, snap it to a band,
 * scale the original RGB to that new value, then push dark bands cool and
 * light bands warm.
 *
 * `loGate` keeps the dither out of the deep darks, where an ordered checker
 * on near-black reads as dirt rather than as a gradient.
 *
 * `buf` is {w,h,px:Uint8ClampedArray}; `mask` is a flat truthy array of
 * length w*h. Mutates buf.px in place at masked pixels.
 */
export function band(buf, mask, { n = 6, dither = 3.0, warm = 0.10, cool = 0.10, loGate = 0.14 } = {}) {
  const { w, h, px } = buf;
  let lo = Infinity, hi = -Infinity, any = false;
  for (let i = 0; i < mask.length; i++) {
    if (!mask[i]) continue;
    any = true;
    const p = i * 4;
    const v = px[p] * 0.299 + px[p + 1] * 0.587 + px[p + 2] * 0.114;
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  if (!any) return buf;
  if (hi - lo < 2.0) return buf;

  const nm1 = Math.max(n - 1, 1);
  const step = (hi - lo) / nm1;
  // THE WINDOW IS IN VALUES, NOT IN FRACTIONS OF A BAND -- see the Python's
  // comment: a fixed fraction of a band dithers a fixed SHARE of every
  // surface (a dot field on a slow gradient); a fixed value-width dithers a
  // fixed WIDTH either side of each boundary, which is what hand dithering
  // actually looks like.
  let win = dither / Math.max(step, 1e-6);
  win = Math.min(win, 0.45);

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      if (!mask[i]) continue;
      const p = i * 4;
      const r0 = px[p], g0 = px[p + 1], b0 = px[p + 2];
      const v = r0 * 0.299 + g0 * 0.587 + b0 * 0.114;
      const t = (v - lo) / (hi - lo) * nm1;
      const d = BAYER[y % 4][x % 4];
      const frac = t - Math.floor(t);
      const hot = (t / nm1) > loGate; // no dither in the deep darks

      let push = 0, pull = 0;
      if (hot) {
        if (frac > 1 - win && d < (frac - (1 - win)) / Math.max(win, 1e-6)) push = 1;
        if (frac < win && d > frac / Math.max(win, 1e-6)) pull = -1;
      }
      let k = npRound(t) + push + pull;
      k = clamp(k, 0, n - 1);

      const nv = lo + (k / nm1) * (hi - lo);
      const scale = nv / Math.max(v, 1.0);
      let r = r0 * scale, g = g0 * scale, b = b0 * scale;

      // ...and the bands themselves carry the light's temperature
      const f = k / nm1;
      const shiftR = (1 + warm) * f + (1 - cool * 0.5) * (1 - f);
      const shiftG = (1 + warm * 0.35) * f + (1 - cool * 0.2) * (1 - f);
      const shiftB = (1 - warm * 0.55) * f + (1 + cool) * (1 - f);
      r *= shiftR; g *= shiftG; b *= shiftB;

      // ...AND QUANTISE THE CHROMA, or the value bands are the only thing
      // that got banded -- scaling RGB to a new value preserves hue (the
      // point) but also every tiny hue difference. Snapping the colour that
      // remains to a coarse lattice is what turns bands into MASSES.
      r = npRound(r / STEP) * STEP;
      g = npRound(g / STEP) * STEP;
      b = npRound(b / STEP) * STEP;

      px[p] = clamp(r, 0, 255);
      px[p + 1] = clamp(g, 0, 255);
      px[p + 2] = clamp(b, 0, 255);
    }
  }
  return buf;
}

/**
 * Rows/cols the mask actually occupies within a w*h flat array, or null.
 */
function bbox(mask, w, h) {
  let y0 = -1, y1 = -1, x0 = w, x1 = -1;
  for (let y = 0; y < h; y++) {
    let rowHas = false;
    for (let x = 0; x < w; x++) {
      if (mask[y * w + x]) {
        rowHas = true;
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
      }
    }
    if (rowHas) {
      if (y0 === -1) y0 = y;
      y1 = y;
    }
  }
  if (y0 === -1) return null;
  return { y0, y1: y1 + 1, x0, x1: x1 + 1 };
}

/**
 * Snap pixels that match none of their neighbours to the local majority.
 *
 * A single pixel that belongs to no cluster reads as dirt at this size;
 * removing it is most of what makes an image look CRISP rather than noisy.
 * Only works within the mask's own bounding box (the Python measured walking
 * the whole frame at 148ms vs a 33ms budget).
 *
 * Faithful to the Python's actual code (not just its "else right" comment):
 * an orphan always pulls from its LEFT neighbour, clamped to the row -- so a
 * leftmost-column orphan pulls from itself, i.e. is left unchanged.
 */
export function declutter(buf, mask, passes = 1) {
  const { w: W, h: H, px } = buf;
  const bb = bbox(mask, W, H);
  if (!bb) return buf;
  const { y0, y1, x0, x1 } = bb;
  const bw = x1 - x0, bh = y1 - y0;

  for (let pass = 0; pass < passes; pass++) {
    // snapshot current colours + submask within the bbox, in local coords
    const cur = new Float64Array(bw * bh * 3);
    const sub = new Uint8Array(bw * bh);
    for (let ly = 0; ly < bh; ly++) {
      for (let lx = 0; lx < bw; lx++) {
        const gi = ((y0 + ly) * W + (x0 + lx)) * 4;
        const ci = (ly * bw + lx) * 3;
        cur[ci] = px[gi]; cur[ci + 1] = px[gi + 1]; cur[ci + 2] = px[gi + 2];
        sub[ly * bw + lx] = mask[(y0 + ly) * W + (x0 + lx)] ? 1 : 0;
      }
    }
    const eq3 = (ai, bi) => cur[ai] === cur[bi] && cur[ai + 1] === cur[bi + 1] && cur[ai + 2] === cur[bi + 2];

    let anyOrphan = false;
    const updates = [];
    for (let ly = 0; ly < bh; ly++) {
      for (let lx = 0; lx < bw; lx++) {
        const li = ly * bw + lx;
        if (!sub[li]) continue;
        const ci = li * 3;
        const sameL = lx >= 1 && eq3(ci, (ly * bw + (lx - 1)) * 3);
        const sameR = lx <= bw - 2 && eq3(ci, (ly * bw + (lx + 1)) * 3);
        if (!sameL && !sameR) {
          // FROM A NEIGHBOUR THAT IS FOOD. Taking the left pixel blindly took the
          // cleared scratch (black) whenever the orphan sat on the mask's edge --
          // the black slashes on flipped links. Left if in the mask, else right,
          // else leave it alone.
          const lIn = lx >= 1 && sub[ly * bw + lx - 1], rIn = lx <= bw - 2 && sub[ly * bw + lx + 1];
          if (!lIn && !rIn) continue;
          anyOrphan = true;
          const srcCi = (ly * bw + (lIn ? lx - 1 : lx + 1)) * 3;
          updates.push([ly, lx, cur[srcCi], cur[srcCi + 1], cur[srcCi + 2]]);
        }
      }
    }
    if (!anyOrphan) break;
    for (const [ly, lx, r, g, b] of updates) {
      const gi = ((y0 + ly) * W + (x0 + lx)) * 4;
      px[gi] = r; px[gi + 1] = g; px[gi + 2] = b;
    }
  }
  return buf;
}

/**
 * Light the object's own edge -- the mark the solve cannot give you.
 *
 * The room is a cool evening kitchen ABOVE, the element is a fire BELOW, so
 * the pan's upper edge takes a cool rim and its lower edge a warm one. Only
 * boundary pixels facing outside the mask vertically (up/down only, same as
 * the Python -- an interior edge between two of the object's own bands isn't
 * a silhouette).
 */
export function rim(buf, mask, up = [120, 132, 168], down = [210, 132, 52], amount = 0.55) {
  const { w, h, px } = buf;
  for (let y = 0; y < h; y++) {
    const yUp = (y - 1 + h) % h;
    const yDn = (y + 1) % h;
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      if (!mask[i]) continue;
      const p = i * 4;
      if (!mask[yUp * w + x]) {
        const k = amount;
        px[p] = clamp(px[p] * (1 - k) + up[0] * k, 0, 255);
        px[p + 1] = clamp(px[p + 1] * (1 - k) + up[1] * k, 0, 255);
        px[p + 2] = clamp(px[p + 2] * (1 - k) + up[2] * k, 0, 255);
      }
      if (!mask[yDn * w + x]) {
        const k = amount * 0.85;
        px[p] = clamp(px[p] * (1 - k) + down[0] * k, 0, 255);
        px[p + 1] = clamp(px[p + 1] * (1 - k) + down[1] * k, 0, 255);
        px[p + 2] = clamp(px[p + 2] * (1 - k) + down[2] * k, 0, 255);
      }
    }
  }
  return buf;
}
