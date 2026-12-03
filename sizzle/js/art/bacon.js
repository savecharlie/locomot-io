// Every rasher is its own rasher, and it cooks like one.
//
// Ivy: "study bacon. the color of it raw and cooked. Get samples. let's
// figure out how to draw it floopy and sticking to the pan and crisping how
// it cooks proceduraly"
//
// The study is in study/BACON.md; every colour below is a k-means cluster off
// a photograph, not a memory. Two findings do all the work here.
//
// A RASHER IS STRIPES. Streaky bacon is three to six ribbons of lean and fat
// running ALONG the strip, uneven and wandering. The old sprite was one pink
// bar with a pale line on it, which is why it never read as bacon.
//
// THE FAT'S ARC IS THE STORY. Raw fat measures (190,183,180) at saturation
// 0.02 -- near-neutral, matte, not cream, not yellow. Rendered, it measures
// (190,106,65) at saturation 0.66. Almost the same brightness; completely
// different colour. White and dull becomes amber and glassy, and that
// transition is the most visible thing bacon does.
//
// The lean goes (128,86,82) dusky mauve to (154,59,28) brick -- MORE
// saturated and slightly lighter, not darker. It stays red rather than grey
// because curing turns myoglobin into nitrosylmyoglobin, and heat turns that
// into nitrosylhemochrome, which survives cooking. Cooked bacon is a browned
// surface over a pigment that stayed red.
//
// The two materials cook on SEPARATE CURVES, which is where the movement
// comes from: fat renders early at a lower threshold and leaves; lean seizes
// later, contracts hard, and does not let go. A strip made of both cannot
// stay flat when only half of it is pulling -- that is the buckle, the direct
// consequence of a mismatch, and also why a cold-pan start gives flat bacon
// (the fat gets out and lubricates before the muscle can seize).
//
// So the life of a rasher, in order: floppy and wet, lying flat to the metal
// -> stuck (protein bonded to steel until there is fat between them) -> fat
// renders and it releases -> the lean seizes and it buckles -> water gone,
// fat gone, the matrix stiffens and holds whatever shape it reached. Floppy
// becomes brittle, and that is the whole animation.

import { rng, clamp } from '../buf.js';

// --- measured, raw -------------------------------------------------------
export const RAW_FAT    = [196.0, 190.0, 187.0]; // sat 0.02: near-neutral, matte
export const RAW_FAT_D  = [168.0, 158.0, 155.0];
export const RAW_LEAN   = [142.0, 110.0, 106.0]; // dusky MAUVE, not pink
export const RAW_LEAN_D = [116.0,  68.0,  64.0];
export const RAW_SEAM   = [ 84.0,  46.0,  40.0];

// --- measured, cooked ------------------------------------------------------
export const CKD_FAT    = [190.0, 106.0,  65.0]; // sat 0.66: AMBER
export const CKD_FAT_H  = [203.0, 150.0, 119.0]; // the gloss on rendered fat
export const CKD_LEAN   = [154.0,  59.0,  28.0]; // sat 0.82: brick
export const CKD_LEAN_D = [ 96.0,  36.0,  18.0];
export const CRISP      = [ 52.0,  19.0,  10.0]; // the thin edges, last to go
export const SPEC       = [227.0, 216.0, 208.0]; // wet highlight

function mixColor(a, b, t) {
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
}

// One rasher's own lean/fat ribbons, along its length. Widths are uneven on
// purpose -- a belly is not a layer cake, and evenly spaced stripes read as a
// barcode rather than as meat.
export function _bands(seed, nHint = null) {
  const r = rng(seed);
  // Three or four, not six. A rasher is only about seven pixels tall here, so
  // six ribbons puts each one at barely a pixel and the strip reads as a
  // barcode. The band structure has to survive the resolution it is drawn at.
  const n = nHint || 3 + Math.floor(r() * 2); // integers(3,5): 3 or 4
  // alternate, starting on either -- a rasher can have fat or lean at its edge
  const fatFirst = Math.floor(r() * 2) === 1;
  const w = [];
  for (let i = 0; i < n; i++) {
    const isFat = (i % 2 === 0) === fatFirst;
    // lean dominates. Streaky bacon is mostly meat by area, and at eight
    // pixels tall an even split reads as a pale ribbon rather than as bacon
    const width = isFat ? 0.40 + r() * (0.75 - 0.40) : 1.0 + r() * (2.1 - 1.0);
    w.push([isFat, width]);
  }
  const tot = w.reduce((sum, [, ww]) => sum + ww, 0);
  const out = [];
  let acc = 0.0;
  for (const [isFat, ww] of w) {
    const lo = acc / tot;
    acc += ww;
    out.push({ fat: isFat, lo, hi: acc / tot, wob: -0.05 + r() * 0.10, ph: r() * 6.28 });
  }
  return out;
}

// One strip: its own bands, its own buckle, its own doneness.
export class Rasher {
  constructor(seed) {
    this.seed = seed | 0;
    const r = rng(this.seed);
    this.bands = _bands(this.seed);
    this.leanFrac = this.bands.filter((b) => !b.fat).reduce((s, b) => s + (b.hi - b.lo), 0);
    this.wave = 9.0 + r() * (14.0 - 9.0);   // buckle wavelength, px
    this.phase = r() * 6.28;
    this.thick = 0.85 + r() * (1.15 - 0.85);
    this.released = false;
  }

  // ---- the two curves ---------------------------------------------------
  // Fat liquefies EARLY and is gone well before the lean is done.
  static renderFat(cook) { return clamp(cook / 0.55, 0, 1); }

  // The lean contracts LATE, and once it starts it goes hard.
  static seizeLean(cook) { return Math.pow(clamp((cook - 0.30) / 0.55, 0, 1), 0.8); }

  // Protein is bonded to steel until there is rendered fat between them. A
  // cook knows this as the only reliable doneness cue there is: it will not
  // lift until it is ready, and then it lifts by itself.
  stuck(cook) { return Rasher.renderFat(cook) < 0.42; }

  // 35-45% for wet-cured, and it is not isotropic -- a rasher loses far more
  // LENGTH than width, because the muscle fibres run lengthwise.
  shrink(cook) {
    const s = Rasher.seizeLean(cook);
    const f = Rasher.renderFat(cook);
    const sx = 1.0 - 0.34 * s * (0.5 + 0.5 * this.leanFrac * 2);
    const sy = 1.0 - 0.13 * s - 0.06 * f;
    return [clamp(sx, 0.55, 1.0), clamp(sy, 0.72, 1.0)];
  }

  // Amplitude follows the MISMATCH, not the temperature. While both are soft
  // it lies flat; while only the lean is pulling it cannot -- so the buckle is
  // driven by how far the lean has seized MINUS how much fat is still there
  // to keep it flexible.
  buckle(cook) {
    const s = Rasher.seizeLean(cook);
    const f = Rasher.renderFat(cook);
    return clamp(s - 0.35 * (1.0 - f), 0, 1) * 2.4 * this.thick;
  }

  // ---- colour -------------------------------------------------------------
  // Colour at (u along, v across) in 0..1. The Python vectorises this over a
  // numpy grid; here it is evaluated one pixel at a time from draw()'s loop,
  // same formula, same argument order.
  // which ribbon is under (u, v): [fat, deep]. Shared by the painted sprite
  // and the material, so the two can never disagree about where the fat is.
  ribbonAt(u, v) {
    let fat = false, deep = false;
    for (const b of this.bands) {
      const lo = b.lo + b.wob * Math.sin(u * 6.28 * 1.4 + b.ph);
      const hi = b.hi + b.wob * Math.sin(u * 6.28 * 1.4 + b.ph + 0.7);
      const m = v >= lo && v < hi;
      if (b.fat) { if (m) fat = true; }
      else if (m && Math.abs(v - (lo + hi) * 0.5) < (hi - lo) * 0.28) deep = true;
    }
    return [fat, deep];
  }

  // `lit`: the colour is going to be LIT by the engine, so the painted wet
  // highlight (SPEC) stays out of it -- gloss is roughness now, not paint.
  shadeAt(u, v, cook, edge, lit = false) {
    const f = Rasher.renderFat(cook);
    const s = Rasher.seizeLean(cook);
    let fat = false, deep = false;
    for (const b of this.bands) {
      const lo = b.lo + b.wob * Math.sin(u * 6.28 * 1.4 + b.ph);
      const hi = b.hi + b.wob * Math.sin(u * 6.28 * 1.4 + b.ph + 0.7);
      const m = v >= lo && v < hi;
      if (b.fat) { if (m) fat = true; }
      else if (m && Math.abs(v - (lo + hi) * 0.5) < (hi - lo) * 0.28) deep = true;
    }
    // fat: white and matte -> amber and glassy. Same brightness, new colour.
    const fc = mixColor(RAW_FAT, CKD_FAT, f);
    const fd = mixColor(RAW_FAT_D, CKD_FAT_H, f);
    // lean: dusky mauve -> brick. It gets MORE saturated, not darker.
    const lc = mixColor(RAW_LEAN, CKD_LEAN, s);
    const ld = mixColor(RAW_LEAN_D, CKD_LEAN_D, s);
    let out = lc;
    if (deep) out = ld;
    if (fat) out = fc;
    // the streak within each fat ribbon, which is what makes it read as fat
    if (fat && Math.sin(v * 90.0 + u * 5.0) > 0.55) out = fd;
    // only the thin EDGES crisp, and only late
    if (edge !== null && edge !== undefined) {
      const k = clamp(edge, 0, 1) * Math.pow(s, 1.6);
      out = mixColor(out, CRISP, k);
    }
    // rendered fat is wet
    if (!lit && f > 0.25 && fat && Math.sin(u * 26.0 + this.phase) > 0.72) {
      out = mixColor(out, SPEC, 0.45 * f);
    }
    return out;
  }
}

// Sweep one rasher into the frame. A strip is a ribbon, so it is drawn as
// one: (u along, v across) inverted analytically rather than stamped from a
// sprite, which is what lets it shrink, buckle and re-colour continuously
// instead of in steps. Returns the boolean mask (Uint8Array, w*h) of pixels
// actually written -- callers (two rashers sharing a pan) intersect it with a
// running `container` to keep one from painting over the other.
export function draw(img, cx, cy, L, W, r, cook, dx = 0.0, dy = 0.0, container = null) {
  const H = img.h, Wd = img.w;
  const full = new Uint8Array(Wd * H);
  const [sx, sy] = r.shrink(cook);
  const halfL = L * 0.5 * sx;
  const halfW = W * 0.5 * sy;
  if (halfL < 1.0 || halfW < 0.6) return full;
  const amp = r.buckle(cook);

  const y0 = Math.max(0, Math.trunc(cy + dy - halfW - amp - 3));
  const y1 = Math.min(H, Math.trunc(cy + dy + halfW + amp + 4));
  const x0 = Math.max(0, Math.trunc(cx + dx - halfL - 2));
  const x1 = Math.min(Wd, Math.trunc(cx + dx + halfL + 3));
  if (y1 <= y0 || x1 <= x0) return full;

  const slack = 0.9 * Math.cos(r.phase * 1.7);
  const twoPiOverWave = (2 * Math.PI) / r.wave;

  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) {
      const t = (x - (cx + dx)) / halfL; // -1..1 along the strip
      const at = Math.abs(t);
      if (at > 1.0) continue;
      // the ends are cut, not moulded -- but a rasher laid in a pan is never
      // a perfect rectangle, so the silhouette narrows a little toward each end
      const taper = 1.0 - 0.30 * Math.pow(clamp((at - 0.72) / 0.28, 0, 1), 1.4);
      const u = (t + 1) * 0.5;
      // the buckle rides on top of a rasher that is not straight even raw --
      // a limp rasher takes up whatever shape it landed in
      const mid = cy + dy
        + slack * Math.sin(t * 2.1 + r.phase)
        + amp * Math.sin(t * halfL * twoPiOverWave + r.phase);
      const vv = (y - mid) / halfW; // -1..1 across
      const avv = Math.abs(vv);
      if (avv > taper) continue;
      const i = y * Wd + x;
      if (container && !container[i]) continue;

      const v01 = (vv + 1) * 0.5;
      // the edges are thinnest, so they crisp first and hardest
      let edge = Math.pow(clamp((avv - 0.62) / 0.38, 0, 1), 1.5);
      edge = Math.max(edge, Math.pow(clamp((at - 0.80) / 0.20, 0, 1), 1.5));
      const rgb = r.shadeAt(u, v01, cook, edge);

      full[i] = 1;
      const p = i * 4;
      img.px[p] = rgb[0]; img.px[p + 1] = rgb[1]; img.px[p + 2] = rgb[2]; img.px[p + 3] = 255;
    }
  }
  return full;
}


/** ONE SEGMENT OF A LAID SLICE, at an angle.
 *
 * A rasher is longer than the pan, so it lays as a FOLDED RIBBON along the path
 * the finger traced (see food.js layAlong) rather than as one straight bar.
 * `draw` above renders a whole slice axis-aligned; this renders a piece of one
 * at an arbitrary angle, so a curve is drawn as many of them.
 *
 * The colour, the bands, the buckle and the shrink all still come from the same
 * Rasher, so a folded slice is the same MEAT as a straight one -- only bent.
 */
export function drawSeg(img, cx, cy, len, wid, angDeg, r, cook, container = null) {
  const a = (angDeg * Math.PI) / 180;
  const ca = Math.cos(a), sa = Math.sin(a);
  const hl = len * 0.5, hw = wid * 0.5;
  const [, sy] = r.shrink(cook);
  const hwc = Math.max(0.8, hw * sy);
  const x0 = Math.max(0, Math.floor(cx - hl - hwc - 2));
  const x1 = Math.min(img.w - 1, Math.ceil(cx + hl + hwc + 2));
  const y0 = Math.max(0, Math.floor(cy - hl - hwc - 2));
  const y1 = Math.min(img.h - 1, Math.ceil(cy + hl + hwc + 2));
  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      const dx = x - cx, dy = y - cy;
      const u = dx * ca + dy * sa;          // along the strip
      const v = -dx * sa + dy * ca;         // across it
      if (Math.abs(u) > hl || Math.abs(v) > hwc) continue;
      if (container && !container[y * img.w + x]) continue;
      // the same shading `draw` uses: u along the strip 0..1, v across 0..1,
      // and the edges crisp first because they are thinnest
      const uu = (u / Math.max(hl, 1e-6)) * 0.5 + 0.5;
      const vv = v / Math.max(hwc, 1e-6);
      const v01 = (vv + 1) * 0.5;
      const edge = Math.pow(Math.max(0, Math.min(1, (Math.abs(vv) - 0.62) / 0.38)), 1.5);
      const rgb = r.shadeAt(uu, v01, cook, edge);
      const p = (y * img.w + x) * 4;
      img.px[p] = rgb[0]; img.px[p + 1] = rgb[1]; img.px[p + 2] = rgb[2]; img.px[p + 3] = 255;
    }
  }
}


// ---------------------------------------------------------------- material
// THE RASHER AS GEOMETRY, SCANNED OFF A GENERATED BELLY.
//
// Ivy, Aug 27 2026: "it's clear ai crap. Nothing artful about it at all" --
// about the sine-stripe version above, which was a formula wearing a bacon
// costume. Then: "DONT try to make it tiny. make it as real as you can at
// whatever size you like and simply scan it" and "no not BUILD. Read the docs.
// we're generating."
//
// So nothing below is drawn. sketch/pork.py builds a pig, squares the belly and
// slices it; sketch/bake_rashers.py writes what the slicer exposed -- eight
// laminates, 512 px long, lean/fat per pixel, thickness per column, grain --
// into assets/rashers.png with substance.py's fry stops beside it. This samples
// that texture 3x3 per game pixel (the scan) and fries it with the stop table:
// myoglobin sets first, fat renders and goes amber-glassy, Maillard darkens
// late, edges crisp; the strain mismatch buckles it and the drying puckers it.
// Colour, height and roughness come out per pixel; the room lights them.
export const ATLAS = { ready: false, w: 0, h: 0, n: 0, data: null, stops: null, colours: null };

/** Load the baked laminates. Browser only (needs a canvas); without it the
 *  material falls back to the sine bands so nothing crashes headless in node. */
export async function loadRashers(pngUrl, jsonUrl) {
  const meta = await (await fetch(jsonUrl)).json();
  const blob = await (await fetch(pngUrl)).blob();
  const bmp = await createImageBitmap(blob);
  const cv = (typeof OffscreenCanvas !== 'undefined') ? new OffscreenCanvas(bmp.width, bmp.height)
           : Object.assign(document.createElement('canvas'), { width: bmp.width, height: bmp.height });
  const ctx = cv.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(bmp, 0, 0);
  ATLAS.data = ctx.getImageData(0, 0, bmp.width, bmp.height).data;
  ATLAS.w = meta.w; ATLAS.h = meta.h; ATLAS.n = meta.n;
  ATLAS.stops = meta.stops; ATLAS.colours = meta.colours; ATLAS.ready = true;
  return ATLAS;
}

/** The fry state at `cook` (0..1.2 of the recipe), interpolated along the
 *  substance.py stops (raw 1 s .. gone 620 s). */
export function fryState(cook) {
  const st = ATLAS.stops, T = 620.0;
  const t = clamp(cook, 0, 1.2) * T;
  let a = st[0], b = st[st.length - 1];
  for (let k = 0; k + 1 < st.length; k++) if (t >= st[k].t && t <= st[k + 1].t) { a = st[k]; b = st[k + 1]; break; }
  if (t > st[st.length - 1].t) a = b;
  const f = a === b ? 0 : (t - a.t) / (b.t - a.t);
  const L = (k) => a[k] + (b[k] - a[k]) * f;
  return { den: L('den'), M: L('M'), rendered: L('rendered'), dried: L('dried'),
           mismatch: L('mismatch'), e_lean: L('e_lean'), e_fat: L('e_fat'), char: L('char') };
}

const mixN = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];

/** pork.py render_rasher's two colour processes, per fry state. */
export function fryColours(st) {
  const C = ATLAS.colours;
  const den = Math.min(st.den, 1);
  let lean = mixN(C.BACON_LEAN, C.BACON_SET, den);
  const b1 = Math.min(st.M * 3.0, 1); lean = mixN(lean, C.BACON_MID, b1);
  const b2 = Math.min(Math.max(st.M - 0.12, 0) * 3.2, 1); lean = mixN(lean, C.BACON_BROWN, b2);
  let fat = mixN(C.FAT, C.FAT_HOT, st.rendered);
  fat = mixN(fat, C.FAT_CRISP, Math.min(st.rendered * 0.75, 1));
  fat = mixN(fat, C.FAT_CRISP, Math.min(st.M * 1.8, 1));
  return { lean, fat, edge: C.BACON_EDGE };
}

export const THICK_PX = 0.8;
const SS = 3;

/** The ply under (along 0..1, v -1..1) for this rasher's laminate: lean 0..1,
 *  averaged over a small window so a ply row of the strip gets its share. */
export function plyAt(r, along, v) {
  if (!ATLAS.ready) return v > 0 ? 1 : 0;
  const row = ((r.seed % ATLAS.n) + ATLAS.n) % ATLAS.n;
  const AW = ATLAS.w, AH = ATLAS.h, D = ATLAS.data;
  const ax = Math.min(AW - 1, Math.max(0, Math.round(along * (AW - 1))));
  const ay0 = Math.round((v * 0.5 + 0.5) * (AH - 1));
  let n = 0, l = 0;
  for (let dy = -3; dy <= 3; dy++) {
    const ay = Math.min(AH - 1, Math.max(0, ay0 + dy));
    const q = ((row * AH + ay) * AW + ax) * 4;
    if (D[q + 3] < 128) continue;
    n++; l += D[q] > 127 ? 1 : 0;
  }
  return n ? l / n : (v > 0 ? 1 : 0);
}

/** The strain table substance.py measured, for the strip's metric. */
export function strainAt(cook) {
  const st = fryState(cook);
  return { lean: st.e_lean, fat: st.e_fat, render: st.rendered };
}

const ELEV_COS = 0.81462;   // cos(35.45 deg): how far up-screen a world height moves a point

/** THE SPINE, PAINTED PER SEGMENT. Ivy's design (sim/strip.js): "render per
 *  segment: screen length foreshortens where it bunches (visible shrink), shade
 *  by height/slope, fat bands + cook ramp, 1px edge dither scaled by cook for
 *  the ragged edge. grease-pop pixels where fat touches the pan." Each segment
 *  is a quad of the strip's width around the spine, foreshortened by the pan's
 *  0.58 and lifted on screen by its height; the laminate is sampled across it
 *  (the scan, 3x3); its colour is that segment's own cook; the height and a
 *  slope-derived normal go to the engine so the room lights the crinkle. */
export function materialSpine(M, cx, cy, strip, r, thickPx, container = null) {
  const K = strip.K, W = strip.width;
  const row = ((r.seed % ATLAS.n) + ATLAS.n) % ATLAS.n, AW = ATLAS.w, AH = ATLAS.h, D = ATLAS.data;
  const scr = (n) => [cx + n[0], cy + n[1] * 0.58 - n[2] * ELEV_COS];
  const nodes = []; for (let k = 0; k < K; k++) nodes.push(strip.node(k));
  let seg0 = 0; const segLen = []; for (let k = 0; k + 1 < K; k++) { const a = nodes[k], b = nodes[k + 1]; segLen.push(Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2])); }
  const total = segLen.reduce((a, b) => a + b, 0) || 1;
  let hash = r.seed * 7919;
  const rnd = () => { hash = (hash * 1103515245 + 12345) % 2147483648; return hash / 2147483648; };
  for (let k = 0; k + 1 < K; k++) {
    const a = nodes[k], b = nodes[k + 1];
    const st = fryState(strip.cook[k]), col = fryColours(st);
    const A = scr(a), B = scr(b);
    // the quad: along the segment on screen, across it by the width, foreshortened by angle
    let tx = B[0] - A[0], ty = B[1] - A[1]; const tl = Math.hypot(tx, ty) || 1e-6; tx /= tl; ty /= tl;
    const fore = 0.58 + 0.42 * Math.abs(tx);            // across is mostly vertical when the strip runs along x
    const turn = strip.turnCos == null ? 1 : strip.turnCos;
    const hw = Math.max(0.6, 0.5 * W * (1 - 0.35 * Math.min(1, strip.cook[k])) * fore * Math.max(0.12, Math.abs(turn)));
    const nx = -ty, ny = tx;
    const x0 = Math.max(0, Math.floor(Math.min(A[0], B[0]) - hw - 1)), x1 = Math.min(M.w - 1, Math.ceil(Math.max(A[0], B[0]) + hw + 1));
    const y0 = Math.max(0, Math.floor(Math.min(A[1], B[1]) - hw - 1)), y1 = Math.min(M.h - 1, Math.ceil(Math.max(A[1], B[1]) + hw + 1));
    const slope = (b[2] - a[2]) / Math.max(segLen[k], 1e-6);       // rising toward the lamp side brightens
    const zmid = 0.5 * (a[2] + b[2]);
    const u0 = seg0 / total, u1 = (seg0 + segLen[k]) / total; seg0 += segLen[k];
    for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
      const i = y * M.w + x;
      if (container && !container[i]) continue;
      let cov = 0, lean = 0, grain = 0, vv = 0;
      for (let sy = 0; sy < SS; sy++) for (let sx = 0; sx < SS; sx++) {
        const px = x + (sx + 0.5) / SS - 0.5, py = y + (sy + 0.5) / SS - 0.5;
        const dx = px - A[0], dy = py - A[1];
        const u = (dx * tx + dy * ty) / tl, v = (dx * nx + dy * ny) / hw;
        if (u < 0 || u > 1 || Math.abs(v) > 1) continue;
        const along = u0 + (u1 - u0) * u;
        const ax = Math.min(AW - 1, Math.max(0, Math.floor(along * (AW - 1))));
        const ay = Math.min(AH - 1, Math.max(0, Math.floor((v * 0.5 + 0.5) * (AH - 1))));
        const q = ((row * AH + ay) * AW + ax) * 4;
        if (D[q + 3] < 128) continue;
        cov++; lean += D[q] > 127 ? 1 : 0; grain += D[q + 2] / 255; vv += v;
      }
      if (!cov) continue;
      // the ragged edge: partial coverage survives raw, and crisps away with cook
      const edgeK = Math.min(1, strip.cook[k]);
      if (cov < SS * SS * (0.5 + 0.35 * edgeK) && rnd() > 0.55 - 0.4 * edgeK) continue;
      if (cov < SS * SS * 0.25) continue;
      lean /= cov; grain /= cov; vv /= cov;
      let rgb = mixN(col.fat, col.lean, lean);
      // the iron face is browner than the top: a strip that turned over shows it
      const showUnder = (strip.face ? 1 : 0) ^ (turn < 0 ? 1 : 0);   // mid-turn the other face is up
      if (showUnder) rgb = mixN(rgb, col.edge, 0.22 * Math.min(1, strip.cook[k] * 1.5));
      const g = 0.90 + 0.18 * grain; rgb = [rgb[0] * g, rgb[1] * g, rgb[2] * g];
      const edge = clamp(1 - Math.abs(vv), 0, 1);
      const crisp = clamp(Math.pow(1 - edge, 2) * Math.min(st.M * 3.6, 1), 0, 1);
      rgb = mixN(rgb, col.edge, crisp * 0.75);
      // the slice's own edge, a touch darker raw too, so it reads as ONE strip
      if (Math.abs(vv) > 0.72) rgb = [rgb[0] * 0.82, rgb[1] * 0.80, rgb[2] * 0.80];
      // shade by height and slope: crests catch the lamp, troughs sit in the pan's shadow
      const shade = clamp(0.82 + 0.10 * zmid + 0.35 * slope, 0.55, 1.35);
      rgb = [Math.min(255, rgb[0] * shade), Math.min(255, rgb[1] * shade), Math.min(255, rgb[2] * shade)];
      const gloss = 0.10 + 0.48 * st.rendered * (1 - Math.min(st.char * 2, 1));
      let rough = lean > 0.5 ? (0.62 - 0.30 * gloss) : (0.70 - 0.85 * gloss);
      rough = clamp(rough + 0.15 * crisp, 0.08, 0.95);
      M.mask[i] = 1;
      M.alb[i * 3] = rgb[0]; M.alb[i * 3 + 1] = rgb[1]; M.alb[i * 3 + 2] = rgb[2];
      M.hgt[i] = Math.max(M.hgt[i], zmid + thickPx * (1 + 0.6 * (1 - Math.abs(vv)))); M.rough[i] = rough;
    }
  }
}

/** grease pops: where rendering fat sits on the steel, a bright fleck now and then (composited, transient) */
export function greasePops(buf, ox, oy, strip, frame) {
  const K = strip.K;
  for (let k = 0; k + 1 < K; k++) {
    const st = fryState(strip.cook[k]);
    if (!strip.contact[k] || st.rendered < 0.25 || st.rendered > 0.95) continue;
    const f = 0.5 * (strip.fat[k] + strip.fat[k + 1]);
    if (((frame * 7919 + k * 104729 + r_seedish(strip)) % 97) / 97 > 0.10 * f) continue;
    const n = strip.node(k);
    const x = Math.round(ox + n[0] + ((frame * 31 + k * 17) % 5) - 2), y = Math.round(oy + n[1] * 0.58 - n[2] * ELEV_COS - 1 - ((frame * 13 + k) % 3));
    if (x < 0 || y < 0 || x >= buf.w || y >= buf.h) continue;
    const i = (y * buf.w + x) * 4; buf.px[i] = 255; buf.px[i + 1] = 236; buf.px[i + 2] = 190; buf.px[i + 3] = 255;
  }
}
const r_seedish = (s) => (s.seedz ? Math.floor(s.seedz[0] * 1000) : 0);

export const ROUGH_FAT_RAW = 0.55, ROUGH_FAT_CKD = 0.12;
export const ROUGH_LEAN_RAW = 0.40, ROUGH_LEAN_CKD = 0.68, ROUGH_CRISP = 0.80;

// the sine-band fallback, kept only so headless node runs without the atlas
export function materialSegBands(M, cx, cy, len, wid, angDeg, r, cook, uOff, container = null) {
  const a = (angDeg * Math.PI) / 180;
  const ca = Math.cos(a), sa = Math.sin(a);
  const hl = len * 0.5, hw = wid * 0.5;
  const [, sy] = r.shrink(cook);
  const hwc = Math.max(0.8, hw * sy);
  const f = Rasher.renderFat(cook), sz = Rasher.seizeLean(cook);
  const amp = r.buckle(cook);
  const x0 = Math.max(0, Math.floor(cx - hl - hwc - 2));
  const x1 = Math.min(M.w - 1, Math.ceil(cx + hl + hwc + 2));
  const y0 = Math.max(0, Math.floor(cy - hl - hwc - 2));
  const y1 = Math.min(M.h - 1, Math.ceil(cy + hl + hwc + 2));
  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      const dx = x - cx, dy = y - cy;
      const u = dx * ca + dy * sa;
      const v = -dx * sa + dy * ca;
      if (Math.abs(u) > hl || Math.abs(v) > hwc) continue;
      const i = y * M.w + x;
      if (container && !container[i]) continue;
      const uu = (u / Math.max(hl, 1e-6)) * 0.5 + 0.5;
      const vv = v / Math.max(hwc, 1e-6);
      const v01 = (vv + 1) * 0.5;
      const edge = Math.pow(Math.max(0, Math.min(1, (Math.abs(vv) - 0.62) / 0.38)), 1.5);
      const rgb = r.shadeAt(uu, v01, cook, edge, true);
      const [fat] = r.ribbonAt(uu, v01);
      // HEIGHT. A thin slab, a little thicker where the fat is raw, and the
      // buckle standing it off the pan along its length (uOff is where this
      // segment starts along the whole slice, so the wave runs through folds).
      const along = uOff + (u + hl);
      const lift = amp * Math.max(0, Math.sin(along * (2 * Math.PI) / r.wave + r.phase));
      const z = THICK_PX * r.thick * (1 - 0.25 * sz) + (fat ? 0.35 * (1 - f) : 0) + lift;
      // ROUGHNESS. Two materials, two curves; the edges crisp.
      let rough = fat ? ROUGH_FAT_RAW + (ROUGH_FAT_CKD - ROUGH_FAT_RAW) * f
                      : ROUGH_LEAN_RAW + (ROUGH_LEAN_CKD - ROUGH_LEAN_RAW) * sz;
      rough += (ROUGH_CRISP - rough) * edge * Math.pow(sz, 1.6);
      M.mask[i] = 1;
      M.alb[i * 3] = rgb[0]; M.alb[i * 3 + 1] = rgb[1]; M.alb[i * 3 + 2] = rgb[2];
      M.hgt[i] = z; M.rough[i] = rough;
    }
  }
}
