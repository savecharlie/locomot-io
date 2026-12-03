// Grated diner hash browns, scanned off a grown potato.
//
// sketch/hashbrown.py grows the potato, shreds it, tosses the pile so depth
// accumulates per pixel, and solves substance.cook() per thickness bracket
// for both faces. sketch/bake_hash.py ships the piles (depth per cell) and
// the cook table; this reads them. A pixel's colour is table[face][t][bracket
// of its depth]: thin edges brown, the tall wet middle stays pale -- the
// crowded-pan mechanism -- and the iron face is the one you see after the
// flip. Nothing is drawn; the pile is the potato's own residue.
import { clamp } from '../buf.js';
export const PILES = { ready: false };

export async function loadHash(pngUrl, jsonUrl) {
  const meta = await (await fetch(jsonUrl)).json();
  const blob = await (await fetch(pngUrl)).blob();
  const bmp = await createImageBitmap(blob);
  const cv = (typeof OffscreenCanvas !== 'undefined') ? new OffscreenCanvas(bmp.width, bmp.height)
           : Object.assign(document.createElement('canvas'), { width: bmp.width, height: bmp.height });
  const ctx = cv.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(bmp, 0, 0);
  Object.assign(PILES, meta, { data: ctx.getImageData(0, 0, bmp.width, bmp.height).data, ready: true });
  return PILES;
}

const mix = (a, b, k) => [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k, a[2] + (b[2] - a[2]) * k];

/** colour of a face at `t` seconds for a depth bracket, interpolated in time */
export function faceColour(face, t, bracket) {
  const T = PILES.cook.times, rows = PILES.cook.faces[face];
  let i = 0; while (i + 1 < T.length && T[i + 1] <= t) i++;
  const j = Math.min(T.length - 1, i + 1), f = j === i ? 0 : clamp((t - T[i]) / (T[j] - T[i]), 0, 1);
  return mix(rows[i][bracket], rows[j][bracket], f);
}

/** depth in mm at pile cell (u, v) in 0..1 of the pile's box, bilinear */
export function depthAt(seed, u, v) {
  const P = PILES, row = ((seed % P.n) + P.n) % P.n, W = P.w, H = P.h;
  const fx = u * (W - 1), fy = v * (H - 1); const x = Math.floor(fx), y = Math.floor(fy);
  if (x < 0 || y < 0 || x + 1 >= W || y + 1 >= H) return 0;
  const at = (xx, yy) => P.data[((row * H + yy) * W + xx) * 4] / 255 * P.max_mm;
  const a = fx - x, b = fy - y;
  return at(x, y) * (1 - a) * (1 - b) + at(x + 1, y) * a * (1 - b) + at(x, y + 1) * (1 - a) * b + at(x + 1, y + 1) * a * b;
}

export function tintAt(seed, u, v) {
  const P = PILES, row = ((seed % P.n) + P.n) % P.n, W = P.w, H = P.h;
  const x = Math.min(W - 1, Math.max(0, Math.round(u * (W - 1)))), y = Math.min(H - 1, Math.max(0, Math.round(v * (H - 1))));
  return (P.data[((row * H + y) * W + x) * 4 + 1] - 128) / 4;
}

const PX_PER_MM = 0.2435;

/** the pile as geometry into M, centred at (cx, cy) in sprite px, plate y foreshortened */
/** THE PILE IS LIVE. `grating` is a sim/grate.js Grating: its depth field is
 *  the potato that was actually shredded into this pan, under the finger.
 *  The cook table (baked) still colours each pixel by its own thickness. */
export function materialLive(M, cx, cy, grating, tTop, tIron, turned, burn, container = null) {
  const P = PILES; if (!P.ready || !grating) return false;
  const R = grating.R;
  const x0 = Math.max(0, Math.floor(cx - R - 1)), x1 = Math.min(M.w - 1, Math.ceil(cx + R + 1));
  const y0 = Math.max(0, Math.floor(cy - R * 0.58 - 1)), y1 = Math.min(M.h - 1, Math.ceil(cy + R * 0.58 + 1));
  const br = P.cook.brackets, tint0 = grating.potato.tint[0] || 0;
  let any = false;
  for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
    const i = y * M.w + x;
    if (container && !container[i]) continue;
    const X = x - cx, Y = (y - cy) / 0.58;
    const d = grating.depthAt(X, Y); if (d < 0.6) continue;
    let b = 0; while (b + 1 < br.length && d > br[b]) b++;
    let rgb = turned ? faceColour('pan', tIron, b) : faceColour('air', tTop, b);
    if (turned && burn > 0) rgb = mix(rgb, P.cook.burnt_pan[b], clamp(burn * 1.5, 0, 1));
    rgb = [rgb[0] + tint0, rgb[1] + tint0 * 0.8, rgb[2] + tint0 * 0.5];
    const grain = ((x * 7 + y * 13 + grating.seed * 5) % 5) / 5 - 0.4;
    M.mask[i] = 1; any = true;
    M.alb[i * 3] = clamp(rgb[0], 0, 255); M.alb[i * 3 + 1] = clamp(rgb[1], 0, 255); M.alb[i * 3 + 2] = clamp(rgb[2], 0, 255);
    M.hgt[i] = d * PX_PER_MM + grain * 0.35;
    const dry = clamp(tTop / 300, 0, 1);
    M.rough[i] = turned ? 0.45 : 0.55 + 0.25 * dry;
  }
  return any;
}

export function material(M, cx, cy, seed, tTop, tIron, turned, burn, container = null) {
  const P = PILES; if (!P.ready) return false;
  const pw = P.w / P.res, ph = P.h / P.res;                 // pile box in game px (plate)
  const x0 = Math.max(0, Math.floor(cx - pw / 2 - 1)), x1 = Math.min(M.w - 1, Math.ceil(cx + pw / 2 + 1));
  const y0 = Math.max(0, Math.floor(cy - ph * 0.58 / 2 - 1)), y1 = Math.min(M.h - 1, Math.ceil(cy + ph * 0.58 / 2 + 1));
  const br = P.cook.brackets;
  let any = false;
  for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
    const i = y * M.w + x;
    if (container && !container[i]) continue;
    const u = (x - cx) / pw + 0.5, v = ((y - cy) / 0.58) / ph + 0.5;
    if (u < 0 || u > 1 || v < 0 || v > 1) continue;
    const d = depthAt(seed, u, v); if (d < 0.6) continue;
    let b = 0; while (b + 1 < br.length && d > br[b]) b++;
    // the face you see: the top (air) while it cooks; the iron face after a flip
    let rgb = turned ? faceColour('pan', tIron, b) : faceColour('air', tTop, b);
    if (turned && burn > 0) rgb = mix(rgb, P.cook.burnt_pan[b], clamp(burn * 1.5, 0, 1));
    const tint = tintAt(seed, u, v); rgb = [rgb[0] + tint, rgb[1] + tint * 0.8, rgb[2] + tint * 0.5];
    // a shred's own crown: the top of the pile is rougher terrain than its depth says
    const grain = ((x * 7 + y * 13 + seed * 5) % 5) / 5 - 0.4;
    M.mask[i] = 1; any = true;
    M.alb[i * 3] = clamp(rgb[0], 0, 255); M.alb[i * 3 + 1] = clamp(rgb[1], 0, 255); M.alb[i * 3 + 2] = clamp(rgb[2], 0, 255);
    M.hgt[i] = d * PX_PER_MM + grain * 0.35;
    // wet and pale is matte-damp; a dried crust is dry-matte; the iron face has fat on it
    const dry = clamp(tTop / 300, 0, 1);
    M.rough[i] = turned ? 0.45 : 0.55 + 0.25 * dry;
  }
  return any;
}
