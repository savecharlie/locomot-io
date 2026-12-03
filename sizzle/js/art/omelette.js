// THE OMELETTE AS GEOMETRY -- phase 1 of OMELETTE.md: it pours, spreads to the
// rim, sets, and browns. Ivy: "omelet is hold to pour eggs, flip to stir, peel
// and fold all with doneness checks." The stir, the cheese and the fold are
// the later phases; this is the body they act on.
//
// One disc, the pancake's jittered outline (a different one every pour), a
// flat top with a rounded edge, thickness from the volume poured. Beaten egg
// goes in glossy and pale; as it sets it turns matte and yellow and puffs a
// little; brownness toasts the rim first (an omelette browns from its edge
// inward on the iron). Burn is the char pass in food.js, like every dish.
import { outline } from './pancake.js';
import { clamp } from '../buf.js';

const RAW = [242, 222, 168];     // beaten egg, wet, pale
const SET = [252, 224, 92];      // set, matte, a real yellow
const EDGE = [186, 126, 48];     // toasted rim
const mix = (a, b, k) => [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k, a[2] + (b[2] - a[2]) * k];

/** paint the omelette into material M. spread 0..1 of the rim, thick >= 1 (vs a
 *  normal pour), setness/brownness 0..1. Returns whether anything was written. */
export function material(M, cx, cy, rx, ry, seed, spread, thick, setness, brownness, container = null, act = {}) {
  const stir = act.stir || 0, swirl = Math.max(0, 0.7 - (act.stirT ?? 9)) / 0.7, tears = act.tears || null;
  const cheese = act.cheese || null, melt = act.melt || 0;
  const fold = act.fold || null, folding = act.folding || null;
  const UNDER = mix(EDGE, [148, 94, 40], 0.3 + 0.6 * clamp(brownness, 0, 1));    // the iron face, once folded over
  if (spread <= 0.01) return false;
  const pts = outline(seed, 96);
  // the outline as a radius-by-angle table
  const N = pts.length, rad = new Float64Array(N);
  for (let i = 0; i < N; i++) rad[i] = Math.hypot(pts[i][0], pts[i][1]);
  const set = clamp(setness, 0, 1), br = clamp(brownness, 0, 1);
  // A STREAM, LIKE THE PANCAKES (Ivy: "make it a stream like the pancakes").
  // Beaten egg arrives as a FLAT puddle under the stream's landing point, not a
  // lit dome popping in -- the dome's rim caught the burner and read as an
  // orange ring. Flat while it pours, then it rises as it sets and puffs.
  const pouring = act.pouring != null;
  const T = 1.9 * thick * (1 + 0.3 * set) * (pouring ? 0.15 : 0.15 + 0.85 * clamp(set * 1.5, 0, 1));
  cy = cy - ry * 0.15 * (1 - spread);                              // the puddle starts where the stream lands
  const x0 = Math.max(0, Math.floor(cx - rx - 2)), x1 = Math.min(M.w - 1, Math.ceil(cx + rx + 2));
  const y0 = Math.max(0, Math.floor(cy - ry - 2)), y1 = Math.min(M.h - 1, Math.ceil(cy + ry + 2));
  let any = false;
  for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
    const i = y * M.w + x;
    if (container && !container[i]) continue;
    const X = (x - cx) / rx, Y = (y - cy) / ry;
    const r = Math.hypot(X, Y); if (r < 1e-6) { /* centre */ }
    const a = Math.atan2(Y, X), k = ((a / (2 * Math.PI) + 1) % 1) * N;
    const k0 = k | 0, kf = k - k0, edgeR = (rad[k0] * (1 - kf) + rad[(k0 + 1) % N] * kf) * spread;
    let u = r / edgeR;
    // THE FOLD: pixels past the line on the flap's side have MOVED -- their mirror
    // lands on the other side, on top, showing the browned underside
    let flapH = 0, flapCol = null, nose = 0, own = u <= 1.0;
    if (fold) {
      const s = fold.side, L = fold.line;
      if (s * X > s * L) own = false;                                   // gone: it is the flap now
      const Xm = 2 * L - X;                                             // where this pixel's flap came from
      if (s * Xm > s * L) {
        const rm = Math.hypot(Xm, Y), am = Math.atan2(Y, Xm), km = ((am / (2 * Math.PI) + 1) % 1) * N;
        const k0m = km | 0, kfm = km - k0m, edgeM = (rad[k0m] * (1 - kfm) + rad[(k0m + 1) % N] * kfm) * spread;
        const um = rm / edgeM;
        if (um <= 1.0) {
          const rimM = clamp((1 - um) / 0.22, 0, 1);
          flapH = T * Math.sqrt(rimM * (2 - rimM)); flapCol = UNDER;
          // a fold is not a cut: the nose bulges past the line and rounds off
          const dn = Math.abs(X - L) * rx; if (dn < T * 1.2) nose = T * 0.6 * Math.sqrt(Math.max(0, 1 - (dn / (T * 1.2)) ** 2));
        }
      } else if (own && Math.abs(X - L) * rx < T * 1.2) {                  // the nose on the omelette's own side of the line
        const dn = Math.abs(X - L) * rx; nose = T * 0.6 * Math.sqrt(Math.max(0, 1 - (dn / (T * 1.2)) ** 2)); flapCol = UNDER;
      }
    }
    if (!own && !flapCol) continue;
    if (!own) u = 1.0;
    // a TEAR: a hole ripped out where the throw landed on set egg
    if (tears) { let hole = false; for (const [ta, tr, ts] of tears) { const hx = Math.cos(ta) * tr, hy = Math.sin(ta) * tr; if (Math.hypot(X - hx, (Y - hy)) < ts * (0.8 + 0.4 * Math.sin(a * 5 + seed))) { hole = true; break; } } if (hole) continue; }
    // a flat top, a rounded edge: height falls over the outer fifth
    const rim = clamp((1 - u) / 0.22, 0, 1); let h = own ? T * Math.sqrt(rim * (2 - rim)) : 0;
    const col0 = () => mix(RAW, SET, set);
    let col = col0();
    // the PEEL while it is held: the end lifts, then travels with the finger
    if (folding && own) {
      const s = folding.side, edge = s * 0.95, tip = folding.tip, L = 0.5 * (edge + tip);
      if (folding.peel < 1 || s * tip > s * edge - 0.02) {          // lifting: the last fifth of the flap side rises
        const band = 0.35; const dd = (s * X - (0.95 - band)) / band;
        if (dd > 0) { h += folding.peel * T * 2.6 * dd; if (dd > 0.5) flapCol = mix(col0(), UNDER, folding.peel * (dd - 0.5) * 2); }   // the curl shows its underside
      } else if (s * X > s * L) { own = false; h = 0; }              // travelling: mirrored below
    }
    if (folding && folding.peel >= 1 && !own) {
      const s = folding.side, edge = s * 0.95, L = 0.5 * (edge + folding.tip), Xm = 2 * L - X;
      if (s * Xm > s * L && Math.hypot(Xm, Y) <= 1.0) { flapH = T * 1.1; flapCol = UNDER; }
      else if (nose <= 0) continue;
    }
    const toast = br * clamp((u - 0.55) / 0.45, 0, 1);            // browns from the rim in
    col = mix(col, EDGE, toast * 0.9);
    // CURDS come from the stir: an unstirred omelette sets smooth; a stirred one
    // is lumpy, and while the whisk is in it the lumps ride a spiral
    const ang = a + swirl * 2.5 * (1 - u), rr = r * rx;
    const gx = Math.round(cx + Math.cos(ang) * rr), gy = Math.round(cy + Math.sin(ang) * rr * (ry / rx));
    const grain = (((gx * 5 + gy * 11 + seed * 3) % 7) / 7 - 0.43) * (0.35 + 0.65 * stir);   // curd, once set
    const curd = stir * set * (0.6 + 0.4 * Math.sin(gx * 0.9 + gy * 1.3 + seed));
    M.mask[i] = 1; any = true;
    M.alb[i * 3] = clamp(col[0] + grain * 14 * set, 0, 255); M.alb[i * 3 + 1] = clamp(col[1] + grain * 14 * set, 0, 255); M.alb[i * 3 + 2] = clamp(col[2] + grain * 9 * set, 0, 255);
    M.hgt[i] = h * (1 + 0.25 * stir) + grain * 0.6 * set + curd * 0.5 + swirl * 0.5 * Math.sin(ang * 3 + rr * 0.8) + flapH + nose;
    if (flapCol) { col = flapCol; }
    M.rough[i] = 0.22 + 0.42 * set + 0.1 * toast;                 // wet gloss -> matte
    if (flapCol) { M.alb[i * 3] = col[0] + grain * 8; M.alb[i * 3 + 1] = col[1] + grain * 8; M.alb[i * 3 + 2] = col[2] + grain * 5; M.rough[i] = 0.7; }
    if (fold && fold.cracked && flapCol && Math.abs(X - fold.line) * rx < 1.2 && Math.abs(Y) < 0.9) { M.alb[i * 3] = 92; M.alb[i * 3 + 1] = 62; M.alb[i * 3 + 2] = 30; M.hgt[i] -= T * 0.5; }   // the crack, along the line
    // CHEESE on top: grated shreds sit raised and pale; on the melt clock they
    // slump flat, go glossy and deepen to melted cheddar
    if (cheese && !flapCol) {
      const d = cheese.depthAt(x - cx, (y - cy) / (ry / rx));
      if (d > 0.35 * (1 - 0.6 * melt)) {                        // melting, it spreads: thinner cheese still counts
        const k = clamp(d / 2.2, 0, 1);
        const shred = [244, 156, 62], molten = [232, 138, 44];    // cheddar: orange against the egg
        const cc = mix(shred, molten, melt);
        M.alb[i * 3] = cc[0] - 10 * (1 - k); M.alb[i * 3 + 1] = cc[1] - 12 * (1 - k); M.alb[i * 3 + 2] = cc[2];
        M.hgt[i] += d * 0.7 * (1 - 0.8 * melt) + 0.2 * melt;
        M.rough[i] = 0.62 - 0.46 * melt;
      }
    }
  }
  return any;
}
