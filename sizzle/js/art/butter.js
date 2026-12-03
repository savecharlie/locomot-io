// Ported from butter.py -- a pat of butter, doing what a pat of butter does.
//
// Ivy: "the egg can get a pat of butter in the pan that sizzles and settles.
// the pancake can get a pat of butter that starts to melt right before it
// gets served." Same melt curve, opposite ends of the cook -- `hot` in step()
// is what makes butter-in-a-hot-pan fast and butter-on-a-warm-pancake slow.
//
// What a pat actually does, in order (from the Python docstring):
//   1. lands as a solid corner, brighter on top than at the sides
//   2. the BOTTOM goes first -- height collapses before the footprint
//      spreads, so for a moment it's a squat wedge in its own puddle
//   3. FOAMS at the edge -- water boiling out, loudest in the middle of the melt
//   4. the puddle spreads, thins, opaque pale yellow -> clear golden film
//   5. on a hot pan the solids brown at the edges; on a pancake they never get there
//
// This module has no PIL to lean on, so the small rasterizers at the bottom
// (ellipseMask/erode) are a from-scratch stand-in for PIL's ellipse fill and
// the Python's np.roll-based _erode. They are NOT pixel-exact against PIL --
// per PORT_CONTRACT the test here checks SHAPE (footprint growing, height
// falling), not exact pixels, and shapeAt() below is the part that actually
// carries that claim: it's pure arithmetic, ported line-for-line from the
// Python's draw(), with no rasterization or randomness involved at all.

import { clamp, rng } from '../buf.js';

export const SOLID_TOP = [255.0, 238.0, 168.0];   // a cut face, catching the light
export const SOLID     = [243.0, 214.0, 122.0];
export const SOLID_D   = [214.0, 176.0,  86.0];   // its shaded side
export const MELT      = [248.0, 202.0,  92.0];   // the puddle, still opaque
export const CLEAR     = [236.0, 176.0,  62.0];   // thinned to a film
export const FOAM      = [255.0, 250.0, 214.0];
export const BROWNED   = [176.0, 118.0,  48.0];

/**
 * The pat's geometry at a given melt (0..1), independent of drawing.
 *
 * Kept as its own function (the Python computes these inline inside draw())
 * so the footprint/height claim can be checked directly: `w`,`h` are the
 * puddle ellipse's half-extents (the footprint) and `lift` is how much the
 * solid corner still stands proud (the height). Pure arithmetic, no
 * rasterization -- same names as the Python's own locals.
 */
export function shapeAt(melt, R) {
  const m = clamp(melt, 0, 1);
  // height collapses BEFORE the footprint spreads -- a pat slumps into its
  // own puddle rather than growing outward like a balloon
  const slump = clamp(m / 0.45, 0, 1);
  const spread = clamp((m - 0.20) / 0.80, 0, 1);
  const w = R * (0.30 + 0.72 * spread);
  const h = w * (0.62 + 0.30 * spread);
  const lift = R * 0.26 * (1.0 - slump);          // how proud it still stands
  // A pat loses HEIGHT and keeps its footprint -- it slumps, it does not
  // shrink. Scaling both together made it dwindle like an ice cube instead
  // of collapsing like butter.
  const sw = R * 0.34 + R * 0.10 * spread;
  const sh = sw * 0.72 * (1.0 - 0.78 * slump);
  return { slump, spread, w, h, lift, sw, sh };
}

// --- tiny from-scratch rasterizers (no PIL here; see file header) ---------

function ellipseMask(W, H, x0, y0, x1, y1) {
  const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
  const rx = Math.max(Math.abs(x1 - x0) / 2, 1e-6);
  const ry = Math.max(Math.abs(y1 - y0) / 2, 1e-6);
  const m = new Uint8Array(W * H);
  const yMin = Math.max(0, Math.floor(Math.min(y0, y1)));
  const yMax = Math.min(H - 1, Math.ceil(Math.max(y0, y1)));
  const xMin = Math.max(0, Math.floor(Math.min(x0, x1)));
  const xMax = Math.min(W - 1, Math.ceil(Math.max(x0, x1)));
  for (let y = yMin; y <= yMax; y++) {
    const dy = (y + 0.5 - cy) / ry;
    const dy2 = dy * dy;
    if (dy2 > 1.0) continue;
    for (let x = xMin; x <= xMax; x++) {
      const dx = (x + 0.5 - cx) / rx;
      if (dx * dx + dy2 <= 1.0) m[y * W + x] = 1;
    }
  }
  return m;
}

// matches the Python's _erode: AND with the four axis-rolled (wraparound) copies
function erode(mask, W, H, n = 1) {
  let out = mask;
  for (let it = 0; it < n; it++) {
    const next = new Uint8Array(W * H);
    for (let y = 0; y < H; y++) {
      const yu = (y - 1 + H) % H, yd = (y + 1) % H;
      for (let x = 0; x < W; x++) {
        const xl = (x - 1 + W) % W, xr = (x + 1) % W;
        const i = y * W + x;
        next[i] = out[i] & out[yu * W + x] & out[yd * W + x] & out[y * W + xl] & out[y * W + xr];
      }
    }
    out = next;
  }
  return out;
}

function andMask(m, extra) {
  if (!extra) return;
  for (let i = 0; i < m.length; i++) m[i] = (m[i] && extra[i]) ? 1 : 0;
}

function anyTrue(m) {
  for (let i = 0; i < m.length; i++) if (m[i]) return true;
  return false;
}

function blendMaskColor(px, mask, col, a) {
  for (let i = 0; i < mask.length; i++) {
    if (!mask[i]) continue;
    const p = i * 4;
    px[p] = px[p] * (1 - a) + col[0] * a;
    px[p + 1] = px[p + 1] * (1 - a) + col[1] * a;
    px[p + 2] = px[p + 2] * (1 - a) + col[2] * a;
  }
}

function setMaskColor(px, mask, col) {
  for (let i = 0; i < mask.length; i++) {
    if (!mask[i]) continue;
    const p = i * 4;
    px[p] = col[0]; px[p + 1] = col[1]; px[p + 2] = col[2];
  }
}

function choiceNoReplace(rndFn, poolSize, n) {
  const idx = Array.from({ length: poolSize }, (_, i) => i);
  const take = Math.min(n, poolSize);
  for (let i = 0; i < take; i++) {
    const j = i + Math.floor(rndFn() * (poolSize - i));
    const t = idx[i]; idx[i] = idx[j]; idx[j] = t;
  }
  return idx.slice(0, take);
}

/** One pat. `melt` runs 0 (just cut) to 1 (a film of fat). */
export class Pat {
  constructor(seed, rate = 0.22) {
    const r = rng(seed >>> 0);
    this.melt = 0.0;
    this.rate = rate;
    this.seed = seed >>> 0;
    this.ox = -0.16 + r() * 0.32;    // where it was dropped
    this.oy = -0.12 + r() * 0.24;
    this.tilt = -0.5 + r() * 1.0;    // a cut cube lands askew
    this.run = r() * 6.28;           // which way the puddle runs
    this.gone = false;
  }

  /** `hot` scales the melt: a pan is hot, a finished pancake is warm. */
  step(dt, hot = 1.0) {
    if (this.melt < 1.0) this.melt = Math.min(1.0, this.melt + dt * this.rate * hot);
    if (this.melt >= 1.0) this.gone = true;
  }

  // the foam is loudest in the middle of the melt, not at either end
  foaming() {
    const m = this.melt;
    return clamp(1.0 - Math.abs(m - 0.42) / 0.34, 0, 1);
  }

  /** R is the pat's size at full spread, in pixels. */
  draw(buf, cx, cy, R, brown = 0.0, mask = null) {
    const m = clamp(this.melt, 0, 1);
    if (m >= 0.995) return;
    const { w: W, h: H, px } = buf;
    const pxc = cx + this.ox * R;
    const pyc = cy + this.oy * R;
    const { slump, spread, w, h, lift, sw, sh } = shapeAt(m, R);

    // the puddle runs slightly downhill from where it landed
    const rx_ = pxc + Math.cos(this.run) * R * 0.16 * spread;
    const ry_ = pyc + Math.sin(this.run) * R * 0.10 * spread;

    const pool = ellipseMask(W, H, rx_ - w, ry_ - h, rx_ + w, ry_ + h);
    andMask(pool, mask);
    if (!anyTrue(pool)) return;

    // opaque pale yellow early, a clear golden film late
    const col = [MELT[0] * (1 - spread) + CLEAR[0] * spread,
                 MELT[1] * (1 - spread) + CLEAR[1] * spread,
                 MELT[2] * (1 - spread) + CLEAR[2] * spread];
    const a = 0.92 - 0.60 * spread;
    blendMaskColor(px, pool, col, a);

    if (brown > 0.02) {
      const inner = erode(pool, W, H, 1);
      const k = clamp(brown, 0, 1) * spread * 0.7;
      for (let i = 0; i < pool.length; i++) {
        if (pool[i] && !inner[i]) {
          const p = i * 4;
          px[p] = px[p] * (1 - k) + BROWNED[0] * k;
          px[p + 1] = px[p + 1] * (1 - k) + BROWNED[1] * k;
          px[p + 2] = px[p + 2] * (1 - k) + BROWNED[2] * k;
        }
      }
    }

    // --- FOAM. The water boiling out, which is the sizzle you hear. Drawn
    // into the pool BEFORE the solid corner below, so that (matching the
    // Python's write-back order: img[pool]=out[pool] then img[solid]=
    // out[solid]) a solid corner sitting on the puddle hides any foam
    // beneath it rather than the reverse.
    const f = this.foaming();
    if (f > 0.05) {
      const inner = erode(pool, W, H, 1);
      const ring = [];
      for (let i = 0; i < pool.length; i++) if (pool[i] && !inner[i]) ring.push(i);
      if (ring.length) {
        const rr = rng((this.seed + Math.floor(m * 40)) >>> 0);
        const n = Math.floor(2 + 12 * f);
        const picks = choiceNoReplace(rr, ring.length, n);
        for (const pi of picks) {
          const p = ring[pi] * 4;
          px[p] = FOAM[0]; px[p + 1] = FOAM[1]; px[p + 2] = FOAM[2];
        }
      }
    }

    // --- the solid corner, while there still is one
    if (slump < 0.985) {
      const sy = pyc - lift;
      const solid = ellipseMask(W, H, pxc - sw, sy - sh, pxc + sw, sy + sh);
      andMask(solid, mask);
      setMaskColor(px, solid, SOLID);

      // a cut face is flat and bright; the side of it is not
      const top = ellipseMask(W, H, pxc - sw * 0.66, sy - sh * 0.95, pxc + sw * 0.66, sy + sh * 0.10);
      const topCol = [SOLID_TOP[0] * (1 - slump * 0.5) + SOLID[0] * (slump * 0.5),
                      SOLID_TOP[1] * (1 - slump * 0.5) + SOLID[1] * (slump * 0.5),
                      SOLID_TOP[2] * (1 - slump * 0.5) + SOLID[2] * (slump * 0.5)];
      for (let i = 0; i < top.length; i++) if (top[i] && solid[i]) {
        const p = i * 4; px[p] = topCol[0]; px[p + 1] = topCol[1]; px[p + 2] = topCol[2];
      }

      const solidInner = erode(solid, W, H, 1);
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          const i = y * W + x;
          if (solid[i] && !solidInner[i] && y > sy) {
            const p = i * 4; px[p] = SOLID_D[0]; px[p + 1] = SOLID_D[1]; px[p + 2] = SOLID_D[2];
          }
        }
      }
    }
  }
}
