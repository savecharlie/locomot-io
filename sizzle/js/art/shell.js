// Ported from shell.py -- the egg shell cracking.
//
// Ivy: "and the shell crack. thats on the list too. Its the little things."
// Nothing arrives in a kitchen, everything is PUT there -- an egg simply
// appearing in the pan is the moment a level loses its diner.
//
// The whole event is under a second (DUR) and it is four beats, from the
// Python docstring:
//   1. the shell comes down over the pan, whole, held
//   2. it BREAKS -- the two halves tip apart around the crack line
//   3. the contents drop out: a blob with a trailing thread of white, because
//      raw white is stringy and doesn't let go cleanly
//   4. the halves lift away, still rotating -- a shell that opens and holds
//      still reads as a pair of doors; one that keeps turning reads as two
//      pieces of something that just broke
//
// No PIL here, so fillPolygon/ellipseMask/erode are from-scratch stand-ins
// (see butter.js for the same trade). Per PORT_CONTRACT the test checks
// SHAPE and TIMING (the sequence's total duration), not exact pixels.

import { clamp, rng } from '../buf.js';

export const SHELL      = [246.0, 238.0, 222.0];   // the outside, matte
export const SHELL_D    = [206.0, 194.0, 176.0];
export const SHELL_IN   = [176.0, 162.0, 148.0];   // the wet inside of a half
export const YOLK       = [255.0, 176.0,  22.0];
export const WHITE      = [214.0, 216.0, 226.0];

export const DUR = 0.62;
// Where in the sequence a HELD shell sits: descended, still closed. Anything
// past 0.26 has already started opening.
// STRICTLY BELOW 0.26, which is where the halves start to part. At 0.30 the
// held shell has a notch out of its middle and reads as already broken --
// which is the one thing it must not look like, since not-yet-cracked is the
// entire state it is communicating.
export const HOLD_P = 0.24;

// --- tiny from-scratch rasterizers -----------------------------------------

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

// even-odd scanline fill of a closed polygon, pts = [[x,y], ...]
function fillPolygon(mask, W, H, pts) {
  const n = pts.length;
  let minY = Infinity, maxY = -Infinity;
  for (const [, y] of pts) { if (y < minY) minY = y; if (y > maxY) maxY = y; }
  const y0 = Math.max(0, Math.floor(minY));
  const y1 = Math.min(H - 1, Math.ceil(maxY));
  for (let y = y0; y <= y1; y++) {
    const yc = y + 0.5;
    const xs = [];
    for (let i = 0; i < n; i++) {
      const [x1, py1] = pts[i];
      const [x2, py2] = pts[(i + 1) % n];
      if ((py1 <= yc && py2 > yc) || (py2 <= yc && py1 > yc)) {
        const t = (yc - py1) / (py2 - py1);
        xs.push(x1 + t * (x2 - x1));
      }
    }
    xs.sort((a, b) => a - b);
    for (let i = 0; i + 1 < xs.length; i += 2) {
      const xa = Math.max(0, Math.round(xs[i]));
      const xb = Math.min(W - 1, Math.round(xs[i + 1]) - 1);
      for (let x = xa; x <= xb; x++) mask[y * W + x] = 1;
    }
  }
}

function drawLine(mask, W, H, x1, y1, x2, y2) {
  x1 = Math.round(x1); y1 = Math.round(y1); x2 = Math.round(x2); y2 = Math.round(y2);
  if (x1 === x2) {
    const x = x1, ylo = Math.min(y1, y2), yhi = Math.max(y1, y2);
    for (let y = ylo; y <= yhi; y++) if (y >= 0 && y < H && x >= 0 && x < W) mask[y * W + x] = 1;
    return;
  }
  const dx = Math.abs(x2 - x1), sx = x1 < x2 ? 1 : -1;
  const dy = -Math.abs(y2 - y1), sy = y1 < y2 ? 1 : -1;
  let err = dx + dy, x = x1, y = y1;
  for (;;) {
    if (x >= 0 && x < W && y >= 0 && y < H) mask[y * W + x] = 1;
    if (x === x2 && y === y2) break;
    const e2 = 2 * err;
    if (e2 >= dy) { err += dy; x += sx; }
    if (e2 <= dx) { err += dx; y += sy; }
  }
}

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

function anyTrue(m) { for (let i = 0; i < m.length; i++) if (m[i]) return true; return false; }

function setMaskColor(px, mask, col) {
  for (let i = 0; i < mask.length; i++) {
    if (!mask[i]) continue;
    const p = i * 4;
    px[p] = col[0]; px[p + 1] = col[1]; px[p + 2] = col[2];
  }
}

export class Crack {
  constructor(seed = 0) {
    const r = rng(seed >>> 0);
    this.t = 0.0;
    this.done = false;
    this.lean = -0.35 + r() * 0.70;    // not held perfectly level
    this.spin = 0.8 + r() * 0.5;
    this.side = r() < 0.5 ? 1.0 : -1.0;
  }

  step(dt) {
    this.t += dt;
    if (this.t >= DUR) this.done = true;
  }

  /** The shell HELD over the pan, whole, before you commit.
   *
   * Ivy: "the egg cracking mini game is the uncracked shell moves left and
   * right over the pan and you have to tap again when it's centered or physics
   * happens."
   *
   * This is beat one of the same animation, pinned. It is not a second sprite:
   * a held shell that did not match the one that breaks would read as a swap,
   * and the whole point of the crack is that nothing in a kitchen APPEARS --
   * everything is put there by a hand.
   */
  drawHeld(buf, cx, cy, R, glow = 1.0) {
    const before = buf.px.slice();
    this._paint(buf, cx, cy, R, HOLD_P);
    // SHADE IT. _paint fills the shell flat, because the crack animation is
    // over in 0.62s and flat is fine at that speed. A HELD shell is the thing
    // the player stares at while they aim, and a flat white oval is a blob.
    //
    // Two lights, and they are the two lights this whole game has: the cool
    // room from above, and the burner directly underneath. An egg held over a
    // lit ring catches the fire on its belly -- which also happens to tell you
    // the burner is on, without a single icon.
    const { w: W, h: H, px } = buf;
    let y0 = H, y1 = -1;
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const i = (y * W + x) * 4;
      if (px[i] !== before[i] || px[i + 1] !== before[i + 1] || px[i + 2] !== before[i + 2]) {
        if (y < y0) y0 = y;
        if (y > y1) y1 = y;
      }
    }
    if (y1 < y0) return;
    const span = Math.max(1, y1 - y0);
    for (let y = y0; y <= y1; y++) {
      const v = (y - y0) / span;                    // 0 at the top, 1 at the belly
      const room = Math.max(0, 1.0 - v * 2.2);      // the ceiling, cool
      const fire = Math.max(0, (v - 0.45) / 0.55) * glow;
      for (let x = 0; x < W; x++) {
        const i = (y * W + x) * 4;
        if (px[i] === before[i] && px[i + 1] === before[i + 1] && px[i + 2] === before[i + 2]) continue;
        // a shell is matte, so this is all diffuse: a lift where the room hits
        // it, a fall through the terminator, a warm rise underneath
        const k = 0.62 + 0.38 * room - 0.30 * Math.max(0, 1 - Math.abs(v - 0.62) * 4.0);
        px[i]     = Math.min(255, SHELL[0] * k + 190 * fire);
        px[i + 1] = Math.min(255, SHELL[1] * k + 104 * fire);
        px[i + 2] = Math.min(255, SHELL[2] * k + 34 * fire);
      }
    }
  }

  /** cx, cy is where the egg is going to LAND; the shell is above it. */
  draw(buf, cx, cy, R) {
    if (this.done) return;
    this._paint(buf, cx, cy, R, clamp(this.t / DUR, 0, 1));
  }

  _paint(buf, cx, cy, R, p) {
    const { w: W, h: H, px } = buf;

    // it comes down, breaks, and the halves leave
    const drop = 1.0 - Math.pow(1.0 - Math.min(p / 0.30, 1.0), 2);
    let sy = cy - R * (2.5 - 1.4 * drop);
    const open_ = clamp((p - 0.26) / 0.30, 0, 1);
    const away = clamp((p - 0.55) / 0.45, 0, 1);
    sy -= R * 1.5 * away * away;

    const sw = R * 0.46;
    const sh = R * 0.60;
    const mk = new Uint8Array(W * H);
    for (const s of [-1.0, 1.0]) {
      // the halves tip apart and KEEP tipping
      const ang = this.lean + s * open_ * 1.5 * this.spin;
      const ox = cx + s * open_ * R * 0.62;
      const oy = sy - open_ * R * 0.16;
      const ca = Math.cos(ang), sa = Math.sin(ang);
      // A LEFT half and a RIGHT half, so closed they make an oval -- two
      // upper domes overlapping into a wedge would never look like an egg
      // before it breaks.
      const pts = [];
      for (let k = 0; k < 15; k++) {
        const th = -Math.PI / 2 + Math.PI * k / 14;
        const pxk = Math.cos(th) * sw * s;
        const pyk = Math.sin(th) * sh;
        pts.push([ox + pxk * ca - pyk * sa, oy + pxk * sa + pyk * ca]);
      }
      // ...closed off flat along the crack
      pts.push([ox + sh * sa, oy - sh * ca]);
      fillPolygon(mk, W, H, pts);
    }
    if (!anyTrue(mk) && open_ <= 0) return;

    // the inside of a shell is wet and darker than the outside
    setMaskColor(px, mk, SHELL);
    if (open_ > 0.05) {
      const inner = erode(mk, W, H, 1);
      for (let i = 0; i < mk.length; i++) if (mk[i] && !inner[i]) {
        const q = i * 4; px[q] = SHELL_D[0]; px[q + 1] = SHELL_D[1]; px[q + 2] = SHELL_D[2];
      }
    }

    // --- the contents, falling. A blob with a thread behind it.
    if (open_ > 0.25) {
      const f = clamp((p - 0.33) / 0.52, 0, 1);
      const fy = sy + (cy - sy) * (f * f);          // accelerating
      const fr = Math.max(1.0, R * 0.26);
      const blob = ellipseMask(W, H, cx - fr * 1.25, fy - fr, cx + fr * 1.25, fy + fr);
      // the thread of white that will not let go
      if (f < 0.92) drawLine(blob, W, H, cx, sy, cx, fy);
      setMaskColor(px, blob, WHITE);
      const yolkM = ellipseMask(W, H, cx - fr * 0.6, fy - fr * 0.55, cx + fr * 0.6, fy + fr * 0.55);
      for (let i = 0; i < yolkM.length; i++) if (yolkM[i] && blob[i]) {
        const q = i * 4; px[q] = YOLK[0]; px[q + 1] = YOLK[1]; px[q + 2] = YOLK[2];
      }
    }
  }
}
