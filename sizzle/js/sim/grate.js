// Grating a potato into a pan, live.
//
// Ivy, Aug 28 2026: "Hashbrowns get shredded in the game. you press and hold to
// grate and how long you grate and how big the potato is determines how many
// shreds you get. we can pre shred and just eat away the potato while they
// appear." And: "a unique potato gets shredded with the grater model i
// downloaded."
//
// The potato is a real tuber from assets/potato/bank.json (potato.py grew it;
// its year's weather is its shape). Its volume decides how many shreds it can
// give (hashbrown.py's shred distributions, ported here); the shreds are
// pre-computed in draw order at the first press, and holding REVEALS them --
// each one lands in the pan under the finger, tossed the way hashbrown.toss
// scatters them, and the potato's remaining volume falls by exactly the shred
// that left it. Let go with a nub left and that nub is what is left.
//
// The pile is a depth field (mm per cell, RES cells per plate px) that the
// hash material reads: thin edges brown, the tall middle steams.
import { rng, clamp } from '../buf.js';
export const BANK = { ready: false };
export const CHEESE = { ready: false };          // a cheddar block in the same format (sketch/bake_cheese.py)
export async function loadBank(pngUrl, jsonUrl, into = BANK) {
  const meta = await (await fetch(jsonUrl)).json();
  const blob = await (await fetch(pngUrl)).blob();
  const bmp = await createImageBitmap(blob);
  const cv = (typeof OffscreenCanvas !== 'undefined') ? new OffscreenCanvas(bmp.width, bmp.height)
           : Object.assign(document.createElement('canvas'), { width: bmp.width, height: bmp.height });
  const ctx = cv.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(bmp, 0, 0);
  Object.assign(into, meta, { data: ctx.getImageData(0, 0, bmp.width, bmp.height).data, ready: true });
  return into;
}

const RES = 2, PX_PER_CM = 2.435;

export class Grating {
  /** seed picks the tuber and the shred order; R is the pan floor radius (plate px) */
  constructor(seed, R, bank = BANK) {
    this.seed = seed; this.R = R; this.bank = bank;   // the bank: tubers, or the cheese block
    const BANK = bank;
    const r = rng(seed);
    this.potato = BANK.ready ? BANK.potatoes[Math.floor(r() * BANK.n)] : { seed, L: 8, W: 5, Th: 4, volume_cm3: 110, tint: [0, 0, 0] };
    this.bankIndex = BANK.ready ? BANK.potatoes.indexOf(this.potato) : 0;
    const S = BANK.ready ? BANK.shred : { w_mm: [4, 6], t_mm: [1.5, 2.5], len_lognormal: [1.7, 0.32], len_min_cm: 0.7, vol_fill: 0.72, avg_vol_cm3: 0.10, spread_cm: 5.6 };
    // the shred list, in draw order, off THIS potato's volume (make_shreds)
    const n = Math.min(3000, Math.floor(this.potato.volume_cm3 / S.avg_vol_cm3));   // every shred the potato has
    this.shreds = [];
    let vol = 0;
    const gauss = () => { const u = 1 - r(), v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
    for (let i = 0; i < n; i++) {
      const w_mm = S.w_mm[0] + r() * (S.w_mm[1] - S.w_mm[0]), t_mm = S.t_mm[0] + r() * (S.t_mm[1] - S.t_mm[0]);
      const len = clamp(Math.exp(Math.log(S.len_lognormal[0]) + S.len_lognormal[1] * gauss()), S.len_min_cm, 0.42 * this.potato.L * 2);
      const bow = gauss() * 0.16 * len;
      const v = len * (w_mm / 10) * (t_mm / 10) * S.vol_fill; vol += v;
      // toss: denser toward the middle, any angle (hashbrown.toss)
      const t = Math.pow(r(), 0.55), a = r() * 2 * Math.PI, ang = r() * Math.PI;
      const px = S.spread_cm * PX_PER_CM * t * Math.cos(a) + gauss() * 0.5, py = S.spread_cm * PX_PER_CM * 0.62 * t * Math.sin(a) + gauss() * 0.5;
      this.shreds.push({ w_mm, t_mm, len, bow, vol: v, px, py, ang });
    }
    this.volume0 = this.potato.volume_cm3; this.left = this.volume0;
    this.revealed = 0; this.centre = [0, 0]; this.done = false;
    // the pile: depth per cell over the floor
    this.n = Math.ceil(2 * R * RES) + 4; this.dx = 1 / RES;
    this.depth = new Float32Array(this.n * this.n); this.owner = new Int16Array(this.n * this.n).fill(-1);
    this.stamped = 0;
  }
  ij(X, Y) { return [(X + this.R + 2 * this.dx) / this.dx - 0.5, (Y + this.R + 2 * this.dx) / this.dx - 0.5]; }
  /** hold for dt seconds at plate (X, Y): shreds fall under the finger. rate = shreds per second */
  grate(dt, X, Y, rate = null) {
    if (this.done) return 0;
    // a whole potato is about seven seconds of holding, whatever its size --
    // how big it is decides how MANY shreds that is, not how long it takes
    if (rate == null) rate = Math.max(60, this.shreds.length / 7);
    this.centre = [X, Y];
    this.acc = (this.acc || 0) + rate * dt;                       // fractional shreds carry over between frames
    const k = Math.floor(this.acc); this.acc -= k;
    const want = Math.min(this.shreds.length, this.revealed + k);
    let n = 0;
    while (this.revealed < want) { this.stamp(this.shreds[this.revealed], X, Y); this.left -= this.shreds[this.revealed].vol; this.revealed++; n++; }
    if (this.revealed >= this.shreds.length || this.left < this.volume0 * 0.08) this.done = true;   // a nub
    return n;
  }
  /** one shred onto the pile: a tapered capsule, height accumulating like a real pile */
  stamp(s, X, Y) {
    const cx = X + s.px, cy = Y + s.py, Lp = s.len * PX_PER_CM;
    const dx = Math.cos(s.ang) * Lp / 2, dy = Math.sin(s.ang) * Lp / 2 * 0.6;
    const pl = Math.hypot(dx, dy) || 1e-6, perpx = -dy / pl * s.bow * PX_PER_CM * 0.1, perpy = dx / pl * s.bow * PX_PER_CM * 0.1;
    const segs = [[cx - dx, cy - dy, cx + perpx, cy + perpy], [cx + perpx, cy + perpy, cx + dx, cy + dy]];
    const wr = s.w_mm / 10 * PX_PER_CM / 2, n = this.n;
    const [ci, cj] = this.ij(cx, cy); const rr = (Lp / 2 + wr + 1) * RES;
    const added = new Map();
    for (let j = Math.max(0, Math.floor(cj - rr)); j <= Math.min(n - 1, Math.ceil(cj + rr)); j++)
      for (let i = Math.max(0, Math.floor(ci - rr)); i <= Math.min(n - 1, Math.ceil(ci + rr)); i++) {
        const X0 = (i + 0.5) * this.dx - this.R - 2 * this.dx, Y0 = (j + 0.5) * this.dx - this.R - 2 * this.dx;
        if (X0 * X0 + Y0 * Y0 > this.R * this.R) continue;                       // the pan
        let best = 0;
        for (const [ax, ay, bx, by] of segs) {
          const vx = bx - ax, vy = by - ay, l2 = vx * vx + vy * vy || 1e-9;
          const u = clamp(((X0 - ax) * vx + (Y0 - ay) * vy) / l2, 0, 1);
          const d = Math.hypot(X0 - (ax + u * vx), Y0 - (ay + u * vy));
          const taper = clamp(Math.pow(Math.sin(Math.PI * clamp(u, 0.03, 0.97)), 0.5), 0.16, 1);
          const rh = wr * taper; if (d > rh) continue;
          best = Math.max(best, s.t_mm * taper * Math.sqrt(Math.max(0, 1 - (d / rh) ** 2)));
        }
        if (best > 0.01) added.set(j * n + i, best);
      }
    for (const [k, v] of added) { this.depth[k] += v; this.owner[k] = this.stamped; }
    this.stamped++;
  }
  depthAt(X, Y) {
    const [fi, fj] = this.ij(X, Y); const i = Math.floor(fi), j = Math.floor(fj), n = this.n;
    if (i < 0 || j < 0 || i + 1 >= n || j + 1 >= n) return 0;
    const a = fi - i, b = fj - j, d = this.depth;
    return d[j * n + i] * (1 - a) * (1 - b) + d[j * n + i + 1] * a * (1 - b) + d[(j + 1) * n + i] * (1 - a) * b + d[(j + 1) * n + i + 1] * a * b;
  }
  /** how much of the potato is left, 0..1 -- the sprite in the hand shrinks by it */
  fraction() { return clamp(this.left / this.volume0, 0, 1); }
}
