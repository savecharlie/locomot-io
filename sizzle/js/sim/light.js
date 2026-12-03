// Who lights what, as a matrix.  Port of light.py -- read that file for why.
//
// Ivy: "everything should get a color and distance from each other in a matrix
// to determine if they affect each other."
//
// The one thing worth repeating here: distances divide the vertical axis by
// SQUASH first, because the range is foreshortened.  70 pixels going AWAY from
// you is 70/0.58 = 121 of actual range; 70 pixels sideways is 70.  So the
// burner BEHIND you is the farther one and arrives weaker.

export const CUTOFF = 0.03;
export const FLAME = [255, 150, 52];
export const EMBER = [255, 96, 28];
export const ROOM  = [104, 108, 124];
const SQUASH = 0.58;

export function thing(key, x, y, {color = [255, 255, 255], radius = 28,
                                  emit = 0, gloss = 0} = {}) {
  return {key, x, y, color, radius, emit, gloss, amp: 1};
}

export class Scene {
  constructor() { this.things = []; this.index = new Map(); this.M = []; this.dirty = true; }

  add(t) { this.index.set(t.key, this.things.length); this.things.push(t); this.dirty = true; return t; }
  get(key) { return this.things[this.index.get(key)]; }

  move(key, x, y) {
    const t = this.get(key);
    if (t.x !== x || t.y !== y) { t.x = x; t.y = y; this.dirty = true; }
  }

  dist(a, b) {
    const dx = a.x - b.x, dy = (a.y - b.y) / SQUASH;
    return Math.sqrt(dx * dx + dy * dy);
  }

  build() {
    this.M = this.things.map((ri, i) => {
      const row = [];
      if (ri.gloss > 0) {
        this.things.forEach((ej, j) => {
          if (i === j || ej.emit <= 0) return;
          const d = this.dist(ri, ej);
          const w = ej.emit * ri.gloss / (1 + Math.pow(d / Math.max(ej.radius, 1e-6), 2));
          if (w >= CUTOFF) row.push([j, w]);
        });
      }
      return row;
    });
    this.dirty = false;
    return this.M;
  }

  // Incident light, unclamped: how much a surface KEEPS is the surface's
  // business, and clamping here would cap a pan over a cranked burner --
  // exactly the case this exists for.
  solve() {
    if (this.dirty) this.build();
    const out = new Map();
    for (let i = 0; i < this.things.length; i++) {
      const row = this.M[i];
      if (!row.length) continue;
      let r = 0, g = 0, b = 0;
      for (const [j, w] of row) {
        const ej = this.things[j], k = w * ej.amp;
        r += ej.color[0] * k; g += ej.color[1] * k; b += ej.color[2] * k;
      }
      out.set(this.things[i].key, [r, g, b]);
    }
    return out;
  }

  pairs() {
    const o = [];
    this.M.forEach((row, i) => row.forEach(([j, w]) =>
      o.push([this.things[i].key, this.things[j].key, w])));
    return o;
  }
}
