// THE FUG -- Dot's smoke, coming up into frame from a woman you never see.
// A port of fug.py, whose lessons I had just re-learned the hard way (Aug 28
// 2026, Ivy: "the breathing looks like steam and the smoke ring sucks. Study
// the old smoke code"):
//
//   * SHE DOES NOT BREATHE SMOKE. A plume on every exhale fogs the stove and
//     makes the drag invisible -- if everything is a cloud then nothing is. A
//     drag banks a CHARGE; the next two or three exhales spend it; then the
//     air is clean until the next thing goes wrong. The plume IS the tell.
//   * CARTOON, MEANING SCULPTED. Not a field with a blur: a puff is 3-5 round
//     lobes unioned into ONE lumpy silhouette, laid down once at one flat
//     value. The silhouette is the whole drawing.
//   * A BUOYANT PLUME SPEEDS UP while it is hot and breaks up as it cools;
//     the wander grows with age -- smooth at the bottom, chaos at the top.
//   * THE RING is a vortex ring: self-propelled, swelling and slowing as it
//     entrains air, its core thinning; foreshortened to an ellipse because we
//     look down at the range. It needs clean air to leave the mouth.
//   * EXHALED smoke is white-grey, not blue: breathed particles grow past the
//     wavelength and scatter every colour. An ashtray's would be blue.
//   * The mouth is below the frame and LEFT of centre: a right-handed cook
//     stands left of the pan and turns her head from the food to exhale.
// Puffs live in WORLD coordinates (they stay where they were blown when the
// view scrolls); only the source follows the view, because she does.
const SMOKE = [176, 179, 190];
const BUOY = 62.0;

function curl(x, y, t, seed) {
  const s = seed * 0.0137, e = 0.6;
  const pot = (px, py) => Math.sin(px * 1.7 + s + t) * Math.cos(py * 1.3 - t * 0.7) + 0.5 * Math.sin(px * 3.1 - t * 1.3 + s) * Math.cos(py * 2.7 + t);
  return [(pot(x, y + e) - pot(x, y - e)) / (2 * e), -(pot(x + e, y) - pot(x - e, y)) / (2 * e)];
}
const U = (rnd, a, b) => a + (b - a) * rnd();

class Puff {
  constructor(rnd, x, y, big = 1.0) {
    this.x = x; this.y = y; this.age = 0;
    this.life = U(rnd, 4.2, 7.0); this.r0 = U(rnd, 4.2, 6.4) * big;
    this.vy = -U(rnd, 9.0, 15.0); this.heat = 1.0; this.cool = U(rnd, 3.6, 5.4);
    this.turb = U(rnd, 0.7, 1.35); this.drift = U(rnd, -4.0, 6.0); this.seed = Math.floor(rnd() * 1e6);
    const n = 3 + Math.floor(rnd() * 3), a0 = rnd() * 2 * Math.PI;
    this.lobes = [];
    for (let i = 0; i < n; i++) { const a = a0 + i * 2 * Math.PI / n; this.lobes.push([Math.cos(a) * U(rnd, 0.30, 0.72), Math.sin(a) * U(rnd, 0.22, 0.55), U(rnd, 0.55, 1.0)]); }
  }
  get dead() { return this.age >= this.life; }
  step(dt, t) {
    this.age += dt;
    this.heat = Math.max(0, this.heat - dt / this.cool);
    this.vy -= BUOY * this.heat * dt;
    this.vy *= (1 - 1.12 * dt);
    const k = this.age / this.life;
    const [u, v] = curl(this.x * 0.05, this.y * 0.05, t * 0.4, this.seed);
    const w = 6.0 * this.turb * (0.2 + 1.3 * k);                 // the wander grows with age
    this.x += (this.drift * 0.35 + u * w) * dt;
    this.y += (v * w + this.vy) * dt;
  }
  draw(buf, sx, sy) {
    const k = this.age / this.life; if (k >= 1) return;
    const r = this.r0 * (1 + 2.3 * k);
    const al = 0.50 * Math.min(1, k / 0.14) * Math.pow(Math.max(0, 1 - (k - 0.45) / 0.55), 1.4);
    if (al <= 0.004) return;
    const spread = 1 + 1.5 * k, rrMax = r * (1 + 0.72 * spread);
    const px = this.x - sx, py = this.y - sy;
    const x0 = Math.max(0, Math.floor(px - rrMax)), x1 = Math.min(buf.w - 1, Math.ceil(px + rrMax));
    const y0 = Math.max(0, Math.floor(py - rrMax)), y1 = Math.min(buf.h - 1, Math.ceil(py + rrMax));
    if (x1 < x0 || y1 < y0) return;
    const L = this.lobes.map(([lx, ly, lr]) => [px + lx * r * spread, py + ly * r * spread * 0.7, lr * r]);
    for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
      let inside = false;                                       // ONE silhouette: the union, laid once
      for (const [cx, cy, rr] of L) { const dx = x - cx, dy = (y - cy) / 0.82; if (dx * dx + dy * dy <= rr * rr) { inside = true; break; } }
      if (!inside) continue;
      const i = (y * buf.w + x) * 4;
      buf.px[i] = buf.px[i] * (1 - al) + SMOKE[0] * al; buf.px[i + 1] = buf.px[i + 1] * (1 - al) + SMOKE[1] * al; buf.px[i + 2] = buf.px[i + 2] * (1 - al) + SMOKE[2] * al;
    }
  }
}

class Ring {
  constructor(rnd, x, y) {
    this.x = x; this.y = y; this.age = 0; this.life = U(rnd, 3.4, 4.6);
    this.r = 6.2; this.vy = -92.0; this.seed = Math.floor(rnd() * 1e6); this.wob = U(rnd, 0.7, 1.3);
  }
  get dead() { return this.age >= this.life; }
  step(dt, t) {
    this.age += dt; const k = this.age / this.life;
    this.r += 7.4 * dt;                                         // entrainment: it swells, and swelling costs it speed
    this.vy *= (1 - 0.58 * dt);
    this.y += this.vy * dt;
    const [u] = curl(this.x * 0.05, this.y * 0.05, t * 0.4, this.seed);
    this.x += u * 7.0 * this.wob * dt * k;                      // a ring holds itself together
  }
  draw(buf, sx, sy) {
    const k = this.age / this.life; if (k >= 1) return;
    const al = 0.66 * Math.min(1, k / 0.08) * Math.pow(Math.max(0, 1 - (k - 0.35) / 0.65), 1.3);
    if (al <= 0.004) return;
    const R = this.r, core = Math.max(1.0, 3.9 * (1 - 0.58 * k)), sq = 0.46;
    const px = this.x - sx, py = this.y - sy, pad = R + core + 2;
    const x0 = Math.max(0, Math.floor(px - pad)), x1 = Math.min(buf.w - 1, Math.ceil(px + pad));
    const y0 = Math.max(0, Math.floor(py - pad * sq - 2)), y1 = Math.min(buf.h - 1, Math.ceil(py + pad * sq + 2));
    for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
      const d = Math.hypot(x - px, (y - py) / sq);
      if (Math.abs(d - R) > core) continue;
      const i = (y * buf.w + x) * 4;
      buf.px[i] = buf.px[i] * (1 - al) + SMOKE[0] * al; buf.px[i + 1] = buf.px[i + 1] * (1 - al) + SMOKE[1] * al; buf.px[i + 2] = buf.px[i + 2] * (1 - al) + SMOKE[2] * al;
    }
  }
}

export class Fug {
  constructor(rnd = Math.random) {
    this.rnd = rnd; this.puffs = []; this.rings = [];
    this.was = 0; this.charge = 0; this.clear = 0; this.t = 0;
  }
  /** mouth (mx, my) in WORLD px: below the view, left of centre of the stove she is on */
  step(dt, lungs, mx, my) {
    this.clear = Math.max(0, this.clear - dt);
    if (lungs.held || this.clear > 0) {
      this.charge = Math.min(1, this.charge + dt * 0.55);       // pulling: nothing leaves her; the drag banks a charge
    } else {
      const out = Math.max(0, this.was - lungs.value);          // only on the way OUT
      const rate = this.charge * 520.0 * out;
      this.charge = Math.max(0, this.charge - out * 0.42);      // each exhale spends some; empty, the air is clean
      let n = rate * dt;
      while (n > 0) {
        if (this.rnd() < Math.min(1, n)) this.puffs.push(new Puff(this.rnd, mx + U(this.rnd, -3, 3), my, 0.85 + 0.9 * this.charge));
        n -= 1;
      }
    }
    this.was = lungs.value;
    this.t += dt;
    for (const p of this.puffs) p.step(dt, this.t);
    for (const r of this.rings) r.step(dt, this.t);
    this.rings = this.rings.filter(r => !r.dead);
    this.puffs = this.puffs.filter(p => !p.dead).slice(-70);
  }
  /** a perfect plate. She blows one, and does not mention it. */
  ring(mx, my) {
    if (this.rings.length >= 3) return false;
    this.rings.push(new Ring(this.rnd, mx, my - 3));
    this.clear = 1.5;                                           // a ring needs clean air: for a second she is not breathing out
    this.charge = Math.max(this.charge, 0.5);
    return true;
  }
  draw(buf, sx = 0, sy = 0) {
    for (const p of this.puffs) p.draw(buf, sx, sy);
    for (const r of this.rings) r.draw(buf, sx, sy);
  }
}
