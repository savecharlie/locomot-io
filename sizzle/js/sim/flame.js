// A PAN FIRE AS A FLUID. Ivy, Aug 28 2026: "looks like candy corn. Solid not
// see thru. Freezes once big ... can you treat it like a fluid?"
//
// Stam's stable fluids on a small grid over the pan: heat T and velocity (u,v),
// heat injected along the grease, buoyancy lifting it, semi-Lagrangian
// advection, a pressure projection so the plume curls instead of streaming,
// and cooling with height. Nothing here is a function of the clock -- the
// shape is whatever the heat did last frame -- so it cannot freeze, and the
// picture is read straight off T: colour by temperature, alpha by density.
//
// ...AND THE SMOKE AND THE STEAM RIDE THE SAME AIR. Ivy, later the same night:
// "Smoke and steam suck. Steam should have no black in it and be transparent.
// Smoke and steam need to be based on particles not lines. make them like the
// fire you just made." So three scalars on one velocity field: T heat (fire),
// S steam (water leaving, the number sound.js hears), K smoke (burning). Each
// lifts the air its own amount, each dies its own way; the shader reads r,g,b.
//
// Grid row 0 is the TOP; the pan's mouth is near the bottom (MOUTH). The
// rectangle it covers on screen is 2.8 pan-radii wide and GH/GW of that tall
// (see renderer.js fieldAt), so a cell is ~1.7 px on a 16 px pan.
export const GW = 24, GH = 44, MOUTH = (GH - 3) / GH;


export class FlameField {
  /** rnd: the page's dice (ports.random), so the golden frame stays a golden */
  constructor(rnd = Math.random) {
    this.rnd = rnd;
    const N = GW * GH;
    this.T = new Float32Array(N); this.u = new Float32Array(N); this.v = new Float32Array(N);
    this.S = new Float32Array(N); this.K = new Float32Array(N); this.S2 = new Float32Array(N); this.K2 = new Float32Array(N);
    this.T2 = new Float32Array(N); this.u2 = new Float32Array(N); this.v2 = new Float32Array(N);
    this.p = new Float32Array(N); this.div = new Float32Array(N);
    this.hot = 0;
    this.flare = [0, 1, 2, 3, 4, 5].map(() => ({ i: (GH - 3) * GW + (GW >> 1), f: 0 }));
    this.src = null;                                    // the food's cells, set each frame by setSource
    this.kDecay = 0.3; this.kick = 1.0;                // smoke's decay /s and the push off its source (Dot's air lingers and is BLOWN)
    this.mouth = []; for (let x = Math.round(GW * 0.16); x <= GW * 0.84; x++) this.mouth.push((GH - 3) * GW + x);
  }
  /** the food's silhouette as grid cells: mask (w*h, nonzero = food) at screen
   *  (fx,fy), against the field's screen rect (x0,y0,Sw,Sh) -- the same rect
   *  renderer.js fieldAt reads, so a cell here is the cell it draws */
  setSource(mask, mw, mh, fx, fy, x0, y0, Sw, Sh) {
    const cells = [], seen = new Uint8Array(GW * GH);
    for (let y = 0; y < mh; y++) for (let x = 0; x < mw; x++) {
      if (!mask[y * mw + x]) continue;
      const gx = ((fx + x - x0) / Sw * GW) | 0, gy = ((fy + y - y0) / Sh * GH) | 0;
      if (gx < 0 || gx >= GW || gy < 0 || gy >= GH) continue;
      const i = gy * GW + gx; if (!seen[i]) { seen[i] = 1; cells.push(i); }
    }
    this.src = cells;
  }
  /** st: {fire, evap, burn, extinguish} for the pan, each 0..1. */
  step(dt, st) {
    const { T, u, v, S, K } = this; const rnd = this.rnd;
    dt = Math.min(dt, 1 / 30);
    const amp = st.fire || 0;
    // THE SOURCES ARE THE FOOD'S OWN SILHOUETTE. Ivy: "the fire, steam, and
    // smoke all appear from a line near the food instead of the profile of the
    // active food in the pan at its location." `src` is the food's mask
    // rasterised into this grid (index.html); with no food it is the mouth.
    let src = this.src;
    if (!src || !src.length) { src = this.mouth; }
    const per = Math.min(1, 17 / src.length);              // the same total as the old 17-cell line, spread over the shape
    const ev = st.evap || 0, bn = (st.burn || 0) * 0.6 + amp * 0.9, ex = st.extinguish ? 1 : 0;
    if (ev > 0.02 || bn > 0.02 || ex || amp > 0) {
      for (let n = 0; n < src.length; n++) {
        const i = src[n];
        if (ev > 0.02 && rnd() < 0.16 * per) { S[i] = Math.min(1, S[i] + ev * (0.4 + 0.4 * rnd())); v[i] -= ev * (6 + 8 * rnd()); }
        if (bn > 0.02 && rnd() < 0.22 * per) { K[i] = Math.min(1, K[i] + bn * (0.45 + 0.4 * rnd())); v[i] -= bn * (5 + 6 * rnd()) * this.kick; }
        if (ex && rnd() < 0.8 * per) { S[i] = Math.min(1, S[i] + 0.9 * rnd()); v[i] -= 14 + 10 * rnd(); u[i] += (rnd() - 0.5) * 12; }
        if (rnd() < per) u[i] += (rnd() - 0.5) * 3;
      }
      // FIRE: a few bursting sources, each sitting on a cell of the shape and
      // hopping to another when it flares -- a grease fire licks, it does not pour
      for (let sidx = 0; sidx < 6; sidx++) {
        const sc = this.flare[sidx];
        sc.f = Math.max(0, sc.f - dt * 2.5);
        if (amp > 0 && rnd() < dt * (1.5 + 2.5 * amp)) { sc.f = 0.6 + 0.6 * rnd(); sc.i = src[(rnd() * src.length) | 0]; }
        if (sc.f <= 0 || amp <= 0) continue;
        const cx = sc.i % GW, cy = (sc.i / GW) | 0;
        for (let oy = -1; oy <= 1; oy++) for (let ox = -2; ox <= 2; ox++) {
          const xx = cx + ox, yy = cy + oy; if (xx < 0 || xx >= GW || yy < 0 || yy >= GH) continue;
          const i = yy * GW + xx, g = amp * sc.f * (1 - 0.18 * Math.abs(ox) - 0.2 * Math.abs(oy));
          T[i] = Math.max(T[i], g * (0.8 + 0.4 * rnd()));
          v[i] -= g * (4 + 6 * rnd());                       // a nudge; the buoyancy does the lifting
          u[i] += (rnd() - 0.5) * 8 * g;
        }
      }
    }
    // BUOYANCY and DYING: hot rises hardest, steam next, smoke drifts; heat
    // dies with height, steam thins and vanishes, smoke lingers longest
    for (let i = 0; i < GW * GH; i++) {
      v[i] -= (T[i] * 90 + S[i] * 40 + K[i] * 28) * dt;
      const yy = (i / GW | 0) / GH;                       // 0 top .. 1 mouth
      T[i] = Math.max(0, T[i] * (1 - dt * (0.8 + 1.2 * (1 - yy))) - dt * 0.15);
      S[i] = Math.max(0, S[i] * (1 - dt * 0.9) - dt * 0.03);
      K[i] = Math.max(0, K[i] * (1 - dt * this.kDecay) - dt * 0.01);
      u[i] *= 1 - dt * 0.8; v[i] *= 1 - dt * 0.8;
    }
    this.diffuse(S, this.S2, 0.18); this.diffuse(K, this.K2, 0.12);   // vapour spreads; a flame does not
    this.project();
    this.advect(dt);
    this.project();
    let h = 0; for (let i = 0; i < GW * GH; i++) h = Math.max(h, T[i], S[i], K[i]);
    this.hot = h;
  }
  diffuse(f, tmp, k) {
    for (let y = 0; y < GH; y++) for (let x = 0; x < GW; x++) {
      const i = y * GW + x;
      const l = x > 0 ? f[i - 1] : f[i], r = x < GW - 1 ? f[i + 1] : f[i], up = y > 0 ? f[i - GW] : 0, dn = y < GH - 1 ? f[i + GW] : f[i];
      tmp[i] = f[i] * (1 - k) + (l + r + up + dn) * 0.25 * k;
    }
    f.set(tmp);
  }
  sample(f, x, y) {
    x = Math.min(Math.max(x, 0), GW - 1.001); y = Math.min(Math.max(y, 0), GH - 1.001);
    const x0 = x | 0, y0 = y | 0, fx = x - x0, fy = y - y0, i = y0 * GW + x0;
    return (f[i] * (1 - fx) + f[i + 1] * fx) * (1 - fy) + (f[i + GW] * (1 - fx) + f[i + GW + 1] * fx) * fy;
  }
  advect(dt) {
    const { T, u, v, T2, u2, v2 } = this;
    for (let y = 0; y < GH; y++) for (let x = 0; x < GW; x++) {
      const i = y * GW + x;
      const bx = x - u[i] * dt, by = y - v[i] * dt;
      u2[i] = this.sample(u, bx, by); v2[i] = this.sample(v, bx, by);
      // OPEN BOUNDARIES for the scalars: a backtrace that leaves the grid finds
      // nothing there. Clamping it made a source on the bottom row sample
      // ITSELF, so the floor became a reservoir that never emptied and the
      // field saturated (measured: 403 steam vs 44 for the same injection).
      const out = bx < 0 || bx > GW - 1 || by < 0 || by > GH - 1;
      T2[i] = out ? 0 : this.sample(T, bx, by);
      this.S2[i] = out ? 0 : this.sample(this.S, bx, by); this.K2[i] = out ? 0 : this.sample(this.K, bx, by);
    }
    T.set(T2); u.set(u2); v.set(v2); this.S.set(this.S2); this.K.set(this.K2);
    for (let x = 0; x < GW; x++) v[(GH - 1) * GW + x] = Math.min(0, v[(GH - 1) * GW + x]);   // the grease is a floor
  }
  project() {
    const { u, v, p, div } = this;
    for (let y = 0; y < GH; y++) for (let x = 0; x < GW; x++) {
      const i = y * GW + x;
      const ur = x < GW - 1 ? u[i + 1] : u[i], ul = x > 0 ? u[i - 1] : u[i];
      const vd = y < GH - 1 ? v[i + GW] : v[i], vu = y > 0 ? v[i - GW] : v[i];
      div[i] = 0.5 * (ur - ul + vd - vu); p[i] = 0;
    }
    for (let it = 0; it < 14; it++) for (let y = 0; y < GH; y++) for (let x = 0; x < GW; x++) {
      const i = y * GW + x;
      const pl = x > 0 ? p[i - 1] : p[i], pr = x < GW - 1 ? p[i + 1] : p[i];
      const pu = y > 0 ? p[i - GW] : p[i], pd = y < GH - 1 ? p[i + GW] : 0;   // open top... the mouth row is 0 pressure below? no: open TOP
      p[i] = (pl + pr + pu + pd - div[i]) * 0.25;
    }
    for (let y = 0; y < GH; y++) for (let x = 0; x < GW; x++) {
      const i = y * GW + x;
      const pl = x > 0 ? p[i - 1] : p[i], pr = x < GW - 1 ? p[i + 1] : p[i];
      const pu = y > 0 ? p[i - GW] : p[i], pd = y < GH - 1 ? p[i + GW] : p[i];
      u[i] -= 0.5 * (pr - pl); v[i] -= 0.5 * (pd - pu);
    }
  }
  /** write T,S,K as r,g,b bytes into out at this burner's slot of the atlas */
  bytes(out, slot, burn = 0) {
    const { T, S, K } = this; const base = slot * GW * GH * 4;
    const bu = Math.min(255, burn * 255 + 0.5) | 0;    // a = how burnt the pan is: the shader darkens the smoke by it
    for (let i = 0; i < GW * GH; i++) {
      out[base + i * 4] = Math.min(255, T[i] * 255 + 0.5) | 0;
      out[base + i * 4 + 1] = Math.min(255, S[i] * 255 + 0.5) | 0;
      out[base + i * 4 + 2] = Math.min(255, K[i] * 255 + 0.5) | 0;
      out[base + i * 4 + 3] = bu;
    }
  }
  static clear(out, slot) { out.fill(0, slot * GW * GH * 4, (slot + 1) * GW * GH * 4); }
}
