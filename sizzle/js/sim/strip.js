// A rasher is a SPINE. Crinkle is buckling under uneven shrink, so only the
// spine is simulated and the shape emerges.
//
// Ivy, Aug 28 2026, the whole design: "per strip: a pbd chain of ~14 nodes in
// 3d (x, z, height), pan = floor plane with friction. each segment gets a fat
// fraction from the strip's seed (2-3 warped lengthwise bands). cooking shrinks
// each segment's rest length toward ~0.7 for fat, ~0.85 for lean. friction pins
// the contact points, the compressed middle has nowhere to go, and it buckles
// into waves and curled tips on its own. seed a tiny random height perturbation
// so every strip buckles in its own pattern. fat asymmetry across the width adds
// an in-plane curvature bias so strips bow into crescents. bend stiffness ramps
// with cookedness: raw flops, crisp holds shape. cook each segment from contact
// heat: lifted middles stay raw, so verdicts (worst segment) and the reason to
// flip both fall out of the sim rather than a timer."
//
// Units: pan px on the plate; z up. Node k = (x, y, z). ~4 solver iterations.
export class Strip {
  /**
   * seed   perturbation and bands
   * K      nodes (14)
   * path   [[x,y],...] K points on the plate, where it was laid
   * width  px across, for the painter
   * fat    fat[k] 0..1 per node (from the laminate), asym[k] -1..1 (fat side)
   */
  constructor(seed, K, path, width, fat, asym, opts = {}) {
    this.K = K; this.width = width; this.fat = fat; this.asym = asym;
    this.pos = new Float64Array(K * 3); this.prev = new Float64Array(K * 3);
    this.rest0 = new Float64Array(K - 1);
    for (let k = 0; k + 1 < K; k++) this.rest0[k] = Math.hypot(path[k + 1][0] - path[k][0], path[k + 1][1] - path[k][1]);
    let h = seed * 9301 + 49297;
    const rnd = () => { h = (h * 1103515245 + 12345) % 2147483648; return h / 2147483648; };
    for (let k = 0; k < K; k++) {
      this.pos[k * 3] = path[k][0]; this.pos[k * 3 + 1] = path[k][1];
      this.pos[k * 3 + 2] = 0.05 + 0.06 * rnd();          // its own pattern
    }
    this.restOff = new Float64Array(K * 3);            // per triple: the shape it has SET into (plastic)
    this.flatten = 0.05 + 0.9 * Math.pow(rnd(), 2);   // /s: how much this strip straightens as it crisps (most a little, a few nearly flat)
    this.seedz = new Float64Array(K - 1); for (let k = 0; k + 1 < K; k++) this.seedz[k] = rnd();
    this.prev.set(this.pos);
    this.cook = new Float64Array(K - 1);                 // per segment, from contact heat
    this.contact = new Uint8Array(K);
    this.g = opts.g ?? 120;
    this.face = 0; this.airborne = false; this.flight = null; this.turnCos = 1;                              // a rasher is light; crisp holds itself up
    this.t = 0;
  }
  node(k) { return [this.pos[k * 3], this.pos[k * 3 + 1], this.pos[k * 3 + 2]]; }

  /** rate: cook/s on the steel; inPan(x,y); dt */
  step(dt, { rate, inPan }) {
    if (this.flight && this.fly(dt)) { this.t += dt; return; }
    const K = this.K, P = this.pos, Q = this.prev;
    // heat: a segment cooks by how much of it touches the steel; lifted, a little; over the rim, none
    for (let k = 0; k + 1 < K; k++) {
      const a = k * 3, b = (k + 1) * 3;
      const over = 0.5 * ((inPan(P[a], P[a + 1]) ? 1 : 0) + (inPan(P[b], P[b + 1]) ? 1 : 0));
      const touch = 0.5 * (this.contact[k] + this.contact[k + 1]);
      this.cook[k] = Math.min(1.25, this.cook[k] + rate * dt * over * (0.3 + 0.7 * touch));
    }
    // integrate (Verlet)
    for (let k = 0; k < K; k++) {
      const i = k * 3;
      const dmp = this.airborne ? 0.985 : 0.9;              // in the air nothing slows it but gravity
      const vx = (P[i] - Q[i]) * dmp, vy = (P[i + 1] - Q[i + 1]) * dmp, vz = (P[i + 2] - Q[i + 2]) * dmp;
      Q[i] = P[i]; Q[i + 1] = P[i + 1]; Q[i + 2] = P[i + 2];
      P[i] += vx; P[i + 1] += vy; P[i + 2] += vz - this.g * dt * dt;
    }
    const rest = (k) => {                                   // shrinks with the segment's own cook
      const c = Math.min(1, this.cook[k]), f = 0.5 * (this.fat[k] + this.fat[k + 1]);
      return this.rest0[k] * (1 - c * (0.30 * f + 0.15 * (1 - f)));
    };
    for (let it = 0; it < 4; it++) {
      // 1. length
      for (let k = 0; k + 1 < K; k++) {
        const a = k * 3, b = a + 3, r = rest(k);
        const dx = P[b] - P[a], dy = P[b + 1] - P[a + 1], dz = P[b + 2] - P[a + 2];
        const d = Math.hypot(dx, dy, dz) || 1e-6, c = (d - r) / d * 0.5;
        // THE IMPERFECTION: a compressed segment lying flat has no sideways to
        // go, so its compression lifts it -- by its own seeded amount, which is
        // why every strip buckles in its own pattern (the seed z in the
        // constructor is flattened by gravity long before anything shrinks).
        // d > r: longer than it wants to be = compressed. A nudge off the steel,
        // bounded, only where it is ON the steel -- an outlet, not a force.
        // ...and only at the nodes the seed picked: the others stay down as the
        // anchors, so the compressed stretch BETWEEN anchors is what rises.
        if (d > r && this.contact[k] && this.contact[k + 1]) {
          const up = Math.min(0.5, (d - r) * 1.5);              // gentler: this ran four times a frame and balled the strip
          if (this.seedz[k] > 0.45) P[a + 2] += up * (0.5 + this.seedz[k]);
          if (this.seedz[Math.min(k + 1, K - 2)] > 0.45) P[b + 2] += up * (0.5 + this.seedz[Math.min(k + 1, K - 2)]);
        }
        P[a] += dx * c; P[a + 1] += dy * c; P[a + 2] += dz * c;
        P[b] -= dx * c; P[b + 1] -= dy * c; P[b + 2] -= dz * c;
      }
      // 2. bending: raw flops, crisp holds -- the middle of each triple is pulled
      //    toward the chord, with an IN-PLANE bias where the fat sits to one side
      for (let k = 1; k + 1 < K; k++) {
        const a = (k - 1) * 3, m = k * 3, b = (k + 1) * 3;
        const c = Math.min(1, 0.5 * (this.cook[k - 1] + this.cook[k]));
        const stiff = 0.04 + 0.55 * c;
        const mx = 0.5 * (P[a] + P[b]), my = 0.5 * (P[a + 1] + P[b + 1]), mz = 0.5 * (P[a + 2] + P[b + 2]);
        // crescent: the long (fat) edge is outside the bow
        const tx = P[b] - P[a], ty = P[b + 1] - P[a + 1], tl = Math.hypot(tx, ty) || 1e-6;
        const nx = -ty / tl, ny = tx / tl;
        const bow = 0.30 * this.asym[k] * c * tl;          // a crescent, not a hook
        // CRISP HOLDS SHAPE: the rest offset of this triple drifts toward its
        // current offset at a rate that climbs with cook -- raw forgets its
        // shape at once (floppy), set bacon keeps whatever it buckled into.
        const R = this.restOff, o = k * 3;
        const cx0 = P[m] - mx - nx * bow, cy0 = P[m + 1] - my - ny * bow, cz0 = P[m + 2] - mz;   // the bow is the fat's, not the set's
        const lock = Math.min(1, dt * (0.2 + 6.0 * c * c));
        R[o] += (cx0 - R[o]) * lock; R[o + 1] += (cy0 - R[o + 1]) * lock; R[o + 2] += (cz0 - R[o + 2]) * lock;
        // ...AND SOME OF IT STRAIGHTENS. Ivy: "Bacon needs to straighten out a
        // little some of the time when cooking. rn it all ends up as balls."
        // Crisping bacon pulls flat as its collagen sets: the locked offsets
        // relax toward zero at a rate this strip was seeded with, so one strip
        // lies out nearly flat while its neighbour keeps its waves.
        if (c > 0.5) { const rl = Math.min(1, dt * this.flatten * (c - 0.5) * 2); R[o] -= R[o] * rl; R[o + 1] -= R[o + 1] * rl; R[o + 2] -= R[o + 2] * rl; }
        const gx = mx + nx * bow + R[o], gy = my + ny * bow + R[o + 1], gz = mz + R[o + 2];
        P[m] += (gx - P[m]) * stiff; P[m + 1] += (gy - P[m + 1]) * stiff; P[m + 2] += (gz - P[m + 2]) * stiff;
        P[a] -= (gx - P[m]) * stiff * 0.5; P[a + 1] -= (gy - P[m + 1]) * stiff * 0.5; P[a + 2] -= (gz - P[m + 2]) * stiff * 0.5;
        P[b] -= (gx - P[m]) * stiff * 0.5; P[b + 1] -= (gy - P[m + 1]) * stiff * 0.5; P[b + 2] -= (gz - P[m + 2]) * stiff * 0.5;
      }
      // 3. the pan: a floor with friction. Bonded (fat not yet rendered) means pinned.
      for (let k = 0; k < K; k++) {
        const i = k * 3;
        if (!inPan(P[i], P[i + 1])) {
          // THE PAN HAS A WALL. A node past the floor's edge used to keep
          // falling with nothing under it -- Ivy: "bacon is still clipping the
          // front of the pan and sometimes falling down towards the floor." Put
          // it back on the edge (bisect toward the centre) and let it lie there.
          let lo = 0, hi = 1;
          for (let it = 0; it < 6; it++) { const m = 0.5 * (lo + hi); if (inPan(P[i] * m, P[i + 1] * m)) lo = m; else hi = m; }
          P[i] *= lo * 0.98; P[i + 1] *= lo * 0.98; Q[i] = P[i]; Q[i + 1] = P[i + 1];
        }
        if (P[i + 2] < 0) P[i + 2] = 0;
        const on = P[i + 2] < 0.4;
        this.contact[k] = on ? 1 : 0;
        if (on) {
          const c = Math.min(1, this.cook[Math.min(k, K - 2)]);
          const slide = c < 0.45 ? 0.0 : 0.35;             // stuck until the fat lets go
          P[i] = Q[i] + (P[i] - Q[i]) * slide; P[i + 1] = Q[i + 1] + (P[i + 1] - Q[i + 1]) * slide;
        }
      }
    }
    this.t += dt;
  }

  /** THE FLIP IS A SNAPSHOT IN FLIGHT. Ivy: "take a snapshot of each bacon and
   *  flip them on their own ... need to turn over like the egg does not just
   *  flip sides." At the toss each strip's shape is frozen and it flies as one
   *  piece on its own clock: rises on a parabola, drifts, and TURNS about its
   *  long axis -- the width squashes to a line and comes back, the underside
   *  arriving mid-turn -- then lands as the snapshot, mirrored if it turned.
   *  Raw strips wobble more in the air; crisp ones go over like planks. */
  toss(up, seedShift = 0) {
    const K = this.K, P = this.pos;
    let h = (this.seedz[0] * 1e6 + seedShift * 7919) | 0;
    const rnd = () => { h = (h * 1103515245 + 12345) % 2147483648; return h / 2147483648; };
    const floppy = 1 - Math.min(1, this.worst());
    const snap = new Float64Array(K * 3); let cx = 0, cy = 0;
    for (let k = 0; k < K; k++) { cx += P[k * 3]; cy += P[k * 3 + 1]; }
    cx /= K; cy /= K;
    for (let k = 0; k < K; k++) { snap[k * 3] = P[k * 3] - cx; snap[k * 3 + 1] = P[k * 3 + 1] - cy; snap[k * 3 + 2] = P[k * 3 + 2]; }
    const T = 0.55 + 0.25 * rnd();
    this.flight = { t: 0, T, snap, cx, cy, up: up * (0.85 + 0.3 * rnd()),
                    dx: (rnd() - 0.5) * 14, dy: (rnd() - 0.5) * 10,
                    turns: rnd() < 0.7 ? 1 : (rnd() < 0.5 ? 0 : 2),          // most go over once
                    wobble: 0.25 * floppy * (rnd() - 0.5), phase: rnd() * 6.28 };
    this.airborne = true; this.turnCos = 1;
    for (let k = 0; k < K; k++) this.contact[k] = 0;
  }
  /** advance the flight; true while still in the air */
  fly(dt) {
    const F = this.flight; if (!F) return false;
    F.t += dt; const u = Math.min(1, F.t / F.T);
    const z = F.up * 0.25 * 4 * u * (1 - u);                     // parabola: peak = up/4 px
    const theta = Math.PI * F.turns * u + F.wobble * Math.sin(u * 9 + F.phase);
    this.turnCos = Math.cos(theta);
    const K = this.K, P = this.pos, Q = this.prev;
    for (let k = 0; k < K; k++) {
      const i = k * 3;
      P[i] = F.cx + F.dx * u + F.snap[i]; P[i + 1] = F.cy + F.dy * u + F.snap[i + 1] * Math.abs(this.turnCos);
      P[i + 2] = z + F.snap[i + 2] * Math.abs(this.turnCos);
      Q[i] = P[i]; Q[i + 1] = P[i + 1]; Q[i + 2] = P[i + 2];
    }
    if (u >= 1) {
      // LANDS LAID OUT, NEAR THE MIDDLE -- as if the cook nudged it with the
      // tongs. Ivy: "a little bias towards landing laid out and in the center
      // of the pan. Like we're adjusting it almost." The landing spot comes
      // 40% back toward the pan's centre and half of the snapshot's bend
      // (each node's offset from the end-to-end chord) is taken out.
      const ax = F.snap[0], ay = F.snap[1], bx = F.snap[(K - 1) * 3], by = F.snap[(K - 1) * 3 + 1];
      const tx = bx - ax, ty = by - ay, tl = Math.hypot(tx, ty) || 1e-6, nx = -ty / tl, ny = tx / tl;
      for (let k = 0; k < K; k++) {
        const ox = F.snap[k * 3] - ax, oy = F.snap[k * 3 + 1] - ay, off = ox * nx + oy * ny;
        F.snap[k * 3] -= nx * off * 0.5; F.snap[k * 3 + 1] -= ny * off * 0.5;
      }
      const lx = (F.cx + F.dx) * 0.45, ly = (F.cy + F.dy) * 0.45;   // 55% back toward the centre
      for (let k = 0; k < K; k++) { P[k * 3] = lx + F.snap[k * 3]; P[k * 3 + 1] = ly + F.snap[k * 3 + 1]; }
      if (F.turns % 2 === 1) { this.face = 1 - (this.face || 0); for (let k = 0; k < K; k++) P[k * 3 + 1] = ly - F.snap[k * 3 + 1]; }
      for (let k = 0; k < K; k++) { P[k * 3 + 2] = Math.max(0, F.snap[k * 3 + 2] * 0.6); Q[k * 3 + 2] = P[k * 3 + 2]; }
      this.flight = null; this.airborne = false; this.turnCos = 1;
      return false;
    }
    return true;
  }
  /** THE FRONT FOLD. Ivy: "it should rarely hang off the front. can you make
   *  it fold itself when that happens? Like the part in the pan stays put and
   *  the messy part folds in." Plate +y is toward the cook (the near wall). A
   *  run of nodes at either end that is past the rim on the front side is
   *  reflected through the last node still on the floor -- the end folds back
   *  over the strip's own body, one thickness up -- and nothing on the floor
   *  moves. Distances along the chain are preserved by the reflection. */
  foldFront(inPan, thick = 0.8) {
    const K = this.K, P = this.pos, Q = this.prev;
    const front = (k) => !inPan(P[k * 3], P[k * 3 + 1]) && P[k * 3 + 1] > 0;
    let folded = false;
    for (const [start, step] of [[0, 1], [K - 1, -1]]) {
      let n = 0; while (n < K - 2 && front(start + step * n)) n++;
      if (!n) continue;
      const pv = (start + step * n) * 3;                       // the pivot: last node on the floor
      for (let j = 0; j < n; j++) {
        const i = (start + step * j) * 3;
        P[i] = 2 * P[pv] - P[i]; P[i + 1] = 2 * P[pv + 1] - P[i + 1]; P[i + 2] = Math.max(P[i + 2], 0) + thick;
        Q[i] = P[i]; Q[i + 1] = P[i + 1]; Q[i + 2] = P[i + 2];
      }
      folded = true;
    }
    return folded;
  }
  /** shift a strip back if it would hang off the front, so that is rare */
  keepOffFront(inPan, R) {
    const K = this.K, P = this.pos, Q = this.prev; let worst = 0;
    for (let k = 0; k < K; k++) { const y = P[k * 3 + 1]; if (y > 0 && !inPan(P[k * 3], y)) worst = Math.max(worst, y - Math.sqrt(Math.max(0, R * R - P[k * 3] * P[k * 3]))); }
    if (worst > 0) for (let k = 0; k < K; k++) { P[k * 3 + 1] -= worst * 0.8; Q[k * 3 + 1] = P[k * 3 + 1]; }
    return worst > 0;
  }

  landed() { let n = 0; for (let k = 0; k < this.K; k++) n += this.contact[k]; return n >= this.K * 0.4; }

  length() { let L = 0; for (let k = 0; k + 1 < this.K; k++) { const a = this.node(k), b = this.node(k + 1); L += Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]); } return L; }
  maxZ() { let m = 0; for (let k = 0; k < this.K; k++) m = Math.max(m, this.pos[k * 3 + 2]); return m; }
  worst() { let w = 0; for (const c of this.cook) w = Math.max(w, c); return w; }
  rawest() { let w = 9; for (const c of this.cook) w = Math.min(w, c); return w; }
}
