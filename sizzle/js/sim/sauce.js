// HOLLANDAISE, IN THE POT. Brunch's boss (BRUNCH.md).
//
// Researched Aug 28 2026 (Cordon Bleu technique page; KitchenNmbrs on holding
// temperatures): hollandaise is an EMULSION -- yolk lecithin holding butter fat
// -- whisked over a bain-marie, held at 65-70 C and never above 70 (the yolk
// coagulates: it scrambles and the fat falls out); below ~45 the butter
// solidifies and it seizes; butter must be drizzled in WHILE whisking or it
// pools unincorporated; left still, it skins. So the three verbs the game has
// are exactly the three things a cook does: the hold drizzles butter, the
// throw is the whisk, the burner's crank is the heat under the bain-marie.
//
// One number the plate reads: C, the emulsion's coherence, 0..1. Everything
// pushes on it. Past BROKEN it does not come back (a broken hollandaise is
// rescued with a fresh yolk, which is a new pot).
export const HOLD_LO = 45, HOLD_HI = 70, BROKEN = 0.25;

export class Sauce {
  constructor(seed = 1) {
    this.seed = seed;
    this.V = 0;          // butter drizzled in, 0..1 of the pot's working volume
    this.T = 40;         // C; yolks go in warm
    this.C = 1.0;        // coherence: the emulsion
    this.W = 0;          // whisk energy, decays
    this.skin = 0;       // 0..1, forms when still
    this.phase = 0;      // the swirl, for the picture
    this.pooled = 0;     // butter that went in unwhisked, 0..1
    this.broken = false;
    this.t = 0;
  }
  /** the throw: a whisk */
  whisk() { this.W = 1.0; this.skin = 0; }
  /** the hold: butter, dV of the working volume this frame */
  pour(dV) {
    if (dV <= 0) return;
    this.V = Math.min(1.2, this.V + dV);
    if (this.W < 0.2) this.pooled = Math.min(1, this.pooled + dV * 1.5);     // poured still: it pools
    else this.pooled = Math.max(0, this.pooled - dV * 0.5);
  }
  /** gas: the burner's share (1 at rest, up to 2.6 cranked, toward 0 starved) */
  step(dt, gas = 1.0) {
    this.t += dt;
    // heat under the bain-marie: at rest it creeps just past the ceiling, so a
    // hollandaise left on an unattended burner breaks -- the crank is faster
    const Teq = 50 + 22 * gas;
    this.T += (Teq - this.T) * 0.12 * dt;
    this.T -= this.W * 2 * dt;                   // whisking cools it and lifts it off
    this.W = Math.max(0, this.W - dt * 0.7);
    this.phase += this.W * 5 * dt;
    // the emulsion
    if (this.T > HOLD_HI) this.C -= (this.T - HOLD_HI) * 0.018 * dt;         // scrambling: the fat falls out
    else if (this.T < HOLD_LO) this.C -= (HOLD_LO - this.T) * 0.006 * dt;    // seizing
    else if (this.W > 0) this.C = Math.min(1, this.C + this.W * 0.12 * dt);  // whisked in the window: it holds
    if (this.pooled > 0 && this.W > 0.2) this.pooled = Math.max(0, this.pooled - this.W * 0.3 * dt);
    this.C -= this.pooled * 0.02 * dt;
    if (this.W < 0.05) this.skin = Math.min(1, this.skin + dt * 0.035);
    this.C = Math.max(0, this.C);
    if (this.C < BROKEN) this.broken = true;
  }
  /** 0..1: what the plate is worth. Thin (too little butter) or thick (too much) both cost. */
  quality() {
    if (this.broken) return 0.1;
    const body = this.V < 0.45 ? this.V / 0.45 : (this.V > 0.95 ? Math.max(0, 1 - (this.V - 0.95) * 2) : 1);
    return Math.max(0, Math.min(1, this.C * body * (1 - 0.6 * this.skin) * (1 - 0.5 * this.pooled)));
  }
  word() {
    if (this.broken) return 'BROKE!';
    if (this.V < 0.45) return 'THIN';
    if (this.skin > 0.5) return 'SKINNED';
    if (this.pooled > 0.3) return 'GREASY';
    if (this.T > HOLD_HI) return 'TOO HOT';
    const q = this.quality();
    return q >= 0.94 ? 'PERFECT' : 'GOOD';
  }
}
