// DOT. You never see her -- she stands at the front of the range, below the
// frame, leaning over the food. What the picture holds is what leaves her
// mouth, and what the room holds is her heart. smoker.py researched the man
// who was here before her (respiration by workload, obstructive I:E ratios,
// measured cigarette draws); the numbers below are HERS, decided Aug 28 2026
// when Ivy handed her to me: "you could decide how she breathes and what her
// heart is like."
//
// HOW SHE BREATHES. Dot has run this diner since 1958, so she is old, not
// sick. Slow and deep: 13 breaths a minute at rest and barely 20 in a rush,
// because she has seen every rush there is; healthy in-to-out of about 1:2,
// stretched a little by sixty years of controlled exhales (1:2.4). Her rate
// lags the line -- nothing on it surprises her. A drag is short and she HOLDS
// it (2.2 s draw, 1.2 s held): that stillness is the tell, same as his was --
// a plate dies and the only thing that happens is her breath stops for three
// seconds. It costs her less than it cost him; she has made her peace with
// the cigarette. Her heart has not.
//
// WHAT HER HEART IS LIKE. 68 at rest, up to 92 on a hard line; every drag adds
// ten beats a minute that take twenty minutes to fade (nicotine does exactly
// this). And it SKIPS: an early beat and then a pause to make up for it --
// about one beat in thirty at rest, more after a drag, more when the line is
// on fire. You feel it under the sizzle as a low double thump, and the pause
// is what you notice. It is the one thing in the room that is not composed.
export const CALM = 13.0, RUSH = 20.0, IE = 2.4;
export const DRAG_S = 2.2, HOLD_S = 1.2, RECOVER_S = 18.0, CIG_DRAGS = 11;

export class Lungs {
  constructor() {
    this.phase = 0; this.value = 0; this.rate = CALM;
    this.dragT = -1; this.sinceDrag = 999; this.strain = 0;
    this.cig = 1.0; this.lit = true; this.ember = 0; this.smoke = 0;
    this.relight = -1;                    // seconds until she lights another
    this.exhale = 0;                      // >0 while air is leaving, how fast
  }
  get held() { return this.dragT >= 0; }
  /** something went wrong. She takes a pull and says nothing. */
  drag(force = false) {
    if (this.dragT >= 0) return false;
    if (!force && this.sinceDrag < 6.0) return false;   // chain-pulling is agitation, and she is not
    if (this.cig <= 0) return false;
    this.dragT = 0; this.sinceDrag = 0; return true;
  }
  lightAnother() { this.cig = 1.0; this.lit = true; this.relight = -1; }
  step(dt, work = 0) {
    this.sinceDrag += dt;
    this.strain = Math.max(0, this.strain - dt / RECOVER_S);
    if (!this.lit) { if (this.relight < 0) this.relight = 8 + 6 * Math.random(); this.relight -= dt; if (this.relight <= 0) this.lightAnother(); }
    const want = CALM + (RUSH - CALM) * Math.min(1, Math.max(0, work)) + 2.0 * this.strain;
    this.rate += (want - this.rate) * Math.min(1, dt * 0.35);          // she does not hurry to meet the line
    const v0 = this.value;
    if (this.dragT >= 0) {
      // THE STILLNESS. Breathing stops; the ember talks.
      this.dragT += dt;
      this.ember = Math.min(1, this.ember + dt * 3.4);
      this.smoke = Math.min(1, this.smoke + dt * 1.6);
      if (this.dragT < DRAG_S) { this.value = Math.min(1, this.value + dt * (1.6 / DRAG_S)); this.cig = Math.max(0, this.cig - (1 / CIG_DRAGS) * (dt / DRAG_S)); }
      if (this.dragT >= DRAG_S + HOLD_S) { this.dragT = -1; this.strain = Math.min(1, this.strain + 0.3); this.phase = 1 / (1 + IE); }   // she lets it go: straight into the exhale
      if (this.cig <= 0) this.lit = false;
      this.exhale = 0; return;
    }
    this.ember = Math.max(this.lit ? 0.12 : 0, this.ember - dt * 1.1);
    this.smoke = Math.max(0, this.smoke - dt * 0.35);
    this.phase = (this.phase + dt * this.rate / 60) % 1;
    const inh = 1 / (1 + IE);
    if (this.phase < inh) { const k = this.phase / inh; this.value = -1 + 2 * (1 - 0.15 * this.strain) * (0.5 - 0.5 * Math.cos(Math.PI * k)); }
    else { const k = (this.phase - inh) / (1 - inh); this.value = (1 - 0.15 * this.strain) * (1 - 2 * Math.pow(k, 1.15)); }
    this.exhale = Math.max(0, (v0 - this.value) / Math.max(dt, 1e-3));   // air leaving, per second
  }
}

export class Heart {
  constructor(rnd = Math.random) {
    this.rnd = rnd; this.bpm = 68; this.t = 0; this.next = 0.88; this.nic = 0;
    this.beats = [];        // events this frame: {strength, skipped}
    this.pause = 0;         // a compensatory pause in progress
  }
  /** a cigarette: ten a minute, twenty minutes to fade */
  drag() { this.nic = Math.min(1.5, this.nic + 1.0); }
  step(dt, work = 0, alarm = 0) {
    this.beats.length = 0;
    this.nic = Math.max(0, this.nic - dt / 1200);
    const want = 68 + 24 * Math.min(1, work) + 10 * this.nic + 8 * alarm;
    this.bpm += (want - this.bpm) * Math.min(1, dt * 0.2);
    this.t += dt;
    if (this.t >= this.next) {
      this.t = 0;
      const period = 60 / this.bpm;
      // the ectopic beat: early, weak, then a pause to make up for it
      const pSkip = (1 / 30) * (1 + 2.5 * this.nic + 3 * alarm);
      if (this.pause > 0) { this.beats.push({ strength: 1.15, skipped: false }); this.pause = 0; this.next = period; }   // the strong beat after the pause
      else if (this.rnd() < pSkip) { this.beats.push({ strength: 0.55, skipped: true }); this.next = period * 1.6; this.pause = 1; }   // early and weak, then the pause
      else { this.beats.push({ strength: 1.0, skipped: false }); this.next = period; }
    }
  }
}
