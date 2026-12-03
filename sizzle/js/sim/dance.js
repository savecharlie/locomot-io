// Fall and recovery. Doris Humphrey, 1928.
//
// Ivy: "look up interpretive dance. that's what you're doing and badly rn. do
// it intentionally."
//
// She is right, and what was there deserved the word badly:
//
//     sway = 2.1 * drive * sin(2*pi*t/period + phase)
//
// A sine wave with a volume knob. Perfectly symmetric, never still,
// identical every cycle, and the only thing the music changed was how big it
// was. That is a metronome, not a body.
//
// ## What the discipline actually says
//
// Interpretive dance begins with Isadora Duncan around 1900 and its second
// generation -- Graham, Humphrey, Weidman -- built the techniques still
// taught now. Humphrey's is the one that applies here, because it is
// GENERATIVE rather than descriptive, and because it is exactly contemporary
// with the records this stove is dancing to: she left Denishawn in 1928, and
// these sides were cut 1923-1925.
//
// Her principle is fall and recovery, which she called "the arc between two
// deaths". At one extreme the body surrenders to gravity; at the other it
// holds perfect balance. Both are death. Dance is the arc between them.
//
// Three things follow, and the old code violated all three.
//
// 1. THE FALL AND THE RECOVERY ARE NOT THE SAME SHAPE. A fall is fast and
// free -- gravity does it. A recovery is slow and effortful -- muscle does
// it, and it costs. A sine spends equal time going out and coming back,
// which is why it reads as a machine. Here the fall takes 28% of the cycle
// and accelerates; the recovery takes the other 72% and arrives gently.
//
// 2. "The more dramatic the movement, the more dramatic the recovery should
// be." Humphrey's own words. The recovery is not a constant return-to-zero,
// it is scaled to what it is recovering from. A big fall earns a big
// rebound past centre; a small one barely disturbs the body.
//
// 3. STILLNESS IS ONE OF THE TWO DEATHS, SO IT HAS TO BE VISITED. Constant
// motion is the other one. This is the part that matters most, and it
// explains something from months ago I never understood: Ivy rejected an
// earlier version where every pan grooved continuously -- "ugh no" -- and I
// filed it as taste. It was not taste. It was perfect balance on one side
// and unbroken motion on the other, both deaths, nothing in between.
// Humphrey named the fault in 1928.
//
// ## Three clocks, where there was one
//
// A body keeps more than one time. Water Study (1928) was danced to no
// music at all -- the dancers moved to their own breathing. So:
//
//     BEAT     the fall fires on an onset, not on a phase accumulator
//     PHRASE   the breath: a slow swell across several beats, scaling everything
//     STILL    below a threshold of musical energy the dance STOPS, not shrinks
//
// The beat is when. The breath is how much. The stillness is what makes
// either one visible.

// One dancer -- here, one pan. Fed onsets, returns a displacement.
export class FallRecovery {
  // share of the cycle spent falling. The rest recovers.
  static FALL = 0.28;
  // how far past centre a big fall throws the recovery
  static REBOUND = 0.34;

  constructor(phase = 0.0) {
    this.t = 1.0;          // position in the current arc, 0..1 (1 = at rest)
    this.amp = 0.0;        // how big THIS fall was
    this.phase = phase;    // this dancer's own offset in the breath
    this.breath = 0.0;
    this.still = true;
  }

  // A beat landed. Fall.
  //
  // Only from a body that has recovered -- interrupting an arc halfway is
  // what makes a dancer look like a puppet being jerked. A stronger beat
  // arriving mid-recovery can still take over, because a body really does
  // get hit again before it is ready; a weaker one waits its turn.
  strike(force) {
    if (this.t < 0.55 && force <= this.amp * 1.15) return false;
    this.t = 0.0;
    this.amp = Math.max(0.0, Math.min(1.0, force));
    return true;
  }

  // Advance. `period` is one beat in seconds; `energy` is 0..1 loudness.
  // UPSET. Ivy: "dance like they're upset when something is burning." In
  // Humphrey's terms: the recovery is lost. The fall still happens but it is
  // not answered by a controlled rise -- the body snaps back without grace, on
  // the off-beats as much as the beats, and never settles. Implemented as a
  // recovery three times too fast with a rattle on it; the strikes that drive
  // it come from the page (off-beats while burning).
  step(dt, period, energy, upset = 0) {
    this.upset = upset;
    // THE BREATH -- a phrase is about four beats, and it is a slow sine
    // because breathing IS smooth. This is the one place a sine belongs.
    this.breath += dt / Math.max(period * 4.0, 0.4);
    const b = 0.55 + 0.45 * Math.sin(2 * Math.PI * this.breath + this.phase);

    // STILLNESS: one of the two deaths, and it must actually be reachable.
    // Not a scale factor -- a stop. A quiet passage leaves the body at
    // rest, and the next fall reads because of it.
    this.still = energy < 0.16;
    if (this.still) {
      this.amp *= 0.90;
    }

    const speed = 1 + 2.0 * (this.upset || 0);
    this.t = Math.min(1.0, this.t + dt * speed / Math.max(period * 0.92, 0.18));
    let d = this.displacement() * b;
    if (this.upset > 0 && this.t < 1) d *= 1 + 0.6 * this.upset * Math.sin(this.t * 41.0 + this.phase);
    return d;
  }

  // The arc itself, in units of this fall's amplitude.
  displacement() {
    const u = this.t;
    if (u >= 1.0) return 0.0;
    if (u < FallRecovery.FALL) {
      // THE FALL. Accelerating, because gravity is doing it and gravity is
      // free. Quadratic is not a stylisation, it is what falling is.
      const k = u / FallRecovery.FALL;
      return -this.amp * (k * k);
    }
    // THE RECOVERY. Longer than the fall and effortful, and it overshoots
    // centre in proportion to the fall it is answering -- Humphrey: "the
    // more dramatic the movement, the more dramatic the recovery should be."
    const k = (u - FallRecovery.FALL) / (1.0 - FallRecovery.FALL);
    const ease = 1.0 - (1.0 - k) ** 2;            // arrives gently
    const rise = -this.amp * (1.0 - ease);
    // The overshoot happens AFTER the body has come back through centre --
    // peaked across k=0.6..1.0. Spread over the whole recovery it simply
    // cancelled against the rise and never showed (max +0.001, measured).
    // A real recovery passes centre and goes slightly beyond before
    // settling; that little rise at the end is what makes it read as a body
    // catching itself rather than a weight being winched back.
    let over = 0.0;
    if (k > 0.60) {
      over = this.amp * FallRecovery.REBOUND * Math.sin(Math.PI * (k - 0.60) / 0.40);
    }
    return rise + over;
  }
}
