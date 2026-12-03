// One gas line, shared. Turning a burner up turns the others down.
//
// Ivy: "i like the idea of a slider under each and turning up one turns the
// rest down" -- and, separately, "Off is a move is good. can always turn
// down a burner."
//
// This is the fix for the thing a four-burner stove was quietly missing:
// four independent burners are four independent timers, and nothing you do
// to one has any bearing on another. A real line has ONE supply, so heat is
// not a setting, it is an ALLOCATION -- and the moment it is an allocation,
// leaning on the egg is a decision about the bacon.
//
// Which also gives the long-press its teeth. Before, cranking bought speed
// with that pan's own margin and cost nothing else. Now it is a theft: every
// second you spend hurrying one dish, three others cool down. That is a
// decision rather than a button, and it needs no currency, no meter and no
// cooldown to enforce.
//
// The total is FIXED. Turning one up must take from somewhere, and it is
// taken proportionally to what each burner has -- so a burner already turned
// down gives up little, and the greedy one gives up most. That keeps a stove
// that has been deliberately unbalanced from being silently flattened by the
// next adjustment.
//
// "Off is a move": a burner can go to zero and stay there, and everything it
// was holding goes to the others. Turning a pan down is how you buy heat for
// a different one, and letting something coast on residual heat while you
// push elsewhere is a real technique rather than a lull.

export const MIN_GAS = 0.0;   // a burner can be fully off, and stay off
export const MAX_GAS = 2.6;   // ...and one burner can hold most of the line

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

// Allocation of one supply across n burners. The sum never changes.
export class GasLine {
  constructor(n) {
    this.n = Math.max(1, n);
    this.total = this.n;                    // one unit each, at rest
    this.g = new Float32Array(this.n).fill(1);
  }

  // A station unlocked. It gets its share out of the same supply -- the
  // line does not get bigger because you earned a burner.
  resize(n) {
    n = Math.max(1, n);
    if (n === this.n) return;
    const old = this.g;
    this.g = new Float32Array(n).fill(1);
    const keep = Math.min(n, old.length);
    for (let i = 0; i < keep; i++) this.g[i] = old[i];
    this.n = n;
    this.total = n;
    this._normalise(null);
  }

  // Ask burner i for `want`. The rest give it up, proportionally.
  set(i, want) {
    if (!(i >= 0 && i < this.n)) return;
    this.g[i] = clamp(want, MIN_GAS, MAX_GAS);
    this._normalise(i);
  }

  nudge(i, amount) {
    this.set(i, this.g[i] + amount);
  }

  // Put the sum back, taking it from everyone except `hold`.
  //
  // Proportional, so a burner already low is not driven negative and a
  // burner running hot gives up the most. Iterated because clipping at zero
  // can leave a remainder that has to come from somewhere else.
  _normalise(hold) {
    for (let iter = 0; iter < 6; iter++) {
      let sum = 0;
      for (let j = 0; j < this.n; j++) sum += this.g[j];
      const excess = sum - this.total;
      if (Math.abs(excess) < 1e-4) break;

      const idx = [];
      for (let j = 0; j < this.n; j++) if (j !== hold) idx.push(j);
      if (idx.length === 0) {
        if (hold !== null) this.g[hold] = this.total;
        break;
      }

      const others = idx.map((j) => this.g[j]);
      const room = excess > 0
        ? others.map((v) => v - MIN_GAS)
        : others.map((v) => MAX_GAS - v);
      const pool = room.reduce((a, b) => a + b, 0);

      if (pool < 1e-6) {
        // nowhere left to take it from: the asker eats the remainder
        if (hold !== null) {
          this.g[hold] = clamp(this.g[hold] - excess, MIN_GAS, MAX_GAS);
        }
        break;
      }

      for (let k = 0; k < idx.length; k++) {
        const j = idx[k];
        this.g[j] = clamp(others[k] - excess * (room[k] / pool), MIN_GAS, MAX_GAS);
      }
    }
  }

  // With nobody leaning on it, the line drifts back toward even.
  relax(dt, rate = 0.55) {
    const even = this.total / this.n;
    const f = Math.min(1.0, rate * dt);
    for (let j = 0; j < this.n; j++) {
      this.g[j] += (even - this.g[j]) * f;
    }
  }
}
