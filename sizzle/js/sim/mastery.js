// How good you actually are at a station, and what that earns.
//
// Ported from mastery.py. Comments condensed -- read mastery.py for the full
// reasoning; the short version:
//
// MASTERY IS NOT A COUNT. No "12/20 eggs", no percentage bar, no streak --
// counting was done TO Ivy, and craft was never a tally anyway.
//
// MASTERY IS YOUR FLOOR RISING. It is the WORST of your recent work at a
// station, not the best and not the average. PERFECT, PERFECT, RAW! is not
// two-thirds of a cook -- the average hides exactly the thing that matters.
// Time matters too, as a floor of its own: you cannot master a station in
// four dishes however well they went, because you have not met it in enough
// states.
//
// A mastered station SEASONS -- the progress bar is the pan (see the render
// side), not a reward token.

// need() looks up a station's position in the unlock ladder, ordered by cook
// time -- mirrors mastery.py's lazy `import progress` inside need().
import { ORDER } from './progress.js';

// port/PORT_CONTRACT.md: persistence uses localStorage in place of the JSON
// file, behind the same method names, every access in try/catch. Was
// ~/.sizzle_mastery.json in mastery.py.
const STORAGE_KEY = 'sizzle_mastery';

export const WINDOW = 6;       // how many recent dishes count as "recently"
export const FLOOR_OK = 0.72;  // GOOD. the floor has to sit here, not the average

// HOW MANY, PER STATION, GROWING. Ivy: "should be five good eggs, 10 good
// pancakes, and be incremental that way".
//
// A flat ten for everything was wrong in both directions. Ten eggs is too
// much to ask before you have any reason to care; ten sausages is eleven
// minutes each and by then you are being asked for a shift. Growing the
// requirement matches the growing commitment -- and the dishes are ordered
// by COOK TIME (see progress.js), so the ask rises twice over, once in count
// and once in minutes.
export function dishesFor(i) {
  return 5 * (i + 1); // 5, 10, 15, 20, 25
}

export const MIN_DISHES = 10; // the default when a station's position is unknown

// ONE BAD DISH IS FORGIVEN. Outside feedback, and it lands:
//
//   "If I nail 15 eggs and one bad physics bounce on the 16th resets my
//    window, that's not measuring mastery; that's demanding robotic
//    perfection... the player feels robbed by the simulation rather than
//    their own lack of skill."
//
// Some of the variance is NOT the player's -- the sausages are a rigid-body
// sim, pans get shoved by the music, a cylinder can roll somewhere stupid
// through nobody's fault. So the floor drops the single worst dish in the
// window. Consistency still has to be real -- TWO bad dishes in six and you
// are not there -- but one is allowed to have been the stove's fault rather
// than yours. The difference between "never fails" and "recovers", and a
// cook is the second.
export const FORGIVE = 1;

function loadStore() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return { hist: {}, total: {} };
    const d = JSON.parse(raw);
    const hist = {};
    for (const [k, v] of Object.entries(d.hist || {})) hist[k] = Array.from(v);
    return { hist, total: Object.assign({}, d.total || {}) };
  } catch (e) {
    return { hist: {}, total: {} };
  }
}

export class Mastery {
  // One record per station name, persisted across sessions.
  constructor() {
    this.hist = {};  // name -> [quality, ...] most recent last
    this.total = {}; // name -> dishes ever
    const loaded = loadStore();
    this.hist = loaded.hist;
    this.total = loaded.total;
  }

  record(name, quality) {
    const h = this.hist[name] || (this.hist[name] = []);
    h.push(Math.round(Number(quality) * 1000) / 1000);
    if (h.length > WINDOW) h.splice(0, h.length - WINDOW);
    this.total[name] = (this.total[name] || 0) + 1;
    this._save();
  }

  _save() {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify({ hist: this.hist, total: this.total }));
    } catch (e) {
      // no-op, same as the Python's silent except
    }
  }

  // The worst of the recent window, minus the worst one dish.
  floor(name) {
    const h = this.hist[name] || [];
    if (h.length < WINDOW) return 0.0;
    const sorted = h.slice().sort((a, b) => a - b);
    return sorted[FORGIVE];
  }

  // How many dishes this particular station asks for.
  need(name) {
    const i = ORDER.indexOf(name);
    if (i === -1) return MIN_DISHES;
    try {
      return dishesFor(i);
    } catch (e) {
      return MIN_DISHES;
    }
  }

  // 0..1. How seasoned this station's pan is.
  //
  // Blends the rising floor with time served, because a station you have
  // only just met cannot be mastered however the first few went -- and both
  // have to be true, so it is the smaller of the two rather than a sum.
  level(name) {
    const f = this.floor(name) / FLOOR_OK;
    const t = (this.total[name] || 0) / this.need(name);
    return Math.max(0.0, Math.min(1.0, Math.min(f, t)));
  }

  // How many more good dishes from here. Ivy: "it should say how many
  // perfect eggs away from unlocking i am."
  //
  // Not a tally of what you have done -- a statement of what is left. Two
  // conditions have to be true at once -- the recent floor has to be up, and
  // you have to have met the station enough times -- so the honest answer is
  // whichever takes longer.
  toGo(name) {
    const h = (this.hist[name] || []).slice();
    // the countdown has to forgive the same dish the floor does, or the sign
    // would tell her she owes six after one slip while the unlock only
    // needed one. Walk it forward: how many good dishes from here until the
    // window holds enough of them.
    let byFloor = 0;
    while (byFloor <= WINDOW) {
      const w = h.concat(new Array(byFloor).fill(1.0)).slice(-WINDOW);
      if (w.length >= WINDOW) {
        const sorted = w.slice().sort((a, b) => a - b);
        if (sorted[FORGIVE] >= FLOOR_OK) break;
      }
      byFloor += 1;
    }
    const byTime = Math.max(0, this.need(name) - (this.total[name] || 0));
    return Math.max(byFloor, byTime);
  }

  mastered(name) {
    return this.level(name) >= 1.0;
  }

  forget() {
    this.hist = {};
    this.total = {};
    this._save();
  }
}
