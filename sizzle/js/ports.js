// The three things that make a frame irreproducible: the clock, the dice, and
// the save.
//
// A golden-image test on a nondeterministic renderer is WORSE than no test. It
// goes red for nothing, you bless it to shut it up, and within a day blessing is
// reflex and the gate means nothing while still looking like coverage.
//
// Measured sources in this game: `Math.random` in till.js (the dine-and-dash
// roll) and formerly in pan.js (removed -- a pan's links are seeded from the pan
// now); three `performance.now()` reads in the page; `t = now/1000` driving the
// flame's breath; and localStorage in four sim modules, which decides HOW MANY
// BURNERS there are -- so a golden taken on one machine's save would not match
// another's at all. `?amp=` freezes exactly one of those five.
//
// This is also what the 608-feature swatch loop needs: rendering "the same
// moment" from two builds is only meaningful if a moment can be named.
export const ports = {
  now: () => performance.now(),
  random: Math.random,
};

/** Deterministic mode. Returns a teardown, though nothing uses it yet.
 *
 * IT MUST NOT BE ABLE TO TOUCH THE REAL SAVE. The obvious implementation is
 * localStorage.clear(), and that would wipe Ivy's diner the first time she
 * opened a URL with the flag on. So the save is shadowed by an in-memory shim
 * for the life of the page instead; her actual storage is never written and
 * never read.
 */
export function deterministic(seed = 1) {
  let t = 0;
  ports.now = () => t;
  ports.tick = (ms) => { t += ms; };

  // mulberry32, the same one web/js/buf.js uses, so a seed means the same
  // sequence everywhere in the codebase.
  let a = (seed >>> 0) + 0x6d2b79f5;
  ports.random = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let x = Math.imul(a ^ (a >>> 15), 1 | a);
    x = (x + Math.imul(x ^ (x >>> 7), 61 | x)) ^ x;
    return ((x ^ (x >>> 14)) >>> 0) / 4294967296;
  };

  const mem = new Map();
  const shim = {
    getItem: (k) => (mem.has(k) ? mem.get(k) : null),
    setItem: (k, v) => { mem.set(k, String(v)); },
    removeItem: (k) => { mem.delete(k); },
    clear: () => mem.clear(),
    key: (i) => [...mem.keys()][i] ?? null,
    get length() { return mem.size; },
  };
  try {
    Object.defineProperty(globalThis, 'localStorage', {
      value: shim, configurable: true, writable: true,
    });
  } catch (e) {
    // If a browser refuses, say so loudly rather than producing a golden that
    // silently depends on whatever save happened to be on the machine.
    console.error('deterministic(): could not shadow localStorage -- ' + e.message);
  }
  return () => {};
}
