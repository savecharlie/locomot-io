// What you can buy with what you made. One screen, swiped to.
//
// Ported from store.py. Ivy: "they pay for the thermo with their dollars.
// Calc it so they're doing guess work on steaks a considerable time before
// the thermo can be bought. need a store screen to swipe to."
//
// The rule this obeys: a shop is a screen you STAND IN instead of cooking.
// Stations are still bought where you are standing, silently, the moment you
// can afford one (see progress.py -- not ported here). This screen is for
// TOOLS, which change how the game plays rather than how much of it there is.
//
// A tool has to be bought deliberately because owning it is a decision about
// what kind of cook you are. The thermometer is the clearest case: without
// it you judge a steak by looking at it, which is the whole skill; with it
// you get a number. Buying it trades the hardest thing in the game for
// certainty, and that should be a thing you CHOSE, with money you earned
// doing it the hard way for a long time first.
//
// PRICES ARE THE REAL ONES, like everything else in this game. A
// ThermoWorks Thermapen ONE is $109 -- not a game number rounded to look
// like money, it is what the good one costs.

// THE PRICE CANNOT DO THE JOB ALONE. $109 is 108 blind steaks if steak were
// your only income -- twelve and a half hours. But the menu is balanced flat
// at about fifty cents per burner-minute, so a four-burner stove clears $109
// in FIFTY-FIVE MINUTES of cooking anything at all. Money is fungible and a
// price can only gate TIME, never experience of one particular dish.
//
// So each tool also has a THRESHOLD: how many of the relevant dish you have
// cooked before the shop stocks it. Not a lock pretending to be a reason --
// the honest one. You do not know you want a thermometer until you have
// stood there guessing and been wrong, and a shop that offered you one on
// day one would be selling you the answer to a question you have not asked.
//
// key, label, cents, needs (dish or null), n (times cooked), what it does
export const ITEMS = [
  ['thermapen', 'Thermapen ONE',   10900, 'steak',    12,
   'reads the middle of a steak in one second'],
  ['tongs',     'spring tongs',     2400, null,        0,
   'flip without the wrist -- a wider window on every turn'],
  ['scraper',   'bench scraper',    1800, null,        0,
   'clears a pan in one pass'],
];

export const BY_KEY = Object.fromEntries(
  ITEMS.map(([key, label, cents, needs, n, what]) => [key, { label, cents, needs, n, what }])
);

const STORE_KEY = 'sizzle_store';

export class Store {
  constructor() {
    this.owned = new Set();
    this._load();
  }

  _load() {
    try {
      const raw = localStorage.getItem(STORE_KEY);
      if (!raw) return;
      const d = JSON.parse(raw);
      this.owned = new Set(Array.isArray(d.owned) ? d.owned : []);
    } catch (e) {
      // no store yet, or a private window that throws -- start clean, same
      // as the Python's bare except
      this.owned = new Set();
    }
  }

  save() {
    try {
      localStorage.setItem(STORE_KEY, JSON.stringify({ owned: Array.from(this.owned).sort() }));
    } catch (e) {
      // storage full, disabled, or a private window -- swallow it, same as
      // the Python's bare except
    }
  }

  has(key) {
    return this.owned.has(key);
  }

  price(key) {
    return Object.prototype.hasOwnProperty.call(BY_KEY, key) ? BY_KEY[key].cents : 0;
  }

  // Spend the till. Returns True only if it actually happened.
  buy(key, till) {
    if (this.owned.has(key) || !Object.prototype.hasOwnProperty.call(BY_KEY, key)) return false;
    if (!till.spend(this.price(key))) return false;
    this.owned.add(key);
    this.save();
    return true;
  }

  // What the screen draws. An item you have not earned the RIGHT to want is
  // simply not on the shelf -- no teaser, no greyed-out row with a
  // requirement printed on it. The shop stocks what you would ask for.
  rows(till, cooked = null) {
    cooked = cooked || {};
    const out = [];
    for (const [key, label, cents, needs, n, what] of ITEMS) {
      if (needs && (cooked[needs] || 0) < n) continue;
      out.push({
        key, label, cents, what,
        owned: this.owned.has(key),
        afford: till.cents >= cents,
        short: Math.max(0, cents - till.cents),
      });
    }
    return out;
  }
}
