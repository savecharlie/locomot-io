// The till. You are not paid for the food -- you are TIPPED on it.
//
// Ported from till.py. Ivy: "you should make less in tips for raw food", and
// earlier, "eggs should just earn less coins than pancakes" and "coins
// unlock".
//
// Tipping is the right mechanic here and not just the flavourful one, because
// it is the only payment model that matches the game: nobody sends a plate
// back, there is no fail state, no rejected order. A tip does exactly that --
// the diner takes the check either way, the plate always goes out, and the
// only thing that varies is what the person eating it thought of you. Raw
// eggs still get eaten. They just get eaten by somebody who leaves thirty
// cents.
//
// PRICES ARE REAL, looked up rather than invented (see till.py for sourcing).
// TIP RATES are the real American ladder: stiffed at 0 for food you would
// send back, ~10% for grudging, the customary 15-20% for good, and over 25%
// for the plate somebody tells their friend about.

// pyRound: Python 3's round() is round-half-to-even (banker's rounding);
// JS's Math.round() always rounds .5 up. They disagree on real values in this
// file -- e.g. 1850*0.27 = 499.50000000000006 rounds the same either way, but
// 950*1*0.27 = 256.5 is 256 in Python and would be 257 under Math.round. Every
// int(round(...)) in the Python is ported through THIS, never Math.round,
// or the JS and Python numbers silently diverge on exact ties. Only ever
// called on non-negative values here (prices, tips, pay -- nothing in this
// file goes negative).
function pyRound(x) {
  const floor = Math.floor(x);
  const diff = x - floor;
  if (diff < 0.5) return floor;
  if (diff > 0.5) return floor + 1;
  return (floor % 2 === 0) ? floor : floor + 1; // exact tie -> nearest even
}

// à-la-carte, in CENTS. The coin is the cent -- a small enough unit that a
// single good plate is a visible number and a shift adds up to something you
// could actually spend, without a fake currency with a name.
// PRICED AS ORDERS, NOT AS PIECES. The pan yields ORDERS, so a pan of bacon
// serves four tables and is priced four times.
//
// The menu is balanced flat on burner-minute on purpose: money per
// burner-minute is basically price over cook time, so fast cheap food always
// wins on that axis unless the long dishes pay out in BATCHES (see YIELD).
// What changes as you progress is how much of the stove you can hold at once,
// not how well any one dish pays.
export const MENU = {
  egg:      700,     // two eggs, any style
  pancake:  950,     // a short stack
  bacon:    500,     // a side of three
  sausage:  550,     // a side of links
  hash:     500,     // a side of home fries
  omelette: 1200,
  hollandaise: 400,  // the sauce, by the ladle -- the benedict is the plate    // three-egg cheese omelette (Silver Diner $12.99) -- the boss pan
  steak:   1850,     // and to temperature, which is the whole risk
  soup:     650,
};
export const DEFAULT = 300;

export function price(dish) {
  return Object.prototype.hasOwnProperty.call(MENU, dish) ? MENU[dish] : DEFAULT;
}

// What somebody actually leaves, given how the plate came out.
//
// Deliberately NOT smooth. A tip is a decision a person makes at a table, and
// people do not tip on a continuum -- they land on a number. The steps are
// what make the difference between a good plate and a perfect one feel like
// something you DID rather than a rounding error, and they let raw be
// genuinely punishing without the game ever refusing the plate.
export function rate(q) {
  if (q < 0.35) return 0.00;   // raw, or carbon. Eaten, not paid for.
  if (q < 0.55) return 0.08;   // they left something to be polite
  if (q < 0.72) return 0.12;
  if (q < 0.86) return 0.16;   // ordinary good service
  if (q < 0.94) return 0.20;
  return 0.27;                 // the one they mention on the way out
}

// Cents earned for this plate. Never negative -- a bad plate costs you the
// tip, and that is already the whole of the punishment.
//
// Scaled by the batch, because six rashers are six people's breakfast and six
// people tip.
export function tip(dish, q) {
  const qq = Math.max(0.0, Math.min(1.0, q));
  return pyRound(price(dish) * portions(dish) * rate(qq));
}

// WHAT AN INGREDIENT COSTS YOU, in cents. Ivy: "losing food should set you
// back and mean ... oh yeah putting down a steak should cost market price!"
// and "Eggs are always free (presumably there's a chicken)".
//
// FOOD COST, charged THE MOMENT IT TOUCHES THE GRILL -- charging only on
// waste made putting a steak down free, since the risk would only arrive
// after you'd already failed. Charging on commitment means the money is gone
// the second you decide, and every plate after that is you earning it back.
//
// The RATE is the real one: restaurant food cost runs 28-35% of menu price;
// 32% sits in the middle and makes the margins honest.
//
// EGGS ARE NOT FREE -- BUT YOU CANNOT RUN OUT OF THEM. Ivy: "Eggs aren't free
// but you can't run out. Once you start you're paying for them on your
// streak, but if you go broke you always get one more egg." A free dish is
// free money and nothing is ever at stake; an egg that COSTS but can never be
// refused keeps every plate honest while making it impossible to be locked
// out of the game by being broke.
export const FOOD_COST = 0.32;
export const ALWAYS = ['egg'];

// YOU DON'T COOK ONE RASHER. YOU LAY A PAN OF THEM.
//
// A fast dish is one portion because it is made to order; a slow one is a
// BATCH. The long cook time is the price of the batch, not of the portion,
// so the middle of the menu stops being a punishment for progressing.
export const YIELD = {
  egg:      1,      // to order
  pancake:  1,      // a short stack IS the order
  bacon:    4,      // one pan, four tables
  sausage:  5,
  hash:     5,
  steak:    1,      // to order, and to temperature
  soup:     4,
  omelette: 1,      // to order; one omelette is one plate
  hollandaise: 1,
};

export function portions(dish) {
  return Object.prototype.hasOwnProperty.call(YIELD, dish) ? YIELD[dish] : 1;
}

export function stockCost(dish) {
  // a pan of six rashers costs six rashers
  return pyRound(price(dish) * FOOD_COST * portions(dish));
}

// BASE PAY, AND IT IS NOT FAIR. Ivy: "there should be base pay + tips and
// its not fair and there's dine and dashers".
//
// Base pay is a cut of the CHECK, paid whether the plate was any good or not,
// because the diner sells it either way -- that's what makes a big ticket
// worth cooking at all. A tipped worker is paid a sub-minimum base and the
// customer is supposed to make up a difference nobody guarantees. Set
// against FOOD_COST so the margin is real: base alone slightly clears the
// stock, and the tip is the part worth cooking well for.
export const BASE_RATE = 0.37;

export function basePay(dish) {
  return pyRound(price(dish) * BASE_RATE * portions(dish));
}

// ...AND SOMETIMES YOU GET NOTHING. Ivy: "and there's dine and dashers".
// Rare, random, and NOT YOUR FAULT -- every other number in this file answers
// to how well you cooked; this one does not answer to anything. It does not
// break your streak. You cooked it right; somebody left.
export const DASH_CHANCE = 0.035;

// THE STREAK. Ivy: "Your whole streak mathematically needs to depend on
// doing well consistently and it needs to hurt more to fuck up the biggest
// ticket food."
//
// The stake could not be money -- there's no rate that makes buying your own
// inventory and being tipped on it profitable, so a purely monetary gamble
// is just a slower way to go broke. What IS worth gambling is the run.
// Consecutive good plates multiply every tip; put a steak down and you are
// staking that multiplier on a dish you have less practice with. Land it and
// the streak pays out on the biggest number on the menu. Burn it and you
// lose the stock AND the run.
export const STREAK_STEP = 0.14;   // what each consecutive good plate adds
export const STREAK_CAP = 12;      // ...and where it stops climbing
export const STREAK_KEEP = 0.72;   // the quality a plate must hit to continue a run

export function streakMult(n) {
  return 1.0 + STREAK_STEP * Math.min(Math.trunc(n), STREAK_CAP);
}

const STORE_KEY = 'sizzle_till';

export class Till {
  // rng: a zero-arg function returning [0,1), used ONLY for dine-and-dash.
  // Defaults to Math.random for real play; tests inject a seeded generator
  // (see web/js/buf.js's rng(seed)) or a fixed-value fake so the deterministic
  // parts of take() can be checked apart from the roll, and the dash RATE
  // checked over many samples rather than any single draw.
  constructor(rng = Math.random) {
    this._rng = rng;
    this.cents = 0;
    this.plates = 0;
    this.stiffed = 0;      // how many went out unpaid, for the shift card
    this.streak = 0;       // consecutive plates at or above STREAK_KEEP
    this.best = 0;
    this.dashed = 0;
    this.cooked = {};
    this.lastBase = 0;
    this.lastDashed = false;
    this._load();
  }

  _load() {
    try {
      const raw = localStorage.getItem(STORE_KEY);
      if (!raw) return;
      const d = JSON.parse(raw);
      this.cents = parseInt(d.cents, 10) || 0;
      this.plates = parseInt(d.plates, 10) || 0;
      this.best = parseInt(d.best, 10) || 0;
      this.cooked = Object.assign({}, d.cooked);
    } catch (e) {
      // no store yet, or a private window that throws -- start clean, same
      // as the Python's bare except
    }
  }

  save() {
    try {
      localStorage.setItem(STORE_KEY, JSON.stringify({
        cents: this.cents, plates: this.plates,
        best: this.best, cooked: this.cooked,
      }));
    } catch (e) {
      // storage full, disabled, or a private window -- swallow it, same as
      // the Python's bare except
    }
  }

  canStart(dish) {
    return ALWAYS.includes(dish) || this.cents >= stockCost(dish);
  }

  // Stock hits the grill. The money is gone NOW.
  //
  // Returns the cents charged, or null if you could not cover it -- a cook
  // with four dollars does not get to put down a steak.
  /** Could this dish be started right now, without charging for it?
   *
   * The same question `start()` answers destructively. Split out because the
   * hold has to ask BEFORE handing the player an ingredient to aim -- Ivy:
   * "Worse than THAT you aim an egg for no reason." */
  canStart(dish) {
    if (ALWAYS.includes(dish)) return true;
    return this.cents >= stockCost(dish);
  }

  start(dish) {
    let c = stockCost(dish);
    if (c > this.cents) {
      if (!ALWAYS.includes(dish)) return null;
      // THE LAST EGG. You are short, and you get it anyway -- the till goes
      // to zero rather than refusing you. This is the only place in the
      // game where the rules bend, and it is what makes "there is no fail
      // state" a mechanism instead of a slogan.
      c = this.cents;
    }
    this.cents -= c;
    this.save();
    return c;
  }

  // A plate went out. Returns the tip in cents, so the caller can SHOW it.
  //
  // Binned food earns nothing and is not a plate -- scraping something into
  // the trash is not service, it is you deciding it never happened. That is
  // the one place the player can spend food with no return, which is what
  // makes scraping a real decision rather than a free undo.
  take(dish, q, binned = false) {
    if (binned) {
      // already paid for on the way in -- binning it simply means you never
      // earn it back, which is loss enough
      this.streak = 0;
      this.save();
      return 0;
    }
    // THE MULTIPLIER IS APPLIED, THEN UPDATED -- so the plate that breaks a
    // run still gets paid at the rate the run had earned. Losing the streak
    // is the punishment; being retroactively docked for it as well would be
    // two punishments for one mistake.
    const dashed = this._rng() < DASH_CHANCE;
    // NO STREAK MULTIPLIER. Ivy: "no ratings..."
    //
    // This read `tip(dish, q) * streakMult(this.streak)`, which is a faithful
    // port -- and NORTH_STAR's Never list rules it out by name: "Queue. Ticket
    // timer. Customers-waiting count. STREAK. Combo meter." The Never list is
    // the newer document and it wins; the port being correct is not a defence,
    // it is just where the mechanic came from.
    //
    // It also fought the rest of the design. A multiplier makes the value of a
    // plate depend on the plates BEFORE it, so a good egg is worth less when
    // you are cold and more when you are hot -- which turns the money into a
    // rating of the player instead of a price for the food, and rewards not
    // taking risks near a long run. Every plate is now worth exactly what it is.
    //
    // streakMult() itself stays exported and stays under test: those assertions
    // check the PORT against Python reference values, and that is still a true
    // thing to know. Nothing in the game calls it.
    let t = tip(dish, q);
    let pay = basePay(dish);
    if (q < 0.35) {
      // THE DINER CANNOT SELL IT. No check exists, so there is no base pay
      // and no tip -- you are simply out the stock.
      pay = 0;
      t = 0;
    }
    if (dashed) {
      // they walked. No check, so no base and no tip.
      t = 0; pay = 0;
      this.dashed += 1;
    }
    this.cents += t + pay;
    this.plates += 1;
    this.cooked[dish] = (this.cooked[dish] || 0) + 1;
    this.lastBase = pay;
    this.lastDashed = dashed;
    if (q >= STREAK_KEEP) {
      this.streak += 1;
      this.best = Math.max(this.best, this.streak);
    } else {
      this.streak = 0;
    }
    if (t === 0) {
      this.stiffed += 1;
    }
    this.save();
    return t;
  }

  spend(cents) {
    if (cents > this.cents) return false;
    this.cents -= cents;
    this.save();
    return true;
  }

  money() {
    const dollars = Math.floor(this.cents / 100);
    const rem = this.cents % 100;
    return '$' + dollars + '.' + String(rem).padStart(2, '0');
  }
}
