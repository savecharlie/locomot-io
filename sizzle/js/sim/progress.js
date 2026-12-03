// What you have earned. One station, and one empty burner waiting.
//
// Ported from progress.py. Ivy: "They're too far apart and shouldn't even be
// there until you earn it. Just one more empty burner waiting. the
// backburner. Container for name. and you should only start with one".
//
// The stove had every station on it from the first second, which gives away
// the whole shape of the thing before you have cooked anything. So: you
// start with ONE. Behind it sits exactly one more burner, empty, unlit and
// unnamed -- the back burner. It is not a locked door with a price on it; it
// is a piece of equipment you can see, that has nothing on it yet, and the
// only thing that puts something on it is getting good at the one in front
// of you. The next station has no name until it has one, because you have
// not learned what you are going to cook on it yet.

// THE ORDER IS COOK TIME, SHORTEST FIRST. Ivy: "Unlock should be in order of
// time is takes to cook!" -- which is how anybody learns a stove: a short
// dish is a whole loop (start, watch, judge, plate) in under a minute, so you
// meet the ENTIRE mechanic many times before anything asks you to commit. A
// long dish is the same mechanic with the stakes multiplied.
//
// progress.py takes this from line.MENU (by Recipe.total, ascending) rather
// than writing it down, so it cannot drift out of step with the recipes. This
// port hard-codes the result of that computation because line.py is a
// rendering-side timing/recipe module, not part of this port pass -- but it
// MUST stay in step with line.py's MENU. Verified against the live Python
// (HOME=/tmp/portref python3 -c "...progress.ORDER...") on the port date:
// egg (165s) < pancake (240s) < bacon (540s) < hash (600s) < sausage (660s).
// If line.py's MENU totals ever change, or a new HAVE_ART dish is drawn, this
// array must be recomputed and re-verified against the Python the same way.
export const HAVE_ART = ['egg', 'pancake', 'bacon', 'hash', 'sausage', 'omelette'];

// THE BOSS GOES LAST, whatever its clock says: the omelette (210 s) would seat
// second on the ladder; it is the sixth pan by design (Ivy, Aug 28 2026: "that
// makes it a showstopper/boss"). progress.py appends BOSS after the sort.
export const ORDER = ['egg', 'pancake', 'bacon', 'hash', 'sausage', 'omelette'];

// ONE LADDER PER MEAL. Ivy: "6 pans for breakfast, brunch, lunch, dinner, and
// then you unlock a 24 hour menu where pans rotate between dishes from all
// menus" / "a new meal's stove starts with NO PANS -- the burners unlock the
// way breakfast's did, one dish at a time" (MENUS.md, Aug 28 2026). Each menu
// is its own ladder with its own boss and its own save, built like breakfast's:
// that meal's DRAWN dishes by cook time, the boss appended. Brunch (BRUNCH.md)
// is pot / egg / bacon / ham / French toast / toast; only egg, bacon and
// hollandaise have art today, so the ladder is egg (165 s) < bacon (540 s),
// then the pot. Toast (150 s) seats first the day it is drawn.
// Hard-coded like ORDER, verified against progress.MENUS in the Python:
//   HOME=/tmp/x python3 -c "import progress as P; print([m['order'] for m in P.MENUS])"
// A meal OPENS when the one before it is fully earned (opened()).
export const MENUS = [
  { name: 'breakfast', order: ORDER,                          key: 'sizzle_unlocked' },
  { name: 'brunch',    order: ['egg', 'bacon', 'hollandaise'], key: 'sizzle_unlocked_brunch' },
];
export const orderOf = (m = 0) => MENUS[m].order;

// port/PORT_CONTRACT.md: persistence uses localStorage in place of the JSON
// file, behind the same method names, every access in try/catch. Was
// ~/.sizzle_unlocked.json in progress.py.
const STORAGE_KEY = 'sizzle_unlocked';
const keyOf = (m = 0) => MENUS[m].key;   // one save per meal

function ever(m = 0) {
  try {
    const raw = localStorage.getItem(keyOf(m));
    if (!raw) return new Set();
    const d = JSON.parse(raw);
    return new Set(d.ever || []);
  } catch (e) {
    return new Set();
  }
}

function remember(name, n, m = 0) {
  const ev = ever(m);
  ev.add(name);
  try {
    localStorage.setItem(keyOf(m), JSON.stringify({ n: Math.trunc(n), ever: Array.from(ev).sort() }));
  } catch (e) {
    // no-op, same as the Python's silent except
  }
}

// Has this dish EVER been mastered? Earned is earned, PER DISH.
//
// The ratchet already protected the unlock COUNT, and that was not the whole
// of it: the progression loop walks ORDER and stops at the first dish that
// is not mastered RIGHT NOW, so a live dip in an early station's floor could
// hide a later station that was already learned. Mastery is deliberately a
// live reading that can fall -- that is what makes it a floor rather than a
// total. But a live reading is the wrong thing to gate PROGRESS on, because
// progress is a thing you did, not a thing you are currently doing. So the
// fact of having mastered a dish is remembered, and the reading goes on being
// live for everything else it feeds -- the pan seasoning, the sign, how good
// you currently are.
export function learned(name, skill, m = 0) {
  if (ever(m).has(name)) return true;
  if (skill.mastered(name)) {
    remember(name, count(m), m);
    return true;
  }
  return false;
}

function count(m = 0) {
  try {
    const raw = localStorage.getItem(keyOf(m));
    const d = raw ? JSON.parse(raw) : {};
    return Math.max(1, Math.trunc(d.n || 1));
  } catch (e) {
    return 1;
  }
}

// WHAT THE NEXT BURNER COSTS, IN CENTS. Ivy: "the next unlock should cost
// real dollars."
//
// Mastery earns you the RIGHT to the station; the money decides WHEN you get
// it. There is no shop and no menu -- you are not buying an unlock, you are
// buying the PAN. When you have earned the station and the jar holds enough,
// the burner lights, on the range where you are standing.
//
// The numbers are real cookware, not game currency: a commercial fry pan
// runs roughly $30-60 depending on size, and prices climb with the station
// because the later dishes need heavier kit -- a griddle for pancakes, a
// proper heavy-bottomed pan for hash.
export const COST = [0, 2800, 3600, 4800, 6500, 8000, 9500];

// Cents to put station i into service.
export function costOf(i) {
  if (i < COST.length) return COST[i];
  return COST[COST.length - 1] + 1500 * (i - COST.length + 1);
}

// How many stations are EARNED. A RATCHET -- earned is earned.
//
// This is recomputed from live mastery every time, and mastery can fall
// (that is the point of it: the floor is your WORST recent dish). So one
// mediocre egg took Ivy's pancake station away again after she had unlocked
// it and cooked on it -- that is not a difficulty setting, it is
// confiscation, and it punishes the exact thing the game wants, which is
// trying a station you are still shaky at. So mastery stays a live reading
// and can dip; the UNLOCK it earned does not. You learned it, the pan is
// yours.
export function unlocked(skill, till = null, m = 0) {
  const ORDER_ = orderOf(m);
  if (!opened(m, skill, till)) return 0;
  let have = 1;
  try {
    const raw = localStorage.getItem(keyOf(m));
    if (raw) {
      const d = JSON.parse(raw);
      have = Math.max(1, Math.trunc(d.n || 1));
    }
  } catch (e) {
    have = 1;
  }
  let n = 1;
  for (const name of ORDER_) {
    if (learned(name, skill, m)) {
      n += 1;
    } else {
      break;
    }
  }
  n = Math.max(n, have);
  n = Math.min(n, ORDER_.length);
  // ...and now it also has to be PAID FOR. Mastery can run ahead of the
  // money -- you can be good enough for a station you cannot afford yet,
  // which is a true thing about kitchens and gives the tips somewhere to go.
  // Only ONE station is bought at a time, in order, so a big jar cannot skip
  // a rung you have not earned.
  if (till !== null && till !== undefined) {
    while (n > have) {
      const price = costOf(have);
      if (!till.spend(price)) break;
      have += 1;
      remember(ORDER_[Math.min(have - 1, ORDER_.length - 1)], have, m);
    }
    return have;
  }
  if (n > have) {
    remember(ORDER_[Math.min(n - 1, ORDER_.length - 1)], n, m);
  }
  return n;
}

// Is this meal's stove open at all? Breakfast always; every later meal the
// moment the one before it is fully earned (all its burners, boss included).
// Until then the stove stands there bare -- no pans, no names.
export function opened(m, skill, till = null) {
  if (m === 0) return true;
  return unlocked(skill, till, m - 1) >= orderOf(m - 1).length;
}

// Cents still needed for the next burner, or 0 if it is not the money that
// is holding you up.
export function owed(skill, till, m = 0) {
  const ORDER_ = orderOf(m);
  const have = unlocked(skill, till, m);
  if (have === 0) return 0;
  let n = 1;
  for (const name of ORDER_) {
    if (learned(name, skill, m)) {
      n += 1;
    } else {
      break;
    }
  }
  if (n <= have || have >= ORDER_.length) return 0;
  return Math.max(0, costOf(have) - till.cents);
}

// Earned stations, plus the one empty burner waiting behind them.
export function visible(skill, till = null, m = 0) {
  if (!opened(m, skill, till)) return 0;   // a meal not yet open: a bare stove
  return Math.min(orderOf(m).length, unlocked(skill, till, m) + 1);
}

// What the station at index i is called -- or nothing, if it is the one
// still waiting. An unnamed burner is the point: you do not know what you
// are going to cook there because you have not earned it yet.
export function nameAt(i, skill, till = null, m = 0) {
  const ORDER_ = orderOf(m);
  return (i < unlocked(skill, till, m) && i < ORDER_.length) ? ORDER_[i] : null;
}
