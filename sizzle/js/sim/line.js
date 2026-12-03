// The line.
//
// A short-order cook's real skill is not cooking any one thing. It is REVERSE
// SEQUENCING -- starting with what takes longest and finishing with what takes
// least, so everything lands on the plate at the same moment.
//
//     "Most home cooks do the opposite -- they start the eggs and then scramble
//      to catch everything else up. Don't."
//      -- heritagediner.com, on building a diner platter
//
// Timings below are from that guide and from the fried-egg testing in cook.py.
// Nothing here is invented.

// A Recipe is a plain frozen-shaped object -- key, name, total (seconds on
// the heat, start to plate), flipAt (fraction of `total` when it gets
// turned), turns (1 = flipped once; more = rolled repeatedly), cue (what a
// cook actually watches for). flipSeconds is derived, not stored, same as
// the Python's @property.
function recipe(key, name, total, flipAt, turns, cue) {
  return Object.freeze({
    key, name, total, flipAt, turns, cue,
    get flipSeconds() { return this.total * this.flipAt; },
  });
}

export const MENU = Object.freeze({
  // sausage links: 10-12 min, covered 3 then turning every 1-2 min
  sausage: recipe('sausage', 'sausage links', 660, 0.27, 6,
                   'browned on all sides'),
  // thick-cut bacon: 8-10 min, flipped once at about halfway
  bacon: recipe('bacon', 'thick-cut bacon', 540, 0.50, 1,
                'curling at the edges'),
  // Pancakes: 2-3 min, then ONE flip and 1-2 more. Only one -- every extra
  // flip compresses it and you get a dense pancake instead of a light one.
  //
  // And the cue is the EDGES, not the bubbles. This used to say "bubbles
  // breaking" and that is the folk version and it is wrong: bubbles only
  // tell you the leavening is working. Flipping on bubbles alone flips too
  // early, raw batter squirts out and streaks the pan, and the pancake comes
  // out thin and dense. Wait for the rim to dry and crust. See study/PANCAKE.md.
  pancake: recipe('pancake', 'buttermilk pancake', 240, 0.62, 1,
                   'edges dry and set, surface gone matte'),
  // a diner cheese omelette: 3-4 min on medium; never turned -- the "flip" is
  // the stir while it is liquid, the fold is the finish (OMELETTE.md)
  omelette: recipe('omelette', 'cheese omelette', 210, 0.45, 1,
                    'edges set, top still wet'),
  hollandaise: recipe('hollandaise', 'hollandaise', 240, 0.30, 1,
                       'thick, coats the whisk'),
  // (the hash pan alternates between these two all morning)
  // shredded hash browns: about 5 min a side, and the cue is to PEEK
  // UNDERNEATH -- "don't turn them until they are golden brown"
  hash: recipe('hash', 'hash browns', 600, 0.50, 1,
               'golden underneath'),
  // toast. not cooked in a pan -- it lives in the toaster, off to the side.
  toast: recipe('toast', 'toast', 150, 0.55, 1,
                'golden'),
  // eggs go last, always: fastest and most fragile
  egg: recipe('egg', 'fried egg', 165, 0.85, 1,
              'white just set'),
});

// The egg station never stops. A breakfast counter sells far more eggs than
// anything else -- every sandwich has one in it -- so the hero pan runs
// continuously while the slow items cycle around it.
export const SANDWICH = recipe('sandwich', 'egg sandwich', 165, 0.85, 1,
                                'white just set');

// a few plates worth ordering
export const TICKETS = [
  ['the works',      ['sausage', 'bacon', 'pancake', 'toast', 'egg']],
  ['eggs and bacon', ['bacon', 'toast', 'egg']],
  ['short stack',    ['pancake', 'bacon', 'egg']],
  ['just eggs',      ['egg', 'toast']],
  ['meat plate',     ['sausage', 'bacon', 'egg']],
];

// One order, sequenced backwards from when it has to be up.
export class Ticket {
  constructor(name, items, plateAt) {
    this.name = name;
    this.items = items;
    this.plateAt = plateAt;
    this.starts = {};
    // reverse sequencing: everything is timed to FINISH together
    for (const k of this.items) {
      const r = MENU[k];
      this.starts[k] = this.plateAt - r.total;
    }
  }

  // How long this ticket takes if nothing overlaps -- the longest item.
  get needs() {
    return Math.max(...this.items.map((k) => MENU[k].total));
  }

  orderOfOperations() {
    return [...this.items].sort((a, b) => this.starts[a] - this.starts[b]);
  }

  // Items that cannot possibly make it -- we were handed the ticket too
  // late for them.
  late() {
    return this.items.filter((k) => this.starts[k] < 0);
  }
}
