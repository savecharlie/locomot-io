// The conductor. Ported from diner.py's Diner.
//
// Ivy: "no dont take two things. start with the WHOLE game." She is right --
// what shipped before this was a game loop I hand-assembled out of ported
// pieces, and every bug she named ("the flip is wrong", "nothing burns", "the
// pan doesn't move") was a place my loop and hers disagreed. So this is her
// loop, not mine.
//
// SCOPE: this file is the STATE half -- everything diner.py does that is not
// per-pixel drawing. The drawing half is not ported, it was REPLACED: the
// stove's light transport, which profiling showed to be most of render(), now
// runs on the GPU in renderer.js at 3.4x the pixels and twice the rate. See
// port/STRATEGY.md for the measurements that decided that.
import { Pan, READY, wantsYou, quality, asOf } from './pan.js';
import { Till } from './till.js';
import * as TILL from './till.js';
import { Plate } from '../art/plate.js';
import { DISH } from '../dish.js';
import { Lungs, Heart } from './lungs.js';
import { Store } from './store.js';
import { Mastery } from './mastery.js';
import { Stove } from './stove.js';
import { GasLine } from './gasline.js';
import * as PROG from './progress.js';
import { MENU } from './line.js';
import { ports } from '../ports.js';

export class Diner {
  static READY = 0.86;
  static IGNITE_AFTER = 20;   // seconds of char before it catches
  static SPREAD_AFTER = 15;   // seconds at full flame before the next pan goes
  static TIP_OUT = 0.55;    // seconds held at full tilt before it goes in the bin
  static HOLD = 2.0;        // a breath on the pass before the next egg goes down
  static HOLD_SLOW = 26.0;  // the slow items rest on the pass a good while
  // A pan is never empty for long on a working line -- he tips one out and the
  // next is already going in. He will take a beat if one is close; he will not
  // stand there waiting for one.
  static BEAT_GRACE = 1.3;

  /** @param stations the baked layout: one entry per burner.
   *  @param play true for the game, false for the ambient piece. */
  constructor(stations, play = true) {
    // WHAT THE PLATE WAS WORTH, and now also what the next burner COSTS. Both
    // have to exist before the stations are counted, because money is half of
    // what decides how many there are.
    this.skill = new Mastery();
    // THE DICE COME THROUGH THE PORT. `new Till()` takes Math.random by
    // default, so deterministic mode's seed never reached the one place this
    // game actually rolls -- the dine-and-dash. A hook that does not reach the
    // thing it is hooking is worse than none, because it reads as covered.
    this.till = new Till(() => ports.random());
    this.shop = new Store();
    this.play = play;
    this.stations = stations;
    // NOT THE SAME THING AS `stations`, AND THAT IS WHY IT HAS ITS OWN NAME.
    // `this.stations` is STSPEC -- the layout's description of each burner. The
    // drawing Stations are built from DINER.pans AFTERWARDS, in index.html, so
    // they cannot be passed to this constructor and they are the only place the
    // food exists as pixels. Reaching for `.scratch` on a spec is exactly the
    // "this.pan was two things" bug that once made the egg vanish silently, so
    // the two live under two names and never get to be confused again.
    this.art = null;
    this.lastWord = null;   // the verdict word from the most recent plate
    this.lastEgg = null;    // {seed, n} of the most recent PERFECT egg -- the one worth keeping
    this.shortOf = 0;       // cents the last refused start would have cost
    // A PLATE IS AN EVENT AND HAS TO BE REPORTED AS ONE. The readout used to
    // notice a plate by watching `till.cents` move, which fails for exactly the
    // plates that need the word most: a RAW! egg earns nothing and costs
    // nothing, so the money never moved and the verdict never appeared. Same
    // mistake as reading a cached mask instead of the screen -- inferring an
    // event from a side-effect it does not always have.
    this.served = 0;

    // ONE PAN PER STATION, however many there are. diner.py records why this is
    // spelled out: it used to zip STATIONS against a literal four-name list, so
    // a six-burner stove silently built four pans and the last two burners
    // glowed with nothing on them -- silently, because zip() stops at the
    // shorter one and never complains.
    //
    // ONE STOVE PER MEAL (MENUS.md): a station carries `stove`, the meal it
    // belongs to, and each meal asks ITS OWN ladder (progress.MENUS) how many
    // of its burners show, which are earned, and what they are called. The
    // pans stay dense by burner index -- the page relies on pans[i] being
    // burner i everywhere -- which holds because a meal only opens once the
    // one before it is full (progress.opened), so there is never a gap.
    this.pans = [];
    for (let k = 0; k < stations.length; k++) {
      const p = this.pan(k);
      if (!p) break;
      this.pans.push(p);
    }

    this.gas = new GasLine(this.pans.length);
    this.stove = new Stove();
    this.t = 0.0;
    this.events = [];
    this.eggs = 0;
    this.focus = null;         // the pan being pointed at, if any
    this.pointerMode = false;
    this.smokeVents = {};      // per station, built on first burn
    this.banner = null;        // [text, seconds elapsed], sweeping across
    this.tiersSeen = new Set();
    this.hits = [0, 0];        // [hat hand, kick hand] -- they should NOT match
    // ONE COOK, ONE PAIR OF HANDS, ONE PLATE. This was `plateBusy = null` --
    // a field with nothing behind it, which is why food vanished out of pans.
    // The plate needs the WORLD's size because it travels out of frame toward
    // the pass; stations are handed to it per trip.
    this.plate = new Plate();
    // DOT. You never see her. Her lungs and her heart -- sim/lungs.js. The heart
    // is tracked, never heard (Ivy: "no audible heartbeat just track it silently").
    this.lungs = new Lungs(); this.heart = new Heart(() => ports.random()); this.ring = 0;
    for (const p of this.pans) p.wait = 0.0;
  }

  get heat() { return this.stove.heat; }
  set heat(v) { this.stove.heat = v; }

  /** How badly this pan needs a decision right now. It points; it never acts. */
  wantsYou(p) { return wantsYou(p); }
  quality(p, broken = 0) { return quality(p, broken); }

  // ---------------------------------------------------------------- the loop
  step(dt) {
    this.t += dt;
    this.stove.step(dt);
    this.gas.relax(dt);

    // THE PLATE'S TRIP, and the pan empties when the food is actually TAKEN --
    // not when the finger came off the glass. `doneWith` fires for exactly one
    // frame, at the end of the load, which is the honest moment: before it the
    // food is still in the pan and you can see it there; after it the plate is
    // carrying it out and the pan is genuinely empty.
    this.plate.step(dt);
    // DOT, working the line: how hard it is running is how many pans have food
    // in them; a fire is the one thing that reaches her heart, not her breath
    { const liveN = this.pans.reduce((n, q) => n + (q.dropped && !q.locked ? 1 : 0), 0);
      const work = Math.min(1, liveN / Math.max(1, this.pans.length - 1) * 0.75);
      const alarm = this.pans.some(q => q.fire > 0.3) ? 1 : 0;
      this.lungs.step(dt, work); this.heart.step(dt, work, alarm);
      this.ring = Math.max(0, this.ring - dt); }
    // WHO OWNS THE FOOD RIGHT NOW -- DERIVED EVERY FRAME, NEVER LATCHED.
    //
    // Ivy: "second egg is invisible." This was a latch: set true when the plate
    // took the food, cleared on `doneWith`. But `doneWith` fires for ONE frame
    // and the trip continues, so the next frame set it true again -- and when
    // the plate finally finished, `target` went null and the branch that could
    // clear it stopped running at all. It stayed true forever. The pan was
    // genuinely cooking a second egg (dropped true) and nobody drew it.
    //
    // A flag that says "someone else is drawing this" must be recomputed from
    // who is actually drawing it, not remembered from when they started. It is
    // true for exactly one situation -- the plate is LOADING from this station
    // -- and once the plate is on its way out the pan is empty anyway, so there
    // is nothing to suppress and everything to lose by suppressing it.
    if (this.art) {
      for (let k = 0; k < this.art.length; k++)
        if (this.art[k]) this.art[k].platedAway = false;
      const tgt = this.plate.target;
      if (tgt !== null && this.plate.state === Plate.LOADING && this.art[tgt])
        this.art[tgt].platedAway = true;
    }
    if (this.plate.doneWith !== null) this.nextDish(this.plate.doneWith);

    for (let i = 0; i < this.pans.length; i++) {
      const p = this.pans[i];
      if (p.locked) continue;
      p.gas = this.gas.g[i] !== undefined ? this.gas.g[i] : 1.0;
      // A PAN SEASONS FROM THE DISH IT HAS COOKED. diner.py:1518 -- the
      // mastery ledger IS the seasoning: polymerised fat filling the iron's
      // pores, so mastery makes the station physically easier (grip reads it)
      // and the surface polished (the material channel reads it). pan.js has
      // carried `season = 0.0` since it was written; this is the writer.
      p.season = this.skill.level(p.item);
      // THE HEAT IS THE STOVE'S, THE SHARE IS THE BURNER'S. Recipes are in real
      // seconds -- an egg is 165 -- so `heat` is what makes that a game, and
      // `gas` is how much of the one line this burner is holding.
      if (p.dropped && !p.flipping)
        p.cook(dt * (this.play ? this.heat : 1.0) * p.heatMult);
      p.step(dt, null, () => this.onBadLanding(p));
      // THE FOOD IS ALIVE while it is in the pan: the egg's white creeps, its
      // yolk lags behind the pan, the links roll. Fed the pan's REAL motion,
      // because that lag is the whole difference between food in a pan and food
      // painted on one.
      if (p.dropped && p.item === 'egg') p.egg.step(dt, p.setness, p.fx[0], p.fx[1]);
      if (p.crack) { p.crack.step(dt); if (p.crack.done) p.crack = null; }
      // the butter is a Pat now and the DISH steps it (dish.js) -- this ticked
      // a `t` that nothing read, for a {seed, rate, t} that was never a pat
      // held at full tilt over the bin, long enough to mean it
      if (p.tip > Diner.TIP_OUT) this.scrape(i);
      // FIRE. Ivy: "eventually it should catch fire and you have to hold it to
      // put it out with a hissing sound ... fire should spread to other pans
      // after a while. no lose state tho. just back to cracking eggs."
      // Grease past its smoke point ignites (thekitchn, servicemaster): here,
      // char that has sat on the iron IGNITE_AFTER seconds. It grows to full in
      // ~8 s, held it dies in ~2.5 s, and when it is out the pan is scraped and
      // you start again. At full flame for SPREAD_AFTER seconds it lights the
      // other pans, empty or not (there is grease in all of them).
      if (p.fire <= 0 && p.dropped && p.burnAny >= 1) { p.ember += dt; if (p.ember > Diner.IGNITE_AFTER) p.fire = 0.05; }
      if (p.fire > 0) {
        if (p.extinguish) p.fire -= dt / 2.5; else p.fire = Math.min(1, p.fire + dt / 8);
        if (p.fire >= 0.8) { p.fireT += dt; if (p.fireT > Diner.SPREAD_AFTER) { for (const q of this.pans) if (q !== p && !q.locked && q.dropped && q.fire <= 0) q.fire = 0.05; p.fireT = -1e9; } }   // only a pan with food in it can catch (Ivy, Aug 28 2026)
        if (p.fire <= 0) { p.fire = 0; p.ember = 0; p.fireT = 0; if (p.dropped) this.scrape(i); }
      }
    }
  }

  /** It survived being thrown and did not survive coming down. */
  onBadLanding(p) {
    if (p.item === 'egg')
      p.egg.breakYolk(p.pdv[0], p.pdv[1] || -1.0,
                      (Math.round(p.sides[0] + p.sides[1]) * 7) & 255);
  }

  // ------------------------------------------------------------- the verbs
  /** The player decides it is done. Ivy: "i should have to decide when to pull
   * it." This is the whole judgement of the game, and it used to be made by an
   * `if setness >= 0.86` -- which meant a dish could never be pulled perfectly
   * OR badly, only adequately, and the one decision a cook actually makes was
   * the one the player did not get.
   *
   * @param ago how long the finger was down, so the dish is judged as of the
   *   moment of COMMITMENT and not the moment of release. */
  /** -> {q, word}. THE FAULT, NOT THE SCORE. Ported from diner.py:2078, whose
   * docstring is the whole design and worth keeping next to the code:
   *
   * Ivy: "it shouldn't say rough it should say RAW! or BURNT!"
   *
   * The first version was one ladder down the quality number -- PERFECT, GOOD,
   * EH, ROUGH, RUINED -- and that throws away the most useful thing the game
   * knows. Quality peaks in the MIDDLE, so a score of 0.3 is either a dish
   * pulled far too early or one left until it charred, and the ladder gave both
   * the same word. It told you how badly you did and refused to say WHAT you
   * did, which is the half you can act on.
   *
   * So the word is a DIAGNOSIS and always names WHICH SIDE of perfect you
   * missed on. Ivy again: "other words under and over done for close."
   *
   * The thresholds come off the measured curve, not off round numbers. Quality
   * peaks at 0.92 of a side, where burn is still exactly zero, so OVERDONE
   * cannot key off quality -- it keys off burn having started at all.
   *
   * Burnt beats raw because a thing cannot be both and char is the louder
   * fault; a broken yolk is its own failure, not a degree of any other.
   *
   * Faults get an exclamation mark and the praise does not. The bad news is the
   * news.
   *
   * WHY THIS IS NOT THE "STAR RATING" THE NEVER LIST FORBIDS, since I ruled it
   * out once on exactly that reading and was wrong twice about it: a star
   * rating grades the PLAYER on a scale. This names a FAULT in the food and
   * says nothing about a scale at all -- it is the difference between "2/5" and
   * a cook looking at your plate and saying "raw". diner.py pairs it with the
   * money for the same reason: "the number that appears over the pan is MONEY,
   * next to the word -- which turns the verdict from a grade into a consequence
   * without adding a fail state." */
  verdict(p, ago = 0) {
    // A DISH MAY JUDGE ITSELF (the hollandaise: its sim knows broken from thin)
    const dv = DISH[p.item] && DISH[p.item].verdict ? DISH[p.item].verdict(p) : null;
    if (dv) return dv;
    const s = asOf(p, ago);
    const q = quality(s, p.egg ? (p.egg.broken || 0) : (p.torn || 0));   // torn: an omelette thrown after it set (dish.omelette.throw)
    if (p.burnAny > 0.40) return { q, word: 'BURNT!' };
    if (s.setness < 0.72) return { q, word: 'RAW!' };
    if (p.item === 'egg' && p.egg && (p.egg.broken || 0) > 0)
      return { q, word: 'BROKE THE YOLK' };
    if (p.item === 'omelette' && (p.torn || 0) > 0) return { q, word: 'TORE IT' };
    if (p.item === 'omelette' && p.fold && p.fold.cracked) return { q, word: 'CRACKED' };
    if (p.item === 'omelette' && !p.fold && s.setness >= 0.72) return { q, word: 'NOT FOLDED' };
    if (p.burnAny > 0.12) return { q, word: 'OVERDONE' };
    if (s.setness < 0.88) return { q, word: 'UNDERDONE' };
    if (q >= 0.94) return { q, word: 'PERFECT' };
    return { q, word: 'GOOD' };
  }

  /** tap the plate on the shelf: everything on it goes out, and is paid for */
  send() {
    if (!this.plate.send()) return false;
    for (const h of this.plate.held) {
      this.skill.record(h.item, h.q);
      const earned = this.till.take(h.item, h.q);
      this.stove.stoke(h.q);
      this.served += 1; this.eggs += 1;
      // HER TELL (diner.py): a stiffed plate and she takes a drag and says nothing; a perfect one, she blows a ring
      if (earned === 0 || h.q < 0.45) { if (this.lungs.drag()) this.heart.drag(); }
      else if (h.q >= 0.94) this.ring = 1.0;
    }
    this.events.push({ k: 'plate', f: Math.max(...this.plate.held.map(h => h.q)), i: 0 });   // the same shape pan.say() makes
    return true;
  }

  serve(i, ago = 0) {
    const p = this.pans[i];
    if (!p || p.locked) return null;
    if (!p.dropped) return this.start(i);
    const v = this.verdict(p, ago);
    const q = v.q;
    this.lastWord = v.word;      // the readout says it, next to the money
    // THE EGG'S NUMBER. A PERFECT egg is the one a player can keep: its seed
    // reproduces the same outline in egg_print --game (mulberry32 on both
    // sides, verified bit-for-bit Sep 12 2026), so this is the handle to its file.
    if (v.word === 'PERFECT' && p.item === 'egg' && p.egg) this.lastEgg = { seed: p.egg.seed, n: (this.lastEgg ? this.lastEgg.n : 0) + 1 };
    p.say('plate', 1.0);
    // THE DISH, NOT THE STATION LABEL. `s.name` is the layout's name for that
    // burner -- 'sausage' for slot 0 whatever is actually in it -- while
    // progress asks whether the EGG is mastered. So every dish Ivy cooked was
    // banked against a station she was not playing and the egg counter never
    // moved: "i beat the eggs and didn't unlock anything." Two names for two
    // different things, one silently standing in for the other.
    // THE PASS: the plate HOLDS what is judged; the money, the ledger and the
    // stove move when the plate itself is sent (send()). Ivy: "food that gets
    // tapped goes [to the plate] ... Tapping the plate send it out."
    // NOTHING VANISHES. Ivy: "Tapping should bring the plate not disappear."
    //
    // The verdict, the money and the ledger all still resolve on the TOUCH --
    // she committed when her finger landed and none of that waits. What used to
    // happen in the same breath was `nextDish(i)`, which emptied the pan
    // instantly, so the food was simply deleted at the moment of the one
    // judgement the whole game is made of.
    //
    // Now a plate is sent for it. The pan keeps its food while the plate travels
    // in, hands it over as the plate loads, and empties when the plate has
    // actually taken it -- `doneWith`, in step() below. plate.py has had this
    // right the whole time and was never ported.
    const a = this.art && this.art[i];
    if (!this.plate.collect(i, p.s.x, p.s.y,
                            a && a.scratch, a && a.lastMask,
                            a ? a.scratch.w : 0, a ? a.scratch.h : 0, true, { item: p.item, q, word: v.word })) {
      // A pull must NEVER silently fail -- "a pull that silently fails is the
      // worst thing an input can do." One cook has one pair of hands and so one
      // plate; if it is already carrying something, the dish still goes, it just
      // does not get the trip.
      this.nextDish(i);
    }
    this.checkUnlock();
    return q;
  }

  /** Put something in the pan. */
  start(i) {
    const p = this.pans[i];
    if (!p || p.locked || p.dropped) return null;
    const cost = this.till.start(p.item);
    if (cost === null) {
      // A REFUSAL HAS TO SAY SOMETHING. Ivy: "i can't put food in the second
      // pan", then "why don't you see what happens when you try to use the 2nd
      // pan? you didn't test it i can tell."
      //
      // She was right that I had not. What happens is NOTHING: the station is
      // unlocked, the gesture lands, start() runs, and the stock cannot be
      // afforded -- everything but an egg costs money up front -- so it returns
      // null and the game goes silent. "A pull that silently fails is the worst
      // thing an input can do" is written three files away about plating, and
      // this is the same failure at the other end of the dish.
      //
      // The register is already an object in the world and already the thing
      // that talks about money, so it says the price she could not meet. No new
      // chrome, no explanation, no number floating off a plate: the till quotes
      // the stock, which is what a till is for.
      this.shortOf = TILL.stockCost(p.item);
      return null;
    }
    this.shortOf = 0;
    p.dropped = true;
    p.due = false;
    p.sides = [0.0, 0.0];
    p.face = 0;
    p.turnsDone = 0;
    // THE DISH SEEDS ITSELF. This branched on the item name and called Pan
    // methods directly, which is a SECOND seeder disagreeing with the first:
    // `DISH.bacon.make()` builds Rasher OBJECTS and `p.newRashers()` builds
    // plain NUMBERS, so whichever ran last decided, and bacon crashed with
    // "r.shrink is not a function" the moment a hold laid a real slice.
    //
    // Same shape as `this.stations` vs `this.art`, and as `this.pan` being two
    // things: one concept, two implementations, silently diverging. The dish
    // table exists exactly so nothing outside it has to know what a bacon is.
    const d = DISH[p.item];
    if (d && d.make) d.make(p);
    p.land(0.6);
    return p.item;
  }

  /** Into the bin. Ivy: scraping something into the trash is not service, it is
   * you deciding it never happened -- the one place the player can spend food
   * with no return, which is what makes it a real decision and not a free undo. */
  scrape(i) {
    if (this.lungs && this.lungs.drag()) this.heart.drag();   // into the bin. She says nothing.
    const p = this.pans[i];
    if (!p || !p.dropped) return false;
    this.till.take(p.item, 0, true);
    this.stove.stoke(0, true);
    this.skill.record(p.item, 0);
    p.say('bin', 1.0);
    this.nextDish(i);
    return true;
  }

  /** Clear a station and start whatever is next on it. One implementation,
   * because there are three ways a pan empties -- the cook plating it, the
   * player pulling it, and the player scraping it -- and three copies of this
   * would have drifted apart within a week. */
  nextDish(i) {
    const p = this.pans[i];
    p.dropped = false;
    p.due = true;
    p.wait = 0.0;
    p.sides = [0.0, 0.0];
    p.face = 0;
    p.flipT = null;
    p.landT = null;
    p.badFlip = false;
    p.tip = 0.0;
    p.crack = null;
    p.butter = null;
    p.turnsDone = 0;
    // the ambient piece cycles its variants -- a diner counter really does swap
    // the griddle between hash and pancakes -- but in PLAY a pan is one thing,
    // so you learn ITS timing rather than re-reading a menu.
    if (!this.play && p.choices.length > 1) {
      p.cycle += 1;
      p.setVariant(p.backlog.shift());
      p.backlog.push(p.choices[(p.cycle + 2) % p.choices.length]);
    }
  }

  /** ONE SHAKE TURNS EVERYTHING TURNABLE. NORTH_STAR law 3c. Ivy: "maybe you
   * flip all available food to flip. so dont do it unless you won't break a
   * yolk too fuss with the sausages." The question is never WHICH pan -- it is
   * whether this is the instant for all of them. */
  throwAll() {
    const out = [];
    for (const p of this.pans) {
      if (p.locked || !p.dropped) continue;
      out.push([p.idx, p.flip()]);
    }
    return out;
  }

  /** Which meal station k belongs to, and which of that meal's burners it is. */
  seat(k) {
    const m = this.stations[k].stove || 0;
    let slot = 0;
    for (let j = 0; j < k; j++) if ((this.stations[j].stove || 0) === m) slot++;
    return { m, slot };
  }

  /** The pan for station k, or null if that burner is not showing yet. */
  pan(k) {
    const s = this.stations[k];
    if (!this.play) {
      const p = new Pan(s, itemFor(s.name, k));
      p.idx = k; p.diner = this; p.locked = false;
      return p;
    }
    const { m, slot } = this.seat(k);
    if (slot >= PROG.visible(this.skill, this.till, m)) return null;
    const nm = PROG.nameAt(slot, this.skill, this.till, m);
    const p = new Pan(s, itemFor(nm || s.name, k));
    p.idx = k;
    p.diner = this;
    // THE BACK BURNER. A piece of equipment with nothing on it yet, not a
    // locked door with a price. It has no pan, so there is nothing to tap,
    // and no name, because you have not learned what you are going to cook
    // there. Ivy: "shouldn't even be there until you earn it. Just one more
    // empty burner waiting. the backburner... you should only start with one."
    p.locked = slot >= PROG.unlocked(this.skill, this.till, m);
    return p;
  }

  /** A new burner, or a new dish on one you already have. */
  checkUnlock() {
    let grew = false;
    while (this.pans.length < this.stations.length) {
      const p = this.pan(this.pans.length);
      if (!p) break;
      this.pans.push(p);
      grew = true;
    }
    if (grew) { this.gas = new GasLine(this.pans.length); return true; }
    let opened = false;
    this.pans.forEach((p, k) => {
      const { m, slot } = this.seat(k);
      if (p.locked && slot < PROG.unlocked(this.skill, this.till, m)) { p.locked = false; opened = true; }
    });
    return opened;
  }
}

/** What a station named `name` actually cooks. */
export function itemFor(name, i) {
  return MENU[name] ? name : 'egg';
}
