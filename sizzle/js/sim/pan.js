// The cooking model and the flip. Ported from diner.py's Pan.
//
// The browser was cooking on `setness += dt * 0.085`, which I made up. This is
// the model Ivy has actually been playing: two SIDES that accumulate seconds on
// the heat, and every reading -- how set, how brown, how burnt, how well it
// grips the iron -- derived from those two numbers and the recipe's own total.
import { MENU } from './line.js';
import { FallRecovery } from './dance.js';
import { Links } from './links.js';
import { Egg } from '../art/egg.js';

const clamp01 = (v) => (v < 0 ? 0 : v > 1 ? 1 : v);
const clampv = (v) => (v < -9 ? -9 : v > 9 ? 9 : v);

/** Python's `hash(str)` is salted per process and would give a different dancer
 * phase every run; this is a fixed one, because the point of the phase is that
 * four pans are four bodies rather than one machine with four arms -- and that
 * only reads if a given station keeps its own body across sessions. */
function hashName(str) {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < String(str).length; i++) {
    h ^= String(str).charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h;
}

export const READY = 0.86;

// MASS MOVES BETWEEN THINGS. The fat that leaves the bacon is the grease that
// arrives on the pan (ATTRIBUTES.md). Per second of a dish on the heat, how
// fast the pan greases -- diner.py:303, "bacon is most of the reason a diner
// pan shines at all." `grease` has been a field on this class since it was
// written, initialised to 0.06 and never once written; this is the writer.
export const GREASE_RATE = { bacon: 0.0090, sausage: 0.0060, hash: 0.0030,
                             egg: 0.0012, pancake: 0.0006 };
export const GREASE_DEFAULT = 0.004;

export class Pan {
  static FLIP_DUR = 0.72;
  /** where flipPose() puts the food edge-on: q = (p - 0.22) / 0.78 hits 0.5 */
  static EDGE_ON = 0.22 + 0.78 * 0.5;
  static LAND_DUR = 0.34;
  static CRANK_MAX = 2.6;   // how much of the one line a single burner can hold
  static CRANK_RAMP = 1.1;  // seconds of leaning to get there
  static FLICK = 13.0;      // how fast, away from you, counts as a throw
  static REARM = 5.0;       // ...and how far back it has to come first

  /** `s` is the station: the baked geometry and where it sits. Ported field for
   * field from diner.py's Pan.__init__ -- and the comment there is the reason
   * it is field for field: "These lived only in the startup seeding loop, so
   * the nominal constructor produced an object that could not survive step()
   * -- fine for years because nothing ever made a Pan anywhere else, and then a
   * station unlocked mid-shift and every missing field surfaced one
   * AttributeError at a time. A constructor should construct." */
  constructor(s, item = 'egg') {
    this.s = s || {};
    // what this station can cook. The hash pan alternates with pancakes -- a
    // smooth circle next to a shredded mass, so you can always tell which.
    this.choices = [item];
    this.setItem(item);
    this.cycle = 0;
    this.backlog = [this.choices[(this.cycle + 1) % this.choices.length],
                    this.choices[(this.cycle + 2) % this.choices.length]];
    // Where this pan's food HAS BEEN, newest first. The steam reads back along
    // it -- air already in the air was emitted when the pan was somewhere else,
    // so it must not be dragged around by the pan now. 26 frames is a shade
    // under a second, about how long a plume takes to climb its own height.
    this.trail = Array.from({length: 26}, () => [0, 0]);
    this.sides = [0.0, 0.0];      // seconds each face spent against the iron
    this.face = 0;
    this.dropped = false;
    this.due = true;
    this.wait = 0.0;
    this.turnsDone = 0;
    this.locked = false;
    this.season = 0.0;      // mastery: a seasoned pan releases sooner
    this.gas = 1.0;         // this burner's share of the one line
    this.lean = 0.0;        // 0..1, how hard a thumb is leaning on it
    this.flipT = null;
    this.flipDur = Pan.FLIP_DUR;
    this.flipH = 6.0;
    this.swapped = false;
    this.landT = null;
    this.landF = 0.0;
    this.badFlip = false;
    this.stuckJolt = 0.0;
    this.onFlip = null;     // set by the Diner, to retire the flip hint
    // WHICH WAY THE HANDLE IS POINTING RIGHT NOW. Ivy: "the handles should
    // point a little different each time." Chosen fresh every time the pan is
    // set down, which is the only moment a hand has been on it.
    this.hvar = 0;
    // How greasy this pan has got. It ACCUMULATES across the shift and is never
    // reset, because a pan does not get clean between orders -- and because Ivy
    // asked for "the greasier the more mirror like", which only means anything
    // if it is a slow arc rather than a per-item flag.
    this.grease = 0.06;
    this.seed = 1;
    this.egg = new Egg(7);
    this.butter = null;     // a pat, if this pan is having one
    this.crack = null;      // the shell, mid-break
    // SEEDED FROM THE PAN, not from Math.random. A pan's links are part of that
    // pan's identity -- same seed, same three sausages lying the same way -- and
    // a global random made a frame impossible to reproduce, which is what a
    // golden-image test and the swatch loop both rest on. Removing a source of
    // nondeterminism beats hooking one.
    this.links = new Links(this.nextSeed());
    // THE DANCE IS THE SELECTION. Ivy: "oh i know the highlighter IS the
    // dancing." A global sway was wrong and she said so -- when everything
    // moves, nothing is being pointed at. The pans IN HIS HANDS sway while the
    // rest sit still, which says which are live the way a kitchen would.
    this.sway = 0.0;
    this.swayLag = 0.0;
    this.dancer = new FallRecovery(((hashName(this.s.name || item) % 628) / 100));
    const ang = ((this.s.hang || 0) * Math.PI) / 180;
    this.axis = [Math.cos(ang), Math.sin(ang) * 0.6];
    this.rashers = [11, 12];
    this.pour = 0;
    this.diner = null;      // set by the Diner when it adopts this pan
    this.idx = 0;
    // the hand on the handle, and what the pan does about it
    this.drive = [0, 0];
    this.pd = [0, 0];       // where the pan actually is
    this.pdv = [0, 0];      // and how fast -- this is what the flip reads
    this.heldDirect = false;
    this.throwArmed = true;
    this.px = 0; this.pv = 0;    // the pan's own bounce, from a landing
    this.fx = [0, 0];            // how far the FOOD has slid inside the pan
    this.fv = [0, 0];
    this.tip = 0;                // held at full tilt = tipping it into the bin
    // FIRE. A pan whose fat has smoked long enough catches (Ivy). fire 0..1;
    // ember = seconds the char has sat there; fireT = seconds at full flame
    // (spread); extinguish = the hold is on it this frame.
    this.fire = 0; this.ember = 0; this.fireT = 0; this.extinguish = false;
    this.peakAway = 0;           // fastest throw seen, for tuning the threshold
  }

  setItem(item) { this.item = item; this.rec = MENU[item]; }

  // ---- the one gas line -------------------------------------------------
  // Ivy: "long pressing should cook faster and hiss harder", and then the part
  // that makes it a mechanic rather than a purchase: "i like the idea of a
  // slider under each and turning up one turns the rest down." A thumb leaning
  // on a burner is a THEFT from the others, so hurrying the egg is a decision
  // about the bacon -- and it costs no currency, no meter and no cooldown.
  crank(heldS) { this.lean = Math.min(1, Math.max(0, heldS) / Pan.CRANK_RAMP); }
  get wantGas() { return 1.0 + (Pan.CRANK_MAX - 1.0) * this.lean; }
  get heatMult() { return this.gas; }
  /** 0..1: how far above normal this burner is, read off the SETTLED share --
   * so a burner that asked for heat and was outbid shows the truth. */
  get cranked() { return clamp01((this.gas - 1.0) / (Pan.CRANK_MAX - 1.0)); }
  /** ...and its mirror: how far BELOW, for a burner robbed to pay for someone
   * else. This is the half a per-pan dial could not have. */
  get starved() { return clamp01(1.0 - this.gas); }

  /** Swap what is in the pan. The art for both is baked; only which layer gets
   * drawn changes. */
  setVariant(item) {
    this.item = item;
    this.rec = MENU[item];
    if (item === 'pancake') this.newPour();
    this.sprite = null;      // the draw layer picks it up again
  }

  /** A cracked egg is a one-off. The shape an egg reaches is an accident of how
   * it landed, so baking one sprite threw that away every single time. */
  newEgg() { this.egg = new Egg(this.nextSeed()); }
  /** A new batch, thrown in fresh -- different places, different angles. */
  newLinks(n = 3) { this.links = new Links(this.nextSeed(), n); }
  newRashers() { this.rashers = [0, 1].map((k) => 11 + k + this.nextSeed() % 97); }
  newPour() { this.pour = this.nextSeed(); this.thick = 1.0; this.volume = 1.0; this.setFactor = 1.0; }

  nextSeed() {
    this.seed = (Math.imul(this.seed, 1103515245) + 12345) & 0x7fffffff;
    return this.seed;
  }

  // butterThePan()/butterTheTop() used to live here and build a {seed, rate, t}
  // that was not a Pat and had no caller. The egg's DISH now makes the real
  // butter.js Pat in make() and steps it -- see dish.js. Nothing in the sim
  // tier needs to know what a pat is.

  /** Something happened worth hearing. The list lives on the Diner, not here,
   * because a Pan does not know who is listening. */
  say(kind, force = 1.0) {
    const d = this.diner;
    if (d && d.events.length < 24)
      d.events.push({k: kind, f: Math.round(force * 100) / 100, i: this.idx || 0});
  }

  /** BOOGIE HARDER. Ivy asked and she is right -- the pans were nudging. A
   * short-order cook working to music does not nudge a pan, he throws it and
   * catches it on the way back. */
  shove(strength) {
    const imp = 68.0 * (0.4 + 0.6 * strength);
    this.pv += imp;
    // whatever is loose slides the other way. Stuck food does not move.
    const g = 1.0 - this.grip;
    this.fv[0] -= this.axis[0] * imp * 0.42 * g;
    this.fv[1] -= this.axis[1] * imp * 0.42 * g;
    // The yolk is NOT shoved here, on purpose: it is dragged by the white,
    // which is dragged by the pan. Pushing it directly collapses the chain and
    // the lag that reads as food goes with it. The WHITE is different -- while
    // it is still liquid a shove runs it further out and it does not come back.
    if (this.item === 'egg') this.egg.jostle(strength, this.setness);
  }

  /** WHERE THE PAN IS, and it may not take its handle off the screen.
   *
   * Ivy: "Some of the handles are cut off on the pans." The bowl is centred but
   * the handle hangs off to one side, so the ASSEMBLY is not centred even
   * though the bowl is -- and there are only a few pixels of margin on the
   * handle side against a drag that routinely travels further than that. So the
   * clamp is on the assembly. It is asymmetric on purpose, because the pan is:
   * you can shove it further toward its handle-free side, which is also true of
   * a real pan on a real range with a wall behind it.
   */
  offset() {
    const d = this.px + this.sway;
    const dx = Math.round(this.axis[0] * d + this.pd[0]);
    const dy = Math.round(this.axis[1] * d + this.pd[1]);
    const [lo, hi] = this.travel();
    return [Math.min(hi, Math.max(lo, dx)), dy];
  }

  /** How far this pan may travel before its handle leaves the frame. */
  travel() {
    const a = this.s.ax0, b = this.s.ax1, W = this.s.W || 192, pad = this.s.pad || 4;
    if (a === undefined || b === undefined) return [-9, 9];
    const x = this.s.x || W / 2;
    return [Math.round(pad - (x + a)), Math.round((W - pad) - (x + b))];
  }

  /** Where this pan ACTUALLY is on screen. The standing offset moves the bowl
   * off the layout's nominal x, and everything that hit-tests has to agree with
   * the picture -- hit-testing against the wrong centre is the exact class of
   * bug that killed input once already. */
  get hitX() { return (this.s.x || 0) + this.offset()[0]; }

  /** The pan's own movement, plus however far the food has slid INSIDE it.
   *
   * The food gets the LAGGED sway. A pan swinging under loose food leaves it
   * behind, and that lag is the difference between food sitting in a pan and
   * food being carried by one. */
  foodOffset() {
    const d = this.px + this.swayLag;
    const dx = Math.round(this.axis[0] * d + this.pd[0]);
    const dy = Math.round(this.axis[1] * d + this.pd[1]);
    return [dx + Math.round(this.fx[0]), dy + Math.round(this.fx[1] * 0.7)];
  }

  reset(item = this.item) {
    this.setItem(item);
    this.sides = [0.0, 0.0];
    this.face = 0;
    this.flipT = null; this.landT = null; this.badFlip = false;
    this.dropped = false;
  }

  /** Seconds on the heat go to the side against the iron -- the one you cannot
   * see. That is the whole geometry of a pan. */
  cook(dt) { this.sides[1 - this.face] += dt; }

  get setness() {
    // THICKNESS MATTERS. Heat reaches the middle by conduction, and conduction
    // time goes with the SQUARE of the thickness (substance.py's slab). A pour
    // twice as thick takes four times as long to set -- while its surface
    // browns on the same clock as ever, which is how a fat pancake comes off
    // the pan brown outside and raw in the middle. Ivy, Aug 27 2026: "pour it
    // until i take my finger off and have the thickness matter."
    const t = this.thick || 1.0, f = this.setFactor || 1.0;   // f: how much of the clock a normal one needs (pancake 0.6)
    return Math.min(1.0, (this.sides[0] + this.sides[1]) / Math.max(1, this.rec.total * f * t * t));
  }

  get brownness() {
    // Flip at halfway and BOTH sides come out browned, so the threshold has to
    // sit below half or a properly-turned pan never colours at all.
    const crispAfter = this.rec.total * 0.30;
    return clamp01((this.sides[this.face] - crispAfter)
                   / Math.max(1, this.rec.total * 0.40));
  }

  burnOf(secs) {
    const scorchAfter = this.rec.total * 0.92;
    return clamp01((secs - scorchAfter) / Math.max(1, this.rec.total * 0.85));
  }

  /** CARBON ON THE FACE YOU CAN SEE, and none borrowed from the one you cannot.
   *
   * Ivy: "Burning looks wrong" -- then, straight at the cause, "are you tracking
   * doneness per side?" The DONENESS was per side. The CHAR was not.
   *
   * This used to be `max(burnOf(visible), 0.62 * burnOf(hidden))`, and the 0.62
   * was mine -- diner.py has no such term, and says so in as many words: "burn
   * reads sides[face] and that is right for DRAWING -- you only see the char on
   * the side pointing at you."
   *
   * I added it solving a real problem. A sunny-side-up egg is never turned, so
   * the heat is always on sides[1-face] and sides[face] stays zero forever; the
   * char pass got a permanent 0 while the game said BURNT! over a picture of a
   * perfectly nice egg. My note then was right about the mechanism -- "a burnt
   * underside is not hidden, it darkens the piece and creeps up the lacy rim,
   * because the edge curls" -- and then applied it to the WHOLE SURFACE instead
   * of to the rim. The top of an unturned egg is white and yolk. Neither chars.
   * So it read as brown speckle sprinkled over a raw egg, which is precisely
   * what it was.
   *
   * The underside now reports itself the two ways a real one does: `edgeBurn`
   * blackens the lace, and `burnAny` makes smoke whichever way up it is. Turn it
   * over and the whole black underside arrives at once, which is the moment the
   * game is actually about. */
  /** The face you SEE chars two ways: from its own time on the iron, and --
   *  Ivy: "the food on top should burn eventually if you don't flip, just
   *  slower and well after the bottom has burned" -- from the heat coming up
   *  through a bottom that is already carbon. burnThrough starts where
   *  burnOf(bottom) reaches 1 and takes a whole recipe more to finish. */
  burnThrough(secs) {
    const start = this.rec.total * (0.92 + 0.85);
    return clamp01((secs - start) / Math.max(1, this.rec.total * 1.0));
  }
  get burn() { return Math.max(this.burnOf(this.sides[this.face]), this.burnThrough(this.sides[1 - this.face])); }

  /** How black the LACE EDGE is, driven by the side against the iron. The edge
   * is where a hidden burn is genuinely visible: it curls up off the pan, so you
   * are looking at the underside of the rim even on an egg you never turned.
   * Distinct from `rim`, which is only browning and is already saturated at
   * t=120s -- long before burning starts at 165s, so it cannot report this. */
  get edgeBurn() { return this.burnOf(this.sides[1 - this.face]); }

  /** What the dish IS, rather than what shows. Carbon smokes whichever way up
   * it is, and using the visible side for the verdict was quietly exploitable:
   * burn one face, turn it over, plate the clean one. Now the pan knows. */
  get burnAny() { return Math.max(this.burnOf(this.sides[0]), this.burnOf(this.sides[1])); }

  /** 1 = welded to the pan, 0 = sliding freely. Raw white grabs hard; a set
   * bottom lets go. Seasoning is polymerised fat filling the iron's pores so
   * protein has less to grip -- so mastery makes the station physically easier
   * and the early flip available a little sooner. */
  get grip() {
    return clamp01(1.25 - this.setness * 2.1 - 0.18 * this.season);
  }

  // ---- the flip ---------------------------------------------------------
  get flipping() { return this.flipT !== null; }

  get flipP() {
    if (this.flipT === null) return null;
    return Math.min(1, Math.max(0, this.flipT / this.flipDur));
  }

  turn(flair = 0.0) {
    this.flipT = 0.0;
    this.flipH = 5.0 + 7.0 * flair;
    this.flipDur = Pan.FLIP_DUR * (1.0 + 0.35 * flair);
    this.swapped = false;
  }

  /** It hits the pan. A splash, a bounce, and the pan takes the weight.
   *
   * A landing is TWO sounds and the second is the interesting one. The slap is
   * obvious. But wet food arriving on hot fat re-boils on contact, so the
   * sizzle SURGES for a second and then settles -- that surge is what a flip
   * actually sounds like in a kitchen, and it is why a flip is audible from the
   * next room while steady frying is not. */
  land(force) {
    this.landT = 0.0;
    this.landF = force;
    this.pv += 16.0 * force;
    this.say('land', force);
  }

  landPose() {
    if (this.landT === null) return [0, 1.0];
    const p = this.landT / Pan.LAND_DUR;
    const drop = Math.round(-14 * (1 - p) ** 2 * this.landF);
    const squash = 1.0 + 0.45 * Math.sin(Math.min(1, Math.max(0, (p - 0.55) / 0.45)) * Math.PI);
    return [drop, squash];
  }

  /** IT ALWAYS FLIPS. Ivy: "it should flip and THEN break."
   *
   * The first version jerked the pan and broke the yolk on the spot, so an early
   * flick produced no throw at all -- the input did nothing you could see, and
   * being punished for a thing you did not get to watch is just the pan saying
   * no with extra steps.
   *
   * Throwing it is also the honest physics. Loose food thrown out of a pan does
   * leave it; what it cannot do is hold its shape through the flight and land as
   * one piece. So the throw is always real and the LANDING decides.
   *
   * @returns true if it was a clean flip.
   */
  flip(skew = 0.0) {
    if (this.flipping || this.landT !== null || !this.dropped) return false;
    const early = this.grip > 0.34;
    this.badFlip = early;
    if (early) this.stuckJolt = 1.0;
    // a sloppy one: lower and flatter. `skew` is how far off the pan's own axis
    // the throw was -- see throwIt() -- and it buys height and airtime, so a
    // wild shake reads as a wild toss.
    this.turn(Math.min(1.0, (early ? 0.30 : 0.55) + 0.45 * skew));
    return !early;
  }

  /** @param onBadLanding called at the frame the food comes down badly. */
  flipStep(dt, onBadLanding = null) {
    if (this.flipT === null) return;
    this.flipT += dt;
    const p = this.flipT / this.flipDur;
    // THE FACE SWAPS IN THE AIR, edge-on, which is the whole point of turning it.
    // The intent in this comment was always right and the NUMBER was wrong: 0.5
    // was measured against an older arc that peaked in the middle. The real
    // waist is where flipPose's `q` reaches a half, and q only starts at 0.22 --
    // so the swap was firing five frames BEFORE the egg went edge-on, and for
    // those five frames you saw the new side at full width. That is the colour
    // changing in front of you instead of a turn. Derived from the same two
    // constants now so the two can never drift apart again.
    if (p >= Pan.EDGE_ON && !this.swapped) { this.face ^= 1; this.swapped = true; }
    if (this.flipT >= this.flipDur) {
      this.flipT = null;
      // The only honest place for the cost of an early flip: it survived being
      // thrown and did not survive coming down. `land()` is a different event --
      // that one is a NEW dish being dropped in -- so hooking it there fired
      // never, which the test caught before this shipped.
      if (this.badFlip) {
        this.badFlip = false;
        this.land(0.85);
        if (onBadLanding) onBadLanding();
      }
    }
  }

  /** A THROW is away and fast. Sideways is a shove.
   *
   * Called a throw and not a flick on purpose (CONTROLS_DECIDED, GPT's call):
   * "flick" describes a hand, "throw" describes what happens to the food -- and
   * "you can't flick a key" is exactly the false constraint that made the
   * keyboard version look impossible. Every hand is a 2D input with a wall.
   *
   * Re-arming matters: without it a single fast drag fires every frame it stays
   * fast, so one wiggle became four flips. The pan has to come back below REARM
   * before it will throw again. */
  throwIt(onFlip) {
    const away = -this.pdv[1];              // up-screen is away from the cook
    // The pan records its own peak, because sampling pdv from OUTSIDE the frame
    // reads zero every time: with heldDirect the velocity is computed per
    // substep and is back to nothing by the time the frame ends. I measured
    // "peak 0.0" on flicks that visibly flipped, which is a broken ruler, not a
    // broken flip.
    if (away > this.peakAway) this.peakAway = away;
    if (!this.throwArmed) {
      if (away < Pan.REARM) this.throwArmed = true;
      return;
    }
    if (away < Pan.FLICK) return;
    // ANYTHING LIKE A FLIP IS A FLIP. Ivy: "anything like a flip should be a
    // flip." This used to read
    //
    //     if (Math.abs(this.pdv[0]) > away * 0.85) return;
    //
    // on the reasoning that "the food has to go over the FAR lip, so the motion
    // has to be mostly away" -- a cone of about +-40 degrees around dead
    // straight. That is a fine description of an expert's wrist and a terrible
    // model of a hand holding a phone: a 45-degree yank scores exactly 1.0 and
    // was thrown away silently. My own suite even asserted it, in as many words:
    // "a diagonal yank is a shove, not a throw."
    //
    // The away component alone already has to clear FLICK, and that is the whole
    // question -- did this hand move the pan away from the cook, hard. Sideways
    // does not make it less of a throw.
    //
    // But it is not free either, because a sloppy throw should LOOK sloppy. The
    // off-axis share becomes FLAIR, which turn() spends on height and airtime:
    // a wild diagonal shake gets a wild high toss rather than nothing at all.
    // The craft is preserved in HOW it flips instead of WHETHER it flips.
    const skew = Math.min(1, Math.abs(this.pdv[0]) / Math.max(away, 1e-3));
    this.throwArmed = false;
    const clean = this.flip(skew);
    if (onFlip) onFlip(clean);
  }

  step(dt, onFlip = null, onBadLanding = null) {
    // THE FOOD FOLLOWS THE PAN, LATE. Ivy: "the food doesn't wiggle with the
    // pans." foodOffset() always read a lagged sway; nothing ever wrote it, so
    // the food sat still while the pan danced under it. Loose food trails the
    // pan by a fraction of a beat; stuck food (raw white, batter) moves with it.
    const grip = this.grip != null ? this.grip : 0.5;
    this.swayLag += (this.sway - this.swayLag) * Math.min(1, dt * (6 + 30 * grip));
    // WHERE THE FOOD HAS BEEN, newest first. Air already in the air was emitted
    // when the pan was somewhere ELSE, so a plume must not be dragged around by
    // the pan now. 26 frames is a shade under a second, about how long a plume
    // takes to climb its own height. diner.py:852.
    this.trail.unshift(this.foodOffset());
    if (this.trail.length > 26) this.trail.pop();
    if (this.landT !== null) {
      this.landT += dt;
      if (this.landT >= Pan.LAND_DUR) this.landT = null;
    }
    this.flipStep(dt, onBadLanding);
    if (this.stuckJolt > 0) this.stuckJolt = Math.max(0, this.stuckJolt - dt * 4.0);
    // fat renders out of some things far faster than others, and it ACCRUES
    // across the shift -- a pan never gets cleaned between orders. diner.py:865.
    // Real seconds, not heated seconds: rendering is a thing time does.
    if (this.dropped)
      this.grease = Math.min(1.0, this.grease + dt * (GREASE_RATE[this.item] ?? GREASE_DEFAULT));

    // A spring integrated with a big dt diverges to NaN, so substep -- the
    // food spring's damping peaks at 43.2, which needs h < 0.046, and a fixed
    // guard never substeps at 30fps. It is not ringing yet; it is on that road.
    const g0 = this.grip;
    const c0 = 3.2 + 40.0 * g0;
    const k0 = 13.0 + 120.0 * g0;
    const hmax = 0.4 * Math.min(2.0 / Math.max(c0, 1e-6),
                                2.0 / Math.max(Math.sqrt(k0), 1e-6), 0.1);
    const n = Math.max(1, Math.ceil(dt / hmax));
    const h = dt / n;
    for (let i = 0; i < n; i++) {
      if (this.heldDirect) {
        // DIRECT MANIPULATION. Ivy: "Controls are sticky... Like playing a game
        // meant for mouse." A stick is a request and the spring's lag is the
        // pan's WEIGHT, which is right on a pad. A finger is not a request --
        // your finger IS the handle, and springing toward it puts ~100ms
        // between the glass and the picture at zero network latency. That lag
        // is the stickiness. So while a finger is down the pan is simply where
        // the finger is, and its velocity is the finger's real velocity, which
        // is what the flip reads -- so a throw is still a throw.
        const nx = clampv(this.drive[0]), ny = clampv(this.drive[1]);
        this.pdv = [(nx - this.pd[0]) / Math.max(h, 1e-4),
                    (ny - this.pd[1]) / Math.max(h, 1e-4)];
        this.pd = [nx, ny];
      } else {
        for (let a = 0; a < 2; a++) {
          this.pdv[a] += (-58.0 * (this.pd[a] - this.drive[a]) - 9.5 * this.pdv[a]) * h;
          this.pd[a] = clampv(this.pd[a] + this.pdv[a] * h);
        }
      }
      this.throwIt(onFlip);
      // HELD at full tilt = tipping it out. Measured: a flick away pins the pan
      // at full deflection for 0 frames, a half-stick hold for 0 -- only a HELD
      // full deflection does it, so impulse and sustained are cleanly separate
      // and the bin can never be hit by a flip.
      if (this.pd[1] > 4.6 && this.drive[1] > 4.2) this.tip += h;
      else this.tip = Math.max(0, this.tip - h * 2.5);

      this.pv += (-40.0 * this.px - 6.4 * this.pv) * h;
      this.pv = Math.max(-400, Math.min(400, this.pv));
      this.px = Math.max(-6.5, Math.min(6.5, this.px + this.pv * h));

      // THE PAN DRAGS ITS CONTENTS. An addition beyond diner.py, and it is
      // marked as one: there, the ONLY writer of `fv` is shove(), and the only
      // caller of shove() is the beat detector. Take the music away and the food
      // is welded to the pan -- which is exactly what the browser looked like,
      // with the yolk reading 0.000 forever while the README says the lag
      // between pan, white and yolk is "most of why it looks like food".
      //
      // Physically this is not an invention: food in an accelerating pan feels a
      // force opposite the acceleration, resisted by however stuck it is. The
      // Python never needed it because a controller stick plus a kick drum
      // covered the same ground. A phone that IS the pan (NORTH_STAR 3b) does
      // not have that excuse -- shake it and a raw egg should slide, a set one
      // should not move at all.
      //
      // It reuses `grip`, which already decides whether a flip works, rather
      // than introducing a second material law. A kick can still shove ON TOP of
      // this when the audio lands.
      const acc = [(this.pd[0] - (this._lastPd ? this._lastPd[0] : this.pd[0])) / Math.max(h, 1e-4),
                   (this.pd[1] - (this._lastPd ? this._lastPd[1] : this.pd[1])) / Math.max(h, 1e-4)];
      this._lastPd = [this.pd[0], this.pd[1]];
      const loose = 1.0 - this.grip;
      this.fv[0] -= acc[0] * 0.030 * loose;
      this.fv[1] -= acc[1] * 0.030 * loose;

      // the food settles back toward the middle of the pan -- slowly when
      // loose. A loose pancake wallows; a stuck one cannot move at all.
      const g = this.grip;
      const k = 13.0 + 120.0 * g;
      const c = 3.2 + 40.0 * g;
      for (let a = 0; a < 2; a++) {
        this.fv[a] += (-this.fx[a] * k - this.fv[a] * c) * h;
        this.fv[a] = Math.max(-60, Math.min(60, this.fv[a]));
        this.fx[a] = Math.max(-4.6, Math.min(4.6, this.fx[a] + this.fv[a] * h));
      }
    }
  }

  /** (dx, dy, tilt, food lift, food squash) -- the J: forward and down, then
   * front edge up while pulling back, then forward to catch it. The pan does the
   * work; the food is just along for the ride. */
  flipPose() {
    if (this.flipT === null) return [0, 0, 0.0, 0, 1.0];
    const p = this.flipT / this.flipDur;
    const reach = 2.2;
    let pd = 0, tilt = 0;
    if (p < 0.18) {
      const k = p / 0.18;
      pd = reach * k; tilt = 0.10 * k;
    } else if (p < 0.32) {
      const k = (p - 0.18) / 0.14;
      pd = reach * (1 - 2.0 * k);
      tilt = 0.10 + 0.85 * Math.sin(k * Math.PI * 0.5);
    } else if (p < 0.76) {
      const k = (p - 0.32) / 0.44;
      pd = -reach * (1 - k * 0.5); tilt = 0.95 - 0.70 * k;
    } else {
      const k = (p - 0.76) / 0.24;
      pd = -reach * 0.5 * (1 - k); tilt = 0.25 * (1 - k);
    }
    // THE SQUASH *IS* THE TURN, and my port had thrown it away. Ivy, watching
    // a flip: "not flipping just changing color."
    //
    // There is no third dimension to rotate in. In a 2D pan the food turning
    // over is drawn the way a card flip has always been drawn: it goes EDGE-ON,
    // squashing to a tenth of its height at the midpoint, and opens back out on
    // the other face -- and the face swap is timed to land exactly at that
    // waist, so the side you were looking at genuinely disappears.
    //
    // I had written `1.0 - 0.18 * arc`, which is a 1.00 -> 0.82 -> 1.00 twitch.
    // Every other part of the flip was correct: the arc, the 0.72s, the face
    // change on the right frame, the pan's own lurch. The egg rose nine pixels,
    // squashed by a sixth, and came down the other colour. That is precisely
    // what she described, and no amount of looking at the state would have
    // shown it -- the state was right. diner.py:744.
    const q = Math.max(0.0, (p - 0.22) / 0.78);
    const lift = -this.flipH * 4 * q * (1 - q);
    const squash = Math.max(0.10, Math.abs(Math.cos(Math.PI * q)));
    // AND THE J HAS A DIRECTION. `pd` is a distance along the pan's own throw
    // axis; the port had dropped `this.axis` and written the push straight into
    // dy, so dx was ALWAYS 0 and every pan on the stove threw the same way
    // regardless of which way it faces. axis is used correctly in five other
    // places in this file -- this was the one that lost it. diner.py:745.
    const dx = this.axis[0] * pd, dy = this.axis[1] * pd;
    return [Math.round(dx), Math.round(dy), tilt, Math.round(lift), squash];
  }
}

/** How badly this pan needs a decision right now, 0..1.
 *
 * Ivy: "it should dance when it needs attention. as a hint." The curve rises as
 * the dish approaches its own right moment and STAYS up while it is being lost,
 * because both edges are mistakes and the pan is asking for you on either side
 * of the peak. It points; it never acts. */
export function wantsYou(p) {
  if (p.locked || !p.dropped) return 0.0;
  const near = clamp01((clamp01(p.setness) - 0.55) / 0.35);
  const losing = clamp01(p.burnAny / 0.30);
  return clamp01(Math.max(near, losing));
}

/** The pan as it was `ago` seconds ago, for judging a commitment by WHEN IT WAS
 * MADE rather than when the finger came off the glass.
 *
 * A tap has to resolve on RELEASE -- that is the only way to tell it from a drag
 * -- so plating lands 60-100ms late. Measured (CONTROLS_DECIDED): at full heat
 * the egg's PERFECT window is 0.26 seconds, so 100ms of tap latency eats 38% of
 * it. That is a platform handicap, not a difficulty setting.
 *
 * The player committed when the finger LANDED. The sim knows sides[] and can
 * simply subtract, so the handicap costs nothing to remove. Only the side
 * against the iron was accumulating, so only that one rewinds.
 */
export function asOf(p, ago) {
  if (!(ago > 0)) return p;
  const s = p.sides.slice();
  s[1 - p.face] = Math.max(0, s[1 - p.face] - ago);
  return {
    item: p.item, rec: p.rec, face: p.face, sides: s,
    get setness() { return Math.min(1, (s[0] + s[1]) / Math.max(1, p.rec.total)); },
    get burnAny() {
      const f = (secs) => Math.max(0, Math.min(1,
        (secs - p.rec.total * 0.92) / Math.max(1, p.rec.total * 0.85)));
      return Math.max(f(s[0]), f(s[1]));
    },
  };
}

/** How close this dish is to its own right doneness, 0..1.
 *
 * Ivy: "There's just the next thing to cook perfectly." Pulling early is raw,
 * leaving it is carbon -- the same mistake from opposite sides, so one curve
 * covers both. */
export function quality(p, brokenYolk = 0) {
  const under = clamp01(clamp01(p.setness) / 0.94) ** 1.6;
  let q = under * (1.0 - 0.92 * p.burnAny);
  if ((p.item === 'egg' || p.item === 'omelette') && brokenYolk > 0) q *= 0.45;   // still food. Just not what was ordered. (omelette: torn -- diner.py quality)
  return clamp01(q);
}
