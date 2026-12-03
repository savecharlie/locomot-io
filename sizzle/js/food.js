// Putting food in the pan.
//
// The egg renderer is a straight port of egg.py and already knows how to draw
// itself; what it does not know is WHERE. That comes off the pan's own baked
// geometry rather than a guessed ellipse:
//
//   fdx, fdy   the food anchor, as an offset from the burner centre
//   frx, fry   the floor's semi-axes, which is what food is sized against
//   floor      a mask the white is not allowed to spill out of
//   front      the near wall and rim, which are drawn OVER the food
//
// That last one is the difference between food IN a pan and food ON one. Ivy:
// "gotta draw the near side of the pan in front of the food." Without it the
// anchor has to be fudged upward to stop an egg hanging over the near rim, and
// then the reflection underneath it disappears -- she caught both halves of
// that, from opposite directions, and the answer was the occlusion, not the
// fudge.
//
// The egg is composited over the LIT frame, not shaded by the engine. That is
// deliberate for now: egg.py outputs finished colour, not albedo, and feeding
// finished colour in as albedo would light it twice. Making food a real
// participant in the lighting means giving it albedo and a normal, which is a
// bigger job and is written down in ENGINE.md rather than half-done here.
import { makeBuf, setPx, getPx } from './buf.js';
import { Egg } from './art/egg.js';
import { Pan, READY, wantsYou, quality, asOf } from './sim/pan.js';
import { Crack } from './art/shell.js';
import * as BACON from './art/bacon.js';
import { drawArgs } from './sim/scale.js';
import { DISH, holdKind } from './dish.js';
import * as BURNT from './art/burnt.js';
import * as STEAM from './art/steam.js';
import { BANK } from './sim/grate.js';
import * as FIN from './art/finish.js';

/** Decode the f_*.png masks into flat Uint8Arrays the renderers can index. */
export async function loadFloor(base, d) {
  const img = await new Promise((ok, no) => {
    const i = new Image();
    i.onload = () => ok(i);
    i.onerror = () => no(new Error(base + d.floor));
    i.src = base + d.floor;
  });
  const c = document.createElement('canvas');
  c.width = img.naturalWidth; c.height = img.naturalHeight;
  const g = c.getContext('2d', { willReadFrequently: true });
  g.drawImage(img, 0, 0);
  const px = g.getImageData(0, 0, c.width, c.height).data;
  const n = c.width * c.height;
  const floor = new Uint8Array(n);
  const front = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    floor[i] = px[i * 4] > 127 ? 1 : 0;
    front[i] = px[i * 4 + 1] > 127 ? 1 : 0;
  }
  return { floor, front, w: c.width, h: c.height };
}

/** One station's food. Owns its egg and knows where its pan's floor is. */

/** LAY A FIXED LENGTH OF BACON ALONG THE PATH THE FINGER TRACED.
 *
 * The slice is 26.7 cm and the pan is 25, so it does not fit lying straight --
 * and that is deliberate. Ivy: "no let it over hang thats what skillful folding
 * is for. the whole point of the dangle."
 *
 * So the strip is a fixed length of ribbon spent following wherever the finger
 * went. A straight drag spends it in a line and runs off the rim; a path that
 * turns or doubles back FOLDS it, and a folded slice fits. Whatever is left
 * when the path runs out keeps going in the last direction -- which is exactly
 * the overhang you earn for not working it.
 */
function layAlong(path, endX, endY) {
  // pan-local units: the floor is -1..1, so 26.7 cm of a 25 cm pan is
  // 2 * 26.7/25 = 2.14 of them
  const TOTAL = 2.14;
  // A FINGER THAT DID NOT MOVE STILL LAID A SLICE. This returned null for a
  // path under two points, and the rasher was committed anyway -- with a
  // clock but no body: it sizzled, it burned, it caught fire, and it never
  // drew. Ivy, Aug 28 2026: "bacon is invisible... i can hear it, it can
  // catch on fire. Nothing is there." A held-and-released slice is set down
  // flat where the finger is: centred on it, straight across the pan, the
  // rest spent in that direction like any lay that runs out of path.
  if (!path || path.length < 2) path = [[endX - TOTAL / 2, endY], [endX + TOTAL / 2, endY]];
  const out = [[path[0][0], path[0][1]]];
  let left = TOTAL;
  for (let i = 1; i < path.length && left > 0; i++) {
    const [ax, ay] = out[out.length - 1];
    const [bx, by] = path[i];
    const d = Math.hypot(bx - ax, by - ay);
    if (d < 1e-4) continue;
    if (d >= left) {
      out.push([ax + (bx - ax) * (left / d), ay + (by - ay) * (left / d)]);
      left = 0;
    } else {
      out.push([bx, by]);
      left -= d;
    }
  }
  if (left > 0.01) {
    const n = out.length;
    let dx = 1, dy = 0;
    if (n >= 2) {
      dx = out[n - 1][0] - out[n - 2][0];
      dy = out[n - 1][1] - out[n - 2][1];
      const m = Math.hypot(dx, dy) || 1;
      dx /= m; dy /= m;
    }
    out.push([out[n - 1][0] + dx * left, out[n - 1][1] + dy * left]);
  }
  return out;
}

/** draw an RGBA image (w,h,data) at (x,y) scaled by s (nearest) */
function blitSprite(buf, spr, x, y, s = 1) {
  const W = buf.w, H = buf.h;
  for (let yy = 0; yy < Math.floor(spr.h * s); yy++) for (let xx = 0; xx < Math.floor(spr.w * s); xx++) {
    const sx = Math.floor(xx / s), sy = Math.floor(yy / s), q = (sy * spr.w + sx) * 4;
    if (spr.data[q + 3] < 128) continue;
    const px = x + xx, py = y + yy; if (px < 0 || py < 0 || px >= W || py >= H) continue;
    const i = (py * W + px) * 4; buf.px[i] = spr.data[q]; buf.px[i + 1] = spr.data[q + 1]; buf.px[i + 2] = spr.data[q + 2]; buf.px[i + 3] = 255;
  }
}
/** one cell of a row atlas (BANK) at (x,y) scaled by s */
function blitCell(buf, atlas, k, x, y, s) {
  const [cw, ch] = atlas.cell, AW = cw;
  const spr = { w: cw, h: ch, data: atlas.data.subarray(k * ch * AW * 4, (k + 1) * ch * AW * 4) };
  blitSprite(buf, spr, x, y, s);
}

export class Station {
  static GRATER = null;   // {w,h,data} -- assets/props/grater.png, loaded by index
  /** @param pan the ported Pan from diner.js. The Station does not own game
   * state any more -- it draws one pan's food and runs the crack minigame's
   * hand. Everything that DECIDES anything is the Diner's. */
  constructor(burner, art, geom, pan) {
    this.b = burner;
    this.pan = pan;
    // `art` is the SPRITE's record -- anchors and floor axes off the baked
    // geometry. `pan` is the COOKING MODEL. They were both called `pan` for
    // about ten minutes and the second one silently shadowed the first, so
    // draw() read `ox` and `fdx` off a Pan and got NaN: the egg simply stopped
    // appearing, with no error, while every number about it stayed healthy.
    this.art = art;
    this.g = geom;          // {floor, front, w, h}
    this.seed = (pan.idx + 1) * 7919;
    // THE CRACK MINIGAME. Ivy: "the uncracked shell moves left and right over
    // the pan and you have to tap again when it's centered or physics happens."
    this.hold = null;      // {crack, t}  -- a shell in the hand, swinging
    // the BREAK lives on the pan (this.pan.crack), because the Diner steps it.
    // It lived here too for one commit and nothing advanced it, so the shell
    // hung in the air above the stove permanently.
    this.landOff = 0;      // where it went in, -1..1 across the floor
    this.lastOff = null;   // for showing the player what they did
    // PAN-LOCAL SPACE, ALLOCATED ONCE. The egg caches its own fields -- the
    // distance transform, the blur, the gradient -- on a key that includes cx,
    // cy and the container. Rendered in FRAME space that key changes whenever
    // the view scrolls, and rebuilding the container array each frame makes it
    // a fresh object every time, so the cache never hit once: the egg was
    // recomputing an EDT over 192x450 sixty times a second and the page ran at
    // 14fps. In the pan's own coordinates none of those move.
    this.behind = makeBuf(geom.w, geom.h);
    // where the dish paints itself, cleared every frame
    this.scratch = makeBuf(geom.w, geom.h);
    this.lastMask = null;
    this.platedAway = false;
    // WHERE THE FINGER IS, across this pan, -1..1. Set by the page each frame
    // while a hold is live; a dangling slice chases it and lags behind.
    this.aimX = 0;
    this.aimY = 0;
    // NOTHING BURNED. Ivy, holding the phone: "doesn't flip doesn't burn."
    // burnt.js was ported whole, tested, and imported by NOBODY -- `tools/
    // graph.mjs` had it on the orphan list the whole time. The food's `burn`
    // counted up correctly and no pixel ever heard about it.
    //
    // The suspectibility field: how readily each pixel chars, low = first.
    // It is not invented -- it comes from the BURNER's own field, so the part
    // that goes first is the part that is hottest and the margins survive.
    // Ported from build_stove.py:101 burner_field_at(), in station-local
    // coordinates, since the pan's centre and radius are what the burner sits
    // under. diner.py:446.
    this.charSus = null;
    this.container = new Uint8Array(geom.w * geom.h);
    for (let i = 0; i < this.container.length; i++)
      this.container[i] = geom.floor[i];
    this.cx = art.fdx + art.ox;
    this.cy = art.fdy + art.oy;
  }

  get egg() { return this.pan.egg; }
  set egg(e) { this.pan.egg = e; }
  get setness() { return this.pan.setness; }
  get brownness() { return this.pan.brownness; }
  /** THE RIM IS WHERE AN EGG BROWNS. `brownness` reads sides[face], which is
   * right for a food that gets TURNED -- and a sunny-side-up egg is never
   * turned, so its brownness is pinned at 0 forever and nothing ever browned.
   * The heat is on the other side, and what you see of it is the lacy rim
   * catching, because the edge curls up out of the fat. diner.py:2955. */
  get rim() {
    const p = this.pan;
    return Math.max(0, Math.min(1, (p.sides[1 - p.face] - p.rec.total * 0.30)
                                   / Math.max(1, p.rec.total * 0.40)));
  }
  get wants() { return wantsYou(this.pan); }

  /** Pick up an egg. HOLD.md: "Cracking the egg is a hold" -- press and hold,
   * release to commit. That is the whole vocabulary this game has, and it is
   * the reason it costs nothing to build: a hand that is holding is not
   * throwing. The scarcity was always physical.
   *
   * The phase is RANDOM. Starting every egg at dead centre would mean a quick
   * tap is always a perfect crack, which hands the player the answer and makes
   * the hold pointless. You pick up an egg and it is already moving.
   */
  take(afford = null) {
    if (this.hold) return false;
    // A DRAPE WORKS ON A PAN THAT IS ALREADY COOKING -- that is the entire
    // point of it. Refusing on `dropped` meant you got exactly one slice ever,
    // because the first drape starts the pan and the pan then locks the door
    // behind it. The dish says when it has had enough (`full`), not this.
    const dd = DISH[this.pan.item] || {};
    const k0 = holdKind(this.pan.item, this.pan, this);
    if (k0 === 'drape') {
      if (dd.full && dd.full(this.pan)) return false;
    } else if (k0 === 'grate' && this.pan.dropped) {
      // A GRATE ONTO A DISH ALREADY COOKING -- the omelette's cheese. The dish
      // says whether its top will take it now (Ivy, Aug 28 2026: "not sure the
      // grater is working" -- this guard refused every hold on a cooking pan).
      if (!(dd.grateOn && dd.grateOn(this.pan))) return false;
    } else if (k0 === 'fold') {
      // a fold only ever happens on a cooking pan
    } else if (this.pan.dropped) {
      return false;
    }
    // DON'T HAND HER SOMETHING SHE CANNOT BUY. Ivy: "Worse than THAT you aim an
    // egg for no reason." Everything but an egg is charged the moment it
    // touches the grill, so a broke station used to let her pick an ingredient
    // up, aim it, release it -- and then swallow the whole gesture. Refusing at
    // the START costs her nothing; refusing at the END costs her the aim.
    if (typeof afford === 'function' && !afford(this.pan.item)) return false;

    this.seed = (this.seed * 1103515245 + 12345) & 0x7fffffff;
    const r = ((this.seed >>> 8) & 0xffff) / 65536;

    // THE DISH DECIDES WHAT A HOLD IS, and it always knew -- `hold: 'position'`
    // or `hold: 'amount'` has been sitting in the dish table this whole time
    // while this function made an EGG SHELL for every single station. Holding
    // the pancake burner handed her a shell to aim at a pan that wanted batter.
    const kind = holdKind(this.pan.item, this.pan, this);
    if (kind === 'drape') {
      // ONE SLICE, HANGING OFF THE FINGER. It is limp, so it lags behind the
      // hand and swings -- that lag IS the difficulty, because you have to
      // settle it before you let go or it lands crooked. Nothing is on a timer:
      // it hangs until you release, however long that is.
      this.hold = { kind, t: 0, phase: r, rasher: new BACON.Rasher(this.seed),
                    x: this.aimX, y: this.aimY, vx: 0, vy: 0, sway: 0,
                    // WHERE THE FINGER HAS BEEN. A rasher is LONGER THAN THE
                    // PAN -- 26.7 cm of bacon into a 25 cm skillet -- and Ivy:
                    // "no let it over hang thats what skillful folding is for.
                    // the whole point of the dangle." So the strip lays along
                    // the path you traced, and a path that doubles back FOLDS
                    // it. Drag straight and it hangs over the rim; work the
                    // finger and the whole slice goes in.
                    path: [[this.aimX, this.aimY]] };
    } else if (kind === 'more') {
      // ONE ITEM AT A TIME, FOR AS LONG AS YOU HOLD. Bacon drapes, sausages
      // tumble; the difference is what lands, not how the hand works. The first
      // item is the one the Diner's start() seeds, so this counts from there.
      this.hold = { kind, t: 0, phase: r, since: 0 };
    } else if (kind === 'fold') {
      // FOLD: the end under the finger peels, then follows it (dish.omelette.foldAt)
      this.hold = { kind, t: 0, phase: r };
    } else if (kind === 'grate') {
      // GRATE: the potato and the grater are in the hand from the press; holding
      // shreds it under the finger, wherever the finger is (dish.hash)
      this.hold = { kind, t: 0, phase: r };
    } else if (kind === 'amount') {
      // Ivy: "you should pour batter until you stop holding. you can pour too
      // much or too little." So the hold IS the pour -- it accumulates while
      // the finger is down and stops when it lifts, and there is no way back.
      // HOLD.md: height is a round trip, AMOUNT IS ONE-WAY, because you cannot
      // un-pour. 1.0 is a good ladleful; POUR_FULL seconds gets you there.
      this.hold = { kind, t: 0, phase: r, amount: 0 };
    } else if (this.pan.item === 'egg') {
      this.hold = { kind, crack: new Crack(this.seed), t: 0, phase: r };
    } else {
      // position, but not an egg -- there is no shell to break, only a place to
      // put it down. Same swing, no crack.
      this.hold = { kind, t: 0, phase: r };
    }
    return true;
  }

  /** How much has been poured so far, 0..5. 1.0 is the ladleful the pan wants;
   *  under is a thin mean pancake, over runs up the sides. */
  poured() {
    if (!this.hold || this.hold.kind !== 'amount') return 0;
    // up to five ladles: the rim is met at 3.2 and the burn ceiling near 4 --
    // you can go past it, that is the point (dish.pancake)
    return Math.min(5.0, this.hold.t / Station.POUR_FULL);
  }

  /** Where the held shell is right now, -1..1 across the pan's floor.
   *
   * CONSTANT SPEED, NOT EASED. I built this as a sine first and wrote a
   * confident argument for it -- that easing makes the centre the fast part and
   * therefore the part you have to catch. HOLD.md records Ivy leaning the other
   * way, and the reason is better than mine: *"Constant is fair and learnable;
   * easing makes the centre the fast part and much harder."* Learnable is the
   * whole project. Law 1 is that you get good at this, and a sweep that spends
   * predictable time everywhere is a thing a hand can learn; one that snaps
   * through the target is a thing a hand can only gamble at.
   *
   * The difficulty knob is SPEED, and it scales off the stove's own heat -- so
   * the game gets harder because you got good, not because a designer moved a
   * number.
   */
  swing() {
    if (!this.hold) return 0;
    const p = (this.hold.t * this.rate() + this.hold.phase) % 1.0;
    return 2.0 * (2.0 * Math.abs(p - 0.5)) - 1.0;   // +1 -> -1 -> +1, linear
  }

  rate() {
    // full sweeps per second, faster as the fire climbs
    return Station.SWING_RATE * (0.75 + 0.25 * (this.heat || 1.0));
  }

  /** Commit. Returns |offset| so the caller can react to a good one. */
  drop() {
    if (!this.hold) return null;
    const amount = this.poured();
    const kind = this.hold.kind || 'position';
    if (kind === 'drape') {
      // IT CLINGS WHERE YOU DROPPED IT. Cold fat on hot iron grabs on contact,
      // so there is no sliding into place afterwards and no correcting it.
      const h = this.hold;
      h.rasher.released = true;
      h.rasher.at = [h.x, h.y];
      h.rasher.lay = layAlong(h.path, h.x, h.y);
      this.pan.rashers = this.pan.rashers || [];
      this.pan.rashers.push(h.rasher);
      this.hold = null;
      this.lastOff = h.x; this.landOff = h.x;
      return Math.abs(h.x);
    }
    if (kind === 'grate') { this.hold = null; this.lastOff = 0; this.landOff = 0; return 0; }
    if (kind === 'fold') { const dd = DISH[this.pan.item]; if (dd && dd.foldDone) dd.foldDone(this.pan); this.hold = null; this.lastOff = 0; this.landOff = 0; return 0; }
    const off = kind === 'amount' ? 0 : this.swing();
    this.hold = null;
    if (kind === 'amount') {
      // the pan already reads `pourAmount` as the cap on how far batter
      // spreads -- it has just never been set by anything until now
      this.pan.pourAmount = Math.max(0.15, amount);
      const dd = DISH[this.pan.item];
      if (dd && dd.poured) dd.poured(this.pan, Math.max(0.15, amount));   // the dish turns a volume into a puddle
      this.pan.pouring = null;                                             // the stream stops when the finger lifts
      this.lastOff = 0; this.landOff = 0;
      return 0;
    }
    this.lastOff = off;
    this.landOff = off;
    // The Diner does the starting -- stock, the fresh egg, the landing. This
    // only adds what the MINIGAME decided: where it went in.
    if (this.pan.item === 'egg') this.pan.crack = new Crack(this.seed);

    // PHYSICS HAPPENS. The egg goes in WHERE YOU PUT IT, and the pan's own food
    // spring carries it back toward the middle -- slowly, because raw white is
    // loose. Nothing here is a penalty bolted on; it is the slosh that was
    // already in the pan, given a reason to start somewhere.
    const reach = 4.6;                       // the spring's own clamp
    this.pan.fx = [off * reach, 0];
    this.pan.fv = [0, 0];
    if (this.egg && Math.abs(off) > 0.30) this.egg.jostle(Math.abs(off), 0.0);
    // ...and past the floor's edge it lands on the WALL, which is where a yolk
    // breaks. Not a dice roll: you missed the pan.
    if (this.egg && Math.abs(off) > Station.RIM) {
      this.egg.breakYolk(Math.sign(off), -0.4, (this.seed >> 3) & 255);
    }
    return Math.abs(off);
  }

  /** The player decides it is done. Ivy: "i should have to decide when to pull
   * it." `ago` is how long the finger was down: the dish is judged as of the
   * moment of COMMITMENT, not the moment of release. Returns the verdict, or
   * null if there was nothing to pull. */
  plate(ago = 0) {
    if (!this.pan.dropped) return null;
    const q = quality(asOf(this.pan, ago), this.egg.broken || 0);
    this.pan.reset('egg');
    return { q, setness: 0, broken: 0 };
  }

  static SWING_RATE = 0.55;   // full sweeps per second at the opening heat
  // HIGH ENOUGH TO SEE PAST A FINGER. Ivy: "need the egg to crack from higher
  // so it can be seen above a finger."
  //
  // A multiple of the pan's own fry, negative = above the burner centre. It was
  // +0.62 -- BELOW centre, deliberately, and the reasoning written beside it was
  // about aim: "a shell you are AIMING has to sit over the floor you are aiming
  // at, or you are judging its centre against the wrong ellipse." That argument
  // only ever applied horizontally, which is the axis the shell swings on, and
  // the vertical half of it bought nothing while parking the shell underneath
  // the one thing guaranteed to be in the way.
  //
  // Measured: the canvas is 192 px across about 60 mm of glass, so ONE PIXEL IS
  // 0.31 mm and a 10 mm fingertip covers ~32 px -- wider than the 28 px pan. The
  // contact patch is not even the whole problem; the finger occludes everything
  // BELOW it too, back toward the hand. So the only reliably visible place is
  // above the touch, and a third of the shell was sitting inside the patch.
  //
  // -1.4 chosen by rendering the real thing at five heights with a fingertip
  // drawn to measured size (art/crack_height_options.png). Past about -1.9 the
  // shell stops reading as belonging to its own burner and floats off into the
  // wall; -1.4 clears the finger with a clean gap and still sits over its pan.
  static HOLD_Y = -1.4;
  static POUR_FULL = 1.15;   // seconds of holding for one good ladleful
  static RIM = 0.72;          // past this the shell is over the pan's wall

  /** The Diner cooks; the DISH lives. This only adds the hand holding a shell. */
  step(dt, heat) {
    this.t = (this.t || 0) + dt;
    this.dt = dt;
    this.heat = Math.min(1.6, heat / 14.0);   // for the fire on a held shell
    if (this.hold) {
      this.hold.t += dt;
      // A HELD 'more' STATION KEEPS LAYING. The pan has to be cooking already --
      // the first item comes from start() on the press -- and the dish decides
      // when it has had enough, so the pan closes itself rather than a counter
      // closing it. Ivy on bacon: "you ca repeat until the most cooked bacon
      // slice in the pan is a certain amount of cooked."
      const d = DISH[this.pan.item];
      // THE POUR IS LIVE. Each frame the dish is told how much has landed so
      // far, and the puddle grows under the stream; the stream itself reaches
      // the pan over the first third of a second.
      if (this.hold.kind === 'fold' && this.pan.dropped && d && d.foldAt) d.foldAt(this.pan, this.aimX, this.hold.t);
      if (this.hold.kind === 'grate' && this.pan.dropped && d && d.grateAt) {
        if (d.ensure) d.ensure(this.pan, this.art.frx);
        d.grateAt(this.pan, this.aimX, this.aimY, dt);
      }
      if (this.hold.kind === 'amount' && this.pan.dropped && d) {
        const V = this.poured(), dV = V - (this.hold.lastV || 0); this.hold.lastV = V;
        this.pan.pouring = Math.min(1, this.hold.t / 0.35);
        // the stream reaches the iron a third of a second in; then it lands
        // UNDER THE FINGER, wherever the finger is
        if (this.pan.pouring >= 1 && d.pourAt) d.pourAt(this.pan, this.aimX, this.aimY, dV);
        else if (d.poured) d.poured(this.pan, Math.max(0.02, V));
      }
      // THE STRIP LAGS THE HAND. A rasher is floppy: the end you are holding
      // goes where your finger goes, and the rest of it arrives late and
      // overshoots. Second order, like the yolk chasing the pan -- the README
      // calls that lag "most of why it looks like food", and it is the reason a
      // drape is a skill rather than a tap.
      if (this.hold.kind === 'drape') {
        // TWO AXES, BECAUSE A PAN HAS TWO. The first version tracked only x, so
        // every slice landed on the same horizontal line and three rashers
        // stacked into one ribbon in the middle of the pan -- placement you
        // could not actually use. Where you let go is where it lies, across the
        // floor and up and down it.
        const h = this.hold;
        const k = 26.0, damp = 6.2;
        h.vx += (-(h.x - this.aimX) * k - h.vx * damp) * dt;
        h.x += h.vx * dt;
        h.vy = (h.vy || 0) + (-(h.y - this.aimY) * k - (h.vy || 0) * damp) * dt;
        h.y += h.vy * dt;
        h.sway = Math.max(-0.9, Math.min(0.9, h.vx * 0.16));
        // one point per real move, not per frame -- the shape of the gesture,
        // not how long it took
        const last = h.path[h.path.length - 1];
        if (Math.hypot(h.x - last[0], h.y - last[1]) > 0.035) {
          h.path.push([h.x, h.y]);
          if (h.path.length > 96) h.path.shift();
        }
      }
      if (this.hold.kind === 'more' && d && d.add && this.pan.dropped) {
        this.hold.since += dt;
        const every = d.every || 0.4;
        while (this.hold.since >= every) {
          this.hold.since -= every;
          if (d.full && d.full(this.pan)) { this.hold.since = 0; break; }
          d.add(this.pan);
          this.pan.say('lay', 0.6);
        }
      }
    }
    const d = DISH[this.pan.item];
    if (d && this.pan.dropped) d.step(dt, this.pan);
  }

  /** THE FOOD AS GEOMETRY, for the renderer's G-buffer pass. Ivy: "why aren't
   * we giving it a local color and then lighting it with our light? ...
   * Everything gets every quality in a matrix." Returns the egg's material
   * sprite in stove pixels, or null when there is no body to light (empty pan,
   * airborne, plated away). The plume, bubbles, smoke, butter and shell still
   * composite in draw(); the BODY is lit by the engine like the pans are.
   */
  material(scrollY) {
    this.bodyMask = null;
    if (!this.pan.dropped || this.platedAway) return null;
    const dish = DISH[this.pan.item];
    if (!dish || !dish.material) return null;
    if ((this.pan.flipping || this.pan.landT !== null) && !dish.ownAir) return null;
    const p = this.art, gg = this.g;
    const fo = this.pan.foodOffset();
    const ox = Math.round(this.b.x - p.ox + fo[0]);
    const oy = Math.round(this.b.y - (this.b.lift || 0) - p.oy - scrollY + fo[1]);
    const m = dish.material({ w: gg.w, h: gg.h, cx: this.cx, cy: this.cy,
                              rx: p.frx * 0.46, ry: p.fry * 0.46, prx: p.frx, pry: p.fry,
                              pan: this.pan, setness: this.setness, brownness: this.brownness,
                              rim: this.rim, container: this.container, front: gg.front });
    if (!m) { this.lastM = null; return null; }
    // CHAR THE LIT BODY TOO. The char pass ran on the painted scratch, and a
    // geometry dish's body never heard about burn -- an unflipped egg's top
    // measured burn 1.0 and stayed cream. Same field (edges first), same
    // arch (scorch, then carbon), on the material's albedo.
    if (this.pan.burn > 0.005 && this.charSus) {
      BURNT.char({ w: gg.w, h: gg.h, px: m.alb }, m.mask, Math.min(1, this.pan.burn * 2.2), this.charSus);
      const a = Math.min(1, this.pan.burn * 2.2);
      if (m.rough && m.rough.length) { for (let i = 0; i < m.mask.length; i++) if (m.mask[i]) m.rough[i * 4] = Math.min(255, m.rough[i * 4] + 90 * a); }   // char is matte (the egg's rough is one number)
      else if (typeof m.rough === 'number') m.rough = Math.min(1, m.rough + 0.35 * a);
    }
    this.bodyMask = m.mask; this.lastM = m;
    return { key: 'food' + this.pan.idx, x: ox, y: oy, w: gg.w, h: gg.h, idx: this.pan.idx, mask: m.mask,   // idx+mask: the fluid's sources are the food's own silhouette
             n: m.nrm, hgt: m.hgt, alb: m.alb, lo: m.lo, hi: m.hi,
             // ONLY A BUFFER IS A TEXTURE. The egg's rough is one number; handed to
             // dynTex it hit texSubImage2D's offset overload ("no bound
             // PIXEL_UNPACK_BUFFER") every frame, and `roughMean` of a number is
             // undefined, so the egg's roughness uniform was NaN.
             rough: ArrayBuffer.isView(m.rough) ? m.rough : null,
             mat: [ArrayBuffer.isView(m.rough) ? m.roughMean : (m.rough || 0), m.metal || 0, 0] };
  }

  /** Draw into a full-frame RGBA buffer, over whatever is already there. */
  draw(buf, W, H, scrollY, scrollX = 0) {
    const p = this.art, gg = this.g;
    const fo = this.pan.foodOffset();
    const ox = Math.round(this.b.x - p.ox + fo[0] - scrollX);   // stoves stand side by side (MENUS.md): world x minus the view's
    // the pan is lifted above its burner on screen (index.html BURN.lift); the food rides in it
    const oy = Math.round(this.b.y - (this.b.lift || 0) - p.oy - scrollY + fo[1]);
    if (oy > H || oy + gg.h < 0) return;          // pan is off-screen

    // What is UNDER the egg, cropped out of the lit frame. Raw white is
    // see-through, so it has to composite over what is actually there -- this
    // pan, on this burner, at this flame. Blending toward a fixed grey instead
    // is just grey paint.
    for (let y = 0; y < gg.h; y++) {
      const fy = oy + y;
      for (let x = 0; x < gg.w; x++) {
        const fx = ox + x;
        if (fy < 0 || fy >= H || fx < 0 || fx >= W) { setPx(this.behind, x, y, 26, 26, 26); continue; }
        const [r, g, b] = getPx(buf, fx, fy);
        setPx(this.behind, x, y, r, g, b);
      }
    }

    const rx = p.frx * 0.46, ry = p.fry * 0.46;

    // AN EMPTY PAN IS EMPTY. The egg was drawn whether or not anything had been
    // cracked into it, so every station opened with a raw egg already in it --
    // which quietly makes the crack minigame pointless, because the food is
    // there before you commit.
    if (!this.hold && !this.pan.dropped && !this.pan.crack) return;

    // THE BUTTER, UNDER EVERYTHING. diner.py:2964 draws it under the shell and
    // :2977 under the egg, both masked to the pan floor, "because it went in
    // first". Its own pass and its own blit, before the dish: so the char and
    // the finish below never touch it (in the Python it is not ids==2), and it
    // shows through both the crack branch and the cooking branch without
    // either having to know. R = frx * 0.34 is the Python's own number.
    //
    // IT PAINTS ONTO THE PAN, NOT INTO A SCRATCH. Pat.draw BLENDS -- a clear
    // film late in the melt is 32% butter over 68% of whatever it lies on --
    // and it writes RGB only, never alpha. The first wiring drew it into an
    // empty scratch and blitted by alpha: zero pixels, silently, while every
    // number about the pat stayed healthy. Weighed with a known weight (a Pat
    // at four melts into a blank buffer: 46 RGB pixels, 0 alpha) before it was
    // trusted. So it goes straight into the lit frame, masked by the pan floor
    // carried into FRAME space, which is exactly diner.py's `top` + shifted
    // floor.
    if (this.pan.butter) {
      if (!this._floorFrame || this._floorFrame.length !== W * H)
        this._floorFrame = new Uint8Array(W * H);
      const fm0 = this._floorFrame; fm0.fill(0);
      for (let y = 0; y < gg.h; y++) {
        const fy = oy + y; if (fy < 0 || fy >= H) continue;
        for (let x = 0; x < gg.w; x++) {
          const i = y * gg.w + x;
          if (!gg.floor[i] || gg.front[i]) continue;
          const fx = ox + x; if (fx < 0 || fx >= W) continue;
          fm0[fy * W + fx] = 1;
        }
      }
      this.pan.butter.draw(buf, ox + this.cx, oy + this.cy, p.frx * 0.34,
                           this.pan.brownness, fm0);
    }

    // A shell in the hand, swinging. Drawn straight into the frame rather than
    // through the egg's buffer, because there is no egg yet.
    // THE SLICE HANGING OFF YOUR FINGER, before you let go of it. Drawn over
    // the pan rather than in it, because it is not in it yet -- and drawn with
    // the SAME Rasher that will land, so what you are aiming is the thing you
    // get, not a stand-in for it.
    if (this.hold && this.hold.rasher) {
      const h = this.hold;
      // IT HANGS. Ivy: "the bacon doesn't dangle it's just on the tip on my
      // finger sideways." It was drawn at its full length ACROSS the finger,
      // which is a plank being carried, not a rasher being held. A strip picked
      // up by one end falls straight down under its own weight -- so it is
      // drawn NARROW and TALL, hanging from the fingertip, and it swings from
      // the top like the thing it is. It only lies flat once it is let go.
      //
      // bacon.js draws along x, so the hang is length in Y and width in X: the
      // arguments swap, and the sway leans the bottom of it.
      const [dL, dW] = drawArgs('bacon', rx);
      const lean = h.sway * 0.55;
      const topY = oy + this.cy + h.y * ry - ry * 1.15;
      for (let k = 0; k < 8; k++) {
        // eight bands down its length, each offset a little further by the
        // swing -- a hanging strip is a chain, not a rigid bar
        const t = k / 7;
        BACON.draw(buf,
                   ox + this.cx + h.x * rx + lean * t * rx * 0.5,
                   topY + t * dL * 0.55,
                   dW * 1.15, dL * 0.10, h.rasher, 0.0, 0, 0, null);
      }
      return;
    }
    if (this.hold && this.hold.kind === 'grate' && (this.pan.grating || this.pan.cheese)) {
      // THE GRATER AND THE POTATO (or the cheese), AT THE FINGER. The sprite is
      // the real tuber's / the block's, and it shrinks by the volume that has left it.
      const G = this.pan.grating || this.pan.cheese, f = G.fraction(), BK = G.bank || BANK;
      const hx = Math.round(ox + this.cx + this.aimX * p.frx * 0.92), hy = Math.round(oy + this.cy + this.aimY * p.fry * 0.92 - 6);
      if (Station.GRATER) blitSprite(buf, Station.GRATER, hx - 12, hy - 40, 1);
      if (BK.ready) {
        // THE POTATO RIDES THE FACE. Ivy: "the potato shouldn't be above the
        // grater it should animate going up and down it." A stroke a bit over
        // twice a second, down the grater's face and back, in front of it.
        const [cw, ch] = BK.cell, k = G.bankIndex, sc = 0.5 * (0.35 + 0.65 * f);
        const stroke = 0.5 - 0.5 * Math.cos((this.t || 0) * 14);
        blitCell(buf, BK, k, hx - Math.round(cw * sc / 2) + 1, hy - 40 + Math.round(stroke * (30 - ch * sc)) - Math.round(ch * sc * 0.15), sc);
      }
      return;
    }
    if (this.hold && this.hold.crack) {
      const hx = ox + this.cx + this.swing() * p.frx * 0.78;
      // DOWN OVER THE PAN, not above it. The crack animation deliberately holds
      // the shell high so the contents have somewhere to fall from; a shell you
      // are AIMING has to sit over the floor you are aiming at, or you are
      // judging its centre against the wrong ellipse.
      const hy = oy + this.cy + p.fry * Station.HOLD_Y;
      this.hold.crack.drawHeld(buf, hx, hy, rx * 1.35, this.heat || 1.0);
      return;
    }
    // AIRBORNE. Ivy could not see a flip at all, because flipPose() was ported
    // and nothing drew it -- the state changed, the face swapped, and the
    // picture sat perfectly still. Food thrown out of a pan goes UP, squashes
    // as it leaves, and passes in FRONT of the near wall on the way, because it
    // is no longer in the bowl.
    const air = this.pan.flipping || this.pan.landT !== null;
    let lift = 0, squash = 1;
    if (this.pan.flipping) {
      const pose = this.pan.flipPose();
      lift = pose[3]; squash = pose[4];
    } else if (this.pan.landT !== null) {
      const lp = this.pan.landPose();
      lift = lp[0]; squash = lp[1];
    }

    // THE DISH DRAWS ITSELF. This function used to name the egg three times
    // and knew nothing else could be cooked -- which is exactly why nine ported
    // renderers sat unused. It now asks the table and never names a dish.
    const dish = DISH[this.pan.item];
    if (!dish) return;
    // ONCE THE PLATE HAS IT, THE PLATE DRAWS IT. plate.py learned this the hard
    // way: the plate is drawn last, so food still being drawn by the PAN slid
    // straight under the disc and vanished -- the exact failure the plate
    // exists to prevent. Whoever owns the food draws it, and only one of them
    // owns it at a time.
    if (this.platedAway) return;
    this.scratch.px.fill(0);
    const ctx = {
      buf: this.scratch, w: gg.w, h: gg.h,
      cx: this.cx, cy: this.cy, rx, ry, prx: p.frx, pry: p.fry,
      pan: this.pan, setness: this.setness, brownness: this.brownness,
      rim: this.rim, behind: this.behind,
      container: this.container, air, squash, lift,
      t: this.t || 0, dt: this.dt || 1 / 60,
      // `smid` is the mid-band energy off the ears in the Python -- the plume
      // count and height ride the music. There is no audio in the browser yet,
      // so it holds at a steady simmer and gets its voice back with the sound.
      smid: 0.45,
      // a dish that draws more than food (steam, smoke) sets this to the FOOD
      // alone; char and the finish work on it, the blit works on everything
      food: null,
    };
    let m = dish.paint(ctx);
    // a dish whose whole body is lit geometry paints NOTHING here and
    // written() says null -- which used to end the frame before the body was
    // composited, and the plate collected a black scratch
    if (!m) { if (!(this.lastM && this.lastM.mask)) return; m = new Uint8Array(gg.w * gg.h); }
    // THE LIT BODY, PAINTED TOO. A dish whose body is geometry (egg, bacon,
    // sausage, hash) paints nothing of it here -- the engine lights it on the
    // pan -- so the plate's cargo (a snapshot of this scratch) and the flip's
    // sprite path had a small old picture or nothing. Ivy: "they get tiny when
    // they flip and plate." So the material comes into the scratch as albedo
    // shaded by its own normal and occlusion; on the pan those pixels are
    // skipped at the blit (the engine has them), in the air and on the plate
    // they are what you see.
    // ...but not over a dish that paints its OWN body in the air (the egg's
    // flip is its painted squash; the composite hid it -- Ivy: "egg doesn't
    // flip end over end at all anymore"). The composite is tinted by the room
    // (hood + fire, warm) so it matches the lit pan instead of reading raw
    // pink ("they turn pink when they flip"), and squashed by the flip pose so
    // a geometry dish turns over too.
    const paintsItself = dish.paint && dish.paint.length && air && !dish.ownAir && this.pan.item === 'egg';
    // ...and not over a dish that FLIES AS GEOMETRY (ownAir: the bacon's strips
    // toss on their own nodes and the engine goes on lighting them in the air).
    // The copy was drawn as well, squashed by the flip pose, so every rasher
    // went up twice -- Ivy: "the bacon turns into doubles in the air."
    const engineFlies = air && dish.ownAir;
    if (this.lastM && this.lastM.mask && !paintsItself && !engineFlies) {
      const L = this.lastM, N = gg.w * gg.h, ROOM = [1.0, 0.84, 0.68];
      const sq = air ? Math.max(0.1, squash) : 1;
      for (let y = 0; y < gg.h; y++) {
        const ty = Math.round(this.cy + (y - this.cy) * sq);
        if (ty < 0 || ty >= gg.h) continue;
        for (let x = 0; x < gg.w; x++) {
          const i = y * gg.w + x;
          if (!L.mask[i]) continue;
          const nz = L.nrm[i * 4 + 2] / 255 * 2 - 1, ny = L.nrm[i * 4 + 1] / 255 * 2 - 1;
          const ao = L.hgt[i * 4 + 2] / 255;
          const shade = (0.55 + 0.45 * Math.max(0, nz * 0.85 - ny * 0.35)) * (0.6 + 0.4 * ao);
          const p = i * 4, q = (ty * gg.w + x) * 4;
          this.scratch.px[q] = Math.min(255, L.alb[p] * shade * ROOM[0]); this.scratch.px[q + 1] = Math.min(255, L.alb[p + 1] * shade * ROOM[1]);
          this.scratch.px[q + 2] = Math.min(255, L.alb[p + 2] * shade * ROOM[2]); this.scratch.px[q + 3] = 255;
          m[ty * gg.w + x] = 1;
          if (ctx.food) ctx.food[ty * gg.w + x] = 1;
        }
      }
    }
    const fm = ctx.food || m;
    // THE PLATE NEEDS A COPY OF THE FOOD, and the only place the food exists as
    // pixels is right here, in the scratch this frame painted. Cached so
    // Diner.serve() can hand it to the plate without re-rendering the dish.
    this.lastMask = m;

    // CARBON FIRST, then light. Char is a change of MATERIAL, not a change of
    // lighting, so it goes underneath -- and leaving the burner's glow to play
    // over the top afterwards is right, because a black crust does still catch
    // a little of the element under it. diner.py:2466.
    if (this.pan.burn > 0.005) {
      if (!this.charSus) {
        const heat = new Float64Array(gg.w * gg.h);
        const br = Math.max(rx, 1e-3), baseY = this.cy + br * 0.20, sq = br * 0.58;
        for (let y = 0; y < gg.h; y++) {
          for (let x = 0; x < gg.w; x++) {
            const dx = (x - this.cx) / br, dy = (y - baseY) / sq;
            const rr = Math.sqrt(dx * dx + dy * dy);
            const t = Math.min(Math.max((rr - 0.94) / 0.56, 0), 1);
            const lat = Math.min(Math.max(1.0 - 0.55 * Math.min(Math.max((baseY - y) / (sq * 1.6), 0), 1), 0), 1)
                      * Math.min(Math.max(1.0 - 0.45 * Math.min(Math.max((y - baseY) / (sq * 1.9), 0), 1), 0), 1);
            heat[y * gg.w + x] = ((1 - t) ** 2.0) * lat;
          }
        }
        let sd = 0; for (const ch of this.name || 'burner') sd = (sd * 31 + ch.charCodeAt(0)) & 0xffff;
        this.charSus = BURNT.field(heat, gg.w, gg.h, sd);
      }
      // THE CHAR TRAVELS WITH THE FOOD. Ivy: "the burntness stays still while
      // the food moves." The element decides where a burn STARTS -- that is why
      // the pattern comes from the burner and why the middle goes first -- but
      // char is carbon, and carbon is on the food. A stationary pattern with
      // food sliding under it reads as a shadow on the pan. diner.py:2472.
      const [gx, gy] = this.pan.foodOffset();
      const sx = Math.round(gx), sy = Math.round(gy);
      let sus = this.charSus;
      if (sx || sy) {
        sus = new Float64Array(gg.w * gg.h).fill(1.0);   // fill=1.0: never chars
        for (let y = 0; y < gg.h; y++) {
          const py = y - sy; if (py < 0 || py >= gg.h) continue;
          for (let x = 0; x < gg.w; x++) {
            const px = x - sx; if (px < 0 || px >= gg.w) continue;
            sus[y * gg.w + x] = this.charSus[py * gg.w + px];
          }
        }
      }
      // BURNT IS BLACK. Ivy: "properly burnt around the edges but then is only
      // sooty on bottom." burnOf is the oracle's (grading, contract); the CHAR
      // the eye gets runs 2.2x ahead of it, so a face left on the iron goes to
      // carbon instead of soot.
      BURNT.char(this.scratch, fm, Math.min(1, this.pan.burn * 2.2), sus);
    }

    // THE LACE GOES BLACK BEFORE THE FACE DOES. An egg you never turn hides its
    // carbon completely -- but not at the EDGE, because the rim curls up off the
    // iron as it sets, so the underside of the lace is pointing at you the whole
    // time. That is the one honest place a hidden burn shows, and it is why an
    // egg left too long reads as burnt even sunny-side up.
    //
    // Same carbon, same field, applied to a band rather than the whole face --
    // char is char, and the difference between the edge and the middle is only
    // WHICH SURFACE YOU CAN SEE. Three erosion passes give a band about as thick
    // as the lace itself.
    if (this.pan.edgeBurn > 0.005) {
      const n = gg.w * gg.h, band = new Uint8Array(n);
      let cur = fm;
      for (let pass = 0; pass < 3; pass++) {
        const next = new Uint8Array(n);
        for (let y = 0; y < gg.h; y++) for (let x = 0; x < gg.w; x++) {
          const i = y * gg.w + x;
          if (!cur[i]) continue;
          if (x === 0 || y === 0 || x === gg.w - 1 || y === gg.h - 1 ||
              !cur[i - 1] || !cur[i + 1] || !cur[i - gg.w] || !cur[i + gg.w]) band[i] = 1;
          else next[i] = 1;
        }
        cur = next;
      }
      BURNT.char(this.scratch, band, Math.min(1, this.pan.edgeBurn * 2.2), this._charSusFlat ||
                 (this._charSusFlat = new Float64Array(n)));
    }

    // THE LIGHT ON THE FOOD IS THE LIGHT THE PAN ALREADY HAS. diner.py:2404
    // _scene_light -- Ivy: "let the scene decide the color. Sim it don't draw
    // it." The food carried a flat painted colour and got blitted on top of
    // shaded steel, and a flat sticker next to shaded steel reads as hazy
    // whatever colour it is (Ivy, on the phone: "the food needs to match the
    // light"). So each food pixel is scaled by the lit frame's own value at
    // that pixel, normalised around the floor's mean and clipped 0.45..1.85,
    // exactly as the Python does with lit_base + lit_burn*amp. When the burner
    // flares the food flares with it.
    {
      let sum = 0, n = 0;
      for (let i = 0; i < gg.w * gg.h; i++) {
        if (!gg.floor[i]) continue;
        const q = i * 4;
        sum += this.behind.px[q] * 0.299 + this.behind.px[q + 1] * 0.587 + this.behind.px[q + 2] * 0.114;
        n++;
      }
      const mean = n ? Math.max(1e-6, sum / n) : 1;
      for (let i = 0; i < gg.w * gg.h; i++) {
        if (!fm[i]) continue;
        const q = i * 4;
        const v = this.behind.px[q] * 0.299 + this.behind.px[q + 1] * 0.587 + this.behind.px[q + 2] * 0.114;
        const k = Math.max(0.45, Math.min(1.85, v / mean));
        this.scratch.px[q] = Math.min(255, this.scratch.px[q] * k);
        this.scratch.px[q + 1] = Math.min(255, this.scratch.px[q + 1] * k);
        this.scratch.px[q + 2] = Math.min(255, this.scratch.px[q + 2] * k);
      }
    }

    // THE FINISH, LAST, FOOD ONLY. diner.py:3139 runs band(n=7, dither=1.2)
    // then declutter(passes=1) on ids==2 -- the food and never the pan or the
    // range -- because "the pixel-art identity is in the quantisation" and it
    // goes on after everything else (ENGINE.md). finish.js was ported, tested
    // (48 assertions) and imported by nobody; without it the egg was a soft
    // filtered render sitting on a pixel-art stove -- EGG.md measured 143
    // distinct colours over 2,275 pixels, 24 after this. Carbon went on above
    // it: char is a change of material, the finish is a change of drawing.
    // STEAM IS WATER LEAVING, FOR EVERY DISH. The egg had the only plume;
    // sound.js reads the same number (steam.wetness x heat), so what you see
    // rising and what you hear are one reading. The egg keeps its own richer
    // plume (dish.egg.paint); the others vent off their body's top edge.
    // STEAM AND SMOKE ARE THE ENGINE'S NOW -- sim/flame.js, the same fluid as
    // the fire, read by renderer.js after the palette. Nothing is painted here.
    // (Ivy, Aug 28 2026: "Smoke and steam need to be based on particles not
    // lines. make them like the fire you just made.")
    FIN.band(this.scratch, fm, { n: 7, dither: 1.2 });
    FIN.declutter(this.scratch, fm, 1);

    // THE BODY IS THE ENGINE'S NOW. When material() handed the egg to the
    // renderer this frame, its body pixels are already lit in the frame under
    // us; only what the engine does not yet know -- plume, bubbles, smoke --
    // is composited here.
    const body = (this.bodyMask && (!air || dish.ownAir)) ? this.bodyMask : null;   // ownAir: the engine has the body in the air too
    const src = this.scratch;
    for (let y = 0; y < gg.h; y++) {
      const fy = oy + y;
      for (let x = 0; x < gg.w; x++) {
        const i = y * gg.w + x;
        if (!m[i]) continue;
        if (body && body[i]) continue;
        // the near wall stands in front of food that is IN the pan -- and in
        // front of nothing at all once the food has left it
        if (!air && gg.front[i]) continue;
        const fx = ox + x;
        const yy = fy + Math.round(lift);
        if (fx < 0 || fx >= W || yy < 0 || yy >= H) continue;
        const [r, g, b] = getPx(src, x, y);
        setPx(buf, fx, yy, r, g, b, 255);
      }
    }

    // The shell breaking, over the egg it just let out -- AT THE SAME HEIGHT IT
    // WAS HELD. This drew at the pan's centre, which put the actual break dead
    // inside the fingertip that had just tapped to cause it: the one frame the
    // player is looking for is the one their own hand is covering. Sharing
    // HOLD_Y also makes the gesture continuous -- the shell is held there, taps,
    // breaks there, and the contents fall from there into the pan.
    if (this.pan.crack) {
      this.pan.crack.draw(buf, ox + this.cx + this.landOff * p.frx * 0.78,
                      oy + this.cy + p.fry * Station.HOLD_Y, rx * 1.5);
    }
  }
}
