// THE PASS. Ported from plate.py, whose opening line is the exact complaint:
//
//   "Food was disappearing out of the pans. On a line, nothing vanishes -- it
//    goes onto a plate and the plate goes to the window."
//
// Ivy, on the browser build: "Tapping should bring the plate not disappear."
// She had already solved this once, in Python, and the module had never been
// ported -- so the browser was re-committing a bug the Python had a whole file
// about not committing.
//
// One cook, one pair of hands, so ONE PLATE AT A TIME: it comes in beside
// whichever pan is ready, takes what is in it, and carries it out toward the
// front of the frame.
import { PW, PH, PIX } from './plate_data.js';
import { setPx, getPx } from '../buf.js';

const IN = 0, LOAD = 1, OUT = 2, HOME = 3, SEND = 4, CARRY = 5;
// ...and CARRY (Ivy, same night: "if we drag the plate to the pan we save an
// entire gesture"): the plate is in the hand, stack and all; let go over a pan
// and it loads right there; let go anywhere else and it slides home.
// THE PASS (Ivy, Aug 28 2026): "add a plate station in the middle top where
// food that gets tapped goes and we can do assembly that way. Tapping the plate
// send it out. that way we can rest a steak!" So OUT no longer leaves the
// frame: the plate carries the food UP to its home on the shelf and stays
// there, stacking whatever else gets plated, until the plate itself is tapped
// -- SEND -- and it goes out through the window. Then a fresh plate is home.
// Slower than it wants to be, on purpose. plate.py: "Plating is the moment the
// work becomes a thing somebody eats, and it was going past faster than you
// could see it."
const T = [0.85, 0.62, 1.05, 0, 0.9, 0];
const WELL = 10;   // (19 cm plate)
const SEATS = [[-7, 1], [7, -1], [0, -5], [-4, 4], [5, 4], [0, 0]];   // where the k-th food sits in the well, px   // from the sprite's bottom-edge anchor up to the middle of the well, px
const ease = (p) => p * p * (3 - 2 * p);

export class Plate {
  /** The one state anybody outside needs to name: the plate has the food and
   *  is drawing it, so the pan must not. */
  static LOADING = LOAD;
  static HOME = HOME;
  static SEND = SEND;
  static CARRY = CARRY;
  /** where the plate lives on the shelf, world px: the gap between the register and the jar */
  static home = [84, 41];    // the sprite's anchor is its BOTTOM edge (pan.json oy); the shelf floor is ~y 41. Left of the back burner (Ivy: "it looks in front of the pan under it. Move it left")
  // NO SIZE IS STORED. plate.py holds the frame's H/W because there is one
  // frame and no scrolling; here the world is taller than the view and slides,
  // so `rest` and `origin` are kept in WORLD coordinates and the frame's own
  // size is read off the buffer at draw time. Mixing the two is how a thing
  // ends up pinned to the screen without anybody deciding that it should be.
  constructor() {
    this.state = null; this.t = 0;
    this.target = null;
    this.doneWith = null;   // set for ONE frame, when the pan actually empties
    this.cargo = null;
    this.byPlayer = false;
    this.rest = [0, 0]; this.origin = [0, 0];
    this.held = [];         // what is on the plate at home: [{cargo, item, q, word}]
    this.state = HOME;      // a plate is always waiting on the shelf
  }

  busy() { return this.state !== null && this.state !== HOME; }
  /** the stack sits here, world px */
  at() { return Plate.home; }
  /** hit test on the resting plate, world px */
  /** an idle plate (state null, as the gates leave it) is a plate at home */
  idle() { return this.state === HOME || this.state === null; }
  /** a press lands on the plate: at home, or anywhere on its way home (Ivy:
   *  "Plate needs to be able to pick up second food" -- she was grabbing it
   *  mid-trip). World px. */
  hit(x, y) {
    if (!(this.idle() || this.state === OUT)) return false;
    const [px, py] = this.where(0, 0);
    return Math.abs(x - px) <= 26 && y >= py - 22 && y <= py + 4;
  }
  /** pick it up (from home) and carry it: it follows the finger, world px */
  carry(x, y) {
    if (!this.idle() && this.state !== CARRY && this.state !== OUT) return false;
    if (this.state === OUT && this.cargo) { this.held.push({ cargo: this.cargo, ...(this.tag || {}) }); this.cargo = null; }   // grabbed mid-trip: the food is on it already
    this.state = CARRY; this.pos = [x, y]; this.target = null; return true;
  }
  /** put it down where it is: slides home, empty-handed or not */
  drop() { if (this.state !== CARRY) return; this.rest = this.pos.slice(); this.state = OUT; this.t = 0; this.target = null; this.cargo = null; }

  /** Come and get it. The plate KEEPS what it took, so you can watch the food
   * ride out on it -- otherwise the food just vanishes into a disc. */
  collect(idx, x, y, foodBuf = null, foodMask = null, w = 0, h = 0, byPlayer = false, tag = null) {
    const carried = this.state === CARRY;
    if (this.state !== null && this.state !== HOME && !carried) return false;
    this.tag = tag;
    this.state = carried ? LOAD : IN; this.t = 0;   // carried to the pan by hand: it is already there
    this.target = idx;
    this.byPlayer = !!byPlayer;
    this.rest = [x, y + 9];      // it waits just in front of the pan
    this.origin = [x, y];        // where the food is coming FROM
    this.cargo = null;
    if (foodMask && foodBuf) {
      let x0 = 1e9, y0 = 1e9, x1 = -1, y1 = -1;
      for (let yy = 0; yy < h; yy++) for (let xx = 0; xx < w; xx++) {
        if (!foodMask[yy * w + xx]) continue;
        if (xx < x0) x0 = xx; if (xx > x1) x1 = xx;
        if (yy < y0) y0 = yy; if (yy > y1) y1 = yy;
      }
      if (x1 >= x0) {
        const cw = x1 - x0 + 1, ch = y1 - y0 + 1;
        const px = new Uint8ClampedArray(cw * ch * 4);
        for (let yy = 0; yy < ch; yy++) for (let xx = 0; xx < cw; xx++) {
          if (!foodMask[(y0 + yy) * w + (x0 + xx)]) continue;
          const [r, g, b] = getPx(foodBuf, x0 + xx, y0 + yy);
          const i = (yy * cw + xx) * 4;
          px[i] = r; px[i + 1] = g; px[i + 2] = b; px[i + 3] = 255;
        }
        this.cargo = { w: cw, h: ch, px };
      }
    }
    return true;
  }

  /** Put it back. The plate leaves empty and the food stays in the pan.
   *
   * plate.py records why, in Ivy's words: "a plate took my egg!" -- and it had.
   * A plate dispatched for a pan the player is NOT holding spends most of a
   * second travelling, and in that window she can pick that pair up; finishing
   * the trip would then lift food out of a pan already in her hands, which is
   * the game reaching past the player to undo the one judgement the game is
   * made of.
   *
   * THE PLAYER'S OWN PLATE IS NEVER ABORTED -- "the submission should show the
   * plating". The trip IS the submission. */
  abort() {
    if (this.byPlayer) return false;
    if (this.state === IN || this.state === LOAD) {
      this.state = HOME; this.target = null;
      this.byPlayer = false; this.cargo = null;
      return true;
    }
    return false;
  }

  /** tap the plate: out through the window with everything on it */
  send() {
    if (!this.idle() || !this.held.length) return false;
    this.state = SEND; this.t = 0; return true;
  }
  step(dt) {
    this.doneWith = null; this.sent = null;
    if (this.state === null || this.state === HOME) return;
    this.t += dt;
    if (this.t < T[this.state]) return;
    this.t = 0;
    if (this.state === IN) this.state = LOAD;
    else if (this.state === LOAD) { this.state = OUT; this.doneWith = this.target; }
    else if (this.state === OUT) {           // home, with the food: it joins the stack
      if (this.cargo) this.held.push({ cargo: this.cargo, ...(this.tag || {}) });
      this.cargo = null; this.state = HOME; this.target = null;
    } else if (this.state === SEND) {        // gone through the window; a fresh plate is home
      this.sent = this.held; this.held = []; this.state = HOME;
    }
  }

  /** How far the food has slid out of the pan and onto the plate. */
  foodOffset() {
    if (this.state !== LOAD) return null;
    const e = ease(this.t / T[LOAD]);
    return [Math.round(6 * e), Math.round(9 * e)];
  }

  /** where the plate is right now, WORLD px (the engine draws the dish there) */
  where(W, H) {
    if (this.state === null) this.state = HOME;
    const rx = this.rest[0], ry = this.rest[1];
    const [hx, hy] = Plate.home;
    if (this.state === IN) { const e = ease(this.t / T[IN]); return [hx + (rx - hx) * e, hy + (ry - hy) * e]; }
    if (this.state === LOAD) return [rx, ry];
    if (this.state === OUT) { const e = ease(this.t / T[OUT]); return [rx + (hx - rx) * e, ry + (hy - ry) * e]; }
    if (this.state === HOME) return [hx, hy];
    if (this.state === CARRY) return [this.pos[0], this.pos[1]];
    const e = ease(this.t / T[SEND]); return [hx + (W + 30 - hx) * e, hy - 6 * e];
  }
  /** @param sy the view's scroll, so world coordinates land on screen. */
  draw(buf, sy = 0, sxv = 0) {
    if (this.state === null) this.state = HOME;
    const W = buf.w, H = buf.h;
    const rx = this.rest[0], ry = this.rest[1] - sy;
    const [hx0, hy0] = Plate.home; const hx = hx0, hy = hy0 - sy;
    let x, y;
    if (this.state === IN) {                  // down from the shelf to the pan
      const e = ease(this.t / T[IN]);
      x = hx + (rx - hx) * e; y = hy + (ry - hy) * e;
    } else if (this.state === LOAD) {
      x = rx; y = ry;
    } else if (this.state === OUT) {          // back up to the shelf with the food
      const e = ease(this.t / T[OUT]);
      x = rx + (hx - rx) * e; y = ry + (hy - ry) * e;
    } else if (this.state === HOME) {
      x = hx; y = hy;
    } else if (this.state === CARRY) {
      x = this.pos[0]; y = this.pos[1] - sy;
    } else {                                  // SEND: out through the window, stage right
      const e = ease(this.t / T[SEND]);
      x = hx + (W + 30 - hx) * e; y = hy - 6 * e;
    }
    x -= sxv;                                  // the view's horizontal scroll (stoves side by side)
    // THE DISC IS THE ENGINE'S NOW (a lit sprite from the real model, drawn as
    // an item at where()); only the food on it is painted here, on top.
    // AND WHAT IT IS CARRYING, ON it -- from the moment it takes the food, not
    // just once it is leaving. plate.py had to learn this the hard way: the
    // plate draws after everything else, so while the food was still being
    // drawn by the PAN it slid straight under this disc and was gone, which is
    // the exact failure the file exists to prevent. So the plate owns the food
    // from collect() onward.
    // THE STACK already on it, in the order it was plated, each a step up
    if (this.state !== IN && this.state !== LOAD) {
      // LAID OUT ACROSS THE WELL, not piled on one spot -- the second food
      // JOINS the first and both stay visible (Ivy: "the second food should
      // join the plate not replace it right?")
      this.held.forEach((h, k) => { const [ox, oy] = SEATS[k % SEATS.length]; blitCargo(buf, h.cargo, x + ox, y - WELL + oy); });
    }
    if ((this.state === LOAD || this.state === OUT) && this.cargo) {
      let cxf, cyf;
      if (this.state === LOAD) {
        const q = ease(this.t / T[LOAD]);
        const oy0 = this.origin[1] - sy;
        cxf = (this.origin[0] - sxv) + (x - (this.origin[0] - sxv)) * q;
        cyf = oy0 + (y - WELL - oy0) * q;
      } else { cxf = x; cyf = y - WELL; }
      blitCargo(buf, this.cargo, cxf, cyf);
    }
  }
}

/** the food's snapshot, squashed a little onto the plate, centred at (cx, cy) */
function blitCargo(buf, cargo, cxf, cyf) {
  const { w: cw, h: ch, px } = cargo;
  const sw = Math.max(1, Math.floor(cw * 0.86)), sh = Math.max(1, Math.floor(ch * 0.74));
  const fx = Math.round(cxf - sw / 2), fy = Math.round(cyf - sh / 2 - 1);
  for (let yy = 0; yy < sh; yy++) {
    const sy = Math.min(ch - 1, Math.floor(yy * ch / sh));
    for (let xx = 0; xx < sw; xx++) {
      const sx = Math.min(cw - 1, Math.floor(xx * cw / sw));
      const i = (sy * cw + sx) * 4;
      if (px[i + 3] < 128) continue;
      setPx(buf, fx + xx, fy + yy, px[i], px[i + 1], px[i + 2], 255);
    }
  }
}