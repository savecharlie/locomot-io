// WHAT THE EGG SCORED, WHICH IS WHAT IT EARNED. Ivy: "score and price the eggs."
//
// The sim already did both -- quality() grades the plate and till.take() prices
// it -- and neither had ever reached a pixel. Measured before touching
// anything: raw earns $0.00, a well-timed egg $3.99, and a burnt one earns
// nothing AND eats the next egg's stock cost. All of it invisible.
//
// THE WORD AND THE MONEY, TOGETHER. Ivy, having asked twice: "i've asked for
// rating twice now. go read the ratings."
//
// I had ruled the word out on my own reading of the Never list -- "Numbers
// floating off a plate. Star rating. Combo meter." -- and argued the money was
// score enough. That was wrong twice over. diner.py:2078 has had `verdict()`
// all along, and it is not a star rating: a star rating grades the PLAYER on a
// scale, while this names a FAULT in the food and has no scale at all. It is
// the difference between "2 out of 5" and a cook looking at your plate and
// saying "raw".
//
// It also carries information the money cannot. Quality peaks in the MIDDLE, so
// $0.00 is either a dish pulled far too early or one left until it charred, and
// the money gives both the same answer. Measured on the real curve: q=0.35 at
// 80s is RAW! and q=0.42 at 240s is BURNT!. Nearly the same number, opposite
// mistakes, and only the word tells you which one you made.
//
// Pairing them is diner.py's own instruction: "the number that appears over the
// pan is MONEY, next to the word -- which turns the verdict from a grade into a
// consequence without adding a fail state." 
//
// WHY THIS IS NOT A HUD. Law 2 is absolute -- "NOTHING IS DRAWN ON TOP OF THE
// PICTURE" -- and its very next clause is "if something must be communicated,
// the physical object carries it". So this is an object: a readout on the
// range's own face, at a WORLD position under the burner it belongs to, and it
// scrolls with the world. That is the whole difference between a diegetic
// display and an overlay, and it is a property you can measure rather than
// promise -- tools/check.mjs gate 9 scrolls the view and fails if the number
// does not move with it.
//
// It is drawn unlit on purpose. Everything else in the frame is shaded by the
// deferred pass; a register readout is a VACUUM-FLUORESCENT DISPLAY, which is
// self-luminous, so its own emission IS its colour. Being the one thing in the
// picture that does not take the burner's light is correct, not an exception.
import { text, measure, CELL } from './font.js';

const AMBER = [236, 150, 58];    // a VFD's own glow
const REST  = [150, 134, 112];    // the total, sitting quietly on the wall
const FLASH = 1.6;               // seconds the plate's own take stays up

// the register's own numerals: 3 x 5, and a 1-wide point
export const DISPLAY_INK = [255, 241, 196];   // exact; gate 9 finds the money by it
const DIGITS = {
  '0': [0b111, 0b101, 0b101, 0b101, 0b111], '1': [0b010, 0b110, 0b010, 0b010, 0b111],
  '2': [0b111, 0b001, 0b111, 0b100, 0b111], '3': [0b111, 0b001, 0b111, 0b001, 0b111],
  '4': [0b101, 0b101, 0b111, 0b001, 0b001], '5': [0b111, 0b100, 0b111, 0b001, 0b111],
  '6': [0b111, 0b100, 0b111, 0b101, 0b111], '7': [0b111, 0b001, 0b001, 0b010, 0b010],
  '8': [0b111, 0b101, 0b111, 0b101, 0b111], '9': [0b111, 0b101, 0b111, 0b001, 0b111],
  '.': [0b0, 0b0, 0b0, 0b0, 0b1],
  // the jar's word (Ivy: "tip jar needs to say tips"), same 3x5 hand
  'T': [0b111, 0b010, 0b010, 0b010, 0b010], 'I': [0b111, 0b010, 0b010, 0b010, 0b111],
  'P': [0b111, 0b101, 0b111, 0b100, 0b100], 'S': [0b111, 0b100, 0b111, 0b001, 0b111],
};
export const LABEL_INK = [52, 46, 42];   // pen on a paper label

/** a word in the 3x5 hand, centred on rect, in ink -- the jar's label */
export function drawLabel(buf, rect, word, ink = LABEL_INK) {
  const w = word.length * 4 - 1, h = 5;
  const cx = (rect[0] + rect[2]) / 2, rx = (rect[2] - rect[0]) / 2, ry = rx * 0.58;   // the jar's ring, from this camera (the pans' 0.58)
  let x = Math.round(cx - w / 2); const y0 = Math.round((rect[1] + rect[3]) / 2 - h / 2);
  for (const ch of word) {
    const g = DIGITS[ch]; if (!g) continue;
    for (let yy = 0; yy < 5; yy++) for (let xx = 0; xx < 3; xx++) {
      if (!((g[yy] >> (2 - xx)) & 1)) continue;
      // WRAPPED ON THE GLASS (Ivy: "Tips needs to curve the jar"): the label's
      // front arc bows down at the centre, so a column lifts toward the edges
      const u = Math.min(0.95, Math.abs(x + xx + 0.5 - cx) / rx);
      const px = x + xx, py = y0 + yy + Math.round(ry * (Math.sqrt(1 - u * u) - 1));
      if (px < 0 || py < 0 || px >= buf.w || py >= buf.h) continue;
      const k = (py * buf.w + px) * 4;
      buf.px[k] = ink[0]; buf.px[k + 1] = ink[1]; buf.px[k + 2] = ink[2]; buf.px[k + 3] = 255;
    }
    x += 4;
  }
}

export class Readout {
  constructor() { this.seen = null; this.take = 0; this.t = 0; this.word = null; this.n = -1;
                  this.shortT = 0; this.shortC = 0; }

  /** @param cents  the till's running total right now.
   *  @param word   the most recent verdict, or null.
   *  @param served how many plates have gone out -- the EVENT. */
  /** The stock price of a start the till just refused, in cents. Shown instead
   *  of the total, because "you cannot afford this" is a fact about a PRICE. */
  short(cents) { if (cents > 0) { this.shortC = cents; this.shortT = FLASH; } }

  step(dt, cents, word = null, served = 0) {
    if (this.shortT > 0) this.shortT = Math.max(0, this.shortT - dt);
    if (this.seen === null) { this.seen = cents; this.n = served; return; }
    if (served !== this.n) {
      // A PLATE WENT OUT. Driven by the count, not by the money: a RAW! egg
      // earns nothing and costs nothing, so watching `cents` missed the one
      // verdict that carries the most information -- the money cannot tell you
      // whether $0.00 means pulled too early or left until it charred.
      this.take = Math.max(0, cents - this.seen);
      this.word = word;
      this.t = FLASH;
      this.n = served;
    }
    // Stock coming off the till when a new egg goes down is not a result, it is
    // the cost of starting; it moves the running total and lights nothing.
    this.seen = cents;
    if (this.t > 0) this.t = Math.max(0, this.t - dt);
  }

  /** Draw on the range face under (bx, by), both in SCREEN pixels. */
  /** THE TOTAL IS IN THE REGISTER'S WINDOW. Ivy: "the price isn't on the
   *  register that i can see. it's separate ... i can't see the numbers." So
   *  the digits go IN the adder's display (light.json props.register.roles
   *  .display), in a 3x5 numeral face that fits it -- cream numerals on the
   *  dark window, like the machine's own. A refusal shows the price it could
   *  not meet, in red. */
  drawDisplay(buf, rect) {
    // five digits fit the window: cents up to $99.99, whole dollars past it
    // (an adder that ran out of columns shows what it can, not nothing)
    const money = (c) => c >= 10000 ? String(Math.floor(c / 100)) : (c / 100).toFixed(2);
    const short = this.shortT > 0;
    const s = short ? money(this.shortC) : (this.t > 0 ? money(this.take) : money(this.seen ?? 0));
    const w = s.length * 4 - 1 - (s.includes('.') ? 2 : 0), h = 5;
    const x0 = Math.round((rect[0] + rect[2]) / 2 - w / 2), y0 = Math.round((rect[1] + rect[3]) / 2 - h / 2);
    const ink = short ? [255, 96, 70] : DISPLAY_INK;
    // the window is tilted with the machine (yaw 8 deg): the cents sit a pixel
    // higher than the dollars. Ivy: "raise the numbers after the decimal one pixel"
    let x = x0, lift = 0;
    for (const ch of s) {
      const g = DIGITS[ch]; if (!g) continue;
      const gw = ch === '.' ? 1 : 3;
      if (ch === '.') lift = 1;
      for (let yy = 0; yy < 5; yy++) for (let xx = 0; xx < gw; xx++) {
        if (!((g[yy] >> (gw - 1 - xx)) & 1)) continue;
        const px = x + xx, py = y0 + yy - lift;
        if (px < 0 || py < 0 || px >= buf.w || py >= buf.h) continue;
        const k = (py * buf.w + px) * 4;
        buf.px[k] = ink[0]; buf.px[k + 1] = ink[1]; buf.px[k + 2] = ink[2]; buf.px[k + 3] = 255;
      }
      x += gw + 1;
    }
  }

  draw(buf, bx, by, wordOnly = false) {
    const money = (c) => '$' + (c / 100).toFixed(2);
    const short = this.shortT > 0;
    const lit = short || this.t > 0;
    const s = short ? money(this.shortC) : (this.t > 0 ? money(this.take) : money(this.seen ?? 0));
    const [r, g, b] = lit ? AMBER : REST;
    // a refusal holds full brightness for its whole flash -- it is not a result
    // settling, it is the register standing on the price.
    // the last third of the flash fades back down, so it settles rather than
    // switching off
    const k = short ? 1 : (lit ? Math.min(1, this.t / (FLASH * 0.34)) : 1);
    const cr = Math.round(r * k + REST[0] * (1 - k));
    const cg = Math.round(g * k + REST[1] * (1 - k));
    const cb = Math.round(b * k + REST[2] * (1 - k));
    const y0 = Math.round(by - CELL / 2);
    if (!wordOnly) text(buf, s, Math.round(bx - measure(s) / 2), y0, cr, cg, cb);
    // THE WORD SITS ABOVE THE MONEY. Two lines rather than one: BROKE THE YOLK
    // beside a price is 103px of a 192px frame and runs off both sides of the
    // pan it belongs to.
    if (lit && !short && this.word)
      text(buf, this.word, Math.round(bx - measure(this.word) / 2),
           y0 - CELL - 2, cr, cg, cb);
  }
}
