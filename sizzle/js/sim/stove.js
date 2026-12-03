// How fast the whole stove cooks, and how that answers your cooking.
//
// Ported from diner.py. The recipes are in real seconds -- an egg is 165 -- and
// nothing in the game runs at real time; `heat` is the multiplier, and it is
// not a difficulty setting. It is the fire, and the fire follows you.
//
// Asymmetric on purpose: a good plate nudges it up, a bad one drops it harder.
// Getting faster should be something you climb toward, and the stove should
// catch you quickly when it has run away -- otherwise a bad run compounds into
// a worse one, which is the punishing-rather-than-teaching shape this game is
// trying to avoid.
export class Stove {
  // HEAT0 puts a first dish at roughly three quarters of a minute of recipe
  // time -- an egg's 165 seconds over 14 is about twelve seconds of play.
  static HEAT0 = 14.0;
  static MIN = 7.0;
  static MAX = 44.0;

  // Named steps on the way up, each announced ONCE, the first time you reach
  // it. Ivy: "Cooking with fire comes across the screen and the flame turns
  // blue then white hot." The flame colour is the continuous reading, always
  // there and always honest; these are the other kind of feedback -- the moment
  // you CROSS, said out loud and then gone. Going up only, because an
  // announcement you can farm is not an announcement.
  static TIERS = [[20.0, 'COOKING WITH FIRE'], [28.0, 'BLUE FLAME'], [36.0, 'WHITE HOT']];
  static BANNER_DUR = 2.1;

  constructor() {
    this.heat = Stove.HEAT0;
    this.seen = new Set();
    this.banner = null;     // [text, age]
  }

  stoke(q, binned = false) {
    if (binned || q < 0.45) this.heat *= 0.84;
    else if (q < 0.72) this.heat *= 0.96;
    else if (q < 0.90) this.heat *= 1.06;
    else this.heat *= 1.13;
    this.heat = Math.max(Stove.MIN, Math.min(Stove.MAX, this.heat));
    this.checkTier();
    return this.heat;
  }

  checkTier() {
    for (const [h, name] of Stove.TIERS)
      if (this.heat >= h && !this.seen.has(name)) {
        this.seen.add(name);
        this.banner = [name, 0.0];
      }
  }

  step(dt) {
    if (this.banner) {
      this.banner[1] += dt;
      if (this.banner[1] >= Stove.BANNER_DUR) this.banner = null;
    }
  }
}
