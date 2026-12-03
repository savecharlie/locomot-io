// A PAN TOSS IS A WRIST ROTATION, NOT A LIFT.
//
// Ivy: "rn i have to lift the phone up suddenly. that's unnatural think about a
// phone in an a hand being flipped like a frying pan. Read about flipping
// motion with real pans so you know what to listen for."
//
// So I did. Georgia Tech filmed professional fried-rice cooks and fitted the
// wok's motion (PMC7061713). The toss is TWO coupled harmonic motions, not one:
//
//   translation   the wok slides forward and back over the stove rim
//   rotation      it see-saws about that rim at the same time
//
//   frequency     3.0 Hz          -- a period of 0.33s
//   amplitude     0.2 rad each    -- both components
//   phase         1.0 rad apart   -- about 57 degrees, and this is what makes
//                                    one lip travel in a circle: the "ski jump"
//   launch        the wok DECELERATES at about 1.5 g at the reversal, and that
//                 deceleration is what detaches the food
//   airtime       0.23s, synchronised to the pan's own period
//
// Two things follow for what to listen to. First, the signature is ROTATION --
// a lift is pure translation and a toss is not, which is exactly why the only
// gesture that worked was an unnatural sudden lift: translation was all I was
// listening to. Second, the moment food leaves is a REVERSAL, not a peak, so
// the event to fire on is the wrist snapping back.
//
// 0.2 rad at 3.0 Hz gives a peak angular velocity of 0.2 * 2*pi*3 = 3.77 rad/s,
// which is 216 deg/s. That is a professional at full tilt; the threshold below
// sits well under it, because Ivy's own law is that anything like a flip should
// be a flip. Setting a phone down or turning to look at it runs at 30-60 deg/s,
// so there is real room between the two.

// WHAT SEPARATES A TOSS FROM A TURN IS THE SNAP BACK, NOT THE SPEED.
//
// The first version fired on magnitude alone and had to sit at 90 deg/s to keep
// "turning the phone to look at it" (~60) out -- which threw away the gentle
// wrist flip at 65 that Ivy's own law says must count: anything like a flip
// should be a flip. Magnitude cannot separate those two; they overlap.
//
// The REVERSAL can. The study's launch is a deceleration through zero at 1.5g,
// and every real toss has one because the wrist snaps back to catch. Turning a
// phone to look at it rotates one way and stops. So the test is a sign change
// within a fifth of a second, and once that is required the threshold can come
// down to where a lazy flip lives.
export const PEAK_MIN = 55.0;    // deg/s -- a gentle wrist, well under the 216
                                 //    a professional reaches
export const BACK_MIN = 0.30;    // ...and the reversal must reach this much of
                                 //    it, so a wobble at the end of a turn is
                                 //    not a throw
export const WINDOW = 0.22;      // seconds the reversal must arrive within. A
                                 //    3 Hz toss reverses every 0.17s; a hand
                                 //    turning a phone over takes seconds.
export const REFRACTORY = 0.40;  // one gesture, one throw

/** Watches the gyroscope for the shape of a pan toss.
 *
 * Fed the raw rotationRate each devicemotion event; reports ONCE per toss, at
 * the reversal, which is where the real pan lets go of the food. */
export class Toss {
  constructor() { this.peak = 0; this.sign = 0; this.age = 0; this.cool = 0; }

  /**
   * @param rate deg/s about the axis the wrist turns -- see pick() below
   * @param dt   seconds since the last sample
   * @returns    strength 0..1 if this sample completed a toss, else 0
   */
  feed(rate, dt) {
    if (this.cool > 0) { this.cool = Math.max(0, this.cool - dt); }
    if (this.peak > 0) {
      this.age += dt;
      if (this.age > WINDOW) { this.peak = 0; this.sign = 0; }
    }
    const mag = Math.abs(rate);
    const sgn = rate >= 0 ? 1 : -1;

    // climbing, one way: remember how hard this wrist went
    if (mag >= PEAK_MIN && (this.peak === 0 || sgn === this.sign)) {
      if (mag > this.peak) { this.peak = mag; this.sign = sgn; this.age = 0; }
      return 0;
    }
    if (this.peak === 0) return 0;

    // THE SNAP BACK IS THE THROW -- a genuine sign change, hard enough and soon
    // enough to be the deceleration the study measures rather than a hand
    // coming to rest.
    if (sgn === this.sign || mag < this.peak * BACK_MIN) return 0;
    const strength = Math.min(1, (this.peak - PEAK_MIN) / (216 - PEAK_MIN));
    this.peak = 0; this.sign = 0; this.age = 0;
    if (this.cool > 0) return 0;      // one gesture, one throw
    this.cool = REFRACTORY;
    return Math.max(0.05, strength);
  }
}

/** Which axis the wrist actually turned about.
 *
 * A hand flipping a pan rotates about the axis running left-to-right across the
 * pan -- beta on a phone held upright. But a phone is not a pan and nobody holds
 * it in a fixed way, so this takes whichever of the two in-plane axes is
 * turning hardest rather than insisting on one. alpha (yaw, flat spin) is left
 * out on purpose: spinning a phone like a plate is not a toss and should not
 * throw an egg. */
export function pick(rr) {
  if (!rr) return 0;
  const b = rr.beta || 0, g = rr.gamma || 0;
  return Math.abs(b) >= Math.abs(g) ? b : g;
}
