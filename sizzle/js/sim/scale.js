// HOW BIG THINGS REALLY ARE. Ivy: "Nothing is scaled right" ... "scale
// everything accurate to the pan size we use."
//
// Every food in this game was sized as a FRACTION OF THE PAN -- rx * 1.5 for a
// rasher, rx * 0.84 for a sausage -- which means each one was eyeballed on its
// own and none of them were ever in proportion to each other. A sausage two
// times too fat next to an egg two times too wide looks fine in isolation and
// wrong together, and it is the "together" that a plate of food is made of.
//
// So there is one anchor and everything hangs off it.
//
// THE ANCHOR: sketch/in_pan.py:18 measured its own bowl -- "72 px bowl / 25 cm
// skillet" -- and a 25 cm skillet is what a diner line actually uses (10 inch).
// Our burner is r = 28, so the pan is 56 px across:
//
//     56 px / 25 cm = 2.24 px per cm
//
// Derived from the burner at runtime rather than typed, so a bigger range does
// not silently un-scale the food.
export function pxPerCm(panRadiusPx) {
  return (panRadiusPx * 2) / SKILLET_CM;
}

export const SKILLET_CM = 25.0;

// REAL SIZES, IN CENTIMETRES. Sources are the food, not the sprite.
export const CM = {
  // a streaky rasher off a 10-inch belly: long, narrow, and thinner than you
  // think -- most of a pan's rasher is length
  // RESEARCHED, not guessed. USDA's spec for sliced bacon runs 5-8 inches for
  // precooked; commercial raw slices off a belly are "10-1/2 inches long, 2
  // inches wide". That is 26.7 x 5.1 cm -- LONGER THAN A 10-INCH SKILLET IS
  // WIDE, which is true of real pan bacon and is why a rasher lies corner to
  // corner and hangs over. It does not stay that long: Rasher.shrink() already
  // pulls 34% out of its LENGTH as the lean seizes, so a slice laid raw across
  // the whole pan draws itself in as it cooks. My earlier 20 x 3.5 was a guess
  // and was wrong in both directions.
  bacon:      { long: 26.7, wide: 5.1 },
  // a fried egg spreads to about the width of a saucer; the yolk is a third of
  // it. It is NOT the width of the pan, which is what it was being drawn at.
  // A fried egg FILLS a 5-inch pan -- that is the pan sold for exactly one egg
  // -- and two eggs need an 8-inch. So one egg is about 12 cm across, and the
  // white is only slightly longer than it is wide once it has spread.
  egg:        { long: 12.0, wide: 11.0 },
  // a breakfast link, not a banger
  sausage:    { long: 10.0, wide: 2.4 },
  // a diner short-stack pancake, poured from a 4 oz ladle
  pancake:    { long: 14.0, wide: 14.0 },
  // a hash brown cake as served, pressed out on the griddle
  hash:       { long: 12.0, wide: 10.0 },
};

// EVERY DRAW FUNCTION HAS ITS OWN CONVENTION, AND THEY ARE NOT THE SAME.
//
// The first version of this file handed all four the same half-extents and got
// an egg a fifth of its proper size next to a correctly-sized pancake, because
// `rx` means something different in each one. Measured, by drawing each at a
// known argument and reading the pixels back:
//
//     egg      rx=20 ry=12  ->  16 x 12 px    a BOUND; the egg fills ~0.8 of it
//     pancake  rx=20 ry=12  ->  43 x 25 px    ~2.15x rx
//     bacon    L=40  W=8    ->  41 x 9  px    FULL extents, near 1:1
//     tube     L=20  r=5    ->  21 x 11 px    L is full length, r is a RADIUS
//
// So the conversion is per dish and it is calibrated, not guessed. If a
// renderer changes shape, re-measure rather than nudging a number until it
// looks right -- that is how these drifted apart in the first place.
const CAL = {
  egg:     (len, wid) => [len / 0.80, (wid / 0.80) * 0.58],   // rx, ry
  pancake: (len, wid) => [len / 2.15, (wid / 2.15) * 0.58],   // rx, ry
  bacon:   (len, wid) => [len, wid],                          // L, W (full)
  sausage: (len, wid) => [len, wid / 2],                      // L (full), r
  hash:    (len, wid) => [len / 2.15, (wid / 2.15) * 0.58],   // drawn as a pour
};

/** The arguments this dish's own draw call wants, in pixels, for a pan of
 *  radius `panRadiusPx`. Two numbers, meaning whatever that renderer means. */
export function drawArgs(item, panRadiusPx) {
  const c = CM[item];
  if (!c) return [panRadiusPx, panRadiusPx * 0.58];
  const k = pxPerCm(panRadiusPx);
  const f = CAL[item] || ((l, w) => [l / 2, (w / 2) * 0.58]);
  return f(c.long * k, c.wide * k);
}

/** A food's drawn half-length and half-width in PIXELS, for a pan of radius r.
 *  Halves because every draw call in this game takes half-extents. */
export function sizeOf(item, panRadiusPx) {
  const c = CM[item];
  if (!c) return [panRadiusPx, panRadiusPx * 0.58];
  const k = pxPerCm(panRadiusPx);
  return [c.long * k * 0.5, c.wide * k * 0.5 * 0.58];
}
