// The one pixel-buffer representation, so eight ports do not invent eight.
// RGBA, row-major, Uint8ClampedArray of width * height * 4. Clamped because
// every renderer in the Python ends in np.clip and this gets it for free.

export function makeBuf(w, h) {
  return { w, h, px: new Uint8ClampedArray(w * h * 4) };
}

export function idx(b, x, y) { return (y * b.w + x) * 4; }

export function setPx(b, x, y, r, g, bl, a = 255) {
  if (x < 0 || y < 0 || x >= b.w || y >= b.h) return;
  const i = (y * b.w + x) * 4;
  b.px[i] = r; b.px[i + 1] = g; b.px[i + 2] = bl; b.px[i + 3] = a;
}

export function getPx(b, x, y) {
  if (x < 0 || y < 0 || x >= b.w || y >= b.h) return [0, 0, 0, 0];
  const i = (y * b.w + x) * 4;
  return [b.px[i], b.px[i + 1], b.px[i + 2], b.px[i + 3]];
}

// blend src over dst at alpha a (0..1) -- the operation almost every renderer
// in the Python spells out by hand as `dst * (1 - a) + src * a`
export function blendPx(b, x, y, r, g, bl, a) {
  if (a <= 0 || x < 0 || y < 0 || x >= b.w || y >= b.h) return;
  const i = (y * b.w + x) * 4, k = 1 - a;
  b.px[i] = b.px[i] * k + r * a;
  b.px[i + 1] = b.px[i + 1] * k + g * a;
  b.px[i + 2] = b.px[i + 2] * k + bl * a;
  b.px[i + 3] = 255;
}

// A SEEDED generator, because "random" in a port must be reproducible or the
// test cannot compare anything. mulberry32 -- small, fast, good enough.
export function rng(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export const clamp = (v, lo, hi) => v < lo ? lo : v > hi ? hi : v;
export const lerp = (a, b, t) => a + (b - a) * t;
