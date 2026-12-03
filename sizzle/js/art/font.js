// OUR BUNNY EARS FONT. Ivy: "use our bunny ears font."
//
// Silkscreen -- the face named in bunnyears-logo.html:117 and set on the Bunny
// Ears promo art. Baked to column bitmasks by tools/bake_font.py rather than
// loaded as a webfont: at its design size it renders to exactly two levels, so
// it IS a bitmap, and a bitmap in the source has no asset to ship, no CORS
// surface, no load race before the first frame, and no silent fallback to
// something that is not the font.
import { FONT } from './font_data.js';
import { setPx } from '../buf.js';

export const CELL = FONT.h;

/** Width in pixels of `s` as it would be drawn. */
export function measure(s, tracking = 1) {
  let w = 0;
  for (const ch of s) {
    const g = FONT.g[ch];
    if (g) w += g.a + tracking;
  }
  return Math.max(0, w - tracking);
}

/**
 * Draw `s` into a pixel buffer at (x, y), y being the TOP of the cell.
 *
 * Nothing is scaled and nothing is smoothed -- a pixel of the font is a pixel
 * of the frame, which is the only way it sits in the same world as the rest of
 * the picture instead of floating above it as an overlay.
 */
export function text(buf, s, x, y, r, g, b, tracking = 1) {
  let px = Math.round(x);
  const py = Math.round(y);
  for (const ch of s) {
    const gl = FONT.g[ch];
    if (!gl) continue;
    for (let cx = 0; cx < gl.c.length; cx++) {
      const m = gl.c[cx];
      if (!m) continue;
      for (let cy = 0; cy < FONT.h; cy++) {
        if (m & (1 << cy)) setPx(buf, px + cx, py + cy, r, g, b, 255);
      }
    }
    px += gl.a + tracking;
  }
  return px - tracking;
}
