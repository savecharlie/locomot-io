// Every pancake is different, because poured batter never lands the same
// twice. It arrives as a thin line of batter falling from the ladle, hits the
// pan, and spreads into an uneven puddle -- and where that puddle ends up is
// the shape of that particular pancake, forever. So the shape is generated
// per pour from a seed, not baked once into a sprite.
//
// This is a RENDERING module: it takes a pixel buffer (see buf.js) and draws
// into it directly. There is no PIL/numpy here, so the polygon/ellipse/arc
// fills that the Python got from ImageDraw are small rasterizers below --
// same shapes, same masks, just hand-rolled for a Uint8ClampedArray instead
// of a PIL Image. The comparison in port/tests/pancake.test.mjs is against
// SHAPE (mask area, bbox, brightness ordering), never against exact pixels --
// this uses buf.js's seeded `rng`, not numpy's bit generator, so it will
// never match numpy draw-for-draw and isn't trying to.

import { rng, clamp } from '../buf.js';

export const BATTER    = [238.0, 226.0, 194.0]; // raw, wet, pale
export const BATTER_HI = [255.0, 248.0, 226.0];
export const COOKED    = [228.0, 190.0, 132.0];
export const TOAST     = [168.0, 118.0,  62.0];
export const DEEP      = [120.0,  76.0,  36.0];

// Blueberries. Ivy: "i realized we can add blueberries to some pancakes for
// free" -- a berry is just three more numbers on the same seed and it
// inherits the spread and the flip without being told about either.
// SOME pancakes: a berry in every one is a recipe, a berry in two of five is
// a kitchen.
export const BERRY    = [ 56.0,  46.0,  96.0]; // deep blue-purple
export const BERRY_D  = [ 30.0,  23.0,  56.0]; // its own shadow, underneath
export const BERRY_HI = [124.0, 112.0, 174.0]; // the waxy bloom on the skin
export const BERRY_CK = [ 34.0,  22.0,  44.0]; // cooked, nearly black
export const STAIN    = [152.0, 116.0, 146.0]; // juice bleeding into the batter
export const STAIN_D  = [104.0,  74.0, 106.0];

// Chocolate chips. Ivy: "a chocolate chip pancake that gets a whipped cream
// face at the end!" They behave nothing like blueberries and that is the
// point of having both: a berry is a wet sphere that bursts and BLEEDS into
// the batter; a chip is a faceted solid that sits proud, softens from the
// bottom up, and goes glossy without ever losing its edges -- chocolate
// slumps, it does not run. A chip leaves a small dark smear directly under
// itself and nothing more, where a berry stains a wide purple halo.
export const CHIP       = [ 62.0,  40.0,  33.0]; // dark, and not black
export const CHIP_D     = [ 38.0,  24.0,  21.0];
export const CHIP_HI    = [108.0,  74.0,  56.0]; // a facet catching the light
export const CHIP_MELT  = [ 84.0,  52.0,  40.0]; // gone glossy at the edges
export const CHIP_SMEAR = [132.0,  92.0,  64.0]; // what it leaves in the batter

// The top side. Two things happen while the first side cooks:
//   BUBBLES -- CO2 breaks the surface and leaves a small crater. Craters do
//   not heal; a cooked pancake is pitted with them.
//   THE EDGE SETS -- a matte, slightly darker ring creeps inward as the
//   batter there dries and crusts.
// The flip cue is the EDGE, not the bubbles: bubbles only say the leavening
// is working, and flipping on bubbles alone flips too early (raw batter
// squirts out, thin dense pancake). Flip once, on the edge, ever -- every
// extra flip compresses it.
export const BUBBLE_D = [171.0, 133.0,  84.0]; // the pit itself, in shadow
export const BUBBLE_R = [248.0, 233.0, 198.0]; // its wet rim, while open
export const MATTE    = [214.0, 181.0, 128.0]; // the set, dried edge

function mixColor(a, b, t) {
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
}

// -------------------------------------------------------------- mix-ins ----

// Where this pancake's chocolate chips are, if it is that kind. Chips get
// STIRRED IN rather than dropped on, so they sit at every depth -- some
// proud on the surface, some half-buried, some barely showing. That variation
// is most of what makes a scatter read as mixed through a batter instead of
// sprinkled on top of it.
export function chips(seed) {
  const r = rng(seed + 913);
  if (r() < 0.62) return [];
  const out = [];
  const want = 7 + Math.floor(r() * 7); // integers(7,14): 7..13
  let tries = 0;
  while (out.length < want && tries < want * 30) {
    tries++;
    const th = r() * 2 * Math.PI;
    const q = Math.sqrt(r()) * 0.74;
    const x = Math.cos(th) * q, y = Math.sin(th) * q;
    if (out.some((c) => (x - c.x) ** 2 + (y - c.y) ** 2 < 0.030)) continue;
    out.push({
      x, y,
      r: 0.075 + r() * (0.115 - 0.075),
      sunk: r() * 0.75,        // how far down in the batter it settled
      turn: r() * 6.28,
    });
  }
  return out;
}

// Where this particular pancake's berries are, if it has any. Positions go
// as sqrt(random), which spreads them evenly over the AREA instead of
// bunching at the middle -- uniform radius crowds the centre, and a pancake
// with all its fruit in a huddle looks arranged rather than stirred in.
// Dart-throwing with a minimum separation: pure random placement kept
// producing berries in a neat diagonal chain (small samples clump), so give
// up after enough tries rather than looping forever on a pancake with no
// room left.
export function berries(seed) {
  const r = rng(seed + 77);
  if (r() < 0.55) return [];
  const out = [];
  const want = 4 + Math.floor(r() * 6); // integers(4,10): 4..9
  let tries = 0;
  while (out.length < want && tries < want * 30) {
    tries++;
    const th = r() * 2 * Math.PI;
    const q = Math.sqrt(r()) * 0.70;
    const x = Math.cos(th) * q, y = Math.sin(th) * q;
    if (out.some((b) => (x - b.x) ** 2 + (y - b.y) ** 2 < 0.070)) continue;
    out.push({
      x, y,
      // sized for the scale it is actually SEEN at: a pancake is about 30px
      // across in the pan, and the first numbers put berries at barely a
      // pixel of radius
      r: 0.115 + r() * (0.175 - 0.115),
      sink: 0.15 + r() * (0.55 - 0.15), // how deep it sank before batter set
      burst: r(),
    });
  }
  return out;
}

// Where this pancake's bubbles come up, and when. Spread over the first
// side's cooking, not all at once: the leavening works steadily and the
// surface sets gradually, so they arrive throughout and stop once the top is
// no longer liquid enough to let one through.
export function bubbles(seed, n = 26) {
  const r = rng(seed + 401);
  const out = [];
  for (let i = 0; i < n; i++) {
    const th = r() * 2 * Math.PI;
    const q = Math.sqrt(r()) * 0.86;
    out.push({
      x: Math.cos(th) * q, y: Math.sin(th) * q,
      born: 0.10 + r() * (0.72 - 0.10),
      r: 0.048 + r() * (0.090 - 0.048),
    });
  }
  return out;
}

// One pancake's own edge. Low harmonics, so it is a round thing that went
// slightly wrong rather than a star.
export function outline(seed, n = 140) {
  const r = rng(seed);
  const ph0 = r() * 6.28, ph1 = r() * 6.28, ph2 = r() * 6.28;
  const a2 = 0.05 + r() * (0.13 - 0.05);
  const a3 = 0.03 + r() * (0.09 - 0.03);
  const a5 = 0.01 + r() * (0.05 - 0.01);
  const lean = r() * 6.28;
  const pull = 0.04 + r() * (0.12 - 0.04); // batter runs slightly downhill
  const pts = [];
  for (let i = 0; i < n; i++) {
    const t = (i / n) * 2 * Math.PI;
    let rad = 1.0 + a2 * Math.sin(2 * t + ph0) + a3 * Math.sin(3 * t + ph1) + a5 * Math.sin(5 * t + ph2);
    rad *= 1.0 + pull * Math.max(0.0, Math.cos(t - lean));
    pts.push([Math.cos(t) * rad, Math.sin(t) * rad]);
  }
  return pts;
}

// ---------------------------------------------------------- rasterizers ----
// Small stand-ins for PIL's ImageDraw, sized to exactly what this file needs:
// even-odd polygon fill, ellipse-inside test, and an arc as sampled points
// (PIL strokes it 1px wide; we drop a dot per sampled position, which reads
// the same at game resolution). All masks are Uint8Array(w*h), one byte per
// pixel, row-major -- boolean via 0/1 so they can be ANDed/ORed by hand.

function polygonMask(w, h, pts) {
  const mask = new Uint8Array(w * h);
  let minY = Infinity, maxY = -Infinity;
  for (const [, y] of pts) { if (y < minY) minY = y; if (y > maxY) maxY = y; }
  const y0 = Math.max(0, Math.floor(minY));
  const y1 = Math.min(h - 1, Math.ceil(maxY));
  const n = pts.length;
  for (let y = y0; y <= y1; y++) {
    const yc = y + 0.5;
    const xs = [];
    for (let i = 0; i < n; i++) {
      const [x1p, y1p] = pts[i];
      const [x2p, y2p] = pts[(i + 1) % n];
      if ((y1p <= yc && y2p > yc) || (y2p <= yc && y1p > yc)) {
        xs.push(x1p + ((yc - y1p) / (y2p - y1p)) * (x2p - x1p));
      }
    }
    xs.sort((a, b) => a - b);
    const rowBase = y * w;
    for (let k = 0; k + 1 < xs.length; k += 2) {
      const xa = Math.max(0, Math.round(xs[k]));
      const xb = Math.min(w - 1, Math.round(xs[k + 1]) - 1);
      for (let x = xa; x <= xb; x++) mask[rowBase + x] = 1;
    }
  }
  return mask;
}

function orEllipseInto(mask, w, h, x0, y0, x1, y1) {
  const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
  const rx = (x1 - x0) / 2, ry = (y1 - y0) / 2;
  if (rx <= 0 || ry <= 0) return;
  const xa = Math.max(0, Math.floor(x0)), xb = Math.min(w - 1, Math.ceil(x1));
  const ya = Math.max(0, Math.floor(y0)), yb = Math.min(h - 1, Math.ceil(y1));
  for (let y = ya; y <= yb; y++) {
    const dy = (y + 0.5 - cy) / ry;
    if (Math.abs(dy) > 1) continue;
    const rowBase = y * w;
    for (let x = xa; x <= xb; x++) {
      const dx = (x + 0.5 - cx) / rx;
      if (dx * dx + dy * dy <= 1) mask[rowBase + x] = 1;
    }
  }
}

function ellipseMask(w, h, x0, y0, x1, y1) {
  const m = new Uint8Array(w * h);
  orEllipseInto(m, w, h, x0, y0, x1, y1);
  return m;
}

function arcMask(w, h, x0, y0, x1, y1, startDeg, endDeg) {
  const m = new Uint8Array(w * h);
  const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
  const rx = (x1 - x0) / 2, ry = (y1 - y0) / 2;
  if (rx <= 0 || ry <= 0) return m;
  const span = endDeg - startDeg;
  const steps = Math.max(16, Math.ceil((span * Math.max(rx, ry)) / 8));
  for (let i = 0; i <= steps; i++) {
    const rad = ((startDeg + (span * i) / steps) * Math.PI) / 180;
    const x = Math.round(cx + rx * Math.cos(rad));
    const y = Math.round(cy + ry * Math.sin(rad));
    if (x >= 0 && x < w && y >= 0 && y < h) m[y * w + x] = 1;
  }
  return m;
}

function andMasks(a, b) {
  const out = new Uint8Array(a.length);
  for (let i = 0; i < a.length; i++) out[i] = a[i] && b[i] ? 1 : 0;
  return out;
}

function anyMask(m) {
  for (let i = 0; i < m.length; i++) if (m[i]) return true;
  return false;
}

// A pixel survives only if every 4-neighbour (with wraparound, matching
// np.roll) is also set -- the boundary of a mask, used to find a chip's far
// (shadowed) edge.
function erode1(mask, w, h) {
  const out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    const yu = (y + 1) % h, yd = (y - 1 + h) % h;
    const row = y * w, rowU = yu * w, rowD = yd * w;
    for (let x = 0; x < w; x++) {
      const xr = (x + 1) % w, xl = (x - 1 + w) % w;
      out[row + x] = mask[row + x] && mask[rowU + x] && mask[rowD + x] && mask[row + xr] && mask[row + xl] ? 1 : 0;
    }
  }
  return out;
}

function blendInto(out, m, color, k) {
  const ik = 1 - k;
  for (let i = 0; i < m.length; i++) {
    if (!m[i]) continue;
    const o = i * 3;
    out[o] = out[o] * ik + color[0] * k;
    out[o + 1] = out[o + 1] * ik + color[1] * k;
    out[o + 2] = out[o + 2] * ik + color[2] * k;
  }
}

function setInto(out, m, color) {
  for (let i = 0; i < m.length; i++) {
    if (!m[i]) continue;
    const o = i * 3;
    out[o] = color[0]; out[o + 1] = color[1]; out[o + 2] = color[2];
  }
}

// -------------------------------------------------------------- drawing ----

// spread 0..1 while the batter is still finding its edges.
// pour = 0..1 draws the falling line of batter above the pan.
export function draw(img, cx, cy, rx, ry, seed, setness, brownness, spread = 1.0, pour = null, turned = false, thick = 1.0, container = null) {
  const W = img.w, H = img.h;
  if (pour !== null && pour !== undefined) pourStream(img, cx, cy, ry, pour, seed);
  if (spread <= 0.02) return;
  const s = Math.max(0.05, spread);

  const ptsUnit = outline(seed);
  // THE WALL. A pancake has a side, and the side is its thickness: the top face
  // sits `wall` px above where the batter meets the pan, and the band between
  // is the cake's edge, darker, catching less of the light. Thin pours have
  // almost none; a mound shows two or three pixels of it.
  const wall = Math.max(0, Math.round((thick - 1.0) * 3.0));
  const pts = ptsUnit.map(([x, y]) => [cx + x * rx * s, cy + y * ry * s - wall]);
  // BATTER STAYS IN THE PAN. Ivy: "overfilling the pancakes leads to batter
  // clipping thru the pan" -- the jittered outline and the wall ran past the
  // rim at full spread. The floor mask is the container; nothing paints outside it.
  const clip = (m) => { if (container) for (let i = 0; i < m.length; i++) if (!container[i]) m[i] = 0; return m; };
  const mask = clip(polygonMask(W, H, pts));
  if (!anyMask(mask)) return;
  if (wall > 0) {
    const base = clip(polygonMask(W, H, ptsUnit.map(([x, y]) => [cx + x * rx * s, cy + y * ry * s])));
    const side = new Uint8Array(W * H);
    for (let i = 0; i < side.length; i++) side[i] = base[i] && !mask[i] ? 1 : 0;
    const wallCol = mixColor(mixColor(BATTER, COOKED, clamp(setness, 0, 1)), DEEP, 0.38);
    for (let i = 0; i < side.length; i++) if (side[i]) { const o = i * 4; img.px[o] = wallCol[0]; img.px[o + 1] = wallCol[1]; img.px[o + 2] = wallCol[2]; img.px[o + 3] = 255; }
  }

  const cook = clamp(setness, 0, 1);
  const base = mixColor(BATTER, COOKED, cook);
  const out = new Float64Array(W * H * 3);
  setInto(out, mask, base);

  const rngB = rng(seed + 17);
  const brn = clamp(brownness, 0, 1);
  if (brn > 0.02) {
    // blotches, this pancake's own, in its own places
    const blot = new Uint8Array(W * H);
    const nBlot = Math.floor(10 + 46 * brn);
    for (let i = 0; i < nBlot; i++) {
      const th = rngB() * 2 * Math.PI;
      const q = Math.sqrt(rngB()) * 0.82;
      const px = cx + Math.cos(th) * rx * s * q;
      const py = cy + Math.sin(th) * ry * s * q;
      const rad = 1.0 + rngB() * 2.2;
      orEllipseInto(blot, W, H, px - rad, py - rad * 0.7, px + rad, py + rad * 0.7);
    }
    const b = andMasks(blot, mask);
    const col = mixColor(TOAST, DEEP, brn * 0.45);
    blendInto(out, b, col, 0.62 * brn);
  }

  // --- chocolate chips ------------------------------------------------
  // Drawn before the berries so a pancake that somehow had both would still
  // look sane, though it never does -- see the exclusivity below.
  const ch = chips(seed);
  if (ch.length && rx * s > 3.0) {
    const soft = clamp(Math.max(cook * 1.3, brn * 1.5), 0, 1);
    for (const c of ch) {
      const cx_ = cx + c.x * rx * s;
      const cy_ = cy + c.y * ry * s;
      const cr = Math.max(1.0, c.r * rx * s);
      // the smear: small, directly under it, and it never spreads far.
      // Chocolate slumps; it does not run the way berry juice does.
      if (soft > 0.25) {
        const sm = ellipseMask(W, H, cx_ - cr * 1.5, cy_ - cr * 0.95, cx_ + cr * 1.5, cy_ + cr * 1.25);
        const smm = andMasks(sm, mask);
        const k = (0.34 * (soft - 0.25)) / 0.75;
        blendInto(out, smm, CHIP_SMEAR, k);
      }
      // a chip sits PROUD by however much it did not sink
      const vis = 0.42 + 0.58 * (1.0 - c.sunk);
      // faceted, not round -- a chip is a squat cone with flat sides
      const hexPts = [];
      for (let k2 = 0; k2 < 6; k2++) {
        const a2 = c.turn + (k2 * Math.PI) / 3.0;
        const rr = cr * (0.78 + 0.30 * (k2 % 2 === 0 ? 1 : 0));
        hexPts.push([cx_ + Math.cos(a2) * rr, cy_ + Math.sin(a2) * rr * 0.72 * vis]);
      }
      const cmask = andMasks(polygonMask(W, H, hexPts), mask);
      if (!anyMask(cmask)) continue;
      setInto(out, cmask, mixColor(CHIP, CHIP_MELT, soft * 0.5));
      // the far side goes into shadow, the near-top facet catches light
      const eroded = erode1(cmask, W, H);
      const low = new Uint8Array(W * H);
      for (let y = 0; y < H; y++) {
        if (!(y > cy_)) continue;
        const rowBase = y * W;
        for (let x = 0; x < W; x++) {
          const i = rowBase + x;
          low[i] = cmask[i] && !eroded[i] ? 1 : 0;
        }
      }
      setInto(out, low, CHIP_D);
      if (cr > 1.4) {
        const hl = ellipseMask(W, H, cx_ - cr * 0.42, cy_ - cr * 0.62 * vis, cx_ + cr * 0.10, cy_ - cr * 0.14 * vis);
        setInto(out, andMasks(hl, cmask), mixColor(CHIP_HI, CHIP_MELT, soft * 0.4));
      }
    }
  }

  // --- blueberries ---------------------------------------------------
  // The STAIN goes down before the fruit does, because it is in the batter
  // and the berry is sitting in it. It grows with cooking: a cold berry in
  // raw batter has not bled yet; one that has been over heat has burst.
  const bl = ch.length ? [] : berries(seed);
  if (bl.length && rx * s > 3.0) {
    const bleed = clamp(Math.max(cook * 1.15, brn * 1.4), 0, 1);
    for (const b of bl) {
      const bx = cx + b.x * rx * s, by = cy + b.y * ry * s;
      const br_ = Math.max(1.0, b.r * rx * s);
      if (bleed > 0.05) {
        // ragged, not a ring -- juice runs, it does not diffuse evenly
        const st = new Uint8Array(W * H);
        for (let j = 0; j < 5; j++) {
          const a_ = (j / 5) * 2 * Math.PI + b.burst * 6.28;
          const q_ = br_ * (1.3 + 1.5 * bleed) * (0.6 + 0.5 * Math.sin(a_ * 2 + b.burst * 9));
          orEllipseInto(
            st, W, H,
            bx + Math.cos(a_) * br_ * 0.5 - q_, by + Math.sin(a_) * br_ * 0.4 - q_ * 0.72,
            bx + Math.cos(a_) * br_ * 0.5 + q_, by + Math.sin(a_) * br_ * 0.4 + q_ * 0.72,
          );
        }
        const sm_ = andMasks(st, mask);
        const k = 0.30 * bleed * (0.5 + 0.5 * b.burst);
        blendInto(out, sm_, STAIN, k);
        // the ring closest to the fruit takes the most juice
        const near = ellipseMask(W, H, bx - br_ * 1.9, by - br_ * 1.4, bx + br_ * 1.9, by + br_ * 1.4);
        blendInto(out, andMasks(near, sm_), STAIN_D, 0.34 * bleed);
      }
    }
    for (const b of bl) {
      const bx = cx + b.x * rx * s, by = cy + b.y * ry * s;
      const br_ = Math.max(1.0, b.r * rx * s);
      const bry = br_ * 0.80;
      // it SANK, so the batter closed over its lower edge -- the visible
      // part is a cap, not a whole sphere, or it reads as a bead on top.
      const vis = 1.0 - 0.45 * b.sink;
      const bmask = andMasks(ellipseMask(W, H, bx - br_, by - bry * vis, bx + br_, by + bry * vis), mask);
      if (!anyMask(bmask)) continue;
      const cookedB = clamp(Math.max(cook * 0.8, brn * 1.2), 0, 1);
      setInto(out, bmask, mixColor(BERRY, BERRY_CK, cookedB));
      // the near-bottom edge is where it goes down into the batter
      const lip = ellipseMask(W, H, bx - br_, by - bry * vis + Math.max(1.0, br_ * 0.5), bx + br_, by + bry * vis);
      setInto(out, andMasks(lip, bmask), BERRY_D);
      // the waxy bloom catches light on the shoulder and burns off as it
      // cooks -- a cooked berry is matte and wrinkled, not shiny
      if (br_ > 1.6 && cookedB < 0.75) {
        const hl = ellipseMask(
          W, H,
          bx - br_ * 0.42 - br_ * 0.22, by - bry * vis * 0.55 - bry * 0.20,
          bx + br_ * 0.42 - br_ * 0.22, by + bry * vis * 0.20 - bry * 0.20,
        );
        blendInto(out, andMasks(hl, bmask), BERRY_HI, 1 - cookedB);
      }
    }
  }

  // --- the edge sets, and that is the real flip cue -------------------
  if (cook > 0.06 && rx * s > 3.0) {
    const band = Math.pow(clamp((cook - 0.06) / 0.55, 0, 1), 0.7); // creeps inward
    const innerK = 1.0 - 0.42 * band;
    const innerPts = ptsUnit.map(([x, y]) => [cx + x * rx * s * innerK, cy + y * ry * s * innerK]);
    const em = polygonMask(W, H, innerPts);
    const ring = new Uint8Array(W * H);
    for (let i = 0; i < ring.length; i++) ring[i] = mask[i] && !em[i] ? 1 : 0;
    blendInto(out, ring, MATTE, 0.55 * band);
  }

  // --- bubbles rise, break, and leave craters that do not heal ---------
  // ...and TURNING IT LOSES THEM. Ivy: "Shouldnt see bubble if i turned over
  // a pancake prematurely. should lose that." They come up through the RAW
  // top surface as the leavening works; the moment that surface goes face
  // down on the iron they are cooked flat and gone. Turning early costs the
  // only instrument for reading the batter, not just the browning.
  if (rx * s > 3.0 && !turned) {
    for (const b_ of bubbles(seed)) {
      if (cook < b_.born) continue;
      const age = (cook - b_.born) / 0.10; // open, then popped
      const bx_ = cx + b_.x * rx * s, by_ = cy + b_.y * ry * s;
      const br_ = Math.max(0.8, b_.r * rx * s);
      const bb = andMasks(ellipseMask(W, H, bx_ - br_, by_ - br_ * 0.72, bx_ + br_, by_ + br_ * 0.72), mask);
      if (!anyMask(bb)) continue;
      if (age < 1.0) blendInto(out, bb, BUBBLE_R, 0.65); // still a wet dome, rim catching light
      else blendInto(out, bb, BUBBLE_D, 0.72); // popped -- a crater, and it stays for good
    }
  }

  // A just-poured puddle is under a pixel across; only draw highlights once
  // there is something big enough to catch light.
  const bigEnough = rx * s > 2.0 && ry * s > 2.0;

  // wet batter is glossy; a cooked face is not
  const wet = Math.max(0.0, 1.0 - cook * 1.4);
  if (wet > 0.05 && bigEnough) {
    const gl = arcMask(W, H, cx - rx * s + 1, cy - ry * s + 1, cx + rx * s - 1, cy + ry * s - 1, 200, 340);
    blendInto(out, andMasks(gl, mask), BATTER_HI, wet);
  }
  // the light along the top of the dome once it has set
  if (cook > 0.25 && rx * s > 4.0 && ry * s > 3.0) {
    const gl = arcMask(W, H, cx - rx * s * 0.66, cy - ry * s * 0.72, cx + rx * s * 0.66, cy + ry * s * 0.46, 205, 320);
    blendInto(out, andMasks(gl, mask), [255.0, 236.0, 190.0], 0.6);
  }

  for (let i = 0; i < mask.length; i++) {
    if (!mask[i]) continue;
    const p = i * 4, o = i * 3;
    img.px[p] = out[o]; img.px[p + 1] = out[o + 1]; img.px[p + 2] = out[o + 2]; img.px[p + 3] = 255;
  }
}

// A thin line of batter coming off the ladle. It wobbles, because it is a
// liquid falling, and it lands where the puddle is going to be.
function pourStream(img, cx, cy, ry, p, seed) {
  const W = img.w, H = img.h;
  const r = rng(seed + 3);
  const top = cy - ry - 16;
  const land = cy - ry * 0.15;
  const tip = top + (land - top) * Math.min(1.0, p * 1.35);
  let y = top;
  while (y < tip) {
    const q = (y - top) / Math.max(1.0, land - top);
    const x = cx + Math.sin(q * 7.0 + p * 9.0 + r() * 0.4) * 1.4 - 1;
    const iy = Math.round(y), ix = Math.round(x);
    if (iy >= 0 && iy < H && ix >= 0 && ix < W) {
      const i = (iy * W + ix) * 4;
      img.px[i] = BATTER[0]; img.px[i + 1] = BATTER[1]; img.px[i + 2] = BATTER[2]; img.px[i + 3] = 255;
      if (ix + 1 >= 0 && ix + 1 < W && q > 0.3) {
        const i2 = (iy * W + (ix + 1)) * 4;
        img.px[i2] = BATTER_HI[0]; img.px[i2 + 1] = BATTER_HI[1]; img.px[i2 + 2] = BATTER_HI[2]; img.px[i2 + 3] = 255;
      }
    }
    y += 1.0;
  }
}

// exported for the test suite, which needs to feed a falling-batter frame
// through the same path draw() uses internally
export { pourStream as _pour };
