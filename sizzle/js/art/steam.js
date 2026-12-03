import { rng, clamp, blendPx } from '../buf.js';

// Steam, for anything on the stove that still has water in it.
//
// This was the egg's alone, ported up from level one along with the rest of
// it, and Ivy caught that immediately: "just realized there's only steam on
// the egg lol". One thing steaming on a four-burner range is worse than
// nothing steaming -- it reads as the egg being the only hot object on the
// stove.
//
// The physical idea that makes it worth generalising rather than
// copy-pasting: STEAM IS WATER LEAVING. So it is not a decoration that means
// "hot", it is a reading of how wet the food still is, and every food gets
// less of it as it cooks. Shredded potato is mostly water and billows;
// batter steams hard until it sets and then stops; bacon barely steams at
// all, because what comes off a rasher is rendering fat, not water. A stove
// where all four pans plume identically is a stove with one idea in it.
//
// Occlusion is not optional. A plume drawn over the pan rim or over the food
// it is rising from stops being behind anything and the depth collapses.

// Steam is a SCATTERING MEDIUM, not a colour. It veils what is behind it: it
// lifts the darks, knocks the contrast down, and never replaces anything.
//
// Compositing fixes it everywhere at once and cannot be re-broken by a
// change of background: a veil lightens a dark stove and hazes a bright one
// correctly, without anybody picking a colour for either.
export const VEIL = [210.0, 216.0, 236.0];
// three discrete steps, not a continuous alpha -- this is pixel art, and a
// smooth ramp over a ramped background multiplies out into mud
export const ALPHAS = [0.15, 0.27, 0.44];

// Smoke is not steam in a different colour, and the differences all run the
// same way: it is soot rather than water, so it DARKENS instead of veiling,
// it is more opaque, and it is buoyant off a much hotter surface so it goes
// up faster and further. And where steam dies as a thing dries out, smoke
// does the opposite -- it is the dry thing that smokes. That inversion is
// why it works as the alarm: the plume you see is the one telling you
// something is wrong.
export const SMOKE = [46.0, 42.0, 44.0];
export const SMOKE_ALPHAS = [0.2, 0.38, 0.58];

function maskAny(mask, x) {
  for (let y = 0; y < mask.h; y++) if (mask.data[y * mask.w + x]) return true;
  return false;
}

function maskTopRow(mask, x) {
  for (let y = 0; y < mask.h; y++) if (mask.data[y * mask.w + x]) return y;
  return -1;
}

// Pick plume roots along the TOP edge of a silhouette.
//
// The top edge specifically -- steam leaves the surface you can see, so a
// vent picked anywhere inside the mask starts its plume underneath the food
// and climbs out of it, which looks like a leak rather than like
// evaporation.
//
// `mask` is `{w, h, data}` with `data` a flat 0/1 (or truthy) array,
// row-major, matching the shape of the pixel-buffer helpers.
export function ventsFromMask(mask, n, seed) {
  const cols = [];
  for (let x = 0; x < mask.w; x++) if (maskAny(mask, x)) cols.push(x);
  if (!cols.length) return [];
  const r = rng(seed);
  // seeded Fisher-Yates -- the exact draw order need not match numpy's
  // Generator.choice, only that it is reproducible and covers the same set
  // when n >= cols.length.
  const pool = cols.slice();
  for (let i = pool.length - 1; i > 0; i--) {
    const j = Math.floor(r() * (i + 1));
    [pool[i], pool[j]] = [pool[j], pool[i]];
  }
  const pick = pool.slice(0, Math.min(n, pool.length));
  return pick.map((x) => [x, maskTopRow(mask, x), r() * 6.28]);
}

function pyRound(x) {
  const f = Math.floor(x);
  const diff = x - f;
  if (diff < 0.5) return f;
  if (diff > 0.5) return f + 1;
  return f % 2 === 0 ? f : f + 1;
}

// Draw the plumes. Straight out of level one's egg, which is the point -- it
// is one implementation, so the stove cannot drift away from the egg.
//
// `smid` is the SLOW mid-band energy, not a fast one. Steam has mass; driven
// off a transient it flickers like a strobe instead of billowing.
//
// `wet` is how much water is left. It scales height, count and opacity
// together, because those three are one thing: less water, less plume.
//
// `trail` is where the vent HAS BEEN -- newest first, one entry per frame.
// Ivy: "moving the pan shouldn't move the steam thats already in the air",
// and she is right in a way worth more than damping the offset would have
// been. Air a hand's width above the pan left it the better part of a
// second ago, when the pan was somewhere else; it has no idea the pan has
// since moved. So the plume is not translated by the pan's offset, it is
// SAMPLED along the pan's own recent history, deep in proportion to height.
//
// Which gets the behaviour for free rather than faking it: shove the pan on
// the kick and a kink appears at the base of the steam column and then
// travels up it, because that is a record of the shove propagating out of
// the pan.
//
// `blocked` must be the FOOD, and not the pan. Steam rising off an egg is
// above the rim in three dimensions, so it passes in FRONT of it --
// blocking on the pan deletes the plume at exactly the moment it crosses the
// rim, and what is left reads as steam coming from behind the pan. Blocking
// on the food is still worth doing: it makes the plume appear to start at
// the surface rather than out of the middle of the egg.
export function plume(
  img, vents, t, dx, dy, smid, blocked,
  wet = 1.0, rise = 26.0, density = 1.0, trail = null, veil = null, alphas = null
) {
  if (wet <= 0.03) return;
  const veilCol = veil || VEIL;
  const alphaSteps = alphas || ALPHAS;
  const H = img.h, W = img.w;
  // Wet controls HEIGHT and OPACITY. It used to also cut the plume count,
  // and multiplying all three by the same number collapsed the whole thing
  // to a single thread the moment the room went quiet -- the mistake was
  // applying one cause three times.
  const riseEff = (rise + 8.0 * smid) * (0.55 + 0.45 * wet);
  const n = Math.min(
    vents.length,
    Math.max(2, pyRound((2.6 + 2.0 * smid) * density))
  );
  const nh = trail ? trail.length : 0;
  for (let k = 0; k < n; k++) {
    const [sx0, sy0, ph0] = vents[k];
    let h = 0.0;
    while (h < riseEff) {
      const ph = t * 1.25 - 2 * Math.PI * (h / riseEff) + ph0;
      const frac = h / riseEff;
      let odx, ody;
      if (nh) {
        const ti = Math.min(nh - 1, Math.trunc(frac * (nh - 1)));
        [odx, ody] = trail[ti];
      } else {
        odx = dx;
        ody = dy;
      }
      const sx = sx0 + odx, sy = sy0 + ody;
      const x = pyRound(sx + Math.sin(ph) * 3.6 + Math.sin(ph * 2 + k) * 1.5 + frac * 2.4);
      const y = pyRound(sy - 1 - h);
      h += 0.55;
      if (!(y >= 0 && y < H && x >= 0 && x < W)) continue;
      if (blocked.data[y * blocked.w + x]) continue;
      const fade =
        (1.0 - frac) *
        (0.55 + 0.45 * Math.sin(ph + k * 1.3)) *
        Math.min(1.0, y / 7.0) *
        (0.72 + 0.28 * smid) *
        (0.55 + 0.45 * wet);
      if (fade < 0.15) continue;
      const a = fade > 0.52 ? alphaSteps[2] : fade > 0.3 ? alphaSteps[1] : alphaSteps[0];
      blendPx(img, x, y, veilCol[0], veilCol[1], veilCol[2], a);
    }
  }
}

// How wet each thing still is as a function of how cooked it is, and how
// hard it plumes when it is at its wettest. Numbers chosen off what each
// food actually is, not off what looks even:
//
//   hash    shredded potato is mostly water, and it billows until it crisps
//   pancake wet batter steams hard, and stops dead the moment it sets
//   sausage water and fat both, so it never really stops
//   bacon   what comes off a rasher is rendering FAT, not water. Thin, low,
//           and it does not climb -- giving bacon a potato's plume was the
//           first thing that looked wrong.
//   egg     handled inside egg.py, off its own generated vents
export const WATER = {
  hash: { wet0: 1.0, wet1: 0.22, rise: 27.0, density: 1.15, n: 7 },
  pancake: { wet0: 1.0, wet1: 0.06, rise: 24.0, density: 1.0, n: 6 },
  sausage: { wet0: 0.78, wet1: 0.42, rise: 21.0, density: 0.85, n: 5 },
  bacon: { wet0: 0.46, wet1: 0.16, rise: 13.0, density: 0.7, n: 5 },
  hollandaise: { wet0: 0.5, wet1: 0.35, rise: 18.0, density: 0.8, n: 5 },   // a bain-marie steams gently the whole time
  // THE EGG IS THE LOUDEST THING ON THE STOVE. Ivy: "Egg is too quiet."
  //
  // It was absent from this table entirely, so wetness('egg') returned 0.0
  // and the egg contributed NOTHING to the sizzle -- the exact opposite of
  // the truth. An egg is mostly water going onto fat well above 100C, and
  // that is the sound everyone means when they say a stove is frying.
  //
  // It is absent from vent generation because its PLUME is generated inside
  // egg.py off the shape that particular egg spilled into, which is right
  // and stays that way. But the plume and the noise were never the same
  // consumer: one needs vents, the other needs a number. Leaving the number
  // out because the vents lived elsewhere is how the loudest pan on the
  // range fell silent.
  egg: { wet0: 1.0, wet1: 0.3, rise: 24.0, density: 1.05, n: 6 },
};

// Water left, 0..1. Browning dries a thing out past merely being set.
export function wetness(item, setness, brownness = 0.0) {
  const w = WATER[item];
  if (w === undefined) return 0.0;
  const c = clamp(Math.max(setness, brownness * 0.8), 0, 1);
  return w.wet0 * (1 - c) + w.wet1 * c;
}
