// One entry per dish. The Station asks this table and never names a dish again.
//
// Ivy: "you keep giving me thing shaped closer to my game but what i want it
// all the fucking parts i made put together." Measured when she said it: nine of
// twelve food renderers were ported, tested and green -- and food.js referenced
// none of them but the egg. Every part was built and sitting on the shelf while
// the browser cooked one dish on one burner.
//
// So the shape here is the fix for that specific failure. A dish is four things:
//
//   make(pan)                  a fresh one, seeded -- the shape food reaches is
//                              an accident of how it landed, and baking one
//                              sprite threw that away every single time
//   step(dt, pan)              what it does while it sits there
//   paint(ctx) -> mask         draw it into the sprite buffer, return where it is
//   hold                       its commitment gesture, per HOLD.md's table
//
// `hold` is the one that keeps this honest. HOLD.md: "All dishes use the
// existing controls... A dish that needs a new gesture is a feature request,
// not a dish." Every entry below is `position` (a round trip -- a hand sways,
// so every cycle is a fresh chance) or `amount` (ONE-WAY, because you cannot
// un-pour and overshooting has no way back). Nothing invents a third.
import { makeBuf, setPx, getPx, clamp as clamp01 } from './buf.js';
import { Egg } from './art/egg.js';
import * as PANCAKE from './art/pancake.js';
import * as BACON from './art/bacon.js';
import { HALF_L, RAD } from './sim/links.js';
import * as HASH from './art/hash.js';
import * as OMELETTE from './art/omelette.js';
import * as SAUCE from './art/sauce.js';
import { Sauce } from './sim/sauce.js';
import { Grating, BANK, CHEESE } from './sim/grate.js';
import { newMaterial, finishMaterial } from './art/material.js';
import { Strip } from './sim/strip.js';
import * as TUBE from './art/tube.js';
import { Links } from './sim/links.js';
import * as STEAM from './art/steam.js';
import { Pat } from './art/butter.js';
// ONE PHYSICAL SCALE FOR EVERY FOOD. Ivy: "scale everything accurate to the pan
// size we use." Sizes were fractions of the pan, eyeballed per dish, so nothing
// was ever in proportion to anything else -- see js/sim/scale.js.
import { drawArgs } from './sim/scale.js';

// STEAM IS THE LIFE OF THE EGG, and it has been ported, green and called by
// nobody. Measured off Ivy's own original loop (art/egg_sizzle_FINAL.gif): the
// mean per-pixel change is 2.25 ABOVE the pan and 0.14 in it. Almost all the
// movement in the good egg is the plume. The egg's own physics is a bit-exact
// port -- 150 frames, six fields, zero divergence against egg.py -- so what was
// missing was never the egg. It was that nothing asked it to do anything.
//
// THE ADAPTER exists because two correctly-ported modules disagree at the join:
// Egg.steam calls _plume(..., {wet, rise, density, trail}) with an options
// object, and steam.plume takes those four positionally. Neither is wrong on its
// own; the mismatch only exists where they meet.
Egg.setPlume(null);   // the egg's plume is the fluid's too now (sim/flame.js) -- see food.js

/** What every paint() is handed. Sprite-local: the Station has already worked
 * out where the pan is and what is behind it. */
// ctx = {buf, w, h, cx, cy, rx, ry, pan, setness, brownness, rim, behind,
//        container, air, squash, t}


// THE STRIP IS THE RASHER'S BODY, built the moment a laid slice has a plate
// scale: the lay polyline becomes K columns on the plate (pan px), the plies
// come off the laminate, and from then on the steel does the rest.
function ensureStrip(r) {
  if (r.strip || !r.lay || r.lay.length < 2 || !r._prx) return;
  const K = 14, pts = [];
  const P = r.lay.map(([x, y]) => [x * r._prx, y * r._prx]);
  let L = 0; for (let k = 1; k < P.length; k++) L += Math.hypot(P[k][0] - P[k - 1][0], P[k][1] - P[k - 1][1]);
  for (let k = 0; k < K; k++) {
    let d = L * k / (K - 1), q = 1;
    while (q < P.length - 1 && Math.hypot(P[q][0] - P[q - 1][0], P[q][1] - P[q - 1][1]) < d) { d -= Math.hypot(P[q][0] - P[q - 1][0], P[q][1] - P[q - 1][1]); q++; }
    const seg = Math.hypot(P[q][0] - P[q - 1][0], P[q][1] - P[q - 1][1]) || 1, f = Math.min(1, d / seg);
    pts.push([P[q - 1][0] + (P[q][0] - P[q - 1][0]) * f, P[q - 1][1] + (P[q][1] - P[q - 1][1]) * f]);
  }
  // the laminate under each node: fat fraction, and which side the fat sits on
  const fat = [], asym = [];
  for (let k = 0; k < K; k++) {
    const u = k / (K - 1);
    const lo = BACON.plyAt(r, u, -0.6), mid = BACON.plyAt(r, u, 0), hi = BACON.plyAt(r, u, 0.6);   // lean 0..1
    fat.push(1 - (lo + mid + hi) / 3); asym.push((lo - hi));                                 // + : fat on the hi side
  }
  r.strip = new Strip(r.seed, K, pts, r._bW, fat, asym);
  r._prx2 = r._prx * r._prx;
  // laid over the front? shift it back a little, then fold what still hangs
  const inPan = (x, y) => x * x + y * y <= r._prx2;
  r.strip.keepOffFront(inPan, r._prx); r.strip.foldFront(inPan);
}

const mixN = (a, b, k) => [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k, a[2] + (b[2] - a[2]) * k];

/** a dish's hold kind for THIS pan: `hold` may be a string or a function of the pan
 *  (the omelette pours while liquid and grates cheese once set) */
export function holdKind(item, pan, st = null) {
  const d = DISH[item]; if (!d) return 'position';
  return typeof d.hold === 'function' ? d.hold(pan, st) : (d.hold || 'position');
}

export const DISH = {
  // ---------------------------------------------------------------- egg
  egg: {
    hold: 'position',
    // THE EGG AS GEOMETRY -- see egg.js material(). c.rx/ry are the food's
    // half-extents (frx * 0.46), the same numbers paint() gets.
    material(c) {
      const [ehx, ehy] = drawArgs('egg', c.rx);
      const [ydx, ydy] = c.pan.egg.yolkSlip(c.pan.fx[0], c.pan.fx[1]);
      return c.pan.egg.material(c.h, c.w, c.cx, c.cy, ehx, ehy, c.setness, c.brownness,
                                c.rim, ydx, ydy, c.container, undefined, Math.max(1, c.pan.rec.total));
    },
    // BUTTER FIRST, ALWAYS. IT NEEDS TO FOAM. diner.py:2208 butters the pan in
    // start() before the egg exists, and butter.js -- ported, 48 assertions,
    // imported by nobody until now (EGG.md 2.2) -- is the pat that melts,
    // slumps, foams and browns under it. It lives here rather than in pan.js
    // because this is the one file allowed to import art AND sim
    // (ARCHITECTURE rule 2); pan.js already carries one such violation for the
    // egg and does not need a second.
    make(pan) { pan.butter = new Pat(pan.nextSeed(), 0.30); pan.newEgg(); },
    step(dt, pan) {
      pan.egg.step(dt, pan.setness, pan.fx[0], pan.fx[1]);
      // a pan is HOT (hot=1.0); a cooked pancake would be merely warm. diner.py:857
      if (pan.butter) {
        pan.butter.step(dt, 1.0);
        if (pan.butter.gone) pan.butter = null;
      }
    },
    paint(c) {
      // THE YOLK IS DRAGGED, NOT MOVED. Three masses in a chain -- pan, white,
      // yolk -- and the lag between them is, in the README's words, "most of why
      // it looks like food". egg.step already solves that chain exactly (150
      // frames diffed against egg.py, zero divergence); this is the line that
      // finally SHOWS it. diner.py:2987.
      const [ydx, ydy] = c.pan.egg.yolkSlip(c.pan.fx[0], c.pan.fx[1]);
      const [ehx, ehy] = drawArgs('egg', c.rx);
      const out = c.pan.egg.render(c.h, c.w, c.cx, c.cy, ehx, ehy * c.squash,
                                   c.setness, c.brownness, c.rim,
                                   c.behind, ydx, ydy, c.air ? null : c.container);
      if (!out.mask) return null;
      blit(c.buf, out.buf, out.mask, c.w, c.h);
      // THE FOOD'S OWN MASK, before the plume goes on. The Python chars and
      // finishes ids==2 -- the food and never the steam -- and the Station
      // needs the same distinction: the mask returned below covers egg AND
      // plume (so the composite blits both), but a band pass over a translucent
      // wisp turns it into a black scratch. Seen in the golden the first time
      // the finish was wired.
      c.food = written(c.buf, null, c.w, c.h);
      // THE SIZZLE, along the lace edge. In the Python the hi-hats pop these --
      // "a cymbal and a frying pan make the same broadband noise" -- and there
      // is no audio in the browser yet, so the pan itself drives it: hot and wet
      // pops, set and dry does not. That is a MATERIAL cause rather than a
      // stand-in, which is the law-4 test, and the hats modulate it rather than
      // replace it when sound arrives. diner.py:3012.
      if (!c.air) {
        const wet = 1.0 - clamp01(c.setness);
        const heat = clamp01(c.pan.gas || 1);
        c.pan.egg.pop(0.35 * wet * heat + 0.10 * heat, c.h, c.w,
                      c.cx, c.cy, c.rx, c.ry, c.container);
        c.pan.egg.bubbles(c.dt, c.buf, 0, 0);
      }

      // ...and whatever is still wet, pluming. `blocked` is the FOOD only and
      // deliberately not the pan: blocking on the rim is what made the plume
      // look like it came from behind the pan instead of off the food.
      if (!c.air) {
        // `blocked` is a {data, w} wrapper in steam.js and a flat typed array
        // out of egg.render -- the THIRD disagreement at a seam between two
        // separately-ported, individually-correct modules. Each port is right;
        // nothing had ever checked the joins.
        // THE NEW MOISTURE SYSTEM, not level one's: how wet this food still is,
        // from steam.WATER, so the plume thins as the water leaves. diner.py:2682.
        c.pan.egg.steam(c.buf, c.t, 0, 0, c.smid, {data: out.mask, w: c.w},
                        c.cx, c.cy, c.rx, c.ry, c.setness,
                        c.pan.trail, c.container,
                        STEAM.wetness('egg', c.setness, c.brownness));
        // ...and once it is past done, SMOKE -- off `burnAny`, so it tells on a
        // burnt underside you cannot see. Without this an egg left too long went
        // quiet: the char is hidden by definition while that face is down, so
        // the smoke is the only thing carrying the news. steam.js had SMOKE and
        // SMOKE_ALPHAS ported and called by nobody, exactly like burnt.js.
        c.pan.egg.smoke(c.buf, c.t, 0, 0, c.smid, {data: out.mask, w: c.w},
                        c.cx, c.cy, c.rx, c.ry, c.pan.burnAny,
                        STEAM.SMOKE, STEAM.SMOKE_ALPHAS, c.pan.trail, c.container);
      }
      // The mask is rebuilt from the buffer's alpha, so it covers the egg AND
      // its plume. Returning null here meant "nothing was painted" to the
      // Station, which bailed before compositing and the egg vanished -- caught
      // by the frame gate in one run, by size: 8118 bytes back down to 6277,
      // which is exactly an empty stove.
      return written(c.buf, null, c.w, c.h);
    },
  },

  // ------------------------------------------------------------ pancake
  // HOLD.md gives this one TWO properties, and they fail in different
  // directions: pour HEIGHT is a round trip (high spreads thin and wide, low
  // stacks thick and round -- a different cook time, not a worse pancake) and
  // AMOUNT is one-way (too little tears on the flip; too much runs to the rim,
  // raw middle, and takes longer).
  pancake: {
    hold: 'amount',
    // AS SIMPLE AS IT GETS. Ivy, Aug 27 2026: "just need to make a circle (with
    // jitter) that fills the edges of the pan and keeps rising until it's too
    // high. make it as simple as you can with as few calculations as possible."
    // One number, the volume V (ladles, one-way). The puddle is a jittered
    // circle (pancake.js outline) aimed at the middle; its radius grows with
    // sqrt(V) until it meets the pan's edge at V = FILL, and past that it can
    // only get TALLER: thick = V / FILL. Thickness drives the cook (pan.js:
    // the inside sets in total * SET_AT * thick^2) while the outside burns on
    // the same clock as ever, so past thick = sqrt(0.92 / SET_AT) it cannot
    // set before it burns. That ceiling is the game; SET_AT is the difficulty.
    FILL: 3.2,            // ladles to reach the rim at normal thickness
    SET_AT: 0.60,         // a normal cake is set at 60% of the clock (harder: closer to 0.92)
    make(pan) { pan.newPour(); pan.spread = 0.0; pan.pouring = null; pan.setFactor = DISH.pancake.SET_AT; DISH.pancake.poured(pan, 0.02); },
    poured(pan, V) {
      const P = DISH.pancake;
      pan.volume = V;
      pan.thick = Math.max(1.0, V / P.FILL);
      pan.pourAmount = Math.sqrt(Math.min(V, P.FILL) / P.FILL);    // radius, 0..1 of the rim
      pan.overfull = pan.thick > Math.sqrt(0.92 / P.SET_AT);       // cannot set before it burns
    },
    // the stream aims at the middle whatever the finger does; the jitter is the outline's
    pourAt(pan, x, y, dV) { DISH.pancake.poured(pan, (pan.volume || 0) + dV); },
    step(dt, pan) {
      const set = Math.min(1, pan.setness / 0.45);
      const rate = pan.pouring != null ? 1.4 : 0.35;
      pan.spread = Math.min(pan.pourAmount || 0, (pan.spread || 0.0) + dt * rate * (1 - set));
    },
    paint(c) {
      const before = mark(c.buf);
      // the circle fills to the RIM: full spread is the floor's own radius
      const rx = c.prx * 0.92, ry = c.pry * 0.92;
      PANCAKE.draw(c.buf, c.cx, c.cy, rx, ry * c.squash, c.pan.pour || 0,
                   c.setness, c.brownness, c.pan.spread || 0.0, c.pan.pouring ?? null,
                   c.pan.face === 1, c.pan.thick || 1.0, c.container);
      return written(c.buf, before, c.w, c.h);
    },
  },

  // -------------------------------------------------------------- bacon
  // CROWDING IS THE GREED MECHANIC, and the economy for it already exists:
  // till.js prices by YIELD (bacon 4), so the number you lay down IS the payout
  // -- but a crowded pan steams instead of crisping, so six mediocre plates
  // against four good ones is the first decision in the game that trades money
  // against craft directly. And it compounds, because stock is charged the
  // moment it touches the grill: lay too many and you paid MORE for WORSE.
  // ONE SLICE, DANGLING FROM YOUR FINGERTIP, UNTIL YOU LET GO. Ivy, after I
  // built a timer that sprayed slices into the pan on a clock:
  //
  //   "the bacon drape was supposed to be ONE PIECE that stays on your
  //    fingertip dangling until you release."
  //
  // She is right and the difference is the whole mechanic. A timer that emits
  // slices is a FAUCET -- you hold longer, you get more, and where they land is
  // nobody's decision. What she wrote is a HAND: one limp strip hanging off your
  // finger, swinging because it is limp, which you carry over the pan and let
  // go of. It lands WHERE YOU DROPPED IT and it clings there, because a cold
  // strip on hot iron grabs instantly. Then you do it again for the next one.
  //
  // So the placement is yours, one slice at a time, and crowding is a thing you
  // DO rather than a number that accrues. `Rasher.released` has been sitting in
  // bacon.js unused since it was written -- this is what it was for.
  bacon: {
    hold: 'drape',
    ownAir: true,   // the strips fly on their own nodes (strip.toss); no sprite lift
    // ...and you may keep draping until the FIRST one you laid is getting done.
    // Greed costs time: every slice you add cooks the ones already down.
    limit: 0.34,
    make(pan) { pan.rashers = []; },
    // EACH SLICE HAS ITS OWN CLOCK. Ivy: "the bacon is one mass. Placing one
    // lifts the rest." She is exactly right and the cause is that every rasher
    // was drawn from the PAN's doneness, so the pan had one number and all the
    // slices wore it -- laying a fresh slice made the old ones look fresh too,
    // and lifting one lifted them all. A slice laid two minutes late is two
    // minutes behind, and now it looks it.
    step(dt, pan) {
      // THE STRIP IS THE RASHER'S BODY. Built the frame it is laid: the lay
      // polyline becomes K columns on the plate (pan px, unforeshortened), the
      // plies come off the laminate, and from then on the steel does the rest --
      // cook accrues per column only while it touches, the metric shortens,
      // and the shape is whatever the sheet does about it.
      const total = Math.max(1, pan.rec.total);
      for (const r of pan.rashers || []) {
        r.age = (r.age || 0) + dt;
        ensureStrip(r);
        if (r.strip) {
          // THE FLIP IS A TOSS (strip.js toss): once, on the flip's first frame
          if (pan.flipping && !r._tossed) { r.strip.toss(38 + 14 * Math.random(), pan.turnsDone || 0); r._tossed = true; }
          if (!pan.flipping && pan.landT === null && r._tossed && !r.strip.airborne) {
            r._tossed = false;
            const inPan = (x, y) => x * x + y * y <= r._prx2;
            r.strip.keepOffFront(inPan, r._prx); r.strip.foldFront(inPan);   // it landed: fold the front end in
          }
          r.strip.step(dt, { rate: 1 / total, inPan: (x, y) => x * x + y * y <= r._prx2 });
        }
      }
    },
    full(pan) {
      return Math.max(pan.setness, pan.brownness) >= 0.34
             || (pan.rashers || []).length >= 8;
    },
    // (a second `step() {}` used to sit here and silently override the one above -- an object literal keeps the LAST key)
    // EVERY SLICE AS GEOMETRY: the same segments paint() draws, written as
    // albedo / height / roughness instead of a picture. Same Rasher, same
    // polyline, same cook -- only bent, and now lit.
    // A LAY IS IN PAN-FLOOR UNITS (+-1 = the floor's half-extent, food.js
    // layAlong), so a rasher scales by the FLOOR (c.prx/pry), not by the food
    // half-extents the egg uses -- at c.rx every slice drew at 46% size.
    material(c) {
      const rs = c.pan.rashers || [];
      if (!rs.length) return null;
      const M = newMaterial(c.w, c.h);
      const total = Math.max(1, c.pan.rec.total);
      // A RASHER OVERHANGS. It is longer than the floor, so it is clipped by the
      // NEAR WALL only, never by the floor -- Ivy: "the bacon constantly
      // disappears into the pan walls." What hangs past the rim is the drape.
      let past = M._pastRim;
      if (!past) { past = new Uint8Array(c.w * c.h); for (let i = 0; i < past.length; i++) past[i] = c.front && c.front[i] ? 0 : 1; }
      rs.forEach((r) => {
        const [, bW] = drawArgs('bacon', c.prx);
        r._prx = c.prx; r._bW = bW;                   // the plate's scale, for the strip
        ensureStrip(r);
        if (r.strip) BACON.materialSpine(M, c.cx, c.cy, r.strip, r, BACON.THICK_PX, past);
      });
      return finishMaterial(M, 0.0);
    },
    paint(c) {
      // ONLY what the engine does not draw: grease pops. The body is the spine,
      // lit as geometry (material). The old painted loop that lived here drew
      // every slice a SECOND time -- Ivy: "bacon is still getting doubled ...
      // im seeing two distinct things" -- and the two drifted apart as they cooked.
      const before = mark(c.buf);
      const rs = c.pan.rashers || [];
      for (const r of rs) if (r.strip) BACON.greasePops(c.buf, c.cx, c.cy, r.strip, Math.floor((c.t || 0) * 60));
      return written(c.buf, before, c.w, c.h);
    },
  },

  // ----------------------------------------------------------- sausage
  // THE LINKS ARE SIMULATED -- three capsules loose on a floor being yanked
  // around under them. Where they sit, which way they point and which way they
  // roll are consequences, not numbers in a table. And only the component of
  // the pan's motion PERPENDICULAR to a link can roll it; along its length it
  // just slides and does nothing to the surface, which is why they do not all
  // turn identically however the pan went.
  // ONE AT A TIME, TUMBLING IN. Ivy: "Sausages press and hold and just tumble
  // one an a time into the pan." No aim and no gate -- a link is a thing you
  // drop, and where it ends up is the sim's business, not yours. Links already
  // land at their own angles and roll off each other; all that was missing was
  // a way to keep dropping them.
  sausage: {
    hold: 'more',
    every: 0.38,
    make(pan) { pan.newLinks(1); },
    add(pan) { if (pan.links) pan.links.drop(pan.nextSeed()); },
    full(pan) { return (pan.links && pan.links.items.length >= 6); },
    step(dt, pan) { if (pan.links) pan.links.step(dt, pan.fv); },
    // THE LINKS AS GEOMETRY. tube.js already solves the cylinder per pixel --
    // the point on the tube each pixel sees, its angle, the browning texture
    // rotated by the roll. The material path takes that surface's own colour
    // and its height (r * cos phi) and lets the room light it, like the egg and
    // the bacon. Dimensions are the SIM's (links.js HALF_L, RAD of the floor
    // radius), so what collides is what is drawn.
    material(c) {
      const items = (c.pan.links && c.pan.links.items) || [];
      if (!items.length) return null;
      const M = newMaterial(c.w, c.h);
      const L = 2 * HALF_L * c.prx, r = RAD * c.prx, sq = 0.58;
      for (const k of items) {
        const kx = c.cx + k.x * c.prx, ky = c.cy + k.y * c.pry, ang = (k.th * 180) / Math.PI;
        const ex = Math.abs(Math.cos(k.th)) * L / 2 + r, ey = (Math.abs(Math.sin(k.th)) * L / 2 + r) * sq;
        const x0 = Math.max(0, Math.floor(kx - ex - 1)), x1 = Math.min(c.w - 1, Math.ceil(kx + ex + 1));
        const y0 = Math.max(0, Math.floor(ky - ey - 1)), y1 = Math.min(c.h - 1, Math.ceil(ky + ey + 1));
        for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
          const i = y * c.w + x;
          if (c.container && !c.container[i]) continue;
          const s = TUBE.shadeAt(x - kx, y - ky, L, r, ang, k.roll, c.setness, c.brownness, { squash: sq });
          if (!s.on) continue;
          const z = r * s.nz;
          if (M.mask[i] && M.hgt[i] > z) continue;                 // the nearer link wins
          let rgb = s.albedo;
          if (s.endish) rgb = [rgb[0] * 0.8, rgb[1] * 0.8, rgb[2] * 0.8];   // the cut faces
          M.mask[i] = 1;
          M.alb[i * 3] = rgb[0]; M.alb[i * 3 + 1] = rgb[1]; M.alb[i * 3 + 2] = rgb[2];
          M.hgt[i] = z;
          // the casing: matte and dry raw, glossier as fat renders under it
          M.rough[i] = 0.62 - 0.32 * Math.min(1, c.setness) + 0.10 * Math.min(1, c.brownness);
        }
      }
      return finishMaterial(M, 0.0);
    },
    paint(c) {
      const before = mark(c.buf);
      const items = (c.pan.links && c.pan.links.items) || [];
      // SAME DIMENSIONS AS THE MATERIAL (the sim's own), so the flip and the
      // plate -- which use this painted path -- do not shrink the links. Ivy:
      // "they get tiny when they flip and plate."
      const prx = c.prx || c.rx / 0.46, pry = c.pry || c.ry / 0.46;
      const sL = 2 * HALF_L * prx, sR = RAD * prx;
      // painted only in the AIR (the flip's sprite path); on the pan and on the
      // plate the body is the lit material, composited by the station
      for (const k of []) {   // never painted: the body is the composited material, in the air too
        TUBE.draw(c.buf, c.cx + k.x * prx, c.cy + k.y * pry,
                  sL, sR, (k.th * 180) / Math.PI, k.roll,
                  c.setness, c.brownness, 0.58 * c.squash);
      }
      return written(c.buf, before, c.w, c.h);
    },
  },

  // -------------------------------------------------------------- hash
  // The mound's POSITION: thick one edge, thin the other means burnt and raw on
  // one dish. Drawn with the pancake's shredded-mass path rather than its own
  // renderer, which is not ported -- flagged rather than faked.
  // -------------------------------------------------------------- omelette
  // THE BOSS PAN. OMELETTE.md has her words and the five acts; this is act 1,
  // the pour: the pancake's one-way amount hold, its own fill and set numbers.
  // It is NEVER turned -- the throw will be the stir (phase 2), the hold on an
  // end the fold (phase 4). Cheese by the grater (phase 3).
  omelette: {
    // ACT THREE, THE CHEESE. Ivy: "we can make it a cheese omelette by using the
    // grater again." The hold is the pour while it is liquid and the GRATER once
    // the top has set enough to hold a shred: press-and-hold over it and cheddar
    // lands on the top and MELTS on a clock. Too early it will not take it (the
    // hold is still a pour); too late the top is dry and the shreds sit unmelted.
    // ACT FOUR, THE FOLD. Ivy: "press and hold either end of it and fold it and
    // being able to fold it poorly potentially." Once it can hold a fold, a
    // press on either END is a fold: the edge PEELS over the first half second,
    // then the flap's tip follows the finger, so the fold line sits halfway
    // between the edge and the finger. Let go short and it lands open, half
    // over. Too raw and the flap TEARS off the line; too dry and it CRACKS.
    hold(pan, st) {
      if (!(pan && pan.dropped)) return 'amount';
      const O = DISH.omelette;
      if (pan.setness >= O.FOLD_LO && st && Math.abs(st.aimX) > 0.42 && !pan.fold) return 'fold';
      return pan.setness >= O.MELT_LO ? 'grate' : 'amount';
    },
    FOLD_LO: 0.50, TEAR_AT: 0.62, CRACK_AT: 0.97, PEEL_S: 0.5,
    foldAt(pan, aimX, t) {
      // while held: the peel, then the flap's tip at the finger (never past the far rim)
      const side = pan.folding ? pan.folding.side : (aimX >= 0 ? 1 : -1);
      const tip = Math.max(-0.95, Math.min(0.95, side > 0 ? Math.min(aimX, 0.95) : Math.max(aimX, -0.95)));
      pan.folding = { side, peel: Math.min(1, t / DISH.omelette.PEEL_S), tip: t >= DISH.omelette.PEEL_S ? tip : side * 0.95 };
    },
    foldDone(pan) {
      const O = DISH.omelette, f = pan.folding; pan.folding = null;
      if (!f) return;
      if (pan.setness < O.TEAR_AT) {                       // raw: the flap tears off along the line
        pan.tears = pan.tears || []; const line = 0.5 * (f.side * 0.95 + f.tip);
        pan.tears.push([f.side > 0 ? 0 : Math.PI, Math.abs(line) * 0.9, 0.28]); pan.torn = (pan.torn || 0) + 1;
        return;
      }
      pan.fold = { side: f.side, tip: f.tip, line: 0.5 * (f.side * 0.95 + f.tip),
                   cracked: pan.setness >= O.CRACK_AT || pan.burnAny > 0.12 };
      pan.stuckJolt = 0.5;
    },
    MELT_LO: 0.30, MELT_HI: 0.80, MELT_S: 6.0,
    grateOn(pan) { return pan.dropped && pan.setness >= DISH.omelette.MELT_LO && !(pan.cheese && pan.cheese.done); },
    ensure(pan, prx) { if (!pan.cheese && prx) { pan.cheese = new Grating(pan.nextSeed(), prx, CHEESE); pan.cheeseT = 0; pan.cheeseLate = pan.setness > DISH.omelette.MELT_HI; } return pan.cheese; },
    grateAt(pan, x, y, dt) { const G = pan.cheese; if (!G) return 0; return G.grate(dt, x * G.R * 0.92, y * G.R * 0.92, Math.max(40, G.shreds.length / 3)); },
    FILL: 2.6,            // ladles to reach the rim -- three eggs fill a smaller pan than a short stack
    SET_AT: 0.55,
    make(pan) { pan.newPour(); pan.spread = 0.0; pan.pouring = null; pan.setFactor = DISH.omelette.SET_AT; pan.stir = 0; pan.stirT = null; pan.tears = null; pan.torn = 0; pan.cheese = null; pan.cheeseT = 0; pan.cheeseLate = false; pan.fold = null; pan.folding = null; DISH.omelette.poured(pan, 0.02); },
    poured(pan, V) {
      const P = DISH.omelette;
      pan.volume = V;
      pan.thick = Math.max(1.0, V / P.FILL);
      pan.pourAmount = Math.sqrt(Math.min(V, P.FILL) / P.FILL);
      pan.overfull = pan.thick > Math.sqrt(0.92 / P.SET_AT);
    },
    pourAt(pan, x, y, dV) { DISH.omelette.poured(pan, (pan.volume || 0) + dV); },
    // ACT TWO, THE STIR. Ivy: "flip to stir." The throw never turns an omelette;
    // while it is still liquid it STIRS -- curds form and it puffs -- and once
    // it has set the same throw TEARS it: a hole ripped along the swirl, which
    // the plate keeps (the verdict's `torn`). That is the doneness check.
    STIR_UNTIL: 0.35,     // setness; past this the top has skinned and a throw tears it
    throw(pan, power = 0) {
      if (pan.flipping || pan.landT !== null || !pan.dropped) return false;
      if (pan.setness < DISH.omelette.STIR_UNTIL) {
        pan.stir = Math.min(1, (pan.stir || 0) + 0.45);
        pan.stirT = 0;                                          // the swirl's clock, for the picture
        pan.stuckJolt = 0.6;                                    // the pan jerks under the whisk
        return true;
      }
      pan.tears = pan.tears || [];
      if (pan.tears.length < 3) {
        const a = pan.nextSeed() % 628 / 100, r = 0.25 + 0.45 * ((pan.nextSeed() % 100) / 100);
        pan.tears.push([a, r, 0.22 + 0.1 * (pan.tears.length)]);   // angle, radius (of the rim), size
      }
      pan.torn = (pan.torn || 0) + 1;
      pan.stuckJolt = 1.0;
      return false;
    },
    step(dt, pan) {
      if (pan.stirT != null) pan.stirT += dt;
      if (pan.cheese && pan.cheese.revealed > 0 && !pan.cheeseLate) pan.cheeseT += dt;   // the melt clock runs once cheese is down
      const set = Math.min(1, pan.setness / 0.45);
      const rate = pan.pouring != null ? 1.6 : 0.4;              // beaten egg runs faster than batter
      pan.spread = Math.min(pan.pourAmount || 0, (pan.spread || 0.0) + dt * rate * (1 - set));
    },
    material(c) {
      const M = newMaterial(c.w, c.h);
      const ok = OMELETTE.material(M, c.cx, c.cy, c.prx * 0.92, c.pry * 0.92 * (c.squash ?? 1), c.pan.pour || 0,
                                   c.pan.spread || 0, c.pan.thick || 1.0, c.setness, c.brownness, c.container,
                                   { stir: c.pan.stir || 0, stirT: c.pan.stirT ?? 9, tears: c.pan.tears || null,
                                     cheese: c.pan.cheese && c.pan.cheese.revealed > 0 ? c.pan.cheese : null, melt: Math.min(1, (c.pan.cheeseT || 0) / DISH.omelette.MELT_S),
                                     fold: c.pan.fold || null, folding: c.pan.folding || null, pouring: c.pan.pouring });
      return ok ? finishMaterial(M, 0.0) : null;
    },
    // the stream while pouring is the pancake's (its own colour comes later)
    paint(c) {
      if (c.pan.pouring == null) return null;
      const before = mark(c.buf);
      PANCAKE._pour(c.buf, c.cx, c.cy, c.pry * 0.92 * (c.squash ?? 1), c.pan.pouring, c.pan.pour || 0);
      return written(c.buf, before, c.w, c.h);
    },
  },

  // -------------------------------------------------------------- hollandaise
  // BRUNCH'S BOSS, IN THE POT. All three verbs at once: the hold drizzles the
  // butter, the throw is the whisk, the burner's crank is the heat under the
  // bain-marie. sim/sauce.js holds the numbers (and sauce.py mirrors them).
  hollandaise: {
    vessel: 'pot',
    hold: 'amount',
    make(pan) { pan.sauce = new Sauce(pan.nextSeed()); pan.newPour(); pan.volume = 0; },
    poured(pan, V) { const d = Math.max(0, V - (pan.volume || 0)); pan.volume = V; if (pan.sauce) pan.sauce.pour(d * 0.35); },   // a ladle is a third of the working volume
    pourAt(pan, x, y, dV) { DISH.hollandaise.poured(pan, (pan.volume || 0) + dV); },
    throw(pan) { if (pan.sauce) pan.sauce.whisk(); pan.stuckJolt = 0.4; return true; },
    step(dt, pan) { if (pan.sauce) pan.sauce.step(dt, pan.gas || 1); },
    verdict(pan) { const S = pan.sauce; return S ? { q: S.quality(), word: S.word() } : null; },
    material(c) {
      const M = newMaterial(c.w, c.h);
      const ok = SAUCE.material(M, c.cx, c.cy, c.prx * 0.92, c.pry * 0.92 * (c.squash ?? 1), c.pan.sauce, c.pan.pour || 0, c.container);
      return ok ? finishMaterial(M, 0.0) : null;
    },
    paint(c) {
      if (c.pan.pouring == null) return null;
      const before = mark(c.buf);
      PANCAKE._pour(c.buf, c.cx, c.cy, c.pry * 0.92 * (c.squash ?? 1), c.pan.pouring, c.pan.pour || 0);
      return written(c.buf, before, c.w, c.h);
    },
    /** dev: run a reference cook (the parity test's scripts) for s seconds */
    script(pan, name, s = 30) {
      const S = { good: [[0, 30, 'whisk'], [2, 4, 'pour']], still: [[2, 4, 'pour']], cranked: [[0, 30, 'whisk'], [2, 4, 'pour'], [6, 30, 'crank']] }[name] || [];
      for (let k = 0; k < s * 60; k++) {
        const t = k / 60;
        for (const [a, b, act] of S) if (a <= t && t < b) { if (act === 'whisk' && k % 60 === 0) pan.sauce.whisk(); if (act === 'pour') pan.sauce.pour(0.6 / 60 / 2); }
        pan.sauce.step(1 / 60, S.some(([a, b, act]) => a <= t && t < b && act === 'crank') ? 2.6 : 1.0);
      }
      pan.volume = 2.0;
    },
  },

  hash: {
    hold: 'grate',
    // GRATED, LIVE. Ivy: "Hashbrowns get shredded in the game. you press and
    // hold to grate and how long you grate and how big the potato is
    // determines how many shreds you get." One real tuber (assets/potato/bank,
    // grown by potato.py) per portion; its shreds are pre-computed off its own
    // volume and holding reveals them under the finger while the potato in
    // the hand eats away. The pile is the residue (sim/grate.js); each pixel
    // cooks by its own thickness (assets/hash cook table). Flip once.
    make(pan) { pan.newPour(); pan.grating = null; pan.spread = 1.0; },
    ensure(pan, prx) { if (!pan.grating && prx) pan.grating = new Grating(pan.pour, prx); return pan.grating; },
    grateAt(pan, x, y, dt) { const G = pan.grating; if (!G) return 0; return G.grate(dt, x * G.R * 0.92, y * G.R * 0.92); },
    step() {},
    material(c) {
      const G = DISH.hash.ensure(c.pan, c.prx); if (!G || !G.revealed) return null;
      const M = newMaterial(c.w, c.h);
      const tTop = c.pan.sides[0] + c.pan.sides[1], tIron = c.pan.sides[c.pan.face];
      const ok = HASH.materialLive(M, c.cx, c.cy, G, tTop, tIron, c.pan.face === 1, c.pan.burn, c.container);
      return ok ? finishMaterial(M, 0.0) : null;
    },
    paint(c) { const before = mark(c.buf); return written(c.buf, before, c.w, c.h); },
  },
};

DISH.grits = DISH.hash;
DISH.toast = DISH.pancake;

/** Everything a dish knows how to be. */
export const DISHES = Object.keys(DISH);

// --------------------------------------------------------------- helpers
//
// The renderers do not agree on how they report themselves: egg.render returns
// {buf, mask}; pancake, bacon and tube draw straight into the buffer. Rather
// than change four tested modules to match, the Station snapshots the alpha
// channel and diffs it -- so "where did this dish end up" is a fact about the
// pixels rather than a promise from the renderer.
// The scratch buffer is CLEARED before every paint, so "what did this dish
// write" is simply "what has alpha now". No bookkeeping, and it cannot drift
// from what actually got drawn.
function mark() { return null; }

function written(buf, _before, w, h) {
  const n = w * h;
  const m = new Uint8Array(n);
  let any = false;
  for (let i = 0; i < n; i++) if (buf.px[i * 4 + 3] > 0) { m[i] = 1; any = true; }
  return any ? m : null;
}

function blit(dst, src, mask, w, h) {
  for (let i = 0; i < w * h; i++) {
    if (!mask[i]) continue;
    const x = i % w, y = (i / w) | 0;
    const [r, g, b] = getPx(src, x, y);
    setPx(dst, x, y, r, g, b, 255);
  }
}
