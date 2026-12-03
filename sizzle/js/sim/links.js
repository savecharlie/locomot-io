import { rng } from '../buf.js';

// Three cylinders loose in a moving pan, simulated rather than arranged.
//
// Ivy: "i want to sim the tubes. we already do so sim what the cylinders would
// really do in the pan and draw it" -- after a sign fix and a layout change
// were offered instead of the real thing.
//
// A small rigid-body sim of three capsules on a floor that is being yanked
// around underneath them. Everything they do is a consequence, not a
// keyframe: where they end up, which way they point, which way they roll,
// and what happens when two of them arrive in the same place.
//
// Coordinates are the STOVE PLANE (a circle here, an ellipse when drawn). The
// pan's floor is the unit circle, so a link's radius and length are fractions
// of the pan and nothing has to be re-tuned if the pan changes size.
//
// The physics, and why each piece is here:
//
// PAN IS THE FRAME: shove the pan and every link feels -a (its acceleration),
// the way a mug slides when you yank the tray under it.
//
// FRICTION ON A CYLINDER IS ANISOTROPIC: across its axis it rolls (nearly
// free); along its axis it scrapes (expensive). That ratio is what makes a
// cylinder behave unlike a box.
//
// WHICH IS ALSO WHY THEY TURN: the cheap and expensive directions differ, so
// unless a link is moving exactly across or along itself, friction pulls
// harder on one end and yaws it -- it turns until the way it is thrown is the
// way it rolls. Nobody tells it to; it falls out of the anisotropy.
//
// ROLLING IS NOT A CLOCK: roll velocity chases sideways speed, so a link
// spins up, coasts when the pan stops, and has to be turned around by a shove
// the other way. That is what makes the browning (tube.js) travel over the
// far side and come back.

// in units of the pan floor radius
export const HALF_L = 0.42; // half the length of a link
export const RAD = 0.105; // its radius
export const MU_ALONG = 7.0; // scraping lengthwise is expensive
export const MU_ACROSS = 0.65; // rolling sideways is nearly free

// A link is a heavy thing lying flat, not a compass needle. At 5.5/3.4 they
// averaged 2.4 full turns a SECOND and peaked at 6 -- pinwheeling. Ivy: "the
// sausages are spinning like crazy lol. Its very funny but not what we're
// going for." Lazy gain, heavy damping, a hard cap: a real link turns a
// fraction of a turn while it slides, never whips round.
export const YAW_GAIN = 1.5; // how hard the friction mismatch turns it
export const YAW_DAMP = 9.0;
export const W_MAX = 2.2; // rad/s, about a third of a turn a second
export const ROLL_GRIP = 6.0; // how fast roll catches up to sideways speed

// HOW MUCH SIDEWAYS MOTION ACTUALLY BECOMES ROLLING.
//
// Rolling-without-slipping says all of it, and the gearing is brutal: a link
// is about a tenth of the pan across, so every tenth of a pan-radius it
// travels is a full radian of rotation. Taken literally it spun forever.
//
// But a sausage is not a roller on a machined surface -- it is soft, it
// flattens where it sits, it has browned flat spots, and it sits in fat. Most
// of the sideways motion is a SLIDE, not a roll, and only some of it turns
// the link.
export const ROLL_COUPLE = 0.3;
export const BOUNCE = 0.28;

// IDEAL ROLLING DOES NOT STOP. Once slip goes to zero there is no force left
// and a link coasts forever -- measured, still rolling a second and a half
// after the pan went still, drifting for seconds. Ivy: "the sausages need
// momentum so they stop rolling sooner. and friction in the pan."
//
// Two things were missing. ROLLING RESISTANCE: a sausage is soft, it
// flattens where it touches, and that deformation eats the rotation -- not a
// ball bearing. And DRAG: the pan is not frictionless glass, it has a film of
// hot fat on it, and anything sliding through that is slowed the whole time.
export const ROLL_FRIC = 6.5; // rolling resistance, on the rotation
export const DRAG = 5.0; // the pan dragging on everything moving across it

// STATIC FRICTION -- the piece that was missing, and the reason they spun.
//
// A sausage in a pan mostly RIDES WITH IT. Shake the pan gently and the links
// go along for free; only a real jolt breaks them loose. With no threshold at
// all, every shove slid them about a fifth of a pan-radius, and
// rolling-without-slipping faithfully turned each of those slides into a
// third of a turn: 4 to 7 FULL TURNS over thirty seconds of a working pan.
// Rocking, technically (net rotation stayed near zero), but visibly spinning
// the whole time. Ivy: "sausages still rolling forever."
//
// The fix is not more damping (that slows a slide that should never have
// started) -- this stops it starting.
//
// The reachable floor, in pan-radii, measured off the baked floor mask
// rather than guessed: 1.28 up, 0.66 down, with margin left for the
// capsule's own body.
export const SIDE = 0.82;
export const UP = 1.05;
export const DOWN = 0.56;

export const STICK = 2.6; // how hard a jolt has to be to break one loose
export const STICK_GRIP = 26.0; // how firmly it is held while it has not

export class Link {
  constructor(x, y, th) {
    this.x = x;
    this.y = y;
    this.th = th;
    this.vx = 0.0;
    this.vy = 0.0;
    this.w = 0.0;
    this.roll = 0.0;
    this.rollV = 0.0;
  }

  axis() {
    return [Math.cos(this.th), Math.sin(this.th)];
  }
}

// linspace(-HALF_L, HALF_L, 7), matching np.linspace bit-for-bit -- numpy
// forces the LAST sample to equal `hi` exactly rather than trust the
// step*i arithmetic to land there, and skipping that correction leaves the
// last sample a couple of ULPs off. In this sim that tiny gap is enough to
// flip which of many near-tied sample pairs `closestPoints` calls the
// minimum, sending two nearly-parallel links off in different directions --
// found by comparing against the Python reference, not by inspection.
function linspace7(lo, hi) {
  const out = new Array(7);
  const step = (hi - lo) / 6;
  for (let i = 0; i < 7; i++) out[i] = i * step + lo;
  out[6] = hi;
  return out;
}

// Closest points between two segments -- sampled, because three links at
// sixty frames a second does not need an exact solver and this one cannot go
// wrong on a degenerate case.
export function closestPoints(A, B) {
  const [aux, auy] = A.axis();
  const [bux, buy] = B.axis();
  const ts = linspace7(-HALF_L, HALF_L);
  let best = null;
  for (const ta of ts) {
    const ax_ = A.x + aux * ta, ay_ = A.y + auy * ta;
    for (const tb of ts) {
      const bx_ = B.x + bux * tb, by_ = B.y + buy * tb;
      const d = (ax_ - bx_) ** 2 + (ay_ - by_) ** 2;
      if (best === null || d < best.d) {
        best = { d, pa: [ax_, ay_], pb: [bx_, by_] };
      }
    }
  }
  return [best.pa, best.pb];
}

export class Links {
  // The three of them, and the pan they are rattling around in.
  // THE PLACES A LINK LANDS, in order. Three was the whole batch when a pan
  // arrived full; now they are dropped ONE AT A TIME while you hold, so this is
  // the queue rather than the contents. Ivy: "Sausages press and hold and just
  // tumble one an a time into the pan."
  static SPOTS = [
    [-0.30, -0.34], [0.16, -0.02], [-0.10, 0.36],
    [0.34, -0.40], [-0.38, 0.10], [0.06, -0.44],
  ];

  constructor(seed = 0, n = 3) {
    this.seed = seed;
    this.items = [];
    for (let k = 0; k < n; k++) this.drop(seed + k * 7919);
    this._lpx = 0.0;
    this._lpy = 0.0;
  }

  /** One more link, tumbled in. It lands at the next unused spot with its own
   *  jitter and its own angle, so no two arrive alike -- and because the sim
   *  runs from the moment it lands, a link dropped late is genuinely behind. */
  drop(seed) {
    const r = rng((seed | 0) ^ (this.items.length * 2654435761));
    const [gx, gy] = Links.SPOTS[this.items.length % Links.SPOTS.length];
    this.items.push(new Link(
      gx + (r() * 2 - 1) * 0.05,
      gy + (r() * 2 - 1) * 0.05,
      r() * Math.PI,
    ));
    return this.items.length;
  }

  // `panVel` is the pan's velocity in plane units per second.
  step(dt, panVel, wall = 0.78) {
    const n = Math.max(1, Math.ceil(dt / 0.008));
    const h = dt / n;
    // the pan's acceleration is what actually throws them
    const ax = (panVel[0] - this._lpx) / Math.max(dt, 1e-6);
    const ay = (panVel[1] - this._lpy) / Math.max(dt, 1e-6);
    this._lpx = panVel[0];
    this._lpy = panVel[1];
    for (let i = 0; i < n; i++) this._sub(h, ax, ay, wall);
  }

  _sub(h, ax, ay, _wall) {
    for (const L of this.items) {
      const [ux, uy] = L.axis();
      // --- the pan is the frame: its acceleration is a force on them
      L.vx -= ax * h;
      L.vy -= ay * h;
      // ...but static friction holds them to it until the jolt is big
      // enough. Below the threshold a link simply travels with the pan.
      const jolt = Math.hypot(ax, ay);
      if (jolt < STICK) {
        L.vx -= L.vx * Math.min(1.0, STICK_GRIP * h);
        L.vy -= L.vy * Math.min(1.0, STICK_GRIP * h);
      }

      // --- friction, split along and across the link
      const along = L.vx * ux + L.vy * uy;
      const across = -L.vx * uy + L.vy * ux;
      // rolling takes up the sideways motion; only the SLIP is resisted
      const slip = across - L.rollV * RAD;
      const fAlong = -MU_ALONG * along;
      const fAcross = -MU_ACROSS * slip;
      L.vx += (fAlong * ux - fAcross * uy) * h;
      L.vy += (fAlong * uy + fAcross * ux) * h;
      // and the sideways force spins it
      L.rollV += (fAcross / RAD) * h * 0.5;
      L.rollV += ((across / RAD) * ROLL_COUPLE - L.rollV) * ROLL_GRIP * h;
      // rolling resistance, and it takes the body with it -- resistance to
      // rolling is resistance to MOVING, that is what it means
      L.rollV -= ROLL_FRIC * L.rollV * h;
      L.vx -= DRAG * L.vx * h;
      L.vy -= DRAG * L.vy * h;
      L.roll += L.rollV * h;

      // --- YAW. It costs more to be dragged lengthwise than sideways, so a
      // link moving at an angle to itself gets turned until it is not. This
      // is the whole reason they end up lying across the shake without
      // anyone placing them there.
      const sp = Math.hypot(L.vx, L.vy);
      if (sp > 1e-4) {
        // torque toward "axis perpendicular to travel"
        const cross = (L.vx * uy - L.vy * ux) / sp; // sin of the mismatch
        const dot = (L.vx * ux + L.vy * uy) / sp;
        // SIGN. This drives the mismatch toward 90 degrees -- axis across
        // the direction of travel, which is the direction it can ROLL.
        // Inverted, it settles at 0 instead, dragging itself lengthwise
        // forever, the expensive state a real link leaves as soon as it can.
        L.w += YAW_GAIN * cross * dot * sp * h;
      }
      L.w -= YAW_DAMP * L.w * h;
      L.w = Math.max(-W_MAX, Math.min(W_MAX, L.w));
      L.th += L.w * h;

      L.x += L.vx * h;
      L.y += L.vy * h;
    }

    this._walls(_wall);
    this._collide();
  }

  // A link is a capsule, so it is its ENDS that hit the pan wall.
  //
  // And the wall is not a circle. Measured on the pan's baked floor, the
  // part you can SEE runs 1.28 pan-radii up from the centre and only 0.66
  // down -- a deep bowl viewed from in front hides its own near floor. A
  // circular limit therefore let links walk straight off the bottom of the
  // visible floor and out onto the bright rim, where the near wall chopped
  // them in half. So the boundary is squashed to match the floor that is
  // actually there. (The `wall` argument this takes is now unused -- SIDE/
  // UP/DOWN replaced it -- kept for call-site compatibility.)
  _walls(_wall) {
    for (const L of this.items) {
      const [ux, uy] = L.axis();
      for (const s of [-1.0, 1.0]) {
        const ex = L.x + ux * HALF_L * s, ey = L.y + uy * HALF_L * s;
        // normalise into a space where the reachable floor IS a circle
        const sy = ey < 0 ? UP : DOWN;
        const nxs = ex / SIDE, nys = ey / sy;
        const d = Math.hypot(nxs, nys);
        const lim = 1.0 - RAD / SIDE;
        if (d <= lim || d < 1e-9) continue;
        let nx = nxs / d / SIDE, ny = nys / d / sy;
        const nl = Math.hypot(nx, ny) || 1.0;
        nx /= nl;
        ny /= nl;
        const push = (d - lim) * SIDE;
        L.x -= nx * push;
        L.y -= ny * push;
        const vn = L.vx * nx + L.vy * ny;
        if (vn > 0) {
          L.vx -= (1 + BOUNCE) * vn * nx;
          L.vy -= (1 + BOUNCE) * vn * ny;
        }
        // hitting a wall with one end turns it -- that is a real torque
        L.w += (ux * ny - uy * nx) * push * 1.5;
      }
    }
  }

  // Capsule against capsule. Sausages in a pan spend most of their time
  // leaning on each other, and a pile that never pushes back is a pile of
  // sprites.
  _collide() {
    const n = this.items.length;
    for (let i = 0; i < n; i++) {
      const A = this.items[i];
      for (let j = i + 1; j < n; j++) {
        const B = this.items[j];
        const [pa, pb] = closestPoints(A, B);
        const dx = pb[0] - pa[0], dy = pb[1] - pa[1];
        const d = Math.hypot(dx, dy);
        if (d >= RAD * 2 || d < 1e-9) continue;
        const nx = dx / d, ny = dy / d;
        const overlap = RAD * 2 - d;
        A.x -= nx * overlap * 0.5;
        A.y -= ny * overlap * 0.5;
        B.x += nx * overlap * 0.5;
        B.y += ny * overlap * 0.5;
        const rv = (B.vx - A.vx) * nx + (B.vy - A.vy) * ny;
        if (rv < 0) {
          const imp = -(1 + BOUNCE) * rv * 0.5;
          A.vx -= imp * nx;
          A.vy -= imp * ny;
          B.vx += imp * nx;
          B.vy += imp * ny;
        }
        // off-centre contact turns them, which is how they end up lying
        // alongside each other instead of crossed. ONLY WITH THE IMPULSE:
        // this used to fire every frame two links touched, and a pile always
        // touches, so it pumped spin forever -- Ivy, Aug 28 2026: "Sausages are
        // displacing each other and chasing each other in circles."
        if (rv < 0) for (const [L, p, s] of [
          [A, pa, -1.0],
          [B, pb, 1.0],
        ]) {
          const [ux, uy] = L.axis();
          const arm = (p[0] - L.x) * ux + (p[1] - L.y) * uy;
          L.w += s * (nx * uy - ny * ux) * arm * Math.min(1.0, -rv * 0.25);
        }
      }
    }
  }
}
