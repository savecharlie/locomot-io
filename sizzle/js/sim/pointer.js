// Point at a pan. Tap it. Wiggle it. That is the whole scheme.
//
// Ported from pointer.py. Ivy: "what if it's just tap and wiggle on
// everything? on mobile you use a joystick to select and you wiggle the
// other to jostle and flip. on pc you use mouse over to select and click and
// drag to wiggle and flip if you do it fast... you touch the thing you want."
//
// This deletes `swap` -- the old scheme's bookkeeping verb -- because you
// POINT at what you want instead of holding a pair in your head. And a
// WIGGLE IS PAN VELOCITY: fast wiggle away = flip, same threshold, same
// physics, on every device (controller stick, mouse drag, or the one finger
// that both points and wiggles on glass). The cost, stated honestly: two
// pans can no longer move at once. Worth it, because the decisions were
// always serial.
//
// Device-agnostic on purpose: it takes a position in BUFFER pixels and a
// button state. Every platform's adapter is a few lines on top of this.
//
// Pure logic, no DOM: `pans` is an array of {hitX, y, frx, fry, locked}.
// hitX/y are the pan's actual on-screen centre (NOT a nominal layout value --
// see the "hit_x" note in diner.py: hit-testing against the wrong centre is
// the exact class of bug that killed input once already). frx/fry are the
// pan's own half-extents; locked pans are skipped entirely.

const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);

export class Pointer {
  // A drag has to travel before it stops being a tap, or every wiggle plates
  // the dish. In buffer pixels: about a third of a pan's width.
  // A THUMB IS NOT A MOUSE. 3 buffer pixels is about a millimetre of glass --
  // nobody's thumb holds still that well, so half her taps were being read
  // as tiny drags and doing nothing. 6 is still well under a pan's radius,
  // so a deliberate wiggle is never mistaken for a tap.
  static TAP_SLOP = 6.0;
  static TAP_MAX_S = 0.45;   // ...and a slow press is a hold, not a late tap
  static BIN_HOLD = 0.55;    // pulled toward you, at the wall, this long
  // Under DIRECT manipulation the pan is where the finger is, so this is no
  // longer a spring gain -- it is how many pan-units one buffer pixel of
  // drag is worth. 0.75 makes the pan travel about three quarters of the
  // distance the thumb does: enough that the pan clearly follows, damped
  // enough that a small screen still reaches the whole burner.
  static GAIN = 0.75;

  constructor() {
    this.focus = null;      // index of the pan under the pointer
    this.down = false;
    this.grab = null;       // index grabbed when the button went down
    this.p0 = null;         // [x, y] where it went down, buffer px
    this.tDown = 0.0;
    this.travel = 0.0;
    this.last = null;       // [x, y]
    this.tap = null;        // set for one frame when a tap completes
    // LEAN ON IT. Ivy: "long pressing should cook faster and hiss harder."
    // A press that goes nowhere was doing nothing at all until it was
    // released -- the one gesture on the glass that was still free.
    this.press = 0.0;       // seconds held still on a pan
    this.pressOn = null;    // ...and which pan
    this.vel = [0.0, 0.0];
  }

  // Which pan owns this point. Nearest centre wins, within reach.
  //
  // Deliberately NOT the pan's pixel mask: the handles overlap, the rims
  // nearly touch, and a player pointing at the gap between two pans means
  // the nearer one rather than nothing at all. A pointer that can land on
  // no target is a pointer that feels broken.
  //
  // AS GENEROUS AS THE NEIGHBOURS ALLOW. Ivy: "more of the area around the
  // pan should be controllable and it should be more forgiving and smart
  // about touches." A fixed radius cannot be both. Tight enough not to grab
  // the wrong pan on a crowded stove is far too mean on a single-file one
  // where the nearest neighbour is a hundred pixels away. So the reach is
  // computed PER PAN: take everything up to HALF THE DISTANCE to the
  // nearest other pan, capped so it never swallows the whole screen. On a
  // spread-out stove that is a huge target; on a tight one it shrinks
  // exactly as far as it has to and no further -- the largest area that
  // still cannot be the wrong answer.
  static hit(pans, x, y) {
    const live = [];
    for (let i = 0; i < pans.length; i++) {
      if (!pans[i].locked) live.push(i);
    }
    if (live.length === 0) return null;
    let best = null;
    let bd = 1e18;
    for (const i of live) {
      const p = pans[i];
      const rx = Math.max(p.frx, 1.0);
      const ry = Math.max(p.fry, 1.0);
      // how far to the nearest OTHER live pan, in this pan's own units
      let near = 1e9;
      for (const j of live) {
        if (j === i) continue;
        const q = pans[j];
        near = Math.min(near, Math.hypot((q.hitX - p.hitX) / rx, (q.y - p.y) / ry));
      }
      const reach = Math.min(3.4, Math.max(1.35, near * 0.5));
      const d = Math.hypot((x - p.hitX) / rx, (y - p.y) / ry) / reach;
      if (d < bd) { best = i; bd = d; }
    }
    return bd < 1.0 ? best : null;
  }

  // -> [focus, drive] where drive is the wiggle in pan-drive units, or null.
  update(pans, x, y, held, dt) {
    this.tap = null;
    const now = [Number(x), Number(y)];
    if (this.last === null) this.last = now;
    const idt = Math.max(dt, 1e-4);
    this.vel = [(now[0] - this.last[0]) / idt, (now[1] - this.last[1]) / idt];
    this.last = now;

    if (held && !this.down) {                       // press
      this.down = true;
      this.grab = Pointer.hit(pans, x, y);
      this.p0 = [now[0], now[1]];
      this.tDown = 0.0;
      this.travel = 0.0;
    } else if (held && this.down) {                  // drag
      this.tDown += dt;
      this.travel = Math.max(this.travel, Math.hypot(now[0] - this.p0[0], now[1] - this.p0[1]));
      // still on the same spot, past the point where it could be a tap:
      // this is somebody leaning on the burner.
      if (this.travel < Pointer.TAP_SLOP * 1.6 && this.tDown > Pointer.TAP_MAX_S) {
        this.press = this.tDown - Pointer.TAP_MAX_S;
        this.pressOn = this.grab;
      } else {
        this.press = 0.0;
        this.pressOn = null;
      }
    } else if (!held && this.down) {                 // release
      this.down = false;
      this.press = 0.0;
      this.pressOn = null;
      if (this.travel < Pointer.TAP_SLOP && this.tDown < Pointer.TAP_MAX_S) {
        this.tap = this.grab;
      }
      this.grab = null;
    }

    // ...and hovering selects NOTHING. Only a finger actually down on a pan
    // picks it up; a mouse merely passing over the stove should not be
    // dragging things around, and on glass there is no hover at all.
    this.focus = this.down ? this.grab : null;
    if (this.grab === null || !this.down) return [this.focus, null];

    // THE WIGGLE IS THE PAN'S DRIVE. Offset from where the drag started, so
    // the pan tracks the hand rather than jumping to the cursor -- and the
    // velocity that comes out the other side is what the flip reads.
    // GAIN LOW ENOUGH THAT A SLOW DRAG CANNOT SATURATE. At 0.9 a mere 6px of
    // travel hit full deflection, so the pan's spring yanked at full force
    // however slowly the hand had moved. At 0.36 (now 0.75 with a wider
    // clamp) full deflection needs real travel, so a slow drag walks the pan
    // across and a fast one arrives with speed -- the velocity that reaches
    // the flip detector is then the hand's, which is the whole idea.
    const dx = now[0] - this.p0[0];
    const dy = now[1] - this.p0[1];
    return [this.focus, [clamp(dx * Pointer.GAIN, -9.0, 9.0), clamp(dy * Pointer.GAIN, -9.0, 9.0)]];
  }
}

// ---------------------------------------------------------------- gesture
//
// The rest of this file is the client-side gesture logic from serve.py's
// embedded page (`toBuf`, `nearPan`, `function on(e, held)`). It decides
// whether a touch on bare range should PAN a burner or SCROLL the stove --
// a much cheaper, approximate hit-test than Pointer.hit() above, run against
// the small {x,y} pan list the server pushes down, because the page doesn't
// have frx/fry/locked to do it properly.
//
// TWO OUTAGES ARE RECORDED HERE and both reasons matter:
//
// (1) DECIDE AT TOUCH-DOWN, THEN COMMIT. The original bug checked
// `downOnPan` BEFORE ever setting it, so the very first touch of every
// gesture looked like bare range, took the scroll branch, and returned
// without sending anything -- "i can't click anything," nothing reached the
// game at all. The kind of gesture is decided ONCE, on the press, and never
// revisited -- otherwise a wiggle could turn into a scroll halfway through
// the one gesture the whole game is built on.
//
// (2) THE CLIENT DOES NOT DECIDE WHETHER THE GAME HEARS YOU. This used to
// gate sending the touch behind nearPan() -- a hit-test reimplemented in the
// page against a stale copy of the pan positions, hardcoded radii, in a
// coordinate space reconstructed from the scroll offset. When any one of
// those was off, the branch fell to 'scroll' and NOTHING was sent, so the
// game looked alive and answered nothing -- the second input outage this one
// function caused. pointer.py (Pointer.hit above) owns real hit-testing; it
// has the real pan positions and the adaptive radius. nearPan() survives for
// ONE job it is allowed to be approximate about: deciding whether this drag
// should ALSO scroll the range. Guessing wrong there costs an awkward
// scroll. Guessing wrong about whether to speak costs the whole game. So
// GestureTracker.onEvent below always returns a `send` action on the press
// and on every drag/release -- never gated on nearPan's guess.

// Buffer-pixel coordinates of a raw client (screen) point, given the video
// element's CSS bounding rect and the logical buffer size (FW x H).
export function toBuf(clientX, clientY, rectLeft, rectTop, rectWidth, rectHeight, FW, H) {
  return {
    x: ((clientX - rectLeft) / rectWidth) * FW,
    y: ((clientY - rectTop) / rectHeight) * H,
  };
}

// A cheap, approximate "is this near any pan" used ONLY to pick pan-vs-scroll
// at touch-down. `pans` is the small [{x,y}] list the server pushes down (not
// Pointer's richer pan objects). `by` is in window coordinates, `pans` are in
// stove coordinates, so the scroll offset has to come off one of them or
// nothing is ever near a pan.
export function nearPan(bx, by, pans, scrollY) {
  for (const p of pans) {
    const dx = (bx - p.x) / 30;
    const dy = (by + scrollY - p.y) / 19;
    if (dx * dx + dy * dy < 1.7) return true;
  }
  return false;
}

// SCROLLING THE STOVE. A drag that starts on bare range scrolls; a drag that
// starts on a PAN moves that pan. Deciding it at touch-DOWN and not letting
// it change afterwards is what stops a wiggle from turning into a scroll
// halfway through.
export class GestureTracker {
  constructor() {
    this.gesture = null;    // null | 'pan' | 'scroll'
    this.sy0 = 0;
    this.s0 = 0;
    this.sx0 = 0;
    this.swiped = false;
  }

  // held: is the pointer/finger currently down.
  // bx, by: this event's point in buffer pixels (from toBuf).
  // clientX, clientY: the same point in raw screen pixels -- the swipe
  //   threshold below is deliberately in screen pixels, same as the
  //   original, not buffer space.
  // pans: the server's [{x,y}] list, for nearPan.
  // scrollY: the CURRENT scroll offset (before this event).
  //
  // Returns what the DOM wiring layer must do:
  //   send        -- {x, y, held} to forward to the server, or null to send
  //                  nothing (only on the swipe-open-shop branch).
  //   openShop    -- true/false to open the shop from that side, or null.
  //   vibrate     -- ms to buzz, or null.
  //   scrollGesture -- true if this drag should also scroll; the wiring
  //                  layer computes the new scrollY itself (via
  //                  scrollDelta/clampScroll below) because that needs the
  //                  DOM rect height this module doesn't touch.
  onEvent(held, bx, by, clientX, clientY, pans, scrollY) {
    if (held && this.gesture === null) {              // the press: decide now
      this.gesture = nearPan(bx, by, pans, scrollY) ? 'pan' : 'scroll';
      this.sy0 = clientY;
      this.s0 = scrollY;
      this.sx0 = clientX;
      this.swiped = false;
      return { send: { x: bx, y: by, held: true }, openShop: null, vibrate: null, scrollGesture: false };
    }
    // A HORIZONTAL DRAG ON BARE RANGE GOES TO THE SHELF. Only on bare range
    // -- a drag that started on a pan is you moving that pan, and having the
    // shop fly in mid-flip would be the worst possible interruption.
    if (held && this.gesture === 'scroll' && !this.swiped) {
      const dx = clientX - this.sx0;
      const dy = Math.abs(clientY - this.sy0);
      if (Math.abs(dx) > 46 && Math.abs(dx) > dy * 1.7) {
        this.swiped = true;
        return { send: null, openShop: dx < 0, vibrate: 12, scrollGesture: false };
      }
    }
    if (!held) {                                       // the release
      const action = { send: { x: bx, y: by, held: false }, openShop: null, vibrate: null, scrollGesture: false };
      this.gesture = null;
      this.sy0 = 0;
      return action;
    }
    return {
      send: { x: bx, y: by, held: true },
      openShop: null,
      vibrate: null,
      scrollGesture: this.gesture === 'scroll',
    };
  }
}

// The new scroll value for a 'scroll' gesture drag, before clamping.
// vScale is H / rectHeight (buffer pixels per CSS pixel of the video rect) --
// computed by the DOM wiring layer, since only it knows the rect.
export function scrollDelta(s0, sy0, clientY, vScale) {
  return s0 + (sy0 - clientY) * vScale;
}

// It only scrolls as far as the last pan you own.
export function clampScroll(v, scrollMax) {
  return Math.max(0, Math.min(scrollMax, v));
}
