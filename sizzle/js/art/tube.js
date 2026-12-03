import { rng, clamp } from '../buf.js';

// Real tubes.
//
// A rolling sausage cannot be faked by sliding a highlight up and down. The
// browning lives ON THE SURFACE, so rolling has to carry a browned patch over
// the far side and bring it back -- and a 2D shine has no far side.
//
// So: solve the cylinder. For every pixel, find the point on the tube it
// sees, get that point's angle around the axis, and rotate that angle by the
// roll before sampling the surface. The shading is N.L on the real normal.
// The browning is a texture in (along, around) coordinates, which is what
// makes it turn with the meat.

// numpy (and Python's round()) round half-to-even; JS's Math.round rounds
// half away from zero. The band quantization below hits exact .5 boundaries
// often enough (integer light-band edges) that the difference matters.
function npRound(x) {
  const f = Math.floor(x);
  const diff = x - f;
  if (diff < 0.5) return f;
  if (diff > 0.5) return f + 1;
  return f % 2 === 0 ? f : f + 1;
}

function normalize3(v) {
  const n = Math.hypot(v[0], v[1], v[2]);
  return [v[0] / n, v[1] / n, v[2] / n];
}

export const LIGHT = normalize3([-0.55, -0.62, 0.56]);
export const HALF = normalize3([LIGHT[0], LIGHT[1], LIGHT[2] + 1.0]);

export const RAW_COL = [236.0, 168.0, 166.0]; // pink
export const COOK_COL = [146.0, 86.0, 50.0];
export const BROWN_COL = [88.0, 46.0, 24.0];

// Uneven browning, in the tube's own coordinates: along x around.
// `nr` rows index the angle around the tube, `na` columns index the position
// along it -- matches TEX.shape == (nr, na) in the Python.
export function texture(seed = 3, na = 48, nr = 32) {
  const r = rng(seed);
  const raw = new Float64Array(nr * na);
  for (let i = 0; i < nr * na; i++) raw[i] = r();
  const at = (y, x) => {
    const yy = ((y % nr) + nr) % nr;
    const xx = ((x % na) + na) % na;
    return raw[yy * na + xx];
  };
  // smooth it just enough to be blotches rather than static -- too much and
  // the pattern is mush and the roll becomes invisible
  const smoothed = new Float64Array(nr * na);
  for (let y = 0; y < nr; y++) {
    for (let x = 0; x < na; x++) {
      smoothed[y * na + x] =
        (at(y, x) + at(y - 1, x) + at(y + 1, x) + at(y, x - 1) + at(y, x + 1)) /
        5.0;
    }
  }
  let min = Infinity, max = -Infinity;
  for (const v of smoothed) {
    if (v < min) min = v;
    if (v > max) max = v;
  }
  const ptp = max - min;
  const data = new Float64Array(nr * na);
  for (let i = 0; i < nr * na; i++) data[i] = (smoothed[i] - min) / (ptp + 1e-9);
  return { data, nr, na };
}

export const TEX = texture();

// The per-pixel math draw() uses, pulled out so it can be tested against a
// single point instead of a whole rendered image. `dx`/`dy` are offsets from
// the link's centre in SCREEN space (dy already squashed, as draw() receives
// it); this undoes the squash itself, exactly like the Python.
export function shadeAt(dx, dy, L, r, angDeg, roll, setness, brownness, {
  squash = 0.62,
  tex = TEX,
} = {}) {
  const rad = (angDeg * Math.PI) / 180;
  const ca = Math.cos(rad), sa = Math.sin(rad);
  const ddy = dy / squash; // undo the viewing squash
  const along = dx * ca + ddy * sa; // position along the axis
  const perp = -dx * sa + ddy * ca; // distance from the axis
  const on = Math.abs(along) <= L / 2 && Math.abs(perp) <= r;

  // the visible surface: phi is the angle around the tube, 0 = facing us
  const s = clamp(perp / r, -1, 1);
  const phi = Math.asin(s);
  const nz = Math.cos(phi); // toward the camera
  // surface normal in screen space
  const nx = -sa * s;
  const ny = ca * s;
  const ndl = clamp(nx * LIGHT[0] + ny * LIGHT[1] + nz * LIGHT[2], 0, 1);
  const spec = clamp(nx * HALF[0] + ny * HALF[1] + nz * HALF[2], 0, 1) ** 14;

  // THE POINT: the surface's own angle, rotated by the roll. A browned patch
  // goes over the far side and comes back.
  const phiMat = ((phi + roll) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI);
  let ai = Math.trunc((along / L + 0.5) * (tex.na - 1));
  ai = Math.min(Math.max(ai, 0), tex.na - 1);
  let ri = Math.trunc((phiMat / (2 * Math.PI)) * (tex.nr - 1));
  ri = Math.min(Math.max(ri, 0), tex.nr - 1);
  const patch = tex.data[ri * tex.na + ai];

  const cook = clamp(setness, 0, 1);
  const brn = clamp(brownness, 0, 1);
  const base = [
    RAW_COL[0] * (1 - cook) + COOK_COL[0] * cook,
    RAW_COL[1] * (1 - cook) + COOK_COL[1] * cook,
    RAW_COL[2] * (1 - cook) + COOK_COL[2] * cook,
  ];
  const amt = clamp((patch - 0.42) * (1.1 + 2.6 * brn) + 0.18 * brn, 0, 1);
  let col = [
    base[0] * (1 - amt) + BROWN_COL[0] * amt,
    base[1] * (1 - amt) + BROWN_COL[1] * amt,
    base[2] * (1 - amt) + BROWN_COL[2] * amt,
  ];

  // BAND the shading. A smooth cylinder gradient is a render; pixel art is
  // sculpted into flat value steps with a deliberate highlight. At the size
  // these are actually drawn (about 15px long, 5 tall) there is no room for
  // five value bands and a specular -- three bands, and a highlight that is a
  // few pixels rather than a stripe down the whole link. Round to the
  // nearest band (floor() sent a low N.L to band zero, nearly black, and the
  // links read as burnt logs) and put a real floor under the shadow side.
  let lit = 0.3 + 0.7 * ndl;
  lit = npRound(lit * 2.5) / 2.5;
  lit = 0.46 + 0.54 * lit;
  let out = [col[0] * lit, col[1] * lit, col[2] * lit];
  const hot = spec > 0.58;
  if (hot) {
    out = [
      out[0] * 0.45 + 255.0 * 0.55,
      out[1] * 0.45 + 238.0 * 0.55,
      out[2] * 0.45 + 214.0 * 0.55,
    ];
  }
  const hotter = spec > 0.82;
  if (hotter) out = [255.0, 248.0, 236.0];
  // the very ends are the browned cut faces
  const endish = Math.abs(along) > L / 2 - r * 0.8;
  if (endish) out = [out[0] * 0.72, out[1] * 0.72, out[2] * 0.72];

  // `.astype(int)` in the Python TRUNCATES (toward zero) after the clip, it
  // does not round -- match that exactly, since the buffer write afterward
  // would otherwise round instead and read a handful of values off.
  const color = [
    Math.trunc(clamp(out[0], 0, 255)),
    Math.trunc(clamp(out[1], 0, 255)),
    Math.trunc(clamp(out[2], 0, 255)),
  ];
  // `albedo` is the surface's own colour before any light -- the material path
  // (dish.sausage.material) lights it with the room instead of LIGHT above
  return { on, phi, phiMat, nz, nx, ny, ndl, spec, ai, ri, patch, amt, lit, color, albedo: col, endish };
}

// Render one link. `squash` foreshortens the tube vertically, because we are
// looking down at the pan rather than straight along it.
export function draw(img, cx, cy, L, r, angDeg, roll, setness, brownness, squash = 0.62, tex = TEX) {
  const W = img.w, H = img.h;
  const x0 = Math.max(0, Math.trunc(cx - L * 0.6 - r * 2));
  const x1 = Math.min(W, Math.trunc(cx + L * 0.6 + r * 2));
  const y0 = Math.max(0, Math.trunc(cy - L * 0.6 - r * 2));
  const y1 = Math.min(H, Math.trunc(cy + L * 0.6 + r * 2));
  if (x1 <= x0 || y1 <= y0) return;

  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) {
      const dx = x - cx, dy = y - cy;
      const s = shadeAt(dx, dy, L, r, angDeg, roll, setness, brownness, { squash, tex });
      if (!s.on) continue;
      const i = (y * W + x) * 4;
      img.px[i] = s.color[0];
      img.px[i + 1] = s.color[1];
      img.px[i + 2] = s.color[2];
      img.px[i + 3] = 255;
    }
  }
}
