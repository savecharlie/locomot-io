// HOLLANDAISE, THE PICTURE. A liquid has no silhouette of its own -- the mask
// is the pot's floor (sketch/CAIRN.md, the gravy note) -- so the material fills
// the floor out to the sauce's level and reads the sim for what it looks like:
// a whisked emulsion is a smooth pale-yellow gloss with a swirl in it; still,
// it skins (matte, duller); broken, it SEPARATES -- a noise field thresholded by
// the coherence: oil pools where the field is high, curds where it is higher.
import { clamp } from '../buf.js';

const EMUL = [250, 224, 150], SKIN = [232, 204, 126], OIL = [242, 192, 62], CURD = [246, 236, 202], BUTTER = [246, 208, 96];
const mix = (a, b, k) => [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k, a[2] + (b[2] - a[2]) * k];
const hash = (x, y, s) => { const v = Math.sin(x * 12.9898 + y * 78.233 + s * 0.618) * 43758.5453; return v - Math.floor(v); };
function noise(x, y, s) {                       // two octaves of smooth value noise
  const f = (px, py) => { const i = Math.floor(px), j = Math.floor(py), a = px - i, b = py - j;
    const u = a * a * (3 - 2 * a), v = b * b * (3 - 2 * b);
    return (hash(i, j, s) * (1 - u) + hash(i + 1, j, s) * u) * (1 - v) + (hash(i, j + 1, s) * (1 - u) + hash(i + 1, j + 1, s) * u) * v; };
  return 0.65 * f(x, y) + 0.35 * f(x * 2.3 + 7, y * 2.3 + 3);
}

/** paint the sauce into M over the pot's floor: (cx, cy) the floor's centre,
 *  (rx, ry) its half-axes; sauce = the Sauce; container = the floor mask */
export function material(M, cx, cy, rx, ry, sauce, seed, container) {
  const S = sauce; if (!S || S.V < 0.03) return false;
  const level = Math.sqrt(clamp(S.V / 0.55, 0, 1));          // how far out it reaches
  const x0 = Math.max(0, Math.floor(cx - rx - 1)), x1 = Math.min(M.w - 1, Math.ceil(cx + rx + 1));
  const y0 = Math.max(0, Math.floor(cy - ry - 1)), y1 = Math.min(M.h - 1, Math.ceil(cy + ry + 1));
  const br = 1 - clamp((S.C - 0.25) / 0.75, 0, 1);            // how far gone the emulsion is
  let any = false;
  for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
    const i = y * M.w + x;
    if (container && !container[i]) continue;
    const X = (x - cx) / rx, Y = (y - cy) / ry, r = Math.hypot(X, Y);
    if (r > level) continue;
    const th = Math.atan2(Y, X);
    // the swirl: while the whisk is in it the surface ripples round the centre
    const ripple = S.W * 0.35 * Math.sin(th * 3 + r * 6 - S.phase * 4);
    let col = EMUL, rough = 0.14 + 0.5 * S.skin;
    if (S.skin > 0.1) col = mix(EMUL, SKIN, S.skin * (0.6 + 0.4 * noise(x * 0.35, y * 0.35, seed)));
    if (br > 0) {                                                 // SEPARATION
      const n = noise(x * 0.28 + S.phase, y * 0.28, seed + 3);
      if (n > 1 - br * 0.9) { col = CURD; rough = 0.7; }
      else if (n > 1 - br * 1.4) { col = OIL; rough = 0.06; }
    }
    if (S.pooled > 0.05 && r > level - 0.35 && noise(x * 0.4, y * 0.4, seed + 9) > 1 - S.pooled * 0.8) { col = BUTTER; rough = 0.05; }
    M.mask[i] = 1; any = true;
    M.alb[i * 3] = col[0]; M.alb[i * 3 + 1] = col[1]; M.alb[i * 3 + 2] = col[2];
    M.hgt[i] = 0.4 + ripple + (col === CURD ? 0.5 : 0);
    M.rough[i] = rough;
  }
  return any;
}
