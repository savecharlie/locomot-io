// WHAT THE SURFACE IS DOING, LOOKED UP RATHER THAN SOLVED.
//
// HANDOFF_ANDROID.md's one rule: "BAKE, DO NOT SIMULATE. Every generator here is
// an OFFLINE tool... Nothing raymarches, distance-transforms or k-means on a
// phone." substance.cook() is a 1-D finite-difference solver over 41 nodes with
// a stability-limited timestep, and none of it belongs here.
//
// What the game needs live is two numbers: how hot the surface is and how dry.
// Everything else the browning law wants is a constant of the food. So the
// solver was swept offline (tools/bake_substance.py) and this samples it.
//
// The law itself IS live, because it is cheap and because the sausage needs it
// per angle -- see below.
import { SUB } from './substance_data.js';

const R_GAS = 8.314;

/** The surface node at (pan temperature, seconds). Bilinear, and the time axis
 *  is NOT uniform -- it is cubed, because the whole wet phase happens in the
 *  first few seconds and a linear grid erases it. */
export function surface(dish, panC, seconds) {
  const f = SUB.food[dish];
  if (!f) return null;
  const P = SUB.pans;
  let pi = 0;
  while (pi < P.length - 2 && panC > P[pi + 1]) pi++;
  const pf = Math.max(0, Math.min(1, (panC - P[pi]) / (P[pi + 1] - P[pi])));
  const t = SUB.t;
  const s = Math.max(0, Math.min(SUB.secs, seconds));
  let ti = 0;
  while (ti < t.length - 2 && s > t[ti + 1]) ti++;
  const tf = Math.max(0, Math.min(1, (s - t[ti]) / Math.max(1e-9, t[ti + 1] - t[ti])));
  const mix = (g) => (g[pi][ti] * (1 - tf) + g[pi][ti + 1] * tf) * (1 - pf) +
                     (g[pi + 1][ti] * (1 - tf) + g[pi + 1][ti + 1] * tf) * pf;
  return { T: mix(f.T), aw: mix(f.aw) };
}

/**
 * The Maillard rate. Arrhenius in temperature, first order in EACH reactant,
 * and a HUMP in water activity peaking at 0.70 -- not at zero. Drier is not
 * simply better, and that is one of the numbers the handoff says not to round.
 *
 * Ported verbatim from substance.py:142, including the calibration note that
 * matters more than the constants: A and Ea were fixed against ONE observable
 * anchor -- bread in a 200 C pan is well toasted in about two and a half
 * minutes -- and every other food is a prediction off that anchor, not a knob.
 *
 * `conc` enters SQUARED because both reactants concentrate as the surface
 * dries. substance.py records that v1 used sqrt(sugar) instead, "which was
 * never justified and which squashed beef's 0.2% sugar and bread's 3.0% to
 * within 1.6x of each other -- the single thing most responsible for beef
 * browning like toast."
 */
export function maillard(dish, T_c, aw, conc = 1.0, brown = 1.0) {
  const f = SUB.food[dish];
  if (!f) return 0;
  const T = T_c + 273.15;
  const A = 7.4e10, Ea = 1.05e5;
  const kT = A * Math.exp(-Ea / (R_GAS * T));
  const hump = Math.exp(-Math.pow((aw - 0.70) / 0.30, 2));
  return kT * brown * f.p * f.sugar * conc * conc * hump;
}

/** Both at once, for the common case. */
export function brownRate(dish, panC, seconds) {
  const s = surface(dish, panC, seconds);
  if (!s) return 0;
  return maillard(dish, s.T, s.aw);
}
