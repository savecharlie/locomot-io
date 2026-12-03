// A deferred renderer for the stove.
//
// Ivy: "we need a lighting engine. Local color, cast color, glowiness/
// brightness. albedo. Etc. every surface is one we can make a 3d model of and
// calculate the relative position of. Nothing should just BE a color."
//
// TWO PASSES.
//
//   1. G-BUFFER. Anything that MOVES draws its geometry and material into an
//      offscreen buffer: world-space normal, world height, a mask. No colour,
//      no light. The pan is a rasterised 9,368-triangle mesh; what ships is its
//      normal at every pixel, not a picture of it.
//
//   2. LIGHTING. One fullscreen pass over the whole stove. Where the G-buffer
//      is empty the pixel is range top, and the range top is STATIC geometry --
//      so its lighting was solved exactly offline and arrives as
//      `ambient + SUM_k amp_k * response_k`, which is valid because shading is
//      linear in a light's power (measured: 2*shade(1) vs shade(2) agree to
//      9.5e-07). Where the G-buffer is full the pixel is shaded live against
//      the same lights, the same room dome and the same constants.
//
// Then the tonemap and the eight-colour palette run ONCE, over everything. That
// is the part that could not be done before: pans were separate PNGs quantised
// at bake time, so the range and the things standing on it were dithered in two
// different passes against two different neighbourhoods. One palette pass over
// the composited frame is the thing that makes it look like one picture.
//
// WHY THE HEIGHT CHANNEL IS ENOUGH. The camera is a fixed oblique at
// asin(0.58); given Z the world point is recovered exactly by inverting the
// projection, so no position buffer is shipped. Checked against the
// rasteriser's own interpolated positions: 0.401px max, all of it the residual
// of box-filtering curved geometry across a 6x6 supersample.
import { GW, GH, MOUTH } from './sim/flame.js';
import {LIGHTING} from './gl/shade.glsl.js';

const QUAD_VS = `#version 300 es
uniform vec4 rect;      // x, y, w, h in stove pixels, y down from the top
uniform vec2 res;
out vec2 vUv;
void main() {
  vec2 c = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);   // 0,0 2,0 0,2
  vUv = c;
  vec2 px = rect.xy + c * rect.zw;
  vec2 ndc = vec2(px.x / res.x * 2.0 - 1.0, 1.0 - px.y / res.y * 2.0);
  gl_Position = vec4(ndc, 0.0, 1.0);
}`;

const GBUF_FS = `#version 300 es
precision highp float;
uniform sampler2D nTex;     // world normal, encoded n*0.5+0.5, alpha = mask
uniform sampler2D hTex;     // world height, r channel, alpha = mask
uniform vec2 zLocal;        // this sprite's own height encoding
uniform vec2 zGlobal;       // the one the lighting pass will decode with
// THE MATERIAL IS PER PIXEL, NOT PER PASS. rough, metal for THIS sprite --
// written into the G-buffer so the light pass reads what each pan is made of
// right now, instead of one panMat for every pan on the stove. This is what
// lets pan.grease (mass that left the food, ATTRIBUTES.md) reach the picture:
// a greasy pan is more mirror than a dry one, per pan, live.
uniform vec3 mat;           // rough, metal, season
// LOCAL COLOUR, PER PIXEL. Ivy: "why aren't we giving it a local color and
// then lighting it with our light? ... Everything gets every quality in a
// matrix." A sprite either carries its own albedo texture (food) or a constant
// (the pan's steel); either way it lands in gA and the light pass shades it
// like everything else. Nothing is composited over the lit frame any more.
uniform sampler2D aTex;
uniform vec3 aConst;
uniform int useATex;
// ROUGHNESS, PER PIXEL. The fat on a rasher goes matte -> glassy while the
// lean beside it goes the other way; one number per sprite cannot say that.
// r channel of mTex, 0..1; metal and season stay the sprite's.
uniform sampler2D mTex;
uniform int useMTex;
in vec2 vUv;
layout(location = 0) out vec4 outN;
layout(location = 1) out vec4 outH;
layout(location = 2) out vec4 outM;
layout(location = 3) out vec4 outA;
void main() {
  vec4 n = texture(nTex, vUv);
  // The quad is drawn as one oversized triangle, so most of it lands outside
  // the sprite; CLAMP_TO_EDGE puts transparent border texels there and this
  // discards them. No pan here means the range shows through, which is the
  // whole point of a G-buffer with a mask instead of a composited picture.
  if (n.a < 0.5) discard;
  vec4 hs = texture(hTex, vUv);
  float z = hs.r * (zLocal.y - zLocal.x) + zLocal.x;
  outN = vec4(n.rgb, 1.0);
  // Re-encoded into ONE range shared by every sprite, so the lighting pass has
  // a single decode and two pans with different height extents cannot disagree
  // about what a stored 0.5 means.
  // CARRY THE OCCLUSION THROUGH. This wrote zeros into g and b, so every pan
  // pixel reached the lighting pass with vis = 0 and ao = 0 and got multiplied
  // to nothing: 2,964 pixels of a single colour, the darkest entry in the ramp.
  // Ivy, looking at it: "its a shadow." It was one, literally -- the pan was
  // being multiplied by zero visibility.
  outH = vec4(clamp((z - zGlobal.x) / max(zGlobal.y - zGlobal.x, 1e-6), 0.0, 1.0),
              hs.g, hs.b, hs.a);
  outM = vec4(useMTex == 1 ? texture(mTex, vUv).r : mat.x, mat.y, mat.z, 1.0);
  outA = vec4(useATex == 1 ? texture(aTex, vUv).rgb : aConst, 1.0);
}`;

const FULL_VS = `#version 300 es
void main() {
  vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}`;

function lightFS(n, ramp, man) {
  const P = ramp.map((c, i) => `const vec3 P${i} = vec3(${(c[0] / 255).toFixed(5)},${(c[1] / 255).toFixed(5)},${(c[2] / 255).toFixed(5)});`).join('\n');
  const Lm = ramp.map((c, i) => `const float L${i} = ${((0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]) / 255).toFixed(5)};`).join('\n');
  let taps = '';
  for (let i = 0; i < n; i++) {
    taps += `    c += amp[${i}] * dec(texture(lm${i}, tuv).rgb, sc[${i}]);\n`;
    // THE CROWN, COLOURED BY STOP. Ivy: "need color. Blue and the a bright
    // white glow." amp is the burner's share of the line: 1.0 at rest, up to
    // CRANK_MAX 2.6 cranked. Low (soot-tipped) fades out past 1.0, med (Swan
    // blue) peaks at 1.8, high (driven white) arrives by 2.6. The shapes are
    // the texture's three channels; the colours are the chemistry's.
    taps += `    { vec3 s = texture(crA, vec2(tuv.x, (tuv.y + ${i}.0) / ${n}.0)).rgb; s = s * s * crs[${i}];
      float a = amp[${i}];
      float wl = clamp(1.0 - (a - 1.0) / 0.8, 0.0, 1.0) * clamp(a / 0.3, 0.0, 1.0);
      float wm = clamp(1.0 - abs(a - 1.8) / 0.8, 0.0, 1.0);
      float wh = clamp((a - 1.8) / 0.8, 0.0, 1.0);
      fl += s.r * wl * crLow + s.g * wm * crMed + s.b * wh * crHigh; }\n`;
  }
  let fireLm = 'vec3 fireLm(int k, vec2 tuv) {\n';
  for (let i = 0; i < n; i++) fireLm += `  if (k == ${i}) return dec(texture(lm${i}, tuv).rgb, sc[${i}]);\n`;
  fireLm += '  return vec3(0.0);\n}\n';
  let search = '';
  for (let i = 0; i < ramp.length; i++)
    // VALUE ONLY. The ramp is eight steps of brightness; the hue is whatever
    // the material's local colour and the light made it. Ivy, Aug 27 2026:
    // "the point is it gets compressed by the lighting now" -- a nearest-COLOUR
    // search snapped a lit egg white to steel grey, because steel is all the
    // ramp knows. Now a cream egg stays cream at the steel's brightness step.
    search += `  { float e = abs(lum - L${i});
    if (e < b0) { b1 = b0; i1 = i0; b0 = e; i0 = ${i}; }
    else if (e < b1) { b1 = e; i1 = ${i}; } }\n`;
  let pick = '';
  // STEEL SNAPS, FOOD KEEPS ITS HUE. Each ramp entry is the steel's own colour
  // at that step, so a pixel whose chromaticity is the steel's lands on the
  // entry exactly (the range does not move); a pixel whose colour is far
  // from steel at that step -- an egg -- keeps its lit hue at the step's
  // brightness. Near black there is no hue to keep, so it snaps too.
  for (let i = 0; i < ramp.length; i++) pick += `  if (idx == ${i}) { vec3 keep = c * (L${i} / max(lum, 1e-4));
    float d = length(c / max(lum, 1e-4) - P${i} / L${i});
    float k = smoothstep(0.12, 0.45, d) * smoothstep(0.0, L0 * 0.8, lum);
    outc = mix(P${i}, keep, k); }\n`;
  const NB = Math.max(n, 1);
  return `#version 300 es
precision highp float;
${LIGHTING}
uniform sampler2D ambT;
${Array.from({length: n}, (_, i) => `uniform sampler2D lm${i};`).join('\n')}
uniform sampler2D gN;
uniform sampler2D gH;
uniform sampler2D gM;            // rough, metal per pixel (pans)
uniform sampler2D gA;            // albedo per pixel, sRGB, from the sprite pass
uniform float amp[${NB}];
uniform float fireAmp[${NB}];      // a PAN FIRE on burner k, 0..1 (pan.fire)
uniform float tNow;                // seconds, for the flicker
uniform float sc[${NB}];
uniform sampler2D crA;             // the six crowns, one atlas, stacked
uniform sampler2D fireT;           // the pan fires' heat fields, GW x (GH*NB), r = T
uniform float crs[${NB}];
uniform vec3 crLow, crMed, crHigh;   // the three stops' colours, linear, from light.json
uniform vec3  bpos[${NB}];       // burner centre, world
uniform float brad[${NB}];       // burner radius, world
uniform float ambScale;
uniform int dbg;                 // 0 picture; 1 albedo; 2 normal; 3 lit colour before palette; 4 rough/metal
uniform vec2 res;
uniform vec2 zRange;
uniform vec3 panAlbedo;
uniform vec2 panMat0;            // rough, metal -- the default
uniform float PAN_LIFT;
out vec4 fragColor;
${P}
${Lm}
const int BAY[16] = int[16](0,8,2,10,12,4,14,6,3,11,1,9,15,7,13,5);
const vec3 DUP = vec3(${man.dome_up.map(v => v.toFixed(5)).join(',')});
const vec3 DHZ = vec3(${man.dome_hz.map(v => v.toFixed(5)).join(',')});
const vec3 DDN = vec3(${man.dome_dn.map(v => v.toFixed(5)).join(',')});
const vec3 FLAME = vec3(${man.flame.map(v => v.toFixed(6)).join(',')});
// A GREASE FIRE. Studied (Aug 28 2026) off a Navy grease-fire demonstration
// photograph and fire.py's two rules: a real one is ONE COLUMN off the pan,
// three pan-widths tall, torn at every edge by turbulence; the CORE is blown to
// white, most of the body is pale soot-yellow (optically thick, 1600-1800 K),
// and orange-to-red is only a thin FRINGE. Ivy: "the flames are cartoon. They
// need transparency and emissivity that affects everything else" / "it just
// looks a bit red." The first attempt had that inverted -- all fringe, no core
// -- at radiance 0.9 while the crowns sit at 12-19 against a tonemap white of
// 3.2, and was rooted above the top of the screen by a dropped (H-1) term.
// So: emission in linear light before the tonemap (translucent -- the pan and
// the grease show through the base), colour desaturating with density (the
// tonemap keeps chroma, so a saturated orange never blows out on its own),
// core radiance in the crowns' range, and a LIGHT at the pan below.
const float FIELD_ASPECT = ${(GH / GW).toFixed(4)};   // sim/flame.js grid, tall
const float FIELD_MOUTH = ${MOUTH.toFixed(4)};        // the pan's mouth, as a fraction down the field
const vec3 FIRE_FRINGE = vec3(1.00000,0.10688,0.00000);   // planck 1000 K
const vec3 FIRE_BODY = vec3(1.00000,0.22453,0.00000);     // planck 1600 K
const vec3 FIRE_CORE = vec3(1.00000,0.52000,0.12000);     // 1800 K blown toward a cream yellow, never grey
// fire.py's _tongue, in GLSL: a TEARDROP, root at the origin, axis ax, length L,
// root half-width w -- widest a third of the way up, pinching to the tip, 0.6 px
// soft edge. Returns (t along, prof across).
// THE PAN FIRE, READ OFF A FLUID (sim/flame.js). Ivy: "looks like candy corn.
// Solid not see thru. Freezes once big ... can you treat it like a fluid?" The
// heat field T covers a square 2.8 pan-radii a side centred on the mouth; the
// colour is the temperature (1000 K fringe, 1600 K body, cream core -- the low
// stop's soot chemistry taken all the way) and the ALPHA is the density, so
// the pan and the smoke show through it. Returns rgb radiance, a = coverage.
// the fluid's three scalars at screen px sp for burner k: r heat, g steam, b smoke
vec4 fieldAt(int k, vec2 sp) {
  vec2 c0 = vec2(bpos[k].x, (res.y - 1.0) - bpos[k].y * 0.58 - PAN_LIFT * 0.81462);
  float R = brad[k] * 0.9, Sw = 2.8 * R, Sh = Sw * FIELD_ASPECT;
  vec2 g = vec2((sp.x - (c0.x - 0.5 * Sw)) / Sw, (sp.y - (c0.y - FIELD_MOUTH * Sh)) / Sh);
  if (g.x < 0.0 || g.x > 1.0 || g.y < 0.0 || g.y > 1.0) return vec4(0.0);
  return texture(fireT, vec2(g.x, (g.y + float(k)) / float(${NB})));   // a = burn
}
vec4 fireAt(float T) {
  if (T < 0.08) return vec4(0.0);
  vec3 col = T < 0.5 ? mix(FIRE_FRINGE, FIRE_BODY, (T - 0.08) / 0.42) : mix(FIRE_BODY, FIRE_CORE, (T - 0.5) / 0.5);
  // the body is opaque and bright, only the fringe is see-through (the photograph)
  return vec4(col * (2.0 + 12.0 * T), smoothstep(0.08, 0.36, T) * 0.92);
}
const float DOME_P = ${man.dome.toFixed(4)};
const float CROWN = ${man.crown.toFixed(3)};
const float RINGF = ${man.ring.toFixed(4)};
const int RN = ${man.ring_samples};
const int RR = ${man.ring_rows};
const float POWER = ${man.flame_power.toFixed(3)};
const vec3 GLOW = vec3(${(man.glow_color || [0.2554,0.0794,0.0092]).map(v=>v.toFixed(5)).join(',')});
const float GLOW_P = ${(man.glow_power || 200.0).toFixed(3)};
const int GN = 12;
const vec3 HOODP = vec3(${(man.hood ? man.hood.pos : [112, 84, 150]).map(v => v.toFixed(3)).join(',')});
const vec3 HOODC = vec3(${(man.hood ? man.hood.color : [1, 0.67, 0.4]).map(v => v.toFixed(5)).join(',')});
const float HOODPOW = ${(man.hood ? man.hood.power : 0).toFixed(3)};
const float HOODR = ${(man.hood ? man.hood.radius : 18).toFixed(3)};

vec3 dec(vec3 t, float s) { return t * t * s; }
${fireLm}

void main() {
  // TWO CONVENTIONS, and they are not the same one. A PNG uploaded from an
  // Image has row 0 at the TOP, so reading it from gl_FragCoord (which is 0.5
  // at the BOTTOM) needs the flip. A render target does NOT: its row 0 is the
  // row written at gl_FragCoord.y = 0.5, the bottom. Reading the G-buffer with
  // the light maps' flip returns the pan mirrored about the middle of the
  // stove, which looks like a placement bug and is a coordinate bug.
  vec2 fuv = gl_FragCoord.xy / res;        // render targets
  vec2 tuv = vec2(fuv.x, 1.0 - fuv.y);     // uploaded images
  vec3 c;
  vec3 fl = vec3(0.0);        // the flame, kept apart from the steel: its own colour
  vec4 gn = texture(gN, fuv);
  if (gn.a < 0.5) {
    // RANGE TOP: static geometry, so its light was solved exactly offline.
    c = dec(texture(ambT, tuv).rgb, ambScale);
${taps}
    // a pan fire pools on the steel around it: the burner's own baked response, re-coloured
    for (int k = 0; k < ${NB}; k++) if (fireAmp[k] > 0.001) c += fireAmp[k] * 2.2 * (FIRE_BODY / max(FLAME, vec3(1e-3))) * fireLm(k, tuv);
  } else {
    // A MOVING SURFACE: shade it live, same lights, same room, same constants.
    vec3 nrm = normalize(gn.rgb * 2.0 - 1.0);
    vec3 gh = texture(gH, fuv).rgb;
    float zArt = gh.r * (zRange.y - zRange.x) + zRange.x;
    // SOLID WALLS BLOCK LIGHT. Ivy: "solid walls need to block light too."
    // vis = the fraction of the burner ring this pixel can actually see; ao =
    // the fraction of the sky above it that is open. Both ray-traced against
    // the real mesh at bake time, because the pan sits DOWN in its well -- the
    // flame crown stands above the bowl's own floor, so without this every
    // interior pixel has a clear geometric line to a fire its outer wall is
    // standing directly in front of, and the pan renders as a bowl of light.
    float vis = gh.g;
    float ao = gh.b;
    float gvis = texture(gH, fuv).a;   // how much of the lit range top it sees
    // Stove pixels, with the near edge of the range at world Y = 0.
    vec2 screen = vec2(gl_FragCoord.x - 0.5, (res.y - 0.5 - gl_FragCoord.y) - (res.y - 1.0));
    // THE ART'S PROJECTION GIVES X AND Y; THE LIFT GIVES Z. The range is drawn
    // as an elevation and Ivy's pans nestle INTO their burners, which puts a
    // flame crown standing off the range inside the bowl -- the bowl floor
    // measured 85% flame-visible. Inverting the projection with the height the
    // art implies keeps the pan exactly where she put it; adding the lift
    // afterwards puts it above the fire, where a pan is.
    vec3 p = worldAt(screen, zArt);
    p.z = zArt + PAN_LIFT;
    float ndv = clamp(dot(nrm, VIEW), 1e-4, 1.0);
    // per-pixel material; panMat is only the fallback for a sprite that did
    // not say (the G-buffer clears to 0, so a written pixel always has a > 0)
    vec4 gm = texture(gM, fuv);
    vec2 panMat = gm.a > 0.5 ? gm.rg : panMat0;
    // SEASONING DARKENS THE BODY. diner.py:2788 -- a seasoned pan's base goes
    // darker by 22% at full mastery (polymerised fat filling the pores) and
    // throws back MORE of what the fire gives it (metal, folded in by the page).
    vec4 ga = texture(gA, fuv);
    vec3 albS = ga.a > 0.5 ? ga.rgb : vec3(-1.0);
    // authored colour comes in through to_linear, like everything else
    vec3 albL = mix(albS / 12.92, pow((albS + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), albS));
    vec3 alb = (ga.a > 0.5 ? albL : panAlbedo) * (1.0 - 0.22 * gm.b);
    vec3 f0 = mix(vec3(0.04), alb, panMat.y);
    c = domeAt(nrm, DUP, DHZ, DDN, DOME_P) * (1.0 - panMat.y) * alb * ao;
    vec3 R = 2.0 * ndv * nrm - VIEW;
    c += domeAt(normalize(R), DUP, DHZ, DDN, DOME_P) * f0 * panMat.y * ao;
    // THE HOOD LAMP, live. The bake has it in amb; a moving surface takes it
    // here, and the sky-openness ao stands in for its shadow (it is overhead).
    c += lightSample(p, nrm, HOODP, HOODC, HOODPOW * ao, HOODR, alb, panMat.x, panMat.y);
    for (int k = 0; k < ${NB}; k++) {
      // a burning pan is a lamp on the range: it lights everything around it
      if (fireAmp[k] > 0.001)
        c += lightSample(p, nrm, bpos[k] + vec3(0.0, 0.0, PAN_LIFT + 8.0), FIRE_BODY, fireAmp[k] * POWER * 2.5 * (0.85 + 0.25 * sin(tNow * 11.0 + float(k) * 2.0) * sin(tNow * 4.3)), brad[k] * 0.8, alb, panMat.x, panMat.y);
      if (amp[k] <= 1e-4) continue;
      // THE LIT RANGE TOP, bouncing. Not a refinement -- required. Once the
      // shadows are right the pan's outer wall gets 0.022 of the direct flame,
      // because a pan 1.3x wider than its burner shadows its own wall from the
      // ring beneath it. This annulus of glowing steel is what actually lights
      // a pan on a stove, and its colour is measured off the baked plate.
      float grad = brad[k] * 1.85;
      float gshare = GLOW_P * amp[k] / float(GN * 2);
      for (int gi = 0; gi < 2; gi++) {
        float rr = brad[k] * (gi == 0 ? 1.5 : 2.2);
        for (int s = 0; s < GN; s++) {
          float a = 6.2831853 * float(s) / float(GN);
          vec3 lp = bpos[k] + vec3(cos(a) * rr, sin(a) * rr, 0.0);
          c += lightSample(p, nrm, lp, GLOW, gshare * gvis, grad,
                           alb, panMat.x, panMat.y);
        }
      }
      float rad = brad[k] * RINGF;
      float share = POWER * amp[k] / float(RN * RR);
      for (int r = 0; r < RR; r++) {
        float zz = CROWN * (float(r) + 0.5) / float(RR);
        for (int s = 0; s < RN; s++) {
          float a = 6.2831853 * float(s) / float(RN);
          vec3 lp = bpos[k] + vec3(cos(a) * rad, sin(a) * rad, zz);
          c += lightSample(p, nrm, lp, FLAME, share * vis, rad,
                           alb, panMat.x, panMat.y);
        }
      }
    }
  }

  if (dbg == 1) { vec4 ga = texture(gA, fuv); fragColor = vec4(ga.a > 0.5 ? ga.rgb : vec3(0.0), 1.0); return; }
  if (dbg == 2) { vec4 gn = texture(gN, fuv); fragColor = vec4(gn.a > 0.5 ? gn.rgb : vec3(0.0), 1.0); return; }
  if (dbg == 4) { vec4 gm = texture(gM, fuv); fragColor = vec4(gm.a > 0.5 ? gm.rgb : vec3(0.0), 1.0); return; }
  {
    vec2 sp = vec2(gl_FragCoord.x - 0.5, res.y - 0.5 - gl_FragCoord.y);

  }
  c = tonemap(c, ${man.white.toFixed(4)});
  // TO sRGB, ONCE, HERE. The ramp is eight 8-bit sRGB colours and everything
  // above this line is linear radiance. Matching one against the other put 89%
  // of the frame on a single dark step and then jumped straight to the pale top
  // step, skipping both of the colours that are actually orange.
  c = clamp(mix(c * 12.92, 1.055 * pow(max(c, vec3(1e-8)), vec3(1.0 / 2.4)) - 0.055,
                step(vec3(0.0031308), c)), 0.0, 1.0);
  if (dbg == 3) { fragColor = vec4(c, 1.0); return; }
  float lum = dot(c, vec3(0.299, 0.587, 0.114));
  int i0 = 0, i1 = 1; float b0 = 1e9, b1 = 1e9;
${search}
  float t = b0 / max(b0 + b1, 1e-9);
  const float DITH = 0.16;
  // Python's row 0 is the TOP; gl_FragCoord.y is 0.5 at the BOTTOM row.
  int bx = int(mod(gl_FragCoord.x - 0.5, 4.0));
  int by = int(mod(res.y - 0.5 - gl_FragCoord.y, 4.0));
  float bay = float(BAY[by * 4 + bx]) / 16.0;
  int idx = (t > 0.5 - DITH && bay < (t - (0.5 - DITH)) / DITH) ? i1 : i0;
  vec3 outc = P0;
${pick}
  outc = clamp(outc, 0.0, 1.0);
  // THE FLAME AFTER THE PALETTE. The ramp is eight STEEL colours; a blue crown
  // added into the radiance before the pick snapped to the nearest warm grey
  // and every stop came out the same (measured: (136,107,78) at amp 2.6). A
  // flame is the one thing that is legitimately its own colour (ENGINE.md), so
  // it is tonemapped and quantised on its own and laid over the picked steel.
  float fe = dot(fl, vec3(0.299, 0.587, 0.114));
  if (fe > 0.03) {
    vec3 fc = tonemap(fl, ${man.white.toFixed(4)});
    fc = clamp(mix(fc * 12.92, 1.055 * pow(max(fc, vec3(1e-8)), vec3(1.0 / 2.4)) - 0.055,
                   step(vec3(0.0031308), fc)), 0.0, 1.0);
    fc = floor(fc * 5.0 + 0.5) / 5.0;          // five steps: pixel art, not a glow
    float k = clamp(fe * 2.5, 0.0, 1.0);
    outc = mix(outc, fc, k);
  }
  // THE PAN'S AIR, last, from the fluid (sim/flame.js): the fire with its own
  // tonemap and five steps like the crown, then SMOKE over it, then STEAM over
  // that -- each laid with the field's density as alpha, in quarter steps, so
  // they are see-through pixels and never lines. Steam has no black in it.
  {
    vec2 sp = vec2(gl_FragCoord.x - 0.5, res.y - 0.5 - gl_FragCoord.y);
    for (int k = 0; k < ${NB}; k++) {
      vec4 f = fieldAt(k, sp);
      if (f.r + f.g + f.b < 0.03) continue;
      vec4 pf = fireAt(f.r);
      if (pf.a > 0.0) {
        vec3 fc = tonemap(pf.rgb, ${man.white.toFixed(4)});
        fc = clamp(mix(fc * 12.92, 1.055 * pow(max(fc, vec3(1e-8)), vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), fc)), 0.0, 1.0);
        fc = floor(fc * 5.0 + 0.5) / 5.0;
        outc = mix(outc, fc, pf.a);
      }
      // SMOKE THICKENS WITH THE BURN: a scorch smokes thin and grey, carbon
      // smokes black and opaque (Ivy: "thicker the more burnt by getting
      // darker/less see thru")
      float ks = floor(clamp(f.b * (1.0 + 0.8 * f.a), 0.0, 0.3 + 0.55 * f.a) * 4.0 + 0.5) / 4.0;
      if (ks > 0.0) outc = mix(outc, mix(vec3(0.30, 0.28, 0.26), vec3(0.04, 0.035, 0.03), f.a), ks);
      float ss = floor(clamp(f.g * 0.9, 0.0, 0.38) * 4.0 + 0.5) / 4.0;
      if (ss > 0.0) outc = mix(outc, vec3(0.94, 0.96, 1.0), ss);
    }
  }
  fragColor = vec4(outc, 1.0);
}`;
}

function sh(gl, type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src); gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS))
    throw new Error(gl.getShaderInfoLog(s) + '\n' +
      src.split('\n').map((l, i) => (i + 1) + ': ' + l).join('\n'));
  return s;
}
function prog(gl, vs, fs) {
  const p = gl.createProgram();
  gl.attachShader(p, sh(gl, gl.VERTEX_SHADER, vs));
  gl.attachShader(p, sh(gl, gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  return p;
}
async function img(url) {
  return new Promise((ok, no) => {
    const i = new Image(); i.onload = () => ok(i); i.onerror = () => no(new Error(url));
    i.src = url;
  });
}
function upload(gl, unit, source) {
  const t = gl.createTexture();
  gl.activeTexture(gl.TEXTURE0 + unit);
  gl.bindTexture(gl.TEXTURE_2D, t);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
  // NEAREST. These are per-pixel measurements of a surface, not a photograph;
  // filtering them averages two different surface points' normals.
  for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.NEAREST],
                        [gl.TEXTURE_MAG_FILTER, gl.NEAREST],
                        [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE],
                        [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]])
    gl.texParameteri(gl.TEXTURE_2D, k, v);
  return t;
}
function target(gl, w, h) {
  const t = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, t);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  return t;
}

export async function makeRenderer(lightBase, man, key, panBase, panMan) {
  const lay = man.layouts[key], n = lay.lm.length;
  const W = man.w, H = man.h;
  const cv = document.createElement('canvas');
  cv.width = W; cv.height = H;
  const gl = cv.getContext('webgl2', {antialias: false, alpha: false,
    // so a test can read the frame back and diff it against the Python
    preserveDrawingBuffer: true});
  if (!gl) throw new Error('no webgl2');

  // --- G-buffer -----------------------------------------------------------
  const gN = target(gl, W, H), gH = target(gl, W, H), gM = target(gl, W, H), gA = target(gl, W, H);
  const fbo = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, gN, 0);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, gH, 0);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT2, gl.TEXTURE_2D, gM, 0);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT3, gl.TEXTURE_2D, gA, 0);
  gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1, gl.COLOR_ATTACHMENT2, gl.COLOR_ATTACHMENT3]);
  if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE)
    throw new Error('gbuffer incomplete');
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);

  const pGbuf = prog(gl, QUAD_VS, GBUF_FS);
  const pLight = prog(gl, FULL_VS, lightFS(n, man.ramp, man));

  // --- pan sprites: geometry, not pictures ---------------------------------
  const pans = {};
  for (const [k, d] of Object.entries(panMan.pans)) {
    pans[k] = {
      n: upload(gl, 10, await img(panBase + d.normal)),
      h: upload(gl, 11, await img(panBase + d.height)),
      w: d.w, hgt: d.h, ox: d.ox, oy: d.oy, lo: d.z_lo, hi: d.z_hi,
      alb: d.albedo || null, mat: d.rough != null ? [d.rough, d.metal || 0, 0] : null,   // pan.json may carry the sprite's own material (the plate)
    };
  }

  // --- static light maps ---------------------------------------------------
  gl.useProgram(pLight);
  upload(gl, 0, await img(lightBase + lay.amb));
  gl.uniform1i(gl.getUniformLocation(pLight, 'ambT'), 0);
  for (let i = 0; i < n; i++) {
    upload(gl, 1 + i, await img(lightBase + lay.lm[i]));
    gl.uniform1i(gl.getUniformLocation(pLight, 'lm' + i), 1 + i);
  }
  // UNITS. A WebGL2 fragment shader is guaranteed 16 samplers and six burners
  // need every one: amb 0, lm 1..6, gN 7, gH 8, gM 9, crowns 10..15. The
  // sprite pass borrows 10 and 11 each frame, so the crowns are REBOUND in
  // draw() after it, before the light pass.
  gl.activeTexture(gl.TEXTURE7); gl.bindTexture(gl.TEXTURE_2D, gN);
  gl.activeTexture(gl.TEXTURE8); gl.bindTexture(gl.TEXTURE_2D, gH);
  gl.activeTexture(gl.TEXTURE9); gl.bindTexture(gl.TEXTURE_2D, gM);
  gl.activeTexture(gl.TEXTURE15); gl.bindTexture(gl.TEXTURE_2D, gA);
  gl.uniform1i(gl.getUniformLocation(pLight, 'gN'), 7);
  gl.uniform1i(gl.getUniformLocation(pLight, 'gH'), 8);
  gl.uniform1i(gl.getUniformLocation(pLight, 'gM'), 9);
  gl.uniform1i(gl.getUniformLocation(pLight, 'gA'), 15);   // the 16th unit; crowns take 10..14
  const crowns = [];
  // SIXTEEN SAMPLERS IS THE GUARANTEE. amb 0, lm 1..n, gN 7, gH 8, gM 9,
  // gA 15 -- so crowns get 10..14: five. A sixth burner's crown would need a
  // crown ATLAS (one texture, six regions); until then it shares unit 14 and
  // a six-burner layout's last crown is wrong. Written in the map.
  // ONE ATLAS (Aug 28 2026): the six crowns stacked in one texture on unit 10,
  // which frees 11..14 -- the pan fires' heat field takes 11.
  {
    const ims = []; for (let i = 0; i < n; i++) ims.push(await img(lightBase + lay.crown[i]));
    const cw = ims[0].width, ch = ims[0].height;
    const at = document.createElement('canvas'); at.width = cw; at.height = ch * n;
    const cx = at.getContext('2d'); for (let i = 0; i < n; i++) cx.drawImage(ims[i], 0, i * ch);
    crowns.push(upload(gl, 10, at));
    gl.uniform1i(gl.getUniformLocation(pLight, 'crA'), 10);
    gl.uniform1i(gl.getUniformLocation(pLight, 'fireT'), 11);
  }
  gl.uniform1fv(gl.getUniformLocation(pLight, 'crs'), new Float32Array(lay.crown_scale));
  const CR = man.crown_rgb || {low: [1, .6, .3], med: [.4, .6, 1], high: [.8, .9, 1]};
  gl.uniform3fv(gl.getUniformLocation(pLight, 'crLow'), new Float32Array(CR.low));
  gl.uniform3fv(gl.getUniformLocation(pLight, 'crMed'), new Float32Array(CR.med));
  gl.uniform3fv(gl.getUniformLocation(pLight, 'crHigh'), new Float32Array(CR.high));
  gl.uniform1f(gl.getUniformLocation(pLight, 'ambScale'), lay.amb_scale);
  gl.uniform1i(gl.getUniformLocation(pLight, 'dbg'), Number(new URLSearchParams(location.search).get('dbg') || 0));
  gl.uniform1fv(gl.getUniformLocation(pLight, 'sc'), new Float32Array(lay.lm_scale));
  gl.uniform2f(gl.getUniformLocation(pLight, 'res'), W, H);
  // The mesh's own base colour is authored as an 8-bit grey, so it is sRGB and
  // has to be linearised on the way in like every other authored colour.
  const toLin = (v) => v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
  gl.uniform3fv(gl.getUniformLocation(pLight, 'panAlbedo'),
                new Float32Array(panMan.albedo.map(toLin)));
  gl.uniform2f(gl.getUniformLocation(pLight, 'panMat0'), panMan.rough, panMan.metal);
  gl.uniform1f(gl.getUniformLocation(pLight, 'PAN_LIFT'), panMan.lift || 0);

  // Burner centres in WORLD space. The near edge of the range is Y = 0, so a
  // burner's world Y comes out of the same inverse projection everything else
  // uses -- no second copy of the camera.
  const bpos = new Float32Array(Math.max(n, 1) * 3);
  const brad = new Float32Array(Math.max(n, 1));
  lay.burners.forEach((b, i) => {
    bpos[i * 3] = b.x;
    bpos[i * 3 + 1] = -((b.y - (H - 1))) / 0.58;
    bpos[i * 3 + 2] = 0;
    brad[i] = b.r;
  });
  gl.uniform3fv(gl.getUniformLocation(pLight, 'bpos'), bpos);
  gl.uniform1fv(gl.getUniformLocation(pLight, 'brad'), brad);
  const uAmp = gl.getUniformLocation(pLight, 'amp');
  const uFire = gl.getUniformLocation(pLight, 'fireAmp');
  const uTNow = gl.getUniformLocation(pLight, 'tNow');
  const fireBuf = new Float32Array(Math.max(n, 1));
  const uZ = gl.getUniformLocation(pLight, 'zRange');

  const uRect = gl.getUniformLocation(pGbuf, 'rect');
  const uMat = gl.getUniformLocation(pGbuf, 'mat');
  const uATex = gl.getUniformLocation(pGbuf, 'aTex');
  const uAConst = gl.getUniformLocation(pGbuf, 'aConst');
  const uUseA = gl.getUniformLocation(pGbuf, 'useATex');
  const uMTex = gl.getUniformLocation(pGbuf, 'mTex');
  const uUseM = gl.getUniformLocation(pGbuf, 'useMTex');
  // FOOD IS GEOMETRY TOO. A station hands the renderer its material each
  // frame -- albedo, normal, height, mask, rough/metal -- and it is drawn in
  // the same pass as the pans. Three textures per station, allocated once,
  // rewritten with texSubImage2D.
  const dyn = new Map();
  function dynTex(key, kind, w, h, data) {
    // A MISSING BUFFER IS NOT AN EMPTY ONE. `undefined` here coerces to the
    // offset overload of texSubImage2D ("no bound PIXEL_UNPACK_BUFFER"), the
    // upload silently fails, and the food is INVISIBLE while it still sizzles
    // and burns (Ivy, Aug 28 2026: "bacon is invisible... i can hear it, it
    // can catch on fire"). Fail loud, with a name.
    if (!ArrayBuffer.isView(data)) throw new Error('dynTex ' + key + '/' + kind + ': no pixel data (' + typeof data + ') ' + w + 'x' + h);
    let d = dyn.get(key); if (!d) { d = {}; dyn.set(key, d); }
    let t = d[kind];
    if (!t || d._w !== w || d._h !== h) {
      t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, data);
      for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.NEAREST], [gl.TEXTURE_MAG_FILTER, gl.NEAREST],
                            [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]])
        gl.texParameteri(gl.TEXTURE_2D, k, v);
      d[kind] = t; d._w = w; d._h = h;   // _w/_h: "h" is also a texture kind, and d.h = h once ate the height texture
    } else { gl.bindTexture(gl.TEXTURE_2D, t); gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, data); }
    return t;
  }
  const uRes = gl.getUniformLocation(pGbuf, 'res');
  const uN = gl.getUniformLocation(pGbuf, 'nTex');
  const uH = gl.getUniformLocation(pGbuf, 'hTex');
  const uZl = gl.getUniformLocation(pGbuf, 'zLocal');
  const uZG = gl.getUniformLocation(pGbuf, 'zGlobal');
  const GLO = Math.min(...Object.values(pans).map(p => p.lo));
  const GHI = Math.max(...Object.values(pans).map(p => p.hi));

  gl.bindVertexArray(gl.createVertexArray());
  gl.viewport(0, 0, W, H);
  const ampBuf = new Float32Array(Math.max(n, 1));

  return {
    canvas: cv, burners: lay.burners, n, pans, lift: panMan.lift || 0,
    /** amps: per-burner flame level. items: [{key, x, y, mat?: [rough, metal, season]}] in stove pixels. */
    /** foods: [{key, x, y, w, h, n, hgt, alb, lo, hi, mat, rough?}] -- per-frame material sprites; rough = RGBA bytes, r = roughness per pixel */
    /** fires: per-burner pan fire 0..1; tNow: seconds; fireField: {w,h,data} heat atlas, GW x GH*n bytes RGBA */
    draw(amps, items, foods, fires, tNow = 0, fireField = null) {
      // 1. geometry of everything that moves
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.useProgram(pGbuf);
      gl.uniform2f(uRes, W, H);
      gl.uniform1i(uN, 10); gl.uniform1i(uH, 11);
      gl.uniform2f(uZG, GLO, GHI);
      for (const it of items || []) {
        const s = pans[it.key];
        if (!s) continue;
        gl.activeTexture(gl.TEXTURE10); gl.bindTexture(gl.TEXTURE_2D, s.n);
        gl.activeTexture(gl.TEXTURE11); gl.bindTexture(gl.TEXTURE_2D, s.h);
        gl.uniform2f(uZl, s.lo, s.hi);
        gl.uniform4f(uRect, it.x - s.ox, it.y - s.oy, s.w, s.hgt);
        const mt = it.mat || s.mat;
        gl.uniform3f(uMat, mt ? mt[0] : panMan.rough,
                           mt ? mt[1] : panMan.metal,
                           mt ? (mt[2] || 0) : 0);
        gl.uniform1i(uUseA, 0); gl.uniform1i(uUseM, 0);
        const al = it.alb || s.alb || panMan.albedo;           // a sprite's own colour (the plate's ceramic), else steel
        gl.uniform3f(uAConst, al[0], al[1], al[2]);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
      }
      for (const f of foods || []) {
        const tn = dynTex(f.key, 'n', f.w, f.h, f.n);
        const th = dynTex(f.key, 'h', f.w, f.h, f.hgt);
        const ta = dynTex(f.key, 'a', f.w, f.h, f.alb);
        // UPLOAD EVERYTHING BEFORE BINDING ANYTHING. dynTex binds to whatever
        // unit is active; uploading the roughness after unit 12 was bound put
        // the ROUGHNESS texture in the albedo slot and lit the bacon with its
        // own roughness as its colour (dbg=1 showed albedo == dbg=4).
        const tm = f.rough ? dynTex(f.key, 'm', f.w, f.h, f.rough) : null;
        gl.activeTexture(gl.TEXTURE10); gl.bindTexture(gl.TEXTURE_2D, tn);
        gl.activeTexture(gl.TEXTURE11); gl.bindTexture(gl.TEXTURE_2D, th);
        gl.activeTexture(gl.TEXTURE12); gl.bindTexture(gl.TEXTURE_2D, ta);
        gl.uniform1i(uATex, 12); gl.uniform1i(uUseA, 1);
        if (tm) {
          gl.activeTexture(gl.TEXTURE13); gl.bindTexture(gl.TEXTURE_2D, tm);
          gl.uniform1i(uMTex, 13); gl.uniform1i(uUseM, 1);
        } else gl.uniform1i(uUseM, 0);
        gl.uniform2f(uZl, f.lo, f.hi);
        gl.uniform4f(uRect, f.x, f.y, f.w, f.h);
        gl.uniform3f(uMat, f.mat[0], f.mat[1], f.mat[2] || 0);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
      }
      // 2. one lighting pass, one tonemap, one palette, over everything
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.useProgram(pLight);
      // the sprite pass borrowed units 10 and 11; the crowns take them back
      // dynTex binds on the ACTIVE unit: select 11 first, or the heat field lands on the crowns' unit
      if (fireField) { gl.activeTexture(gl.TEXTURE11); dynTex('fire', 'f', fireField.w, fireField.h, fireField.data); }
      gl.activeTexture(gl.TEXTURE10); gl.bindTexture(gl.TEXTURE_2D, crowns[0]);
      gl.activeTexture(gl.TEXTURE15); gl.bindTexture(gl.TEXTURE_2D, gA);
      for (let i = 0; i < n; i++) ampBuf[i] = amps[i] || 0;
      gl.uniform1fv(uAmp, ampBuf);
      for (let i = 0; i < n; i++) fireBuf[i] = (fires && fires[i]) || 0;
      gl.uniform1fv(uFire, fireBuf); gl.uniform1f(uTNow, tNow);
      gl.uniform2f(uZ, GLO, GHI);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    },
  };
}
