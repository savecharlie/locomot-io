// The range, lit live from baked light maps.
//
// Ivy: "i want this to look real. we need a lighting engine."
//
// Everything physical happened offline in surface.py: a G-buffer of albedo,
// normals, world position, roughness and metalness, shaded with area lights
// against a two-colour room dome.  What ships is the one consequence of that
// which is exactly linear -- ambient, plus one response map per burner at unit
// power -- because shading IS linear in a light's power and additive across
// lights.  Measured, not assumed: 2*shade(1) and shade(2) agree to 9.5e-07.
//
//     plate = ambient + SUM_k amp_k * response_k
//
// So a frame is one multiply-add per burner per pixel.  The two NON-linear
// steps -- the tonemap and the eight-colour palette -- have to come after the
// sum, which is the whole reason they live here in a shader instead of in the
// bake.  Baking finished pictures is what the old range did, and it is why a
// burner turned up moved its neighbour's strip by 0.67/255.
//
// The shader is GENERATED with the burner count and the palette unrolled into
// it.  Not a style choice: a dynamically-indexed local array cost an afternoon
// of black screens on this exact page, and a sampler array cannot be indexed by
// a non-constant at all.

const VERT = `#version 300 es
void main() {
  // one big triangle; cheaper than a quad and no diagonal seam
  vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}`;

function frag(n, ramp, white) {
  const pal = ramp.map(c => `vec3(${(c[0] / 255).toFixed(5)},${(c[1] / 255).toFixed(5)},${(c[2] / 255).toFixed(5)})`);
  let taps = '';
  for (let i = 0; i < n; i++)
    taps += `  c += amp[${i}] * dec(texture(lm${i}, uv).rgb, sc[${i}]);\n`;
  // The palette search, unrolled.  Nearest two entries, then an ordered dither
  // only in a narrow window around the midpoint between them -- a dither hides
  // a SEAM, and in the middle of a flat there is no seam, only noise.
  let search = '';
  for (let i = 0; i < ramp.length; i++) {
    search += `  { vec3 d = c - P${i}; float e = dot(d, d);
    if (e < b0) { b1 = b0; i1 = i0; b0 = e; i0 = ${i}; }
    else if (e < b1) { b1 = e; i1 = ${i}; } }\n`;
  }
  let pick = '';
  for (let i = 0; i < ramp.length; i++)
    pick += `  if (idx == ${i}) outc = P${i};\n`;
  return `#version 300 es
precision highp float;
uniform sampler2D ambT;
${Array.from({length: n}, (_, i) => `uniform sampler2D lm${i};`).join('\n')}
uniform float amp[${Math.max(n, 1)}];
uniform float sc[${Math.max(n, 1)}];
uniform float ambScale;
uniform vec2 res;
out vec4 fragColor;
${pal.map((p, i) => `const vec3 P${i} = ${p};`).join('\n')}

// Stored square-rooted so the darks keep their precision; scale is per map.
vec3 dec(vec3 t, float s) { return t * t * s; }

void main() {
  vec2 uv = gl_FragCoord.xy / res;
  uv.y = 1.0 - uv.y;
  vec3 c = dec(texture(ambT, uv).rgb, ambScale);
${taps}
  // Tonemap on LUMINANCE, carrying chroma through unchanged.  Clipping the
  // channels independently is what turns a flame reflection white: red pins
  // first, then green, and the hue is gone exactly where it matters most.
  float lum = max(dot(c, vec3(0.2126, 0.7152, 0.0722)), 1e-6);
  float W2 = ${(white * white).toFixed(4)};
  c *= (lum * (1.0 + lum / W2) / (1.0 + lum)) / lum;
  c = clamp(c, 0.0, 1.6);

  int i0 = 0, i1 = 1; float b0 = 1e9, b1 = 1e9;
${search}
  float t = b0 / max(b0 + b1, 1e-9);
  const float DITH = 0.16;
  // Python's row 0 is the TOP; gl_FragCoord.y is 0.5 at the BOTTOM row. Getting
  // this half-pixel wrong shifts the dither lattice by one row and disagrees
  // with the reference on 3 percent of the picture -- invisible, and exactly
  // the kind of drift that makes a port stop being a port.
  int bx = int(mod(gl_FragCoord.x - 0.5, 4.0));
  int by = int(mod(res.y - 0.5 - gl_FragCoord.y, 4.0));
  float bay = float(int(BAY[by * 4 + bx])) / 16.0;
  int idx = (t > 0.5 - DITH && bay < (t - (0.5 - DITH)) / DITH) ? i1 : i0;
  vec3 outc = P0;
${pick}
  fragColor = vec4(outc, 1.0);
}`;
}

// Bayer as a constant expression the compiler can fold; a uniform array indexed
// by a computed int is the thing that broke here before.
const BAY_DECL = 'const int BAY[16] = int[16](0,8,2,10,12,4,14,6,3,11,1,9,15,7,13,5);';

function compile(gl, type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src); gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS))
    throw new Error(gl.getShaderInfoLog(s) + '\n' + src.split('\n').map((l, i) => (i + 1) + ': ' + l).join('\n'));
  return s;
}

async function tex(gl, unit, url) {
  const img = await new Promise((ok, no) => {
    const i = new Image(); i.onload = () => ok(i); i.onerror = no; i.src = url;
  });
  const t = gl.createTexture();
  gl.activeTexture(gl.TEXTURE0 + unit);
  gl.bindTexture(gl.TEXTURE_2D, t);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
  // NEAREST everywhere.  These are per-pixel measurements, not a photograph;
  // filtering them mixes two different surface points' light.
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  return t;
}

export async function makeRange(base, man, key) {
  const lay = man.layouts[key], n = lay.lm.length;
  const cv = document.createElement('canvas');
  cv.width = man.w; cv.height = man.h;
  const gl = cv.getContext('webgl2', {antialias: false, alpha: false,
    // so a test can read the range back out and diff it against the Python
    preserveDrawingBuffer: true});
  if (!gl) throw new Error('no webgl2');

  const src = frag(n, man.ramp, man.white).replace('out vec4 fragColor;',
                                                   'out vec4 fragColor;\n' + BAY_DECL);
  const p = gl.createProgram();
  gl.attachShader(p, compile(gl, gl.VERTEX_SHADER, VERT));
  gl.attachShader(p, compile(gl, gl.FRAGMENT_SHADER, src));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  gl.useProgram(p);

  await tex(gl, 0, base + lay.amb);
  gl.uniform1i(gl.getUniformLocation(p, 'ambT'), 0);
  for (let i = 0; i < n; i++) {
    await tex(gl, 1 + i, base + lay.lm[i]);
    gl.uniform1i(gl.getUniformLocation(p, 'lm' + i), 1 + i);
  }
  gl.uniform1f(gl.getUniformLocation(p, 'ambScale'), lay.amb_scale);
  gl.uniform1fv(gl.getUniformLocation(p, 'sc'), new Float32Array(lay.lm_scale));
  gl.uniform2f(gl.getUniformLocation(p, 'res'), man.w, man.h);
  const uAmp = gl.getUniformLocation(p, 'amp');
  gl.viewport(0, 0, man.w, man.h);
  gl.bindVertexArray(gl.createVertexArray());

  const buf = new Float32Array(n);
  return {
    canvas: cv, burners: lay.burners, n,
    draw(amps) {
      for (let i = 0; i < n; i++) buf[i] = amps[i] || 0;
      gl.uniform1fv(uAmp, buf);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    },
  };
}
