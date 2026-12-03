// THE RANGE, ON THE GPU.
//
// Ivy: "let's get it on itchio". Measured first: the Python render costs 69ms a
// frame and 77% of that is this surface -- brushed steel, its blurs, its
// reflections, its glow. Every one of those is per-pixel work with no
// branching, which is the one thing a fragment shader does for nothing. So the
// port is not "numpy in JavaScript". It is: the sim in JS, and THIS on the GPU.
//
// The maths is not reinvented, it is transcribed from build_stove.steel_rgb and
// burner_field_at, because that is where all the arguing with Ivy about how a
// stove looks is recorded. Every constant here has a reason written down in the
// Python next to it.

export const RAMP = [
  [ 30, 33, 43], [ 43, 47, 60], [ 60, 63, 74], [ 82, 74, 75],
  [112, 87, 71], [151,107, 68], [190,135, 74], [221,168, 96],
];

const VERT = `#version 300 es
in vec2 p; out vec2 uv;
void main(){ uv = p * 0.5 + 0.5; gl_Position = vec4(p, 0.0, 1.0); }`;

// ---- pass 1: the burner field -------------------------------------------
// An annulus of light escaping from under a pan, squashed 0.58 in y for the
// camera's 35 degrees and dimmed above and below the element. Analytic, so it
// costs nothing and works at any resolution -- the Python had the same property
// and only had its extent hard-wired.
const FIELD = `#version 300 es
precision highp float;
in vec2 uv; out vec4 frag;
uniform vec2 res;
uniform float scrollY;
uniform int n;
uniform vec4 burners[8];      // x, y, r, amp
void main(){
  // WORLD COORDINATES, not screen ones. The visible window is a slice of a
  // 640-tall range, so everything analytic here works in stove space and the
  // scroll is one addition. Nothing else in the pass has to know.
  vec2 g = vec2(uv.x * res.x, (1.0 - uv.y) * res.y + scrollY);
  float best = 0.0;
  for(int i = 0; i < 8; i++){
    if(i >= n) break;
    float bx = burners[i].x, by = burners[i].y, br = burners[i].z;
    float amp = burners[i].w;
    if(amp <= 0.0) continue;
    float baseY = by + br * 0.20;
    float rr = sqrt(pow((g.x - bx) / br, 2.0)
                  + pow((g.y - baseY) / (br * 0.58), 2.0));
    float t = clamp((rr - 0.94) / 0.56, 0.0, 1.0);
    float lat = clamp(1.0 - 0.55 * clamp((baseY - g.y) / (br * 0.58 * 1.6), 0.0, 1.0), 0.0, 1.0)
              * clamp(1.0 - 0.45 * clamp((g.y - baseY) / (br * 0.58 * 1.9), 0.0, 1.0), 0.0, 1.0);
    best = max(best, pow(1.0 - t, 2.0) * lat * amp);
  }
  frag = vec4(best, 0.0, 0.0, 1.0);
}`;

// ---- pass 2: separable box blur -----------------------------------------
// The Python does this with cumsum, which is exact and was 35% of its frame.
// Here it is a handful of taps, run twice, which is what the Python's
// _box(_box(...)) already amounts to: two boxes in a row ARE a triangle filter,
// and nobody can tell it from a gaussian at this size.
const BLUR = `#version 300 es
precision highp float;
in vec2 uv; out vec4 frag;
uniform sampler2D src;
uniform vec2 res;
uniform vec2 dir;             // (1,0) or (0,1)
uniform float radius;
void main(){
  float acc = 0.0, wsum = 0.0;
  float R = max(1.0, radius);
  for(float i = -16.0; i <= 16.0; i += 1.0){
    if(abs(i) > R) continue;
    vec2 o = dir * i / res;
    acc += texture(src, uv + o).r;
    wsum += 1.0;
  }
  frag = vec4(acc / max(wsum, 1.0), 0.0, 0.0, 1.0);
}`;

// ---- pass 3: the steel ---------------------------------------------------
// THE POOL AND THE SHEEN ARE DIFFERENT THINGS, and that is the whole illusion.
// Ivy: "the stove glow should be circular not just go sideways. and it should
// be reflected in the stove."
//   POOL  -- light actually LANDING on the metal. It is the shape of the
//            source, so it stays elliptical. Blurred gently and evenly.
//   SHEEN -- the reflected IMAGE of the glowing ring, stretched along the grain
//            because that is what a brushed surface does. Anisotropic, dimmer.
// Merging them let the smear masquerade as the light: measured, the raw field
// is 1.81 wide-to-tall (right for a circle at 35 degrees) and the old single
// blur made it 3.37, running the full width of the frame.
const STEEL = `#version 300 es
precision highp float;
in vec2 uv; out vec4 frag;
uniform sampler2D pool, sheen, grime;
uniform vec2 res;
uniform float poolNorm, sheenNorm, scrollY, stoveH;
uniform vec3 ramp[8];
uniform vec3 grimeLut[5];

// THE ORDERED MATRIX AS A TEXTURE, not a local array.
// build_stove.BAY is a 4x4 float table and the obvious transcription is
// a local float[16] indexed by m[y*4+x]. That is legal GLSL ES 3.00
// and it LOST THE CONTEXT -- dynamic indexing of a local array is a famous
// soft spot in real drivers, and SwiftShader answered it by killing the
// context outright while the canvas reported a cheerful 60fps of black. A 4x4
// NEAREST/REPEAT texture is the same table, costs one fetch, and cannot upset
// anybody.
uniform sampler2D bay;
float bayer(vec2 px){ return texture(bay, px / 4.0).r; }
float hash(vec2 p){ return fract(sin(dot(p, vec2(41.7, 289.3))) * 43758.5453); }

void main(){
  // uv is SCREEN space over the visible window; the blurs live in STOVE space
  // over the whole 640-tall range. The field and both blurs are computed once
  // for the entire stove -- they have to be, or a blur would see a cliff at
  // the edge of the window and the steel would change as you scrolled -- and
  // only this pass windows into them.
  vec2 px = vec2(uv.x * res.x, (1.0 - uv.y) * res.y);
  float worldY = px.y + scrollY;
  vec2 suv = vec2(uv.x, 1.0 - worldY / stoveH);
  float po = texture(pool, suv).r, sh = texture(sheen, suv).r;
  float r = 1.00 * po / poolNorm + 0.16 * sh / sheenNorm;
  r = clamp(r / 1.12, 0.0, 1.30);
  float v = 0.22 + 0.92 * pow(r, 0.32);
  // the front lip is nearer the elements and tips toward them
  v *= 0.88 + 0.26 * (worldY / stoveH);
  // the grain: 1px rows, each a hair off its neighbours, plus streaks along it
  v += (hash(vec2(0.0, floor(worldY))) - 0.5) * 0.075;
  v += (hash(floor(vec2(px.x / 9.0, worldY))) - 0.5) * 0.10;

  // DITHER AT THE SEAMS, NOT ACROSS THE WHOLE SURFACE. Ivy: "the dithering is
  // too much." A dither belongs in a narrow window either side of a band
  // boundary, doing the one job it is for -- hiding the seam between two flats.
  // In the middle of a band there is no seam and the checker is just noise.
  float n = 7.0;
  float f = clamp(v, 0.0, 1.0) * n;
  float fl = floor(f), frac = f - fl;
  float d = bayer(px), WIN = 0.16;
  float up = (frac > 1.0 - WIN && d < (frac - (1.0 - WIN)) / WIN) ? 1.0 : 0.0;
  float dn = (frac < WIN && d > frac / WIN) ? 1.0 : 0.0;
  int idx = int(clamp(fl + up - dn, 0.0, n));
  vec3 col = ramp[idx];

  // ORDER: dirt, then flame. The grease is ON the range; the element is
  // luminous gas ABOVE it, so the grime goes down everywhere with no light term
  // and the glow composites over it see-through.
  float lab = texture(grime, suv).r * 255.0;
  int gi = int(lab + 0.5);
  if(gi > 0 && gi < 5) col = mix(col, grimeLut[gi], 0.55);

  frag = vec4(col / 255.0, 1.0);
}`;

// ---- the pans -----------------------------------------------------------
// Drawn AFTER the range, shaded live against the element under them. The
// `base + burn * amp` is exact rather than approximate because light is
// linear -- which is why the reflection in the steel swells with the music
// instead of being a highlight painted at build time.
export const SPRITE = `#version 300 es
precision highp float;
in vec2 uv; out vec4 frag;
uniform sampler2D base, burn;
uniform vec2 res;          // the visible window
uniform vec2 src;          // the sprite sheet's size
uniform vec2 at;           // where this pan sits, in STOVE coordinates
uniform vec2 anchor;       // where the pan's own origin is inside its sheet
uniform float scrollY, amp, season;
void main(){
  vec2 px = vec2(uv.x * res.x, (1.0 - uv.y) * res.y);
  vec2 world = vec2(px.x, px.y + scrollY);
  // back into the sprite's own space
  vec2 sp = world - at + anchor;
  if(sp.x < 0.0 || sp.y < 0.0 || sp.x >= src.x || sp.y >= src.y) discard;
  // NO FLIP. The sheets are uploaded with UNPACK_FLIP_Y_WEBGL false, so image
  // row 0 lives at v = 0 -- sampling 1.0 - sp.y/src.y reads the MIRRORED row
  // instead, which for a sprite sheet that is mostly empty means reading empty
  // and discarding on alpha. Every pan has been silently invisible since this
  // shader was written; I blamed the layout, then the burner count, then the
  // camera, and it was one sign in a texture coordinate the whole time.
  vec2 t = vec2(sp.x / src.x, sp.y / src.y);
  vec4 b = texture(base, t);
  if(b.a < 0.5) discard;
  vec3 u = texture(burn, t).rgb;
  // A MASTERED PAN IS A SEASONED PAN: darker in the body and MORE responsive
  // to the element, because a polished surface throws back more of what the
  // fire gives it.
  vec3 col = b.rgb * (1.0 - 0.22 * season)
           + u * amp * (1.0 + 0.45 * season);
  frag = vec4(clamp(col, 0.0, 1.0), 1.0);
}`;

export function makeRange(gl, W, H){
  const prog = (fs) => {
    const c = (t, s) => { const o = gl.createShader(t); gl.shaderSource(o, s);
      gl.compileShader(o);
      if(!gl.getShaderParameter(o, gl.COMPILE_STATUS))
        throw new Error(gl.getShaderInfoLog(o));
      return o; };
    const p = gl.createProgram();
    gl.attachShader(p, c(gl.VERTEX_SHADER, VERT));
    gl.attachShader(p, c(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p);
    if(!gl.getProgramParameter(p, gl.LINK_STATUS))
      throw new Error(gl.getProgramInfoLog(p));
    return p;
  };
  const quad = gl.createVertexArray();
  gl.bindVertexArray(quad);
  const vb = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, vb);
  gl.bufferData(gl.ARRAY_BUFFER,
    new Float32Array([-1,-1, 3,-1, -1,3]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

  // RGBA16F, NOT R16F. Single-channel float textures are in the spec but are
  // not reliably COLOUR-RENDERABLE -- SwiftShader took one look at an R16F
  // framebuffer attachment and lost the context outright (glGetError 0x9242,
  // CONTEXT_LOST_WEBGL, with the canvas cheerfully reporting 60fps of black).
  // RGBA16F is renderable everywhere the float extension exists at all. Three
  // channels wasted, and this runs on a GPU, so the cost is nothing.
  const tex = () => {
    const t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, W, H, 0, gl.RGBA, gl.FLOAT, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return t;
  };
  // five scratch targets: the field, plus two ping-pong pairs so the pool
  // and the sheen can each take TWO box passes without treading on the other
  const A = tex(), B = tex(), C = tex(), D = tex(), B2 = tex();
  const fbo = gl.createFramebuffer();
  const to = (t) => {
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0,
                            gl.TEXTURE_2D, t, 0);
    gl.viewport(0, 0, W, H);
  };

  return { prog, quad, A, B, C, D, B2, to, fbo,
           field: prog(FIELD), blur: prog(BLUR), steel: prog(STEEL),
           sprite: prog(SPRITE) };
}
