// The lighting model, as one string, so the GLSL and surface.py can be diffed
// line for line. Everything here is a transcription of surface.shade -- if the
// two disagree the Python is right and this is wrong, because the Python is
// what the light maps were baked with.
export const LIGHTING = `
const float SIN_E = 0.58;
const float COS_E = 0.81462;
const vec3  VIEW  = vec3(0.0, -COS_E, SIN_E);

// Screen + world height -> world point. The projection is analytic and
// invertible once Z is known, which is why nothing ships a position buffer:
//   sx = X            sy = -(Y*SIN_E + Z*COS_E)
vec3 worldAt(vec2 screen, float z) {
  return vec3(screen.x, -(screen.y + z * COS_E) / SIN_E, z);
}

float ggx(float ndh, float r) {
  float a = max(r * r, 1e-3), a2 = a * a;
  float d = ndh * ndh * (a2 - 1.0) + 1.0;
  return a2 / max(3.14159265 * d * d, 1e-7);
}
float smithG(float ndv, float ndl, float r) {
  float k = (r + 1.0) * (r + 1.0) / 8.0;
  return (ndv / (ndv * (1.0 - k) + k)) * (ndl / (ndl * (1.0 - k) + k));
}

// The room, as two colours and a floor rather than a constant. A flat ambient
// paints a bowl's floor and its walls the same value and the pan stops being a
// bowl; real fill has direction.
vec3 domeAt(vec3 n, vec3 up, vec3 hz, vec3 dn, float power) {
  float u = clamp(n.z, 0.0, 1.0);
  float d = clamp(-n.z, 0.0, 1.0);
  return (up * u + hz * (1.0 - u - d) + dn * d) * power;
}

// One light sample. Cook-Torrance; metals have no diffuse, which is the whole
// reason a Lambert range top can only ever look like painted board.
vec3 lightSample(vec3 p, vec3 n, vec3 lp, vec3 col, float share, float radius,
                 vec3 albedo, float rough, float metal) {
  vec3 d = lp - p;
  float dist2 = max(dot(d, d), 1.0);
  vec3 ld = d * inversesqrt(dist2);
  float ndl = clamp(dot(n, ld), 0.0, 1.0);
  if (ndl <= 0.0) return vec3(0.0);
  float atten = share / (1.0 + dist2 / max(radius * radius, 1.0));
  float ndv = clamp(dot(n, VIEW), 1e-4, 1.0);
  vec3 hv = normalize(ld + VIEW);
  float ndh = clamp(dot(n, hv), 0.0, 1.0);
  float vdh = clamp(dot(hv, VIEW), 0.0, 1.0);
  vec3 f0 = mix(vec3(0.04), albedo, metal);
  vec3 fres = f0 + (vec3(1.0) - f0) * pow(1.0 - vdh, 5.0);
  vec3 spec = ggx(ndh, rough) * smithG(ndv, ndl, rough) * fres
            / max(4.0 * ndv * ndl, 1e-4);
  vec3 kd = vec3(1.0 - metal);
  return col * atten * ndl * (kd * albedo / 3.14159265 + spec);
}

// Tonemap on LUMINANCE, chroma carried through. Clipping channels one at a time
// is what turns a flame reflection white: red pins, then green, and the hue is
// gone exactly where it matters.
vec3 tonemap(vec3 c, float white) {
  float lum = max(dot(c, vec3(0.2126, 0.7152, 0.0722)), 1e-6);
  return c * ((lum * (1.0 + lum / (white * white)) / (1.0 + lum)) / lum);
}
`;
