// The end of every food material: height -> normal, floats -> the byte
// textures the renderer uploads. egg.js did this inline first; bacon needed
// the same tail, so it lives here and any dish can use it.
export function newMaterial(w, h) {
  const N = w * h;
  return { w, h, alb: new Float64Array(N * 3), hgt: new Float64Array(N),
           rough: new Float64Array(N), mask: new Uint8Array(N),
           nrm: null, ao: null };   // a dish that rasterised real geometry supplies these
}

export function finishMaterial(M, metal = 0.0) {
  const { w: W, h: H, mask, hgt } = M;
  const N = W * H;
  if (!mask.some((v) => v)) return null;
  const nrm = new Uint8ClampedArray(N * 4);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const i = y * W + x;
    if (!mask[i]) continue;
    if (M.nrm) {                       // averaged face normals from a mesh
      let nx = M.nrm[i * 3], ny = M.nrm[i * 3 + 1], nz = M.nrm[i * 3 + 2];
      const m = Math.hypot(nx, ny, nz) || 1; nx /= m; ny /= m; nz /= m;
      nrm[i * 4] = (nx * 0.5 + 0.5) * 255; nrm[i * 4 + 1] = (ny * 0.5 + 0.5) * 255;
      nrm[i * 4 + 2] = (nz * 0.5 + 0.5) * 255; nrm[i * 4 + 3] = 255;
      continue;
    }
    const hx = ((x + 1 < W ? hgt[i + 1] : hgt[i]) - (x > 0 ? hgt[i - 1] : hgt[i])) * 0.5;
    const hy = ((y + 1 < H ? hgt[i + W] : hgt[i]) - (y > 0 ? hgt[i - W] : hgt[i])) * 0.5;
    let nx = -hx, ny = hy / 0.58, nz = 1.0;   // screen y grows toward the camera
    const m = Math.hypot(nx, ny, nz); nx /= m; ny /= m; nz /= m;
    nrm[i * 4] = (nx * 0.5 + 0.5) * 255; nrm[i * 4 + 1] = (ny * 0.5 + 0.5) * 255;
    nrm[i * 4 + 2] = (nz * 0.5 + 0.5) * 255; nrm[i * 4 + 3] = 255;
  }
  let lo = 1e9, hi = -1e9;
  for (let i = 0; i < N; i++) if (mask[i]) { if (hgt[i] < lo) lo = hgt[i]; if (hgt[i] > hi) hi = hgt[i]; }
  if (!(hi > lo)) { lo = 0; hi = 1; }
  const hg = new Uint8ClampedArray(N * 4), ab = new Uint8ClampedArray(N * 4), rg = new Uint8ClampedArray(N * 4);
  let rsum = 0, rn = 0;
  for (let i = 0; i < N; i++) {
    if (!mask[i]) continue;
    hg[i * 4] = (hgt[i] - lo) / (hi - lo) * 255; hg[i * 4 + 1] = 255; hg[i * 4 + 2] = M.ao ? M.ao[i] * 255 : 255; hg[i * 4 + 3] = 255;
    ab[i * 4] = M.alb[i * 3]; ab[i * 4 + 1] = M.alb[i * 3 + 1]; ab[i * 4 + 2] = M.alb[i * 3 + 2]; ab[i * 4 + 3] = 255;
    rg[i * 4] = M.rough[i] * 255; rg[i * 4 + 3] = 255;
    rsum += M.rough[i]; rn++;
  }
  return { alb: ab, nrm, hgt: hg, rough: rg, mask, lo, hi, roughMean: rsum / Math.max(rn, 1), metal };
}
