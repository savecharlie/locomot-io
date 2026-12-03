// The sizzle. What a cook hears is water leaving hot fat -- so this is not a
// sound effect, it is a reading of the same number the steam plume reads.
//
// ATTRIBUTES.md: T -> "sizzle pitch/loudness, shimmer, steam"; wetness ->
// "hiss, beads skittering, steam before sear". A hot pan looks like a cold pan;
// this is how you tell them apart. Per pan, one voice:
//   * HISS   -- white noise through a bandpass. Loudness follows the rate
//              water leaves (wetness x heat); as the food dries the band
//              narrows and climbs (a wet pan is a low broad roar, a nearly dry
//              one a thin high fizz).
//   * CRACKLE -- sparse clicks through a highpass, rate following fat
//              rendering (bacon, sausage) and rising when something burns.
//   * TRANSIENTS -- the pan's own events (pan.say): 'land' is the hiss burst
//              of wet food meeting iron, scaled by force; 'lay' a smaller one;
//              the flip's landing the same through 'land'.
// Starts on the first touch, with the record (mobile autoplay rules). Levels
// sit under the record: the music is the room, the sizzle is the pan.
export class Sizzle {
  constructor() { this.ctx = null; this.voices = new Map(); this.started = false; this.master = null; }
  start() {
    if (this.started) return;
    const AC = window.AudioContext || window.webkitAudioContext; if (!AC) return;
    this.ctx = new AC(); this.started = true;
    this.master = this.ctx.createGain(); this.master.gain.value = 0.55; this.master.connect(this.ctx.destination);
    // one noise buffer for everyone
    const sr = this.ctx.sampleRate, len = sr * 2, buf = this.ctx.createBuffer(1, len, sr), d = buf.getChannelData(0);
    for (let i = 0; i < len; i++) d[i] = Math.random() * 2 - 1;
    this.noise = buf;
    if (this.ctx.state === 'suspended') this.ctx.resume();
  }
  voice(idx) {
    let v = this.voices.get(idx); if (v) return v;
    const c = this.ctx;
    const src = c.createBufferSource(); src.buffer = this.noise; src.loop = true;
    const bp = c.createBiquadFilter(); bp.type = 'bandpass'; bp.frequency.value = 900; bp.Q.value = 0.7;
    const g = c.createGain(); g.gain.value = 0;
    src.connect(bp); bp.connect(g); g.connect(this.master); src.start();
    // crackle: a second noise path, highpassed, gated by short random envelopes
    const src2 = c.createBufferSource(); src2.buffer = this.noise; src2.loop = true;
    const hp = c.createBiquadFilter(); hp.type = 'highpass'; hp.frequency.value = 2600;
    const g2 = c.createGain(); g2.gain.value = 0;
    src2.connect(hp); hp.connect(g2); g2.connect(this.master); src2.start();
    // transient burst path
    const src3 = c.createBufferSource(); src3.buffer = this.noise; src3.loop = true;
    const bp3 = c.createBiquadFilter(); bp3.type = 'bandpass'; bp3.frequency.value = 1400; bp3.Q.value = 0.5;
    const g3 = c.createGain(); g3.gain.value = 0;
    src3.connect(bp3); bp3.connect(g3); g3.connect(this.master); src3.start();
    // fire: a low roar (noise, lowpassed) -- and the extinguisher: broadband, loud
    const src4 = c.createBufferSource(); src4.buffer = this.noise; src4.loop = true;
    const lp = c.createBiquadFilter(); lp.type = 'lowpass'; lp.frequency.value = 420; lp.Q.value = 0.8;
    const g4 = c.createGain(); g4.gain.value = 0; src4.connect(lp); lp.connect(g4); g4.connect(this.master); src4.start();
    const src5 = c.createBufferSource(); src5.buffer = this.noise; src5.loop = true;
    const hp5 = c.createBiquadFilter(); hp5.type = 'highpass'; hp5.frequency.value = 1800;
    const g5 = c.createGain(); g5.gain.value = 0; src5.connect(hp5); hp5.connect(g5); g5.connect(this.master); src5.start();
    v = { bp, g, hp, g2, g3, g4, g5, next: 0, level: 0 }; this.voices.set(idx, v); return v;
  }
  /** per frame: state[idx] = {evap 0..1, dry 0..1, fat 0..1, burn 0..1, heat 0..1} */
  step(dt, states) {
    if (!this.started || !this.ctx) return;
    const t = this.ctx.currentTime;
    for (const [idx, s] of states) {
      const v = this.voice(idx);
      // the hiss: loudness with evaporation, band climbing as it dries
      const level = Math.min(1, s.evap * (0.35 + 0.65 * s.heat));
      v.level += (level - v.level) * Math.min(1, dt * 6);
      v.g.gain.setTargetAtTime(0.22 * v.level, t, 0.05);
      v.bp.frequency.setTargetAtTime(500 + 2200 * s.dry, t, 0.2);
      v.bp.Q.setTargetAtTime(0.6 + 1.6 * s.dry, t, 0.2);
      // BURNING IS SILENCE. The sizzle is water vaporising (every sound a vapour
      // cavity -- Physics of Fluids 2022); once the food is browned through no
      // water is released and the sizzle STOPS, and burning happens in that
      // quiet. So burn does not add a sound, it removes one. The only thing
      // that still pops is FAT, and only where the food has fat to render.
      // (Ivy: "it rattles funny when burning" then "burning doesn't click.
      // Study burning sounds.")
      const rate = 5 * s.fat;                                     // fat pops per second, at most
      if (rate > 0.2 && t >= v.next) {
        const amp = (0.05 + 0.06 * s.fat) * (0.4 + 0.6 * Math.random());
        v.g2.gain.cancelScheduledValues(t);
        v.g2.gain.setValueAtTime(amp, t);
        v.g2.gain.exponentialRampToValueAtTime(0.0005, t + 0.006 + 0.012 * Math.random());
        v.next = t + (-Math.log(1 - Math.random()) / rate);        // exponential gaps: never a rhythm
      }
      // FIRE roars low and flickers; the EXTINGUISHER is a loud broadband hiss while held
      const fl = (s.fire || 0) * (0.75 + 0.25 * Math.sin(t * 13.1) * Math.sin(t * 7.3));
      v.g4.gain.setTargetAtTime(0.45 * fl, t, 0.08);
      v.g5.gain.setTargetAtTime(s.extinguish ? 0.7 : 0, t, 0.03);
      // and the hiss goes OUT as it burns: there is no water left to make it
      if (s.burn > 0) v.g.gain.setTargetAtTime(0.22 * v.level * Math.max(0, 1 - 1.6 * s.burn), t, 0.15);
    }
  }
  /** a pan event: {k, f, i} */
  event(e) {
    if (!this.started || !this.ctx) return;
    const v = this.voice(e.i), t = this.ctx.currentTime, f = Math.min(1, e.f || 1);
    const amp = e.k === 'land' ? 0.5 * f : e.k === 'lay' ? 0.25 * f : e.k === 'plate' ? 0.12 : 0;
    if (amp <= 0) return;
    v.g3.gain.cancelScheduledValues(t);
    v.g3.gain.setValueAtTime(amp, t);
    v.g3.gain.exponentialRampToValueAtTime(0.001, t + 0.35 + 0.4 * f);
  }
}
