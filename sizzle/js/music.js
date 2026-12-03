// The cook's own records, and the clock the stove dances to.
//
// jukebox.py: "we're pivoting. we're saying the guy likes old timey music that
// all happens to be old enough to be public domain." The phone plays the same
// files; the pulse was measured once (tools/bake_music.py, the 78-era band the
// ears use) and ships as JSON, so playback and the beat read the SAME clock --
// audio.currentTime -- and nothing on the phone analyses sound.
//
// Ivy, Aug 27 2026: "They dance to the music but as a hint system." So this
// module only says WHEN: onsets (with strength), the off-beats between them,
// the period, and how loud the record is right now. What each pan does with a
// beat is the page's business (index.html) and the dancer's (sim/dance.js).
export class Music {
  constructor(base = './') {
    this.base = base; this.index = null; this.rec = null; this.audio = null;
    this.i = 0; this.next = 0; this.started = false; this.fixed = null;
  }
  async load(fixed = null) {
    this.index = await (await fetch(this.base + 'assets/music/index.json')).json();
    this.fixed = fixed;
  }
  /** call from a user gesture (mobile autoplay rules) */
  async start() {
    if (this.started || !this.index) return;
    this.started = true;
    await this.cue(this.fixed ?? Math.floor(Math.random() * this.index.records.length));
  }
  async cue(k) {
    const rec = this.index.records[k % this.index.records.length];
    this.rec = await (await fetch(this.base + 'assets/music/' + rec.name + '.json')).json();
    this.i = 0;
    if (!this.audio) { this.audio = new Audio(); this.audio.preload = 'auto'; }
    this.audio.src = this.base + this.rec.file;
    this.audio.onended = () => this.cue(k + 1);
    try { await this.audio.play(); } catch (e) { this.started = false; }
  }
  get period() { return this.rec ? 60 / this.rec.bpm : 0.5; }
  get t() { return this.audio ? this.audio.currentTime : 0; }
  /** loudness 0..1 right now, from the baked envelope */
  energy() {
    if (!this.rec) return 0;
    const e = this.rec.env, k = Math.min(e.length - 1, Math.floor(this.t * this.rec.env_hz));
    return e[k] || 0;
  }
  /** everything that struck since the last call: [{t, strength, off}] */
  step() {
    const out = [];
    if (!this.rec || !this.audio || this.audio.paused) return out;
    const now = this.t, on = this.rec.onsets;
    while (this.i < on.length && on[this.i][0] <= now) {
      const [t, s] = on[this.i++];
      out.push({ t, strength: s, off: false });
    }
    // the off-beat: halfway to the next onset, for a pan that has lost its grace
    if (this.i < on.length && this.i > 0) {
      const a = on[this.i - 1][0], b = on[this.i][0], mid = (a + b) / 2;
      if (this._lastOff !== mid && now >= mid && b - a < this.period * 1.5) { this._lastOff = mid; out.push({ t: mid, strength: 0.5, off: true }); }
    }
    return out;
  }
}
