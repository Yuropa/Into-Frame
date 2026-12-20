// A bundle's sounds in the browser (FORMAT.md "sounds"), placed in space with Web Audio.
// The same model of loudness as Unity's IFSound and the rendered videos (server/pipeline/
// soundscape/mix.py): a level in dB at 1 m, less 20 log10(distance), faded out toward
// `audible_m`, played at half its difference from `full_scale_db`. Each emitter is an HRTF
// panner at its object, a boat's goes with the boat; the ambience is a bed with no direction.
// The viewer has no physics, so the impacts, splashes and breaks are not played here; wind and
// waves are the photographed day's. Audio starts only after the user turns it on (browsers
// allow sound only after a gesture).

const SQUEEZE = 0.5;

export class SceneSound {
  constructor() {
    this.ctx = null;
    this.master = null;
    this.on = false;
    this.volume = 0.8;
    this.doc = null;
    this.base = '';
    this.voices = [];
    this.buffers = new Map();
    this.movers = [];
    this.token = 0;
  }

  get available() { return !!(this.doc && (this.doc.sounds || []).some((s) => s.role === 'ambience' || s.role === 'emitter')); }

  /** A new scene: its sounds.json (if any) and its movers by index in instances.json. */
  async setScene(base, manifest, movers) {
    const token = ++this.token;
    this.stopAll();
    this.doc = null;
    this.base = base;
    this.movers = movers || [];
    const file = manifest && manifest.sounds && manifest.sounds.file;
    if (!file) return false;
    try {
      const r = await fetch(base + file);
      if (!r.ok) return false;
      const doc = await r.json();
      if (token !== this.token) return false;
      this.doc = doc;
    } catch (e) {
      console.warn('sounds not loaded:', e && e.message);
      return false;
    }
    if (this.on) await this.start(token);
    return this.available;
  }

  /** Turn sound on or off; the first call must come from a click or key press. */
  async toggle() {
    this.on = !this.on;
    if (this.on) {
      if (!this.ctx) {
        const AC = window.AudioContext || window.webkitAudioContext;
        if (!AC) { this.on = false; return false; }
        this.ctx = new AC();
        this.master = this.ctx.createGain();
        this.master.gain.value = this.volume;
        this.master.connect(this.ctx.destination);
      }
      await this.ctx.resume();
      if (!this.voices.length) await this.start(this.token);
      this.master.gain.setTargetAtTime(this.volume, this.ctx.currentTime, 0.05);
    } else if (this.ctx) {
      this.master.gain.setTargetAtTime(0, this.ctx.currentTime, 0.05);
    }
    return this.on;
  }

  async buffer(rel) {
    if (this.buffers.has(rel)) return this.buffers.get(rel);
    const p = fetch(this.base + rel).then((r) => (r.ok ? r.arrayBuffer() : Promise.reject(new Error(`${rel}: ${r.status}`))))
      .then((a) => this.ctx.decodeAudioData(a)).catch((e) => { console.warn('sound not decoded:', e && e.message); return null; });
    this.buffers.set(rel, p);
    return p;
  }

  async start(token) {
    if (!this.doc || !this.ctx) return;
    this.buffers.clear();
    this.full = this.doc.full_scale_db || 80;
    for (const s of this.doc.sounds || []) {
      if (s.role !== 'ambience' && s.role !== 'emitter') continue;
      const clips = (await Promise.all((s.files || []).map((f) => this.buffer(f.file)))).filter(Boolean);
      if (token !== this.token) return;
      if (!clips.length) continue;
      const add = (mover, point) => this.voices.push(this.voice(s, clips, mover, point));
      if (s.role === 'ambience') { add(-1, null); continue; }
      for (const m of s.movers || []) add(m, null);
      const pts = s.points || [];
      if (!pts.length) continue;
      if (s.place === 'nearest') add(-1, null);
      else for (const p of pts) add(-1, p);
    }
  }

  voice(s, clips, mover, point) {
    const ctx = this.ctx;
    const gain = ctx.createGain();
    gain.gain.value = 0;
    let panner = null;
    if (s.role === 'emitter') {
      panner = ctx.createPanner();
      panner.panningModel = 'HRTF';
      panner.distanceModel = 'inverse';
      panner.rolloffFactor = 0;           // the distance is in the gain already
      gain.connect(panner).connect(this.master);
    } else {
      gain.connect(this.master);
    }
    const v = { s, clips, mover, point, gain, panner, src: null, next: 0, was: null, top: 0 };
    if ((s.mode || 'loop') === 'loop') {
      const src = ctx.createBufferSource();
      src.buffer = clips[Math.floor(Math.random() * clips.length)];
      src.loop = true;
      src.connect(gain);
      src.start(0, Math.random() * 0.95 * src.buffer.duration);    // two of a kind do not beat together
      v.src = src;
    } else {
      v.next = ctx.currentTime + Math.random() * (s.every_s || 30);
    }
    return v;
  }

  stopAll() {
    for (const v of this.voices) {
      try { if (v.src) v.src.stop(); } catch (e) { /* already stopped */ }
      v.gain.disconnect();
      if (v.panner) v.panner.disconnect();
    }
    this.voices = [];
  }

  /** Every frame: the listener at the camera, each source where its thing is. */
  update(camera, dt) {
    if (!this.on || !this.ctx || !this.voices.length) return;
    const ctx = this.ctx, now = ctx.currentTime, L = ctx.listener;
    camera.updateMatrixWorld();
    const e = camera.matrixWorld.elements;
    const ex = e[12], ey = e[13], ez = e[14];
    const fx = -e[8], fy = -e[9], fz = -e[10], ux = e[4], uy = e[5], uz = e[6];
    if (L.positionX) {
      L.positionX.setTargetAtTime(ex, now, 0.02); L.positionY.setTargetAtTime(ey, now, 0.02); L.positionZ.setTargetAtTime(ez, now, 0.02);
      L.forwardX.setTargetAtTime(fx, now, 0.02); L.forwardY.setTargetAtTime(fy, now, 0.02); L.forwardZ.setTargetAtTime(fz, now, 0.02);
      L.upX.setTargetAtTime(ux, now, 0.02); L.upY.setTargetAtTime(uy, now, 0.02); L.upZ.setTargetAtTime(uz, now, 0.02);
    } else {
      L.setPosition(ex, ey, ez); L.setOrientation(fx, fy, fz, ux, uy, uz);
    }
    for (const v of this.voices) {
      const s = v.s;
      let x = ex, y = ey, z = ez, d = 1, on = 1;
      if (s.role === 'emitter') {
        if (v.mover >= 0) {
          const h = this.movers[v.mover];
          if (!h || !h.visible) { v.gain.gain.setTargetAtTime(0, now, 0.1); v.was = null; continue; }
          x = h.position.x; y = h.position.y; z = h.position.z;
          if (s.driven_by === 'speed') {
            const sp = v.was ? Math.hypot(x - v.was[0], z - v.was[2]) / Math.max(dt, 1e-3) : 0;
            v.was = [x, y, z];
            if (sp > 30) on = 1;                              // put back to the start of its course
            else { v.top = Math.max(v.top, sp); on = sp < 0.15 ? 0 : Math.min(1, 0.3 + 0.7 * sp / Math.max(v.top, 0.3)); }
          }
        } else if (v.point) {
          [x, y, z] = v.point;
        } else {
          // one wide thing (a river, a line of trees): from its nearest part, toward most of it
          let mx = 0, my = 0, mz = 0, sum = 0; d = Infinity;
          for (const p of s.points) {
            const tx = p[0] - ex, ty = p[1] - ey, tz = p[2] - ez;
            const r = Math.max(Math.hypot(tx, ty, tz), 0.5), w = 1 / (r * r);
            mx += tx * w / r; my += ty * w / r; mz += tz * w / r; sum += w; d = Math.min(d, r);
          }
          const n = Math.hypot(mx, my, mz) || 1;
          x = ex + mx / n * d; y = ey + my / n * d; z = ez + mz / n * d;
        }
        d = Math.max(Math.hypot(x - ex, y - ey, z - ez), 1);
        const P = v.panner;
        if (P.positionX) { P.positionX.setTargetAtTime(x, now, 0.05); P.positionY.setTargetAtTime(y, now, 0.05); P.positionZ.setTargetAtTime(z, now, 0.05); }
        else P.setPosition(x, y, z);
      }
      const audible = Math.max(s.audible_m || 60, 1);
      const k = Math.min(Math.max((d / audible - 0.7) / 0.3, 0), 1);
      const edge = s.role === 'emitter' ? 1 - k * k * (3 - 2 * k) : 1;
      const atEar = (s.level_db || 50) - (s.role === 'emitter' ? 20 * Math.log10(d) : 0);
      const g = Math.min(Math.pow(10, (atEar - this.full) * SQUEEZE / 20), 1) * edge * on;
      if ((s.mode || 'loop') === 'loop') {
        v.gain.gain.setTargetAtTime(g, now, 0.15);
      } else if (now >= v.next) {
        v.next = now - (s.every_s || 30) * Math.log(Math.max(Math.random(), 1e-3)) + 1;
        if (g > 1e-4) {
          const src = ctx.createBufferSource();
          src.buffer = v.clips[Math.floor(Math.random() * v.clips.length)];
          src.playbackRate.value = 0.95 + 0.1 * Math.random();
          src.connect(v.gain);
          v.gain.gain.setValueAtTime(g, now);
          src.start(now + d / 343);                       // seen before it is heard
        }
      }
    }
  }
}
