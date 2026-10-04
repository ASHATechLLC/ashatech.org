/**
 * A/B playback of the premaster against the master.
 *
 * Switching between two versions is only informative if they are at the same
 * loudness - otherwise the louder one always "sounds better". Level matching
 * is therefore on by default, and it works by attenuating whichever version
 * is louder rather than boosting the quieter one, so nothing clips.
 */

export class AbPlayer extends EventTarget {
  constructor() {
    super();
    this.ctx = null;
    this.buffers = { before: null, after: null };
    this.loudness = { before: null, after: null };
    this.source = null;
    this.gainNode = null;
    this.which = 'after';
    this.levelMatch = true;
    this.startedAt = 0;
    this.offset = 0;
    this.playing = false;
    this._raf = null;
  }

  setVersions({ before, after, beforeLufs, afterLufs }) {
    this.buffers = { before, after };
    this.loudness = { before: beforeLufs, after: afterLufs };
    this.offset = 0;
    this.stop();
  }

  get duration() {
    const buffer = this.buffers[this.which] || this.buffers.after || this.buffers.before;
    return buffer ? buffer.duration : 0;
  }

  /** Playback gain so both versions sit at the quieter one's loudness. */
  gainFor(which) {
    if (!this.levelMatch) return 1;
    const { before, after } = this.loudness;
    if (!Number.isFinite(before) || !Number.isFinite(after)) return 1;
    const reference = Math.min(before, after);
    const own = which === 'before' ? before : after;
    return Math.pow(10, (reference - own) / 20);
  }

  async ensureContext() {
    if (!this.ctx) {
      this.ctx = new (window.AudioContext || window.webkitAudioContext)();
    }
    if (this.ctx.state === 'suspended') await this.ctx.resume();
    return this.ctx;
  }

  get position() {
    if (!this.playing || !this.ctx) return this.offset;
    return Math.min(this.duration, this.offset + (this.ctx.currentTime - this.startedAt));
  }

  async play(fromSeconds = null) {
    const buffer = this.buffers[this.which];
    if (!buffer) return;
    await this.ensureContext();
    this._teardownSource();
    if (fromSeconds !== null) this.offset = Math.max(0, Math.min(fromSeconds, this.duration));

    this.source = this.ctx.createBufferSource();
    this.source.buffer = buffer;
    this.gainNode = this.ctx.createGain();
    this.gainNode.gain.value = this.gainFor(this.which);
    this.source.connect(this.gainNode);
    this.gainNode.connect(this.ctx.destination);
    this.source.onended = () => {
      if (!this.playing) return;
      // Natural end of the track.
      this.playing = false;
      this.offset = 0;
      this.dispatchEvent(new Event('ended'));
      this.dispatchEvent(new Event('change'));
    };
    this.startedAt = this.ctx.currentTime;
    this.source.start(0, this.offset);
    this.playing = true;
    this.dispatchEvent(new Event('change'));
    this._tick();
  }

  _tick() {
    cancelAnimationFrame(this._raf);
    const step = () => {
      if (!this.playing) return;
      this.dispatchEvent(new Event('position'));
      this._raf = requestAnimationFrame(step);
    };
    this._raf = requestAnimationFrame(step);
  }

  pause() {
    if (!this.playing) return;
    this.offset = this.position;
    this._teardownSource();
    this.playing = false;
    cancelAnimationFrame(this._raf);
    this.dispatchEvent(new Event('change'));
  }

  stop() {
    this._teardownSource();
    this.playing = false;
    this.offset = 0;
    cancelAnimationFrame(this._raf);
    this.dispatchEvent(new Event('change'));
  }

  async toggle() {
    if (this.playing) this.pause();
    else await this.play();
  }

  /** Switch version without losing the playhead - the point of an A/B. */
  async select(which) {
    if (which === this.which) return;
    const wasPlaying = this.playing;
    const at = this.position;
    this.which = which;
    if (wasPlaying) await this.play(at);
    else {
      this.offset = at;
      this.dispatchEvent(new Event('change'));
    }
  }

  setLevelMatch(enabled) {
    this.levelMatch = enabled;
    if (this.gainNode && this.ctx) {
      this.gainNode.gain.setTargetAtTime(this.gainFor(this.which), this.ctx.currentTime, 0.01);
    }
    this.dispatchEvent(new Event('change'));
  }

  async seek(seconds) {
    const wasPlaying = this.playing;
    this.offset = Math.max(0, Math.min(seconds, this.duration));
    if (wasPlaying) await this.play(this.offset);
    else this.dispatchEvent(new Event('change'));
  }

  _teardownSource() {
    if (this.source) {
      this.source.onended = null;
      try { this.source.stop(); } catch { /* already stopped */ }
      this.source.disconnect();
      this.source = null;
    }
    if (this.gainNode) {
      this.gainNode.disconnect();
      this.gainNode = null;
    }
  }
}
