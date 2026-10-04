/**
 * Minimal iterative radix-2 FFT plus Welch-averaged magnitude spectra.
 * No dependencies: this ships to the browser as-is and is also imported by
 * the Node test suite.
 */

/** Precomputed twiddles + bit-reversal table for one transform size. */
export class FFT {
  constructor(size) {
    if (size < 2 || (size & (size - 1)) !== 0) {
      throw new Error(`FFT size must be a power of two, got ${size}`);
    }
    this.size = size;
    this.cos = new Float64Array(size / 2);
    this.sin = new Float64Array(size / 2);
    for (let i = 0; i < size / 2; i++) {
      this.cos[i] = Math.cos((-2 * Math.PI * i) / size);
      this.sin[i] = Math.sin((-2 * Math.PI * i) / size);
    }
    // Bit-reversal permutation.
    this.rev = new Uint32Array(size);
    const bits = Math.log2(size);
    for (let i = 0; i < size; i++) {
      let r = 0;
      for (let b = 0; b < bits; b++) if (i & (1 << b)) r |= 1 << (bits - 1 - b);
      this.rev[i] = r;
    }
  }

  /** In-place complex FFT over separate real/imag arrays of length `size`. */
  transform(re, im) {
    const n = this.size;
    const { rev, cos, sin } = this;
    for (let i = 0; i < n; i++) {
      const j = rev[i];
      if (j > i) {
        let t = re[i]; re[i] = re[j]; re[j] = t;
        t = im[i]; im[i] = im[j]; im[j] = t;
      }
    }
    for (let len = 2; len <= n; len <<= 1) {
      const half = len >> 1;
      const step = n / len;
      for (let i = 0; i < n; i += len) {
        for (let k = 0; k < half; k++) {
          const tw = k * step;
          const c = cos[tw];
          const s = sin[tw];
          const a = i + k;
          const b = a + half;
          const xr = re[b] * c - im[b] * s;
          const xi = re[b] * s + im[b] * c;
          re[b] = re[a] - xr;
          im[b] = im[a] - xi;
          re[a] += xr;
          im[a] += xi;
        }
      }
    }
  }

  /**
   * Magnitude spectrum of a real signal window. Returns size/2+1 bins,
   * scaled so a full-scale sine reads 1.0 at its bin (coherent gain
   * corrected for the supplied window).
   */
  magnitude(input, window, out) {
    const n = this.size;
    const re = this._re || (this._re = new Float64Array(n));
    const im = this._im || (this._im = new Float64Array(n));
    let winSum = 0;
    for (let i = 0; i < n; i++) {
      const w = window ? window[i] : 1;
      re[i] = (input[i] || 0) * w;
      im[i] = 0;
      winSum += w;
    }
    this.transform(re, im);
    const bins = n / 2 + 1;
    const res = out || new Float64Array(bins);
    const norm = 2 / (winSum || n);
    for (let i = 0; i < bins; i++) {
      res[i] = Math.hypot(re[i], im[i]) * norm;
    }
    // DC and Nyquist are not mirrored, so they must not be doubled.
    res[0] *= 0.5;
    res[bins - 1] *= 0.5;
    return res;
  }
}

export function hann(n) {
  const w = new Float64Array(n);
  for (let i = 0; i < n; i++) w[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (n - 1)));
  return w;
}

/**
 * Welch (averaged periodogram) power spectrum over a mono signal.
 *
 * `magnitude()` is scaled for amplitude (a full-scale sine reads 1.0 at its
 * bin), which overstates broadband power by the window's noise-gain ratio.
 * Here we rescale to be Parseval-consistent instead, so that
 * `sum(power) / 2 === mean square of the signal`. Band energies and every
 * ratio derived from them depend on that.
 */
export function welchPower(samples, fftSize = 4096, hopSize = fftSize / 2) {
  const fft = new FFT(fftSize);
  const win = hann(fftSize);
  let winSum = 0;
  let winSq = 0;
  for (let i = 0; i < fftSize; i++) {
    winSum += win[i];
    winSq += win[i] * win[i];
  }
  const powerFix = (winSum * winSum) / (fftSize * winSq);
  const bins = fftSize / 2 + 1;
  const acc = new Float64Array(bins);
  const mag = new Float64Array(bins);
  const frame = new Float64Array(fftSize);
  let frames = 0;
  for (let start = 0; start + fftSize <= samples.length; start += hopSize) {
    for (let i = 0; i < fftSize; i++) frame[i] = samples[start + i];
    fft.magnitude(frame, win, mag);
    for (let i = 0; i < bins; i++) acc[i] += mag[i] * mag[i];
    frames++;
  }
  if (frames === 0) {
    // Signal shorter than one window: zero-pad a single frame.
    frame.fill(0);
    for (let i = 0; i < Math.min(fftSize, samples.length); i++) frame[i] = samples[i];
    fft.magnitude(frame, win, mag);
    for (let i = 0; i < bins; i++) acc[i] = mag[i] * mag[i];
    frames = 1;
  }
  for (let i = 0; i < bins; i++) acc[i] = (acc[i] / frames) * powerFix;
  return { power: acc, frames, fftSize };
}
