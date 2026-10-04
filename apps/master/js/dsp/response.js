/**
 * Analytic frequency response of the chain's filters.
 *
 * Used to draw the EQ curve the profiler decided on. The coefficient
 * formulas are the ones the Web Audio specification defines for
 * BiquadFilterNode (the RBJ cookbook), so what is drawn is the response that
 * is actually rendered - not a sketch of the band gains.
 *
 * Two spec quirks are reproduced faithfully, because getting them wrong
 * means drawing one curve and rendering another:
 *   - lowshelf and highshelf ignore Q and behave as S = 1 shelves;
 *   - lowpass and highpass take Q in *decibels*, not as a plain quality
 *     factor, while peaking takes it as a plain factor.
 */

/** Web Audio expresses lowpass/highpass Q in dB. 0.7071 (Butterworth) is -3.01 dB. */
export const BUTTERWORTH_Q_DB = 20 * Math.log10(Math.SQRT1_2);

/** Convert a classic quality factor to the dB value lowpass/highpass want. */
export function qToDb(q) {
  return 20 * Math.log10(q);
}

/** Biquad coefficients for a Web Audio filter type. */
export function biquadCoefficients(type, freq, q, gainDb, sampleRate) {
  const w0 = (2 * Math.PI * freq) / sampleRate;
  const cos = Math.cos(w0);
  const sin = Math.sin(w0);
  const A = Math.pow(10, gainDb / 40);

  switch (type) {
    case 'peaking': {
      const alpha = sin / (2 * q);
      return {
        b: [1 + alpha * A, -2 * cos, 1 - alpha * A],
        a: [1 + alpha / A, -2 * cos, 1 - alpha / A],
      };
    }
    case 'lowshelf': {
      const alpha = (sin / 2) * Math.SQRT2;
      const ap = A + 1;
      const am = A - 1;
      const twoSqrtAlpha = 2 * Math.sqrt(A) * alpha;
      return {
        b: [
          A * (ap - am * cos + twoSqrtAlpha),
          2 * A * (am - ap * cos),
          A * (ap - am * cos - twoSqrtAlpha),
        ],
        a: [
          ap + am * cos + twoSqrtAlpha,
          -2 * (am + ap * cos),
          ap + am * cos - twoSqrtAlpha,
        ],
      };
    }
    case 'highshelf': {
      const alpha = (sin / 2) * Math.SQRT2;
      const ap = A + 1;
      const am = A - 1;
      const twoSqrtAlpha = 2 * Math.sqrt(A) * alpha;
      return {
        b: [
          A * (ap + am * cos + twoSqrtAlpha),
          -2 * A * (am + ap * cos),
          A * (ap + am * cos - twoSqrtAlpha),
        ],
        a: [
          ap - am * cos + twoSqrtAlpha,
          2 * (am - ap * cos),
          ap - am * cos - twoSqrtAlpha,
        ],
      };
    }
    case 'lowpass': {
      // Spec: alphaQdB = sin(w0) / (2 * 10^(Q/20))
      const alpha = sin / (2 * Math.pow(10, q / 20));
      return {
        b: [(1 - cos) / 2, 1 - cos, (1 - cos) / 2],
        a: [1 + alpha, -2 * cos, 1 - alpha],
      };
    }
    case 'highpass': {
      const alpha = sin / (2 * Math.pow(10, q / 20));
      return {
        b: [(1 + cos) / 2, -(1 + cos), (1 + cos) / 2],
        a: [1 + alpha, -2 * cos, 1 - alpha],
      };
    }
    default:
      throw new Error(`unsupported filter type ${type}`);
  }
}

/** Magnitude in dB of one biquad at `freq`. */
export function biquadMagnitudeDb(coeffs, freq, sampleRate) {
  const { b, a } = coeffs;
  const w = (2 * Math.PI * freq) / sampleRate;
  const cos1 = Math.cos(w);
  const sin1 = Math.sin(w);
  const cos2 = Math.cos(2 * w);
  const sin2 = Math.sin(2 * w);
  const numRe = b[0] + b[1] * cos1 + b[2] * cos2;
  const numIm = -(b[1] * sin1 + b[2] * sin2);
  const denRe = a[0] + a[1] * cos1 + a[2] * cos2;
  const denIm = -(a[1] * sin1 + a[2] * sin2);
  const num = Math.hypot(numRe, numIm);
  const den = Math.hypot(denRe, denIm);
  return 20 * Math.log10(Math.max(1e-9, num / Math.max(1e-12, den)));
}

/**
 * Composite response in dB of a list of band definitions with gains.
 * @param {Array<{type:string, freq:number, q:number}>} bands
 * @param {Array<number>} gains dB per band
 * @param {Array<number>} frequencies evaluation points, Hz
 */
export function compositeResponse(bands, gains, frequencies, sampleRate) {
  const out = new Float64Array(frequencies.length);
  for (let i = 0; i < bands.length; i++) {
    const gain = gains[i] ?? 0;
    if (Math.abs(gain) < 1e-4) continue;
    const coeffs = biquadCoefficients(
      bands[i].type, bands[i].freq, bands[i].q, gain, sampleRate,
    );
    for (let f = 0; f < frequencies.length; f++) {
      out[f] += biquadMagnitudeDb(coeffs, frequencies[f], sampleRate);
    }
  }
  return out;
}

/** Log-spaced frequency axis, inclusive of both ends. */
export function logFrequencies(count, lo = 20, hi = 20000) {
  const out = new Float64Array(count);
  const a = Math.log2(lo);
  const b = Math.log2(hi);
  for (let i = 0; i < count; i++) out[i] = Math.pow(2, a + ((b - a) * i) / (count - 1));
  return out;
}

/**
 * Smooth a power spectrum to a fractional-octave resolution so it is
 * readable as a curve rather than a hedge.
 */
export function octaveSmooth(power, fftSize, sampleRate, frequencies, fraction = 6) {
  const binHz = sampleRate / fftSize;
  const out = new Float64Array(frequencies.length);
  const factor = Math.pow(2, 1 / (2 * fraction));
  for (let i = 0; i < frequencies.length; i++) {
    const lo = Math.max(1, Math.floor(frequencies[i] / factor / binHz));
    const hi = Math.min(power.length - 1, Math.ceil((frequencies[i] * factor) / binHz));
    let sum = 0;
    let count = 0;
    for (let b = lo; b <= hi; b++) { sum += power[b]; count++; }
    if (count === 0) {
      const nearest = Math.min(power.length - 1, Math.max(1, Math.round(frequencies[i] / binHz)));
      out[i] = 10 * Math.log10(power[nearest] + 1e-20);
    } else {
      out[i] = 10 * Math.log10(sum / count + 1e-20);
    }
  }
  return out;
}
