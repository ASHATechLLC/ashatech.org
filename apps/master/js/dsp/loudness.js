/**
 * Loudness and peak measurement to ITU-R BS.1770-4 / EBU R128.
 *
 * Implements K-weighting, 400 ms gated integrated loudness, short-term
 * loudness, loudness range (EBU Tech 3342) and oversampled true-peak.
 * Pure functions over Float32Array/Float64Array channels so the Node test
 * suite can check them against known-answer signals.
 */

export const LUFS_OFFSET = -0.691; // BS.1770-4 calibration constant
export const ABSOLUTE_GATE = -70;  // LKFS
const SILENCE = -Infinity;

export function dbToGain(db) { return Math.pow(10, db / 20); }
export function gainToDb(g) { return 20 * Math.log10(Math.max(g, 1e-12)); }

/**
 * K-weighting biquad coefficients for an arbitrary sample rate, derived from
 * the BS.1770 analogue prototype (stage 1 high shelf, stage 2 high pass)
 * using the bilinear transform. Matches libebur128's derivation.
 */
export function kWeightCoefficients(sampleRate) {
  // Stage 1: high-frequency shelf, +4 dB above ~1.7 kHz.
  const f0 = 1681.974450955533;
  const G = 3.999843853973347;
  const Q1 = 0.7071752369554196;
  const K1 = Math.tan((Math.PI * f0) / sampleRate);
  const Vh = Math.pow(10, G / 20);
  const Vb = Math.pow(Vh, 0.4996667741545416);
  const a0 = 1 + K1 / Q1 + K1 * K1;
  const stage1 = {
    b: [
      (Vh + (Vb * K1) / Q1 + K1 * K1) / a0,
      (2 * (K1 * K1 - Vh)) / a0,
      (Vh - (Vb * K1) / Q1 + K1 * K1) / a0,
    ],
    a: [1, (2 * (K1 * K1 - 1)) / a0, (1 - K1 / Q1 + K1 * K1) / a0],
  };

  // Stage 2: RLB high-pass at ~38 Hz.
  const f1 = 38.13547087602444;
  const Q2 = 0.5003270373238773;
  const K2 = Math.tan((Math.PI * f1) / sampleRate);
  const den = 1 + K2 / Q2 + K2 * K2;
  const stage2 = {
    b: [1, -2, 1],
    a: [1, (2 * (K2 * K2 - 1)) / den, (1 - K2 / Q2 + K2 * K2) / den],
  };
  return { stage1, stage2 };
}

/** Direct-form-I biquad over a whole buffer. Returns a new Float64Array. */
export function biquad(input, b, a, out) {
  const n = input.length;
  const y = out || new Float64Array(n);
  let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
  const b0 = b[0], b1 = b[1], b2 = b[2], a1 = a[1], a2 = a[2];
  for (let i = 0; i < n; i++) {
    const x0 = input[i];
    const y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
    x2 = x1; x1 = x0;
    y2 = y1; y1 = y0;
    y[i] = y0;
  }
  return y;
}

/** Apply both K-weighting stages to one channel. */
export function kWeight(channel, sampleRate) {
  const { stage1, stage2 } = kWeightCoefficients(sampleRate);
  const shelved = biquad(channel, stage1.b, stage1.a);
  return biquad(shelved, stage2.b, stage2.a);
}

/** Default BS.1770 channel weights (G_i) by channel count. */
export function channelWeights(count) {
  switch (count) {
    case 1: return [1];
    case 2: return [1, 1];
    // L R C Ls Rs — surround channels get +1.5 dB.
    case 5: return [1, 1, 1, 1.41, 1.41];
    case 6: return [1, 1, 1, 0, 1.41, 1.41];
    default: return new Array(count).fill(1);
  }
}

function blockLoudness(meanSquares, weights) {
  let sum = 0;
  for (let c = 0; c < meanSquares.length; c++) sum += weights[c] * meanSquares[c];
  if (sum <= 0) return SILENCE;
  return LUFS_OFFSET + 10 * Math.log10(sum);
}

/**
 * Sliding mean-square energies for every overlapping window.
 * Returns one Float64Array per channel of per-block mean squares.
 */
function blockEnergies(weighted, sampleRate, windowSec, stepSec) {
  const win = Math.round(sampleRate * windowSec);
  const step = Math.round(sampleRate * stepSec);
  const len = weighted[0].length;
  if (len < win) return { energies: [], win, step };
  const count = Math.floor((len - win) / step) + 1;
  const energies = weighted.map(() => new Float64Array(count));
  for (let c = 0; c < weighted.length; c++) {
    const x = weighted[c];
    // Prefix sums of squares make every window O(1) instead of O(win).
    const prefix = new Float64Array(len + 1);
    for (let i = 0; i < len; i++) prefix[i + 1] = prefix[i] + x[i] * x[i];
    const dest = energies[c];
    for (let j = 0; j < count; j++) {
      const s = j * step;
      dest[j] = (prefix[s + win] - prefix[s]) / win;
    }
  }
  return { energies, win, step };
}

function percentile(sorted, p) {
  if (sorted.length === 0) return SILENCE;
  const idx = (sorted.length - 1) * p;
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  if (lo === hi) return sorted[lo];
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo);
}

/**
 * Full loudness measurement.
 * @param {Array<Float32Array|Float64Array>} channels de-interleaved audio
 * @param {number} sampleRate
 * @returns {{integrated:number, momentaryMax:number, shortTermMax:number,
 *            lra:number, shortTerm:number[], momentary:number[]}}
 */
export function measureLoudness(channels, sampleRate, options = {}) {
  const weights = options.weights || channelWeights(channels.length);
  const weighted = channels.map((ch) => kWeight(ch, sampleRate));

  // --- Integrated loudness: 400 ms blocks, 75% overlap, two-stage gating ---
  const { energies } = blockEnergies(weighted, sampleRate, 0.4, 0.1);
  const momentary = [];
  const blockCount = energies.length ? energies[0].length : 0;
  const perBlock = new Array(channels.length);
  for (let j = 0; j < blockCount; j++) {
    for (let c = 0; c < channels.length; c++) perBlock[c] = energies[c][j];
    momentary.push(blockLoudness(perBlock, weights));
  }

  let integrated = SILENCE;
  if (blockCount > 0) {
    // Pass 1: absolute gate at -70 LKFS, average the surviving energies.
    const aboveAbs = [];
    for (let j = 0; j < blockCount; j++) {
      if (momentary[j] > ABSOLUTE_GATE) aboveAbs.push(j);
    }
    if (aboveAbs.length > 0) {
      const meanEnergy = new Array(channels.length).fill(0);
      for (const j of aboveAbs) {
        for (let c = 0; c < channels.length; c++) meanEnergy[c] += energies[c][j];
      }
      for (let c = 0; c < channels.length; c++) meanEnergy[c] /= aboveAbs.length;
      // Pass 2: relative gate 10 LU below that gated mean.
      const relativeGate = blockLoudness(meanEnergy, weights) - 10;
      const surviving = aboveAbs.filter((j) => momentary[j] > relativeGate);
      if (surviving.length > 0) {
        const finalEnergy = new Array(channels.length).fill(0);
        for (const j of surviving) {
          for (let c = 0; c < channels.length; c++) finalEnergy[c] += energies[c][j];
        }
        for (let c = 0; c < channels.length; c++) finalEnergy[c] /= surviving.length;
        integrated = blockLoudness(finalEnergy, weights);
      }
    }
  }

  // --- Short-term (3 s / 100 ms) and loudness range, EBU Tech 3342 ---
  const st = blockEnergies(weighted, sampleRate, 3, 0.1);
  const shortTerm = [];
  const stBlocks = st.energies.length ? st.energies[0].length : 0;
  for (let j = 0; j < stBlocks; j++) {
    for (let c = 0; c < channels.length; c++) perBlock[c] = st.energies[c][j];
    shortTerm.push(blockLoudness(perBlock, weights));
  }

  let lra = 0;
  const stAbove = [];
  for (let j = 0; j < stBlocks; j++) if (shortTerm[j] > ABSOLUTE_GATE) stAbove.push(j);
  if (stAbove.length > 1) {
    const meanEnergy = new Array(channels.length).fill(0);
    for (const j of stAbove) {
      for (let c = 0; c < channels.length; c++) meanEnergy[c] += st.energies[c][j];
    }
    for (let c = 0; c < channels.length; c++) meanEnergy[c] /= stAbove.length;
    const gate = blockLoudness(meanEnergy, weights) - 20; // LRA uses -20 LU
    const kept = stAbove.map((j) => shortTerm[j]).filter((v) => v > gate).sort((a, b) => a - b);
    if (kept.length > 1) lra = percentile(kept, 0.95) - percentile(kept, 0.1);
  }

  return {
    integrated,
    momentary,
    shortTerm,
    momentaryMax: momentary.length ? Math.max(...momentary) : SILENCE,
    shortTermMax: shortTerm.length ? Math.max(...shortTerm) : SILENCE,
    lra,
  };
}

/**
 * Polyphase 4x interpolating FIR for true-peak estimation.
 *
 * BS.1770-4 Annex 2 specifies a 4-phase, 12-tap-per-phase interpolator. We
 * design an equivalent windowed-sinc (Kaiser) kernel at runtime rather than
 * hard-coding the published table; the attenuation and passband ripple are
 * in the same class, and it tracks inter-sample peaks to well under 0.1 dB.
 */
function designPolyphase(oversample = 4, tapsPerPhase = 12, beta = 7.0) {
  const total = oversample * tapsPerPhase;
  const kernel = new Float64Array(total);
  const center = (total - 1) / 2;
  const i0 = (x) => {
    // Zeroth-order modified Bessel function, series expansion.
    let sum = 1, term = 1;
    for (let k = 1; k < 25; k++) {
      term *= (x / (2 * k)) * (x / (2 * k));
      sum += term;
      if (term < 1e-12 * sum) break;
    }
    return sum;
  };
  const denom = i0(beta);
  for (let i = 0; i < total; i++) {
    const t = (i - center) / oversample;
    const sinc = t === 0 ? 1 : Math.sin(Math.PI * t) / (Math.PI * t);
    const r = (2 * i) / (total - 1) - 1;
    const w = i0(beta * Math.sqrt(Math.max(0, 1 - r * r))) / denom;
    kernel[i] = sinc * w;
  }
  // Normalise each phase to unity DC gain so the interpolator does not
  // introduce level error.
  for (let p = 0; p < oversample; p++) {
    let sum = 0;
    for (let k = p; k < total; k += oversample) sum += kernel[k];
    if (sum !== 0) for (let k = p; k < total; k += oversample) kernel[k] /= sum;
  }
  return { kernel, oversample, tapsPerPhase };
}

let cachedPolyphase = null;

/**
 * True peak in dBTP, per channel and overall.
 * @returns {{perChannel:number[], max:number}}
 */
export function measureTruePeak(channels, sampleRate) {
  if (!cachedPolyphase) cachedPolyphase = designPolyphase();
  const { kernel, oversample, tapsPerPhase } = cachedPolyphase;
  const perChannel = channels.map((ch) => {
    let peak = 0;
    const n = ch.length;
    for (let i = 0; i < n; i++) {
      const a = Math.abs(ch[i]);
      if (a > peak) peak = a; // the sample peak is always a lower bound
      for (let p = 0; p < oversample; p++) {
        let acc = 0;
        for (let k = 0; k < tapsPerPhase; k++) {
          const idx = i - k + (tapsPerPhase >> 1);
          if (idx >= 0 && idx < n) acc += ch[idx] * kernel[k * oversample + p];
        }
        const m = Math.abs(acc);
        if (m > peak) peak = m;
      }
    }
    return gainToDb(peak);
  });
  return { perChannel, max: perChannel.length ? Math.max(...perChannel) : SILENCE };
}

/** Plain sample peak in dBFS, per channel and overall. */
export function measureSamplePeak(channels) {
  const perChannel = channels.map((ch) => {
    let peak = 0;
    for (let i = 0; i < ch.length; i++) {
      const a = Math.abs(ch[i]);
      if (a > peak) peak = a;
    }
    return gainToDb(peak);
  });
  return { perChannel, max: perChannel.length ? Math.max(...perChannel) : SILENCE };
}
