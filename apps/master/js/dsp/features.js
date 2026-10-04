/**
 * Feature extraction for the mastering profiler.
 *
 * This module is the contract between the offline trainer
 * (tools/train-profiler.mjs) and the in-browser runtime: both import these
 * constants and functions, so a change to the layout or the normalisation
 * automatically applies to both. Retrain after editing anything here.
 */

import { FFT, hann } from './fft.js';
import { gainToDb, measureLoudness } from './loudness.js';

export const FEATURE_DIM = 26;
export const PARAM_DIM = 18;

/** 16 analysis bands, log-spaced 20 Hz -> 20 kHz (17 edges). */
export const BAND_EDGES = (() => {
  const edges = [];
  const lo = Math.log2(20);
  const hi = Math.log2(20000);
  for (let i = 0; i <= 16; i++) edges.push(Math.pow(2, lo + ((hi - lo) * i) / 16));
  return edges;
})();

export const BAND_CENTERS = BAND_EDGES.slice(0, -1).map(
  (e, i) => Math.sqrt(e * BAND_EDGES[i + 1]),
);

/**
 * Default spectral target: a pink-ish tilt, which is what a balanced master
 * tends to average out to. Bass is shelved rather than allowed to keep
 * rising, and the top octave rolls off slightly.
 *
 * Returned zero-mean in dB, so it describes a *shape* and carries no level.
 */
export const REFERENCE_TILT_DB_PER_OCT = 3.5;

export function referenceCurve(tiltDbPerOct = REFERENCE_TILT_DB_PER_OCT) {
  const curve = new Float64Array(16);
  for (let b = 0; b < 16; b++) {
    const f = BAND_CENTERS[b];
    let db = -tiltDbPerOct * Math.log2(f / 1000);
    // Below ~60 Hz the tilt flattens: real masters do not keep gaining 3.5
    // dB per octave down to 20 Hz.
    if (f < 60) db = -tiltDbPerOct * Math.log2(60 / 1000) - 2.5 * Math.log2(60 / f);
    // Gentle air roll-off above 14 kHz.
    if (f > 14000) db -= 3 * Math.log2(f / 14000);
    curve[b] = db;
  }
  let mean = 0;
  for (let b = 0; b < 16; b++) mean += curve[b];
  mean /= 16;
  for (let b = 0; b < 16; b++) curve[b] -= mean;
  return curve;
}

/**
 * Per-band deviation from a target curve, in dB, zero-mean.
 *
 * Both the measured spectrum and the target are centred before subtracting,
 * so the result is invariant to overall level *and* to a constant offset:
 * it is purely "which bands are proud or shy relative to the target shape".
 */
export function bandDeviation(bands, curve = referenceCurve()) {
  const levels = new Float64Array(16);
  let mean = 0;
  for (let b = 0; b < 16; b++) {
    levels[b] = 10 * Math.log10(bands[b] + 1e-20);
    mean += levels[b];
  }
  mean /= 16;
  const dev = new Float64Array(16);
  let devMean = 0;
  for (let b = 0; b < 16; b++) {
    dev[b] = levels[b] - mean - curve[b];
    devMean += dev[b];
  }
  devMean /= 16;
  for (let b = 0; b < 16; b++) dev[b] -= devMean;
  return dev;
}

/**
 * The corrective EQ the renderer builds. The profiler emits one gain per
 * entry, in this order.
 */
export const EQ_BANDS = [
  { freq: 35,    type: 'lowshelf',  q: 0.7, label: 'sub' },
  { freq: 90,    type: 'peaking',   q: 0.9, label: 'low' },
  { freq: 220,   type: 'peaking',   q: 0.9, label: 'low-mid' },
  { freq: 550,   type: 'peaking',   q: 1.0, label: 'mid' },
  { freq: 1400,  type: 'peaking',   q: 1.0, label: 'upper-mid' },
  { freq: 3500,  type: 'peaking',   q: 1.0, label: 'presence' },
  { freq: 7500,  type: 'peaking',   q: 0.9, label: 'high' },
  { freq: 13000, type: 'highshelf', q: 0.7, label: 'air' },
];

/** Crossover frequencies for the 3-band compressor. */
export const CROSSOVERS = [180, 2200];

/** Human-readable names for every slot of the parameter vector. */
export const PARAM_LAYOUT = [
  ...EQ_BANDS.map((b) => `eq.${b.label}`),
  'mb.low.threshold', 'mb.mid.threshold', 'mb.high.threshold',
  'mb.low.ratio', 'mb.mid.ratio', 'mb.high.ratio',
  'glue.threshold', 'glue.ratio',
  'stereo.width', 'saturation.drive',
];

const FEATURE_NAMES = [
  ...BAND_CENTERS.map((f) => `dev${Math.round(f)}`),
  'centroid', 'flatness', 'crest', 'correlation',
  'sideRatio', 'loudness', 'dynamics', 'transients',
  'targetLufs', 'gainNeeded',
];
export { FEATURE_NAMES };

const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);

/** Sum power bins into the 16 analysis bands (mean power per band). */
export function bandPower(power, fftSize, sampleRate) {
  const bands = new Float64Array(16);
  const binHz = sampleRate / fftSize;
  for (let b = 0; b < 16; b++) {
    const loBin = Math.max(1, Math.ceil(BAND_EDGES[b] / binHz));
    const hiBin = Math.min(power.length - 1, Math.floor(BAND_EDGES[b + 1] / binHz));
    let sum = 0;
    let count = 0;
    for (let i = loBin; i <= hiBin; i++) { sum += power[i]; count++; }
    // Narrow low bands can span less than one bin at small FFT sizes:
    // fall back to the nearest bin so they are never empty.
    if (count === 0) {
      const nearest = clamp(Math.round(BAND_CENTERS[b] / binHz), 1, power.length - 1);
      sum = power[nearest];
      count = 1;
    }
    bands[b] = sum / count;
  }
  return bands;
}

/** Spectral centroid in Hz and spectral flatness (0..1) from a power spectrum. */
export function spectralShape(power, fftSize, sampleRate) {
  const binHz = sampleRate / fftSize;
  let weighted = 0;
  let total = 0;
  let logSum = 0;
  let count = 0;
  const maxBin = Math.min(power.length - 1, Math.floor(20000 / binHz));
  for (let i = 1; i <= maxBin; i++) {
    const p = power[i];
    weighted += p * i * binHz;
    total += p;
    logSum += Math.log(p + 1e-20);
    count++;
  }
  const centroid = total > 0 ? weighted / total : 0;
  const geo = Math.exp(logSum / Math.max(1, count));
  const arith = total / Math.max(1, count);
  const flatness = arith > 0 ? clamp(geo / arith, 0, 1) : 0;
  return { centroid, flatness };
}

/** Peak-to-RMS crest factor in dB over a mono signal. */
export function crestFactor(mono) {
  let peak = 0;
  let sumSq = 0;
  for (let i = 0; i < mono.length; i++) {
    const v = mono[i];
    const a = v < 0 ? -v : v;
    if (a > peak) peak = a;
    sumSq += v * v;
  }
  const rms = Math.sqrt(sumSq / Math.max(1, mono.length));
  if (rms <= 0) return 0;
  return gainToDb(peak) - gainToDb(rms);
}

/** Inter-channel correlation (-1..1) and side/mid energy ratio in dB. */
export function stereoStats(channels) {
  if (channels.length < 2) return { correlation: 1, sideRatio: -60 };
  const [l, r] = channels;
  const n = Math.min(l.length, r.length);
  let sumLR = 0, sumLL = 0, sumRR = 0, mid = 0, side = 0;
  for (let i = 0; i < n; i++) {
    const a = l[i], b = r[i];
    sumLR += a * b; sumLL += a * a; sumRR += b * b;
    const m = (a + b) * 0.5, s = (a - b) * 0.5;
    mid += m * m; side += s * s;
  }
  const denom = Math.sqrt(sumLL * sumRR);
  const correlation = denom > 0 ? clamp(sumLR / denom, -1, 1) : 1;
  const sideRatio = mid > 0 ? 10 * Math.log10((side + 1e-20) / mid) : -60;
  return { correlation, sideRatio };
}

/** Downmix to mono (energy-preserving for correlated material). */
export function toMono(channels) {
  const n = channels[0].length;
  const out = new Float64Array(n);
  const k = 1 / channels.length;
  for (let c = 0; c < channels.length; c++) {
    const ch = channels[c];
    for (let i = 0; i < n; i++) out[i] += ch[i] * k;
  }
  return out;
}

/**
 * Short-time analysis of a mono signal: per-frame band powers plus spectral
 * flux, which the transient-density feature is built from.
 */
export function stft(mono, sampleRate, fftSize = 2048, hopSize = 1024) {
  const fft = new FFT(fftSize);
  const win = hann(fftSize);
  const bins = fftSize / 2 + 1;
  const mag = new Float64Array(bins);
  const frame = new Float64Array(fftSize);
  const prev = new Float64Array(bins);
  const frames = [];
  const flux = [];
  const rms = [];
  let winSum = 0, winSq = 0;
  for (let i = 0; i < fftSize; i++) { winSum += win[i]; winSq += win[i] * win[i]; }
  const powerFix = (winSum * winSum) / (fftSize * winSq);
  for (let start = 0; start + fftSize <= mono.length; start += hopSize) {
    let sq = 0;
    for (let i = 0; i < fftSize; i++) {
      const v = mono[start + i];
      frame[i] = v;
      sq += v * v;
    }
    fft.magnitude(frame, win, mag);
    const power = new Float64Array(bins);
    let f = 0;
    for (let i = 0; i < bins; i++) {
      power[i] = mag[i] * mag[i] * powerFix;
      const d = mag[i] - prev[i];
      if (d > 0) f += d; // half-wave rectified spectral flux
      prev[i] = mag[i];
    }
    frames.push(power);
    flux.push(f);
    rms.push(Math.sqrt(sq / fftSize));
  }
  return { frames, flux, rms, fftSize, hopSize, frameRate: sampleRate / hopSize };
}

/** Onsets per second, from adaptive peak-picking on the spectral flux. */
export function transientDensity(flux, frameRate) {
  if (flux.length < 3) return 0;
  const mean = flux.reduce((a, b) => a + b, 0) / flux.length;
  if (mean <= 0) return 0;
  const sorted = [...flux].sort((a, b) => a - b);
  const median = sorted[sorted.length >> 1];
  const threshold = median * 1.6 + mean * 0.3;
  let onsets = 0;
  let lastOnset = -Infinity;
  const minGap = frameRate * 0.05; // 50 ms refractory period
  for (let i = 1; i < flux.length - 1; i++) {
    if (flux[i] > threshold && flux[i] >= flux[i - 1] && flux[i] > flux[i + 1] && i - lastOnset > minGap) {
      onsets++;
      lastOnset = i;
    }
  }
  return onsets / (flux.length / frameRate);
}

/**
 * Build a normalised feature vector. Every component is scaled into roughly
 * [-1, 1] so the network sees a well-conditioned input.
 *
 * @param {object} raw
 * @param {Float64Array} raw.bands      mean power per analysis band
 * @param {number} raw.centroid         Hz
 * @param {number} raw.flatness         0..1
 * @param {number} raw.crest            dB
 * @param {number} raw.correlation      -1..1
 * @param {number} raw.sideRatio        dB
 * @param {number} raw.loudness         LUFS
 * @param {number} raw.dynamics         LU (loudness range)
 * @param {number} raw.transients       onsets/sec
 */
export function packFeatures(raw, curve = referenceCurve()) {
  const out = new Float32Array(FEATURE_DIM);
  // Deviation from the target curve rather than raw band levels: level- and
  // tilt-invariant, and centred near zero for typical material.
  const dev = raw.deviation || bandDeviation(raw.bands, curve);
  for (let b = 0; b < 16; b++) out[b] = clamp(dev[b] / 12, -1, 1);
  out[16] = clamp((Math.log2((raw.centroid || 20) / 20) / 10) * 2 - 1, -1, 1);
  // Flatness spans several decades on a linear scale, so condition it in dB.
  out[17] = clamp((10 * Math.log10(raw.flatness + 1e-7) + 30) / 30, -1, 1);
  out[18] = clamp((raw.crest - 12) / 12, -1, 1);
  out[19] = clamp(raw.correlation, -1, 1);
  out[20] = clamp((raw.sideRatio + 12) / 12, -1, 1);
  out[21] = clamp((raw.loudness + 16) / 12, -1, 1);
  out[22] = clamp((raw.dynamics - 8) / 8, -1, 1);
  out[23] = clamp((raw.transients - 3) / 3, -1, 1);
  // The target is part of the decision, not just the material: the same mix
  // is mastered differently for a club play-out than for streaming.
  const targetLufs = raw.targetLufs ?? -14;
  out[24] = clamp((targetLufs + 14) / 8, -1, 1);
  out[25] = clamp((targetLufs - raw.loudness) / 12, -1, 1);
  return out;
}

/** Convenience: full-file analysis of decoded channels. */
export function analyseProgram(channels, sampleRate, options = {}) {
  const mono = toMono(channels);
  const loudness = options.loudness || measureLoudness(channels, sampleRate);
  const { frames, flux, rms, frameRate, fftSize } = stft(mono, sampleRate);

  // Average the per-frame spectra, weighted by frame energy, so quiet
  // passages do not drag the tonal profile around.
  const bins = fftSize / 2 + 1;
  const avgPower = new Float64Array(bins);
  let weightSum = 0;
  for (let f = 0; f < frames.length; f++) {
    const w = rms[f] * rms[f] + 1e-12;
    weightSum += w;
    const p = frames[f];
    for (let i = 0; i < bins; i++) avgPower[i] += p[i] * w;
  }
  if (weightSum > 0) for (let i = 0; i < bins; i++) avgPower[i] /= weightSum;

  const bands = bandPower(avgPower, fftSize, sampleRate);
  const curve = options.curve || referenceCurve();
  const { centroid, flatness } = spectralShape(avgPower, fftSize, sampleRate);
  const { correlation, sideRatio } = stereoStats(channels);
  const raw = {
    bands,
    deviation: bandDeviation(bands, curve),
    centroid,
    flatness,
    crest: crestFactor(mono),
    correlation,
    sideRatio,
    loudness: Number.isFinite(loudness.integrated) ? loudness.integrated : -70,
    dynamics: loudness.lra,
    transients: transientDensity(flux, frameRate),
    targetLufs: options.targetLufs ?? -14,
  };
  return {
    raw,
    curve,
    features: packFeatures(raw, curve),
    loudness,
    spectrum: { power: avgPower, fftSize, sampleRate },
    stft: { frames, flux, rms, frameRate, fftSize },
  };
}

/**
 * Re-pack features for a different delivery target. Analysis is expensive;
 * switching target only changes two inputs, so this avoids redoing it.
 */
export function retarget(analysis, targetLufs) {
  analysis.raw.targetLufs = targetLufs;
  analysis.features = packFeatures(analysis.raw, analysis.curve);
  return analysis;
}

/**
 * Per-section features for time-varying decisions. Sections are groups of
 * STFT frames (~0.5 s each); the profiler runs on all of them as one batch.
 */
export function analyseSections(analysis, channels, sampleRate, sectionSec = 0.5) {
  const curve = analysis.curve || referenceCurve();
  const { frames, flux, rms, frameRate, fftSize } = analysis.stft;
  const perSection = Math.max(1, Math.round(sectionSec * frameRate));
  const bins = fftSize / 2 + 1;
  const sections = [];
  for (let start = 0; start < frames.length; start += perSection) {
    const end = Math.min(frames.length, start + perSection);
    const avg = new Float64Array(bins);
    let w = 0;
    let peak = 0;
    let sumSq = 0;
    for (let f = start; f < end; f++) {
      const ww = rms[f] * rms[f] + 1e-12;
      w += ww;
      const p = frames[f];
      for (let i = 0; i < bins; i++) avg[i] += p[i] * ww;
      if (rms[f] > peak) peak = rms[f];
      sumSq += rms[f] * rms[f];
    }
    if (w > 0) for (let i = 0; i < bins; i++) avg[i] /= w;
    const meanRms = Math.sqrt(sumSq / Math.max(1, end - start));
    const { centroid, flatness } = spectralShape(avg, fftSize, sampleRate);
    const sectionFlux = flux.slice(start, end);
    // Momentary loudness of this section, taken from the global timeline.
    const tStart = (start / frameRate);
    const mIdx = Math.min(analysis.loudness.momentary.length - 1, Math.round(tStart / 0.1));
    const momentary = analysis.loudness.momentary.length
      ? analysis.loudness.momentary[Math.max(0, mIdx)]
      : -23;
    const sectionBands = bandPower(avg, fftSize, sampleRate);
    const raw = {
      bands: sectionBands,
      deviation: bandDeviation(sectionBands, curve),
      centroid,
      flatness,
      crest: meanRms > 0 ? gainToDb(peak) - gainToDb(meanRms) : 0,
      correlation: analysis.raw.correlation,
      sideRatio: analysis.raw.sideRatio,
      loudness: Number.isFinite(momentary) ? momentary : -70,
      dynamics: analysis.raw.dynamics,
      transients: transientDensity(sectionFlux, frameRate),
      targetLufs: analysis.raw.targetLufs ?? -14,
    };
    sections.push({
      startTime: tStart,
      endTime: end / frameRate,
      raw,
      features: packFeatures(raw, curve),
    });
  }
  return sections;
}
