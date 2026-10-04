/**
 * Distils the mastering rulebook into the small MLP that ships in
 * apps/master/model/profiler.json and runs on the NPU at request time.
 *
 * The training set is synthetic: we sample plausible program analyses across
 * the whole input space (spectral balance, crest, loudness range, stereo
 * behaviour, delivery target) and label each one with what the rulebook
 * decides. The network therefore learns the rulebook as a single smooth
 * function instead of a stack of branches.
 *
 *   node tools/train-profiler.mjs [--samples 60000] [--epochs 40]
 *
 * Deterministic: the same seed gives the same weights.
 */

import { writeFileSync, mkdirSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

import { FEATURE_DIM, PARAM_DIM, packFeatures, BAND_CENTERS } from '../apps/master/js/dsp/features.js';
import {
  TARGETS, masteringRulebook, paramsToVector, normaliseParams, denormaliseParams,
  PARAM_RANGES,
} from '../apps/master/js/nn/rulebook.js';
import {
  createModel, forward, activateDerivative, serialiseModel, parameterCount, DEFAULT_SHAPE,
} from '../apps/master/js/nn/mlp.js';
import { PARAM_LAYOUT } from '../apps/master/js/dsp/features.js';

const here = dirname(fileURLToPath(import.meta.url));
const argv = process.argv.slice(2);
const argInt = (name, fallback) => {
  const i = argv.indexOf(`--${name}`);
  return i >= 0 && argv[i + 1] ? parseInt(argv[i + 1], 10) : fallback;
};

const SAMPLES = argInt('samples', 60000);
const EPOCHS = argInt('epochs', 40);
const BATCH = argInt('batch', 64);
const SEED = argInt('seed', 20260104);

/** Deterministic PRNG so builds are reproducible. */
function mulberry32(seed) {
  let a = seed >>> 0;
  return function rng() {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const rng = mulberry32(SEED);
const uniform = (lo, hi) => lo + rng() * (hi - lo);
const gauss = () => {
  // Box-Muller
  let u = 0, v = 0;
  while (u === 0) u = rng();
  while (v === 0) v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
};
const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);

const TARGET_LIST = Object.values(TARGETS);

/**
 * Sample a plausible spectral deviation curve: a broad tilt, a few resonant
 * bumps or dips, and some band-to-band roughness. Zero-meaned, because the
 * feature extractor produces zero-mean deviations.
 *
 * Roughness is drawn per example rather than fixed. Most real spectra are
 * fairly smooth, but narrow resonances - room modes, resonant synths, a
 * ringing snare - produce curves that jump several dB between neighbouring
 * bands, and the model has to handle those too.
 */
function sampleDeviation() {
  const dev = new Float64Array(16);
  const tilt = gauss() * 2.2;                 // dB per octave of error
  const bumps = 1 + Math.floor(rng() * 4);
  const centres = [];
  for (let k = 0; k < bumps; k++) {
    centres.push({
      f: Math.pow(2, uniform(Math.log2(25), Math.log2(16000))),
      gain: gauss() * 4.5,
      // Down to a third of an octave: narrow enough to affect one band.
      width: Math.pow(2, uniform(Math.log2(0.3), Math.log2(2.4))),
    });
  }
  // Skewed toward smooth, with a long tail of rough cases.
  const roughness = 0.3 + Math.pow(rng(), 2) * 2.7;
  for (let b = 0; b < 16; b++) {
    const f = BAND_CENTERS[b];
    let v = tilt * Math.log2(f / 1000) * 0.5;
    for (const c of centres) {
      const d = Math.log2(f / c.f) / c.width;
      v += c.gain * Math.exp(-d * d);
    }
    v += gauss() * roughness;
    dev[b] = v;
  }
  let mean = 0;
  for (let b = 0; b < 16; b++) mean += dev[b];
  mean /= 16;
  for (let b = 0; b < 16; b++) dev[b] = clamp(dev[b] - mean, -18, 18);
  return dev;
}

/**
 * Sample a physically consistent stereo picture.
 *
 * Inter-channel correlation and the side/mid energy ratio are not free of
 * each other. Treating L = m + s and R = m - s with independent mid and side
 * of powers M and S, and writing r = S/M:
 *
 *     correlation = (1 - r) / (1 + r),   sideRatio = 10 log10(r)
 *
 * So "weakly correlated but almost no side energy" is not a mix that can
 * exist. We therefore draw r and derive both figures from it, with a little
 * jitter because real programme material is not a stationary mid/side model
 * - panning that moves, and reverb, pull the two apart slightly.
 */
function sampleStereo() {
  const sideOverMidDb = uniform(-40, 3);
  const r = Math.pow(10, sideOverMidDb / 10);
  const correlation = clamp((1 - r) / (1 + r) + gauss() * 0.04, -1, 1);
  const sideRatio = clamp(sideOverMidDb + gauss() * 1.5, -45, 6);
  return { correlation, sideRatio };
}

function sampleAnalysis() {
  const { correlation, sideRatio } = sampleStereo();
  const crest = clamp(10 + gauss() * 4, 3, 24);
  const loudness = clamp(-16 + gauss() * 6, -34, -4);
  const target = TARGET_LIST[Math.floor(rng() * TARGET_LIST.length)];
  return {
    deviation: sampleDeviation(),
    bands: null, // not needed: packFeatures uses raw.deviation when present
    crest,
    dynamics: clamp(Math.abs(gauss()) * 6 + 1, 0.3, 24),
    transients: clamp(Math.abs(gauss()) * 3 + 0.4, 0, 12),
    correlation,
    sideRatio,
    loudness,
    flatness: Math.pow(10, uniform(-5, -1.2)),
    centroid: Math.pow(2, uniform(Math.log2(150), Math.log2(6000))),
    dynamicsRaw: 0,
    targetLufs: target.lufs,
    _target: target,
  };
}

console.log(`Generating ${SAMPLES} synthetic training examples...`);
const X = new Float64Array(SAMPLES * FEATURE_DIM);
const Y = new Float64Array(SAMPLES * PARAM_DIM);
for (let s = 0; s < SAMPLES; s++) {
  const raw = sampleAnalysis();
  const features = packFeatures(raw);
  const params = masteringRulebook(raw, raw._target);
  const labels = normaliseParams(paramsToVector(params));
  X.set(features, s * FEATURE_DIM);
  Y.set(labels, s * PARAM_DIM);
}

const VAL = Math.floor(SAMPLES * 0.1);
const TRAIN = SAMPLES - VAL;
console.log(`  ${TRAIN} train / ${VAL} validation`);

const model = createModel(DEFAULT_SHAPE, rng);
console.log(`Network ${DEFAULT_SHAPE.join('->')}, ${parameterCount(model)} parameters`);

// --- Adam ------------------------------------------------------------------
const state = model.layers.map((l) => ({
  mw: new Float64Array(l.weights.length), vw: new Float64Array(l.weights.length),
  mb: new Float64Array(l.bias.length), vb: new Float64Array(l.bias.length),
}));
const beta1 = 0.9, beta2 = 0.999, eps = 1e-8;
let step = 0;

const acts = model.layers.map((l) => new Float64Array(l.outDim));
const deltas = model.layers.map((l) => new Float64Array(l.outDim));
const gradW = model.layers.map((l) => new Float64Array(l.weights.length));
const gradB = model.layers.map((l) => new Float64Array(l.bias.length));
const input = new Float64Array(FEATURE_DIM);

function forwardStore(x) {
  let cur = x;
  for (let li = 0; li < model.layers.length; li++) {
    const l = model.layers[li];
    const out = acts[li];
    for (let o = 0; o < l.outDim; o++) {
      let sum = l.bias[o];
      for (let i = 0; i < l.inDim; i++) sum += cur[i] * l.weights[i * l.outDim + o];
      out[o] = Math.tanh(sum);
    }
    cur = out;
  }
  return cur;
}

function backward(x, targetRow) {
  const last = model.layers.length - 1;
  const yOut = acts[last];
  let loss = 0;
  for (let o = 0; o < model.paramDim; o++) {
    const err = yOut[o] - targetRow[o];
    loss += err * err;
    deltas[last][o] = err * activateDerivative(yOut[o], 'tanh');
  }
  for (let li = last; li >= 0; li--) {
    const l = model.layers[li];
    const prev = li === 0 ? x : acts[li - 1];
    const d = deltas[li];
    for (let o = 0; o < l.outDim; o++) {
      gradB[li][o] += d[o];
      const dv = d[o];
      for (let i = 0; i < l.inDim; i++) gradW[li][i * l.outDim + o] += prev[i] * dv;
    }
    if (li > 0) {
      const dPrev = deltas[li - 1];
      dPrev.fill(0);
      for (let i = 0; i < l.inDim; i++) {
        let sum = 0;
        for (let o = 0; o < l.outDim; o++) sum += d[o] * l.weights[i * l.outDim + o];
        dPrev[i] = sum * activateDerivative(acts[li - 1][i], 'tanh');
      }
    }
  }
  return loss / model.paramDim;
}

function applyAdam(lr, scale) {
  step++;
  const c1 = 1 - Math.pow(beta1, step);
  const c2 = 1 - Math.pow(beta2, step);
  for (let li = 0; li < model.layers.length; li++) {
    const l = model.layers[li];
    const st = state[li];
    for (let k = 0; k < l.weights.length; k++) {
      const g = gradW[li][k] * scale;
      st.mw[k] = beta1 * st.mw[k] + (1 - beta1) * g;
      st.vw[k] = beta2 * st.vw[k] + (1 - beta2) * g * g;
      l.weights[k] -= (lr * (st.mw[k] / c1)) / (Math.sqrt(st.vw[k] / c2) + eps);
      gradW[li][k] = 0;
    }
    for (let k = 0; k < l.bias.length; k++) {
      const g = gradB[li][k] * scale;
      st.mb[k] = beta1 * st.mb[k] + (1 - beta1) * g;
      st.vb[k] = beta2 * st.vb[k] + (1 - beta2) * g * g;
      l.bias[k] -= (lr * (st.mb[k] / c1)) / (Math.sqrt(st.vb[k] / c2) + eps);
      gradB[li][k] = 0;
    }
  }
}

const order = Int32Array.from({ length: TRAIN }, (_, i) => i);
const targetRow = new Float64Array(PARAM_DIM);

function validationLoss() {
  let loss = 0;
  for (let s = TRAIN; s < SAMPLES; s++) {
    for (let i = 0; i < FEATURE_DIM; i++) input[i] = X[s * FEATURE_DIM + i];
    const y = forward(model, input);
    for (let o = 0; o < PARAM_DIM; o++) {
      const err = y[o] - Y[s * PARAM_DIM + o];
      loss += err * err;
    }
  }
  return loss / (VAL * PARAM_DIM);
}

console.log('Training...');
const startedAt = Date.now();
let lastVal = Infinity;
for (let epoch = 0; epoch < EPOCHS; epoch++) {
  // Shuffle (Fisher-Yates)
  for (let i = TRAIN - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const t = order[i]; order[i] = order[j]; order[j] = t;
  }
  // Cosine decay with a short warmup.
  const progress = epoch / EPOCHS;
  const lr = 0.004 * (epoch < 2 ? (epoch + 1) / 2 : 0.5 * (1 + Math.cos(Math.PI * progress)));
  let epochLoss = 0;
  let batches = 0;
  for (let b = 0; b < TRAIN; b += BATCH) {
    const size = Math.min(BATCH, TRAIN - b);
    for (let k = 0; k < size; k++) {
      const s = order[b + k];
      for (let i = 0; i < FEATURE_DIM; i++) input[i] = X[s * FEATURE_DIM + i];
      for (let o = 0; o < PARAM_DIM; o++) targetRow[o] = Y[s * PARAM_DIM + o];
      forwardStore(input);
      epochLoss += backward(input, targetRow);
    }
    applyAdam(lr, 1 / size);
    batches++;
  }
  lastVal = validationLoss();
  if (epoch % 4 === 0 || epoch === EPOCHS - 1) {
    console.log(`  epoch ${String(epoch + 1).padStart(3)}/${EPOCHS}  lr ${lr.toFixed(5)}  train ${(epochLoss / (batches * BATCH)).toExponential(3)}  val ${lastVal.toExponential(3)}`);
  }
}
console.log(`Done in ${((Date.now() - startedAt) / 1000).toFixed(1)}s`);

// --- Report error in real units, which is what actually matters -----------
const mae = new Float64Array(PARAM_DIM);
const maxErr = new Float64Array(PARAM_DIM);
for (let s = TRAIN; s < SAMPLES; s++) {
  for (let i = 0; i < FEATURE_DIM; i++) input[i] = X[s * FEATURE_DIM + i];
  const predicted = denormaliseParams(forward(model, input));
  const expected = denormaliseParams(Y.subarray(s * PARAM_DIM, (s + 1) * PARAM_DIM));
  for (let o = 0; o < PARAM_DIM; o++) {
    const e = Math.abs(predicted[o] - expected[o]);
    mae[o] += e;
    if (e > maxErr[o]) maxErr[o] = e;
  }
}
console.log('\nValidation error vs rulebook (real units):');
for (let o = 0; o < PARAM_DIM; o++) {
  const unit = PARAM_RANGES[o].max - PARAM_RANGES[o].min;
  console.log(`  ${PARAM_LAYOUT[o].padEnd(18)} mean ${(mae[o] / VAL).toFixed(3)}  max ${maxErr[o].toFixed(3)}  (range ${unit.toFixed(1)})`);
}

const outPath = resolve(here, '../apps/master/model/profiler.json');
mkdirSync(dirname(outPath), { recursive: true });
const json = serialiseModel(model, {
  trainedAt: new Date().toISOString().slice(0, 10),
  samples: SAMPLES,
  epochs: EPOCHS,
  seed: SEED,
  valLoss: Number(lastVal.toExponential(4)),
  teacher: 'apps/master/js/nn/rulebook.js masteringRulebook()',
  note: 'Distilled from the analytical mastering rulebook, not trained on commercial masters. Regenerate with: node tools/train-profiler.mjs',
});
writeFileSync(outPath, JSON.stringify(json));
const kb = (JSON.stringify(json).length / 1024).toFixed(1);
console.log(`\nWrote ${outPath} (${kb} kB, ${parameterCount(model)} parameters)`);
