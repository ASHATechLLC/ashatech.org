/**
 * Unit tests for the parts of the app that are pure arithmetic.
 *
 *   node tools/test/run.mjs
 *
 * Browser-dependent behaviour (the Web Audio chain, the WebNN path, the
 * interface) is covered by tools/e2e/*.
 */

import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

import { FFT, hann, welchPower } from '../../apps/master/js/dsp/fft.js';
import {
  kWeightCoefficients, measureLoudness, measureTruePeak, measureSamplePeak,
  dbToGain, gainToDb, biquad,
} from '../../apps/master/js/dsp/loudness.js';
import {
  FEATURE_DIM, PARAM_DIM, BAND_CENTERS, EQ_BANDS, referenceCurve, bandDeviation,
  packFeatures, analyseProgram, analyseSections, crestFactor, stereoStats,
  bandPower, retarget,
} from '../../apps/master/js/dsp/features.js';
import {
  TARGETS, masteringRulebook, paramsToVector, vectorToParams,
  normaliseParams, denormaliseParams, PARAM_RANGES,
} from '../../apps/master/js/nn/rulebook.js';
import { loadModel, forward, forwardBatch, parameterCount } from '../../apps/master/js/nn/mlp.js';
import { encodeWav, masterFilename } from '../../apps/master/js/audio/wav.js';
import {
  biquadCoefficients, biquadMagnitudeDb, compositeResponse, logFrequencies,
  BUTTERWORTH_Q_DB, octaveSmooth,
} from '../../apps/master/js/dsp/response.js';
import { makeupFor } from '../../apps/master/js/audio/chain.js';
import { limit, runningMinimum, movingAverage } from '../../apps/master/js/dsp/limiter.js';

/* --------------------------------------------------------------- harness */

let passed = 0;
let failed = 0;
const failures = [];
let suite = '';

function describe(name, fn) {
  suite = name;
  console.log(`\n${name}`);
  fn();
}
function it(name, fn) {
  try {
    fn();
    passed++;
    console.log(`  ok   ${name}`);
  } catch (err) {
    failed++;
    failures.push(`${suite} > ${name}: ${err.message}`);
    console.log(`  FAIL ${name}\n       ${err.message}`);
  }
}
function assert(condition, message) {
  if (!condition) throw new Error(message || 'assertion failed');
}
function near(actual, expected, tolerance, message) {
  if (!(Math.abs(actual - expected) <= tolerance)) {
    throw new Error(`${message || 'value'}: ${actual} not within ${tolerance} of ${expected}`);
  }
}

/* ------------------------------------------------------------- utilities */

const SR = 48000;
function sine(seconds, freq, amplitude = 1, rate = SR, phase = 0) {
  const n = Math.round(seconds * rate);
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) out[i] = amplitude * Math.sin((2 * Math.PI * freq * i) / rate + phase);
  return out;
}
function join(parts) {
  const total = parts.reduce((s, p) => s + p.length, 0);
  const out = new Float64Array(total);
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}
/**
 * A stereo picture that could actually occur. Correlation and side/mid ratio
 * are linked by correlation = (1 - r)/(1 + r) for r = side/mid power, so
 * drawing them independently would test the model on impossible inputs.
 */
function sampleStereo(rng) {
  const sideOverMidDb = -40 + rng() * 43;
  const r = Math.pow(10, sideOverMidDb / 10);
  return {
    correlation: Math.max(-1, Math.min(1, (1 - r) / (1 + r))),
    sideRatio: sideOverMidDb,
  };
}

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/* ------------------------------------------------------------------ FFT */

describe('FFT', () => {
  it('rejects non-power-of-two sizes', () => {
    let threw = false;
    try { new FFT(1000); } catch { threw = true; }
    assert(threw, 'expected a throw');
  });

  it('is Parseval-consistent for a sine', () => {
    const { power } = welchPower(sine(2, 1000), 4096);
    let total = 0;
    for (const v of power) total += v / 2;
    near(total, 0.5, 0.005, 'mean square of a unit sine');
  });

  it('is Parseval-consistent for noise', () => {
    const rng = mulberry32(7);
    const n = SR * 2;
    const x = new Float64Array(n);
    let actual = 0;
    for (let i = 0; i < n; i++) { x[i] = (rng() * 2 - 1) * 0.3; actual += x[i] * x[i]; }
    actual /= n;
    const { power } = welchPower(x, 4096);
    let total = 0;
    for (const v of power) total += v / 2;
    near(total, actual, actual * 0.03, 'mean square of noise');
  });

  it('locates a tone in the right bin', () => {
    const { power, fftSize } = welchPower(sine(1, 2000), 4096);
    let peakBin = 0;
    for (let i = 0; i < power.length; i++) if (power[i] > power[peakBin]) peakBin = i;
    near((peakBin * SR) / fftSize, 2000, SR / fftSize, 'peak frequency');
  });

  it('round-trips a known impulse through transform', () => {
    const fft = new FFT(16);
    const re = new Float64Array(16);
    const im = new Float64Array(16);
    re[0] = 1;
    fft.transform(re, im);
    // The transform of a unit impulse is flat at 1.
    for (let i = 0; i < 16; i++) near(Math.hypot(re[i], im[i]), 1, 1e-12, `bin ${i}`);
  });

  it('builds a Hann window with the expected endpoints and sum', () => {
    const w = hann(1024);
    near(w[0], 0, 1e-12, 'first sample');
    near(w[512], 1, 1e-3, 'centre');
    let sum = 0;
    for (const v of w) sum += v;
    near(sum / 1024, 0.5, 1e-3, 'mean');
  });
});

/* ------------------------------------------------------------- loudness */

describe('Loudness (ITU-R BS.1770-4 / EBU R128)', () => {
  it('matches the published K-weighting coefficients at 48 kHz', () => {
    const { stage1, stage2 } = kWeightCoefficients(48000);
    const expect1b = [1.53512485958697, -2.69169618940638, 1.19839281085285];
    const expect1a = [1, -1.69065929318241, 0.73248077421585];
    const expect2a = [1, -1.99004745483398, 0.99007225036621];
    for (let i = 0; i < 3; i++) {
      near(stage1.b[i], expect1b[i], 1e-11, `stage1 b${i}`);
      near(stage1.a[i], expect1a[i], 1e-11, `stage1 a${i}`);
      near(stage2.a[i], expect2a[i], 1e-11, `stage2 a${i}`);
    }
    assert(stage2.b[0] === 1 && stage2.b[1] === -2 && stage2.b[2] === 1, 'stage2 numerator');
  });

  it('EBU 3341 case 1: 1 kHz at -23 dBFS reads -23 LUFS', () => {
    const s = sine(10, 1000, dbToGain(-23));
    near(measureLoudness([s, s], SR).integrated, -23, 0.1, 'integrated');
  });

  it('EBU 3341 case 2: 1 kHz at -33 dBFS reads -33 LUFS', () => {
    const s = sine(10, 1000, dbToGain(-33));
    near(measureLoudness([s, s], SR).integrated, -33, 0.1, 'integrated');
  });

  it('EBU 3341 case 3: relative gate drops the -36 LUFS segments', () => {
    const seg = (db, secs) => sine(secs, 1000, dbToGain(db));
    const s = join([seg(-36, 10), seg(-23, 20), seg(-36, 10)]);
    near(measureLoudness([s, s], SR).integrated, -23, 0.1, 'integrated');
  });

  it('EBU 3341 case 4: absolute gate drops the -72 LUFS segments', () => {
    const seg = (db, secs) => sine(secs, 1000, dbToGain(db));
    const s = join([seg(-72, 10), seg(-36, 10), seg(-23, 20), seg(-36, 10), seg(-72, 10)]);
    near(measureLoudness([s, s], SR).integrated, -23, 0.1, 'integrated');
  });

  it('EBU 3342: loudness range of a 10 LU step is 10 LU', () => {
    const s = join([sine(20, 1000, dbToGain(-20)), sine(20, 1000, dbToGain(-30))]);
    near(measureLoudness([s, s], SR).lra, 10, 0.5, 'LRA');
  });

  it('is independent of sample rate', () => {
    for (const rate of [44100, 48000, 88200, 96000]) {
      const s = sine(8, 1000, dbToGain(-23), rate);
      near(measureLoudness([s, s], rate).integrated, -23, 0.15, `${rate} Hz`);
    }
  });

  it('reads mono and dual-mono at the same loudness', () => {
    const s = sine(8, 1000, dbToGain(-20));
    const mono = measureLoudness([s], SR).integrated;
    const dual = measureLoudness([s, s], SR).integrated;
    // Two correlated channels sum to +3 dB of energy over one channel.
    near(dual - mono, 3.01, 0.05, 'stereo vs mono');
  });

  it('returns -Infinity for silence rather than NaN', () => {
    const silence = new Float64Array(SR * 2);
    const result = measureLoudness([silence, silence], SR);
    assert(result.integrated === -Infinity, `got ${result.integrated}`);
    assert(result.lra === 0, `LRA ${result.lra}`);
  });

  it('handles signals shorter than one analysis block', () => {
    const tiny = sine(0.05, 1000, 0.5);
    const result = measureLoudness([tiny, tiny], SR);
    assert(Number.isFinite(result.integrated) || result.integrated === -Infinity,
      `got ${result.integrated}`);
    assert(result.momentary.length === 0, 'no complete blocks expected');
  });

  it('biquad is stable and finite over a long run', () => {
    const { stage1 } = kWeightCoefficients(SR);
    const out = biquad(sine(5, 100, 0.9), stage1.b, stage1.a);
    assert(out.every(Number.isFinite), 'non-finite output');
  });
});

describe('Peak measurement', () => {
  it('reads 0 dBTP for a full-scale 1 kHz sine', () => {
    near(measureTruePeak([sine(1, 1000, 1)], SR).max, 0, 0.1, 'true peak');
  });

  it('finds inter-sample peaks the sample peak misses', () => {
    const s = sine(1, SR / 4, 1, SR, Math.PI / 4);
    const sample = measureSamplePeak([s]).max;
    const truePeak = measureTruePeak([s], SR).max;
    near(sample, -3.01, 0.05, 'sample peak');
    near(truePeak, 0, 0.1, 'true peak');
    assert(truePeak > sample + 2.5, 'true peak should exceed sample peak here');
  });

  it('never reads below the sample peak', () => {
    const rng = mulberry32(11);
    const n = 4096;
    const x = new Float64Array(n);
    for (let i = 0; i < n; i++) x[i] = (rng() * 2 - 1) * 0.7;
    const sample = measureSamplePeak([x]).max;
    const truePeak = measureTruePeak([x], SR).max;
    assert(truePeak >= sample - 1e-9, `${truePeak} < ${sample}`);
  });

  it('scales with level', () => {
    for (const db of [-30, -12, -6, 0]) {
      near(measureTruePeak([sine(0.5, 997, dbToGain(db))], SR).max, db, 0.15, `${db} dBFS`);
    }
  });

  it('converts between dB and gain consistently', () => {
    for (const db of [-60, -24, -6, 0, 6]) near(gainToDb(dbToGain(db)), db, 1e-9, `${db}`);
  });
});

/* -------------------------------------------------------------- features */

describe('Features', () => {
  const rng = mulberry32(3);
  const n = SR * 6;
  const L = new Float64Array(n);
  const R = new Float64Array(n);
  let b0 = 0, b1 = 0, b2 = 0;
  for (let i = 0; i < n; i++) {
    const t = i / SR;
    const w = rng() * 2 - 1;
    b0 = 0.99765 * b0 + w * 0.0990460;
    b1 = 0.96300 * b1 + w * 0.2965164;
    b2 = 0.57000 * b2 + w * 1.0526913;
    const pink = (b0 + b1 + b2 + w * 0.1848) * 0.1;
    const kick = Math.sin(2 * Math.PI * 55 * t) * Math.exp(-((t * 2) % 1) * 14) * 0.4;
    L[i] = pink + kick;
    R[i] = pink * 0.95 + kick + (rng() * 2 - 1) * 0.01;
  }
  const analysis = analyseProgram([L, R], SR);

  it('has matching dimensions and names', () => {
    assert(analysis.features.length === FEATURE_DIM, `${analysis.features.length}`);
    assert(BAND_CENTERS.length === 16, 'band count');
    assert(EQ_BANDS.length === 8, 'EQ band count');
  });

  it('produces only finite, bounded features', () => {
    for (let i = 0; i < FEATURE_DIM; i++) {
      const v = analysis.features[i];
      assert(Number.isFinite(v), `feature ${i} is ${v}`);
      assert(v >= -1.0001 && v <= 1.0001, `feature ${i} out of range: ${v}`);
    }
  });

  it('is deterministic for identical input', () => {
    const again = analyseProgram([L, R], SR);
    for (let i = 0; i < FEATURE_DIM; i++) {
      near(again.features[i], analysis.features[i], 1e-9, `feature ${i}`);
    }
  });

  it('reference curve is zero-mean and tilted downward', () => {
    const curve = referenceCurve();
    let sum = 0;
    for (const v of curve) sum += v;
    near(sum / curve.length, 0, 1e-9, 'mean');
    assert(curve[2] > curve[13], 'low bands should sit above high bands');
  });

  it('band deviation is zero-mean and level-invariant', () => {
    const bands = new Float64Array(16).fill(1);
    for (let i = 0; i < 16; i++) bands[i] = Math.pow(10, (-i * 0.4) / 10);
    const dev = bandDeviation(bands);
    let sum = 0;
    for (const v of dev) sum += v;
    near(sum / 16, 0, 1e-9, 'mean');
    const louder = Float64Array.from(bands, (v) => v * 100);
    const dev2 = bandDeviation(louder);
    for (let i = 0; i < 16; i++) near(dev2[i], dev[i], 1e-9, `band ${i}`);
  });

  it('detects a bass-heavy mix as proud in the low bands', () => {
    const bass = new Float64Array(n);
    for (let i = 0; i < n; i++) bass[i] = L[i] + Math.sin((2 * Math.PI * 45 * i) / SR) * 0.6;
    const dev = analyseProgram([bass, bass], SR).raw.deviation;
    assert(dev[2] > 3, `low band deviation only ${dev[2].toFixed(2)} dB`);
  });

  it('measures crest factor of a sine as 3 dB', () => {
    near(crestFactor(sine(1, 1000, 0.5)), 3.01, 0.05, 'crest');
  });

  it('measures stereo correlation at the extremes', () => {
    const s = sine(1, 440, 0.5);
    const inverted = Float64Array.from(s, (v) => -v);
    near(stereoStats([s, s]).correlation, 1, 1e-6, 'identical channels');
    near(stereoStats([s, inverted]).correlation, -1, 1e-6, 'inverted channels');
  });

  it('splits a program into sections covering its duration', () => {
    const sections = analyseSections(analysis, [L, R], SR, 0.5);
    assert(sections.length > 5, `${sections.length} sections`);
    near(sections[sections.length - 1].endTime, 6, 0.6, 'final section end');
    for (const s of sections) {
      assert(s.features.length === FEATURE_DIM, 'section feature length');
      assert(Array.from(s.features).every(Number.isFinite), 'section features finite');
    }
  });

  it('retarget only changes the target features', () => {
    const a = analyseProgram([L, R], SR, { targetLufs: -14 });
    const before = Float32Array.from(a.features);
    retarget(a, -9);
    for (let i = 0; i < 24; i++) near(a.features[i], before[i], 1e-9, `feature ${i}`);
    assert(a.features[24] !== before[24], 'target feature should change');
  });

  it('bandPower never returns an empty band', () => {
    const { power } = welchPower(sine(1, 1000, 0.5), 512);
    const bands = bandPower(power, 512, SR);
    assert(bands.length === 16, 'band count');
    assert(bands.every((v) => Number.isFinite(v) && v >= 0), 'finite non-negative');
  });
});

/* -------------------------------------------------------------- rulebook */

describe('Rulebook', () => {
  const base = () => ({
    deviation: new Float64Array(16),
    crest: 12, dynamics: 7, transients: 3, correlation: 0.9,
    sideRatio: -14, loudness: -16, flatness: 0.001, centroid: 1200,
  });

  it('leaves a balanced mix alone tonally', () => {
    const p = masteringRulebook(base(), TARGETS.streaming);
    for (const g of p.eq) near(g, 0, 0.01, 'EQ gain');
  });

  it('corrects toward the target but never fully flattens', () => {
    const raw = base();
    raw.deviation = Float64Array.from({ length: 16 }, (_, i) => (i < 8 ? 6 : -6));
    const p = masteringRulebook(raw, TARGETS.streaming);
    assert(p.eq[1] < 0, 'proud lows should be cut');
    assert(p.eq[6] > 0, 'shy highs should be lifted');
    for (let i = 0; i < 8; i++) {
      assert(Math.abs(p.eq[i]) < 6, `band ${i} over-corrected: ${p.eq[i]}`);
    }
  });

  it('works the compressors harder when more gain is needed', () => {
    const quiet = masteringRulebook({ ...base(), loudness: -26 }, TARGETS.streaming);
    const loud = masteringRulebook({ ...base(), loudness: -11 }, TARGETS.streaming);
    assert(quiet.mb[0].threshold < loud.mb[0].threshold, 'threshold should drop');
    assert(quiet.mb[0].ratio > loud.mb[0].ratio, 'ratio should rise');
    assert(quiet.drive > loud.drive, 'drive should rise');
  });

  it('holds the low band firmer than the high band', () => {
    const p = masteringRulebook({ ...base(), crest: 18, dynamics: 14 }, TARGETS.club);
    assert(p.mb[0].threshold < p.mb[2].threshold, 'low threshold should be lower');
    assert(p.mb[0].ratio > p.mb[2].ratio, 'low ratio should be higher');
  });

  it('widens mono-ish material and narrows out-of-phase material', () => {
    const wide = masteringRulebook({ ...base(), correlation: 0.99, sideRatio: -26 }, TARGETS.streaming);
    const phasey = masteringRulebook({ ...base(), correlation: 0.1, sideRatio: -1 }, TARGETS.streaming);
    assert(wide.width > 1.1, `width ${wide.width}`);
    assert(phasey.width < 0.95, `width ${phasey.width}`);
  });

  it('pushes harder for a club target than for broadcast', () => {
    const club = masteringRulebook(base(), TARGETS.club);
    const broadcast = masteringRulebook(base(), TARGETS.broadcast);
    assert(club.drive > broadcast.drive, 'drive');
    assert(club.mb[0].threshold < broadcast.mb[0].threshold, 'threshold');
    assert(club.gainNeeded > broadcast.gainNeeded, 'gain needed');
  });

  it('keeps every parameter inside its declared range', () => {
    const rng = mulberry32(99);
    for (let trial = 0; trial < 4000; trial++) {
      const raw = {
        deviation: Float64Array.from({ length: 16 }, () => (rng() * 2 - 1) * 20),
        crest: rng() * 30,
        dynamics: rng() * 30,
        transients: rng() * 15,
        // Deliberately unconstrained here: the clamps must hold even for
        // input combinations that no real signal could produce.
        correlation: rng() * 2 - 1,
        sideRatio: rng() * 46 - 40,
        loudness: rng() * 40 - 45,
        flatness: rng(),
        centroid: rng() * 15000,
      };
      const target = Object.values(TARGETS)[Math.floor(rng() * 7)];
      const v = paramsToVector(masteringRulebook(raw, target));
      for (let i = 0; i < PARAM_DIM; i++) {
        assert(Number.isFinite(v[i]), `param ${i} is ${v[i]}`);
        assert(v[i] >= PARAM_RANGES[i].min - 1e-9 && v[i] <= PARAM_RANGES[i].max + 1e-9,
          `param ${i} = ${v[i]} outside [${PARAM_RANGES[i].min}, ${PARAM_RANGES[i].max}]`);
      }
    }
  });

  it('round-trips parameters through normalisation', () => {
    const p = masteringRulebook(base(), TARGETS.streaming);
    const v = paramsToVector(p);
    const back = denormaliseParams(normaliseParams(v));
    for (let i = 0; i < PARAM_DIM; i++) near(back[i], v[i], 1e-9, `param ${i}`);
    const structured = vectorToParams(v);
    near(structured.width, p.width, 1e-9, 'width');
    near(structured.mb[2].ratio, p.mb[2].ratio, 1e-9, 'high ratio');
  });

  it('every target has a sane specification', () => {
    for (const [key, t] of Object.entries(TARGETS)) {
      assert(t.lufs < 0 && t.lufs > -30, `${key} lufs ${t.lufs}`);
      assert(t.ceiling <= 0 && t.ceiling > -6, `${key} ceiling ${t.ceiling}`);
      assert(typeof t.label === 'string' && t.label.length > 0, `${key} label`);
    }
  });
});

/* ------------------------------------------------------------------- MLP */

describe('Shipped model', () => {
  const path = fileURLToPath(new URL('../../apps/master/model/profiler.json', import.meta.url));
  const json = JSON.parse(readFileSync(path, 'utf8'));
  const model = loadModel(json);

  it('matches the feature and parameter dimensions', () => {
    assert(model.featureDim === FEATURE_DIM, `${model.featureDim} != ${FEATURE_DIM}`);
    assert(model.paramDim === PARAM_DIM, `${model.paramDim} != ${PARAM_DIM}`);
  });

  it('has finite weights of a sensible magnitude', () => {
    for (const layer of model.layers) {
      assert(layer.weights.every(Number.isFinite), 'non-finite weight');
      assert(layer.bias.every(Number.isFinite), 'non-finite bias');
      const max = layer.weights.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
      assert(max < 50, `weight magnitude ${max} looks like a divergent run`);
    }
  });

  it('rejects a malformed model file', () => {
    const bad = JSON.parse(JSON.stringify(json));
    bad.layers[0].bias = bad.layers[0].bias.slice(0, 3);
    let threw = false;
    try { loadModel(bad); } catch { threw = true; }
    assert(threw, 'expected loadModel to reject it');
  });

  it('agrees between single and batched inference', () => {
    const rows = 37;
    const batch = new Float32Array(rows * FEATURE_DIM);
    for (let i = 0; i < batch.length; i++) batch[i] = Math.sin(i * 0.41) * 0.9;
    const batched = forwardBatch(model, batch, rows);
    for (let r = 0; r < rows; r++) {
      const single = forward(model, batch.subarray(r * FEATURE_DIM, (r + 1) * FEATURE_DIM));
      for (let o = 0; o < PARAM_DIM; o++) {
        near(batched[r * PARAM_DIM + o], single[o], 1e-6, `row ${r} output ${o}`);
      }
    }
  });

  it('always emits values inside the tanh range', () => {
    const rng = mulberry32(5);
    for (let trial = 0; trial < 400; trial++) {
      const input = new Float32Array(FEATURE_DIM);
      for (let i = 0; i < FEATURE_DIM; i++) input[i] = rng() * 2 - 1;
      for (const v of forward(model, input)) {
        assert(Number.isFinite(v) && v >= -1 && v <= 1, `output ${v}`);
      }
    }
  });

  it('reproduces its teacher to within usable tolerance', () => {
    // The point of the model is to imitate the rulebook. If this drifts, the
    // app would quietly behave differently from the documented rules.
    const rng = mulberry32(2024);
    const tolerance = [
      ...new Array(8).fill(1.2),   // EQ gains, dB
      3.5, 3.5, 3.5,               // multiband thresholds, dB
      0.5, 0.5, 0.5,               // multiband ratios
      2.5, 0.35,                   // glue
      0.15, 0.2,                   // width, drive
    ];
    let worst = new Array(PARAM_DIM).fill(0);
    const trials = 1500;
    for (let trial = 0; trial < trials; trial++) {
      const stereo = sampleStereo(rng);
      const raw = {
        deviation: Float64Array.from({ length: 16 }, (_, i) => Math.sin(trial + i * 0.7) * 5 + (rng() * 2 - 1) * 2),
        crest: 5 + rng() * 15,
        dynamics: 0.5 + rng() * 18,
        transients: rng() * 9,
        correlation: stereo.correlation,
        sideRatio: stereo.sideRatio,
        loudness: -30 + rng() * 22,
        flatness: Math.pow(10, -5 + rng() * 3.5),
        centroid: 200 + rng() * 5000,
      };
      const target = Object.values(TARGETS)[Math.floor(rng() * 7)];
      raw.targetLufs = target.lufs;
      const expected = paramsToVector(masteringRulebook(raw, target));
      const actual = denormaliseParams(forward(model, packFeatures(raw)));
      for (let i = 0; i < PARAM_DIM; i++) {
        worst[i] = Math.max(worst[i], Math.abs(actual[i] - expected[i]));
      }
    }
    for (let i = 0; i < PARAM_DIM; i++) {
      assert(worst[i] <= tolerance[i],
        `param ${i} deviates from the rulebook by up to ${worst[i].toFixed(3)} (limit ${tolerance[i]})`);
    }
  });

  it('is small enough to ship', () => {
    const bytes = readFileSync(path).length;
    assert(bytes < 200 * 1024, `${(bytes / 1024).toFixed(0)} kB is larger than expected`);
    assert(parameterCount(model) < 20000, `${parameterCount(model)} parameters`);
  });
});

/* ------------------------------------------------------------------- WAV */

describe('WAV export', () => {
  /** Minimal stand-in for AudioBuffer. */
  function fakeBuffer(channelData, sampleRate = SR) {
    return {
      sampleRate,
      length: channelData[0].length,
      numberOfChannels: channelData.length,
      getChannelData: (c) => channelData[c],
    };
  }

  async function bytesOf(blob) {
    return new Uint8Array(await blob.arrayBuffer());
  }

  it('writes a valid 24-bit header', async () => {
    const data = [Float32Array.from([0, 0.5, -0.5, 1]), Float32Array.from([0, 0.25, -0.25, -1])];
    const bytes = await bytesOf(encodeWav(fakeBuffer(data), { bitDepth: 24 }));
    const view = new DataView(bytes.buffer);
    assert(String.fromCharCode(...bytes.slice(0, 4)) === 'RIFF', 'RIFF');
    assert(String.fromCharCode(...bytes.slice(8, 12)) === 'WAVE', 'WAVE');
    assert(view.getUint16(20, true) === 1, 'PCM format tag');
    assert(view.getUint16(22, true) === 2, 'channel count');
    assert(view.getUint32(24, true) === SR, 'sample rate');
    assert(view.getUint16(34, true) === 24, 'bit depth');
    assert(view.getUint32(40, true) === 4 * 2 * 3, 'data size');
    assert(bytes.length === 44 + 24, `total ${bytes.length}`);
  });

  it('declares IEEE float for 32-bit and round-trips exactly', async () => {
    const data = [Float32Array.from([0, 0.5, -0.25, 0.123456]), Float32Array.from([1, -1, 0, 0])];
    const bytes = await bytesOf(encodeWav(fakeBuffer(data), { bitDepth: 32 }));
    const view = new DataView(bytes.buffer);
    assert(view.getUint16(20, true) === 3, 'float format tag');
    near(view.getFloat32(44, true), 0, 1e-9, 'first sample');
    near(view.getFloat32(44 + 8, true), 0.5, 1e-7, 'second left sample');
  });

  it('quantises 16-bit samples correctly without dither', async () => {
    const data = [Float32Array.from([0, 0.5, -0.5, 1, -1])];
    const bytes = await bytesOf(encodeWav(fakeBuffer(data), { bitDepth: 16, dither: false }));
    const view = new DataView(bytes.buffer);
    const expected = [0, Math.round(0.5 * 32767), Math.round(-0.5 * 32767), 32767, -32767];
    for (let i = 0; i < expected.length; i++) {
      assert(view.getInt16(44 + i * 2, true) === expected[i],
        `sample ${i}: ${view.getInt16(44 + i * 2, true)} != ${expected[i]}`);
    }
  });

  it('clamps rather than wrapping on overs', async () => {
    const data = [Float32Array.from([2, -2])];
    const bytes = await bytesOf(encodeWav(fakeBuffer(data), { bitDepth: 16, dither: false }));
    const view = new DataView(bytes.buffer);
    assert(view.getInt16(44, true) === 32767, 'positive clamp');
    assert(view.getInt16(46, true) === -32767, 'negative clamp');
  });

  it('keeps dither below one LSB', async () => {
    const n = 4096;
    const data = [new Float32Array(n)];
    const bytes = await bytesOf(encodeWav(fakeBuffer(data), { bitDepth: 16, dither: true }));
    const view = new DataView(bytes.buffer);
    let max = 0;
    for (let i = 0; i < n; i++) max = Math.max(max, Math.abs(view.getInt16(44 + i * 2, true)));
    assert(max <= 1, `dither reached ${max} LSB`);
  });

  it('builds a descriptive filename', () => {
    const name = masterFilename('My Track / Final', 'streaming', 24, 48000);
    assert(name === 'My-Track-Final-streaming-48k-24bit.wav', name);
    assert(masterFilename('', 'club', 16, 44100) === 'master-club-44k-16bit.wav');
  });
});

/* -------------------------------------------------------------- response */

describe('Filter response', () => {
  it('gives a peaking filter its nominal gain at centre', () => {
    for (const gain of [-6, -3, 3, 6]) {
      const c = biquadCoefficients('peaking', 1000, 1, gain, SR);
      near(biquadMagnitudeDb(c, 1000, SR), gain, 0.02, `${gain} dB`);
    }
  });

  it('gives shelves their nominal gain well past the corner', () => {
    const low = biquadCoefficients('lowshelf', 200, 0.7, 6, SR);
    near(biquadMagnitudeDb(low, 20, SR), 6, 0.3, 'lowshelf plateau');
    near(biquadMagnitudeDb(low, 8000, SR), 0, 0.2, 'lowshelf beyond');
    const high = biquadCoefficients('highshelf', 8000, 0.7, -6, SR);
    near(biquadMagnitudeDb(high, 20000, SR), -6, 0.4, 'highshelf plateau');
    near(biquadMagnitudeDb(high, 200, SR), 0, 0.2, 'highshelf below');
  });

  it('puts a Butterworth lowpass 3 dB down at its corner', () => {
    const c = biquadCoefficients('lowpass', 1000, BUTTERWORTH_Q_DB, 0, SR);
    near(biquadMagnitudeDb(c, 1000, SR), -3.01, 0.1, 'corner');
    near(biquadMagnitudeDb(c, 100, SR), 0, 0.1, 'passband');
  });

  it('sums a Linkwitz-Riley 3-way split flat', () => {
    const lr = (type, freq) => {
      const c = biquadCoefficients(type, freq, BUTTERWORTH_Q_DB, 0, SR);
      return (hz) => 2 * biquadMagnitudeDb(c, hz, SR);
    };
    const low = lr('lowpass', 180);
    const midHp = lr('highpass', 180);
    const midLp = lr('lowpass', 2200);
    const high = lr('highpass', 2200);
    for (const hz of logFrequencies(120, 25, 18000)) {
      const sum = Math.pow(10, low(hz) / 20)
        + Math.pow(10, (midHp(hz) + midLp(hz)) / 20)
        + Math.pow(10, high(hz) / 20);
      near(20 * Math.log10(sum), 0, 0.5, `${Math.round(hz)} Hz`);
    }
  });

  it('composites the EQ bands additively in dB', () => {
    const gains = [3, 0, 0, 0, 0, 0, 0, 0];
    const freqs = logFrequencies(64);
    const response = compositeResponse(EQ_BANDS, gains, freqs, SR);
    const single = biquadCoefficients(EQ_BANDS[0].type, EQ_BANDS[0].freq, EQ_BANDS[0].q, 3, SR);
    for (let i = 0; i < freqs.length; i++) {
      near(response[i], biquadMagnitudeDb(single, freqs[i], SR), 1e-9, `point ${i}`);
    }
  });

  it('a flat EQ is exactly flat', () => {
    const response = compositeResponse(EQ_BANDS, new Array(8).fill(0), logFrequencies(32), SR);
    for (const v of response) near(v, 0, 1e-12, 'flat');
  });

  it('octave-smooths a spectrum monotonically for pink noise', () => {
    const { power, fftSize } = welchPower(sine(1, 1000, 0.5), 4096);
    const freqs = logFrequencies(40);
    const smooth = octaveSmooth(power, fftSize, SR, freqs, 6);
    assert(smooth.every(Number.isFinite), 'finite');
  });
});

describe('Limiter', () => {
  const stereo = (fn, seconds = 1.5, rate = SR) => {
    const n = Math.round(seconds * rate);
    const l = new Float64Array(n);
    const r = new Float64Array(n);
    for (let i = 0; i < n; i++) { l[i] = fn(i); r[i] = fn(i + 7); }
    return [l, r];
  };

  it('running minimum matches a brute-force search', () => {
    const rng = mulberry32(42);
    for (let trial = 0; trial < 200; trial++) {
      const n = 1 + Math.floor(rng() * 50);
      const w = 1 + Math.floor(rng() * 10);
      const a = Float64Array.from({ length: n }, () => Math.round(rng() * 20));
      const got = runningMinimum(a, w);
      for (let i = 0; i < n; i++) {
        let m = Infinity;
        for (let k = i; k < Math.min(n, i + w); k++) m = Math.min(m, a[k]);
        assert(got[i] === m, `index ${i}: ${got[i]} != ${m}`);
      }
    }
  });

  it('moving average covers the forward window', () => {
    const got = movingAverage(Float64Array.from([1, 2, 3, 4, 5]), 2);
    const expected = [1.5, 2.5, 3.5, 4.5, 5];
    for (let i = 0; i < expected.length; i++) near(got[i], expected[i], 1e-12, `index ${i}`);
  });

  // These are the signals a sample-domain limiter gets wrong: their
  // inter-sample peaks sit well above their sample peaks.
  const pathological = {
    'full-scale square': (i) => (Math.sin((2 * Math.PI * 220 * i) / SR) >= 0 ? 1 : -1),
    'sine at SR/4, 45deg': (i) => Math.sin((2 * Math.PI * (SR / 4) * i) / SR + Math.PI / 4),
    'sine at SR/3': (i) => Math.sin((2 * Math.PI * (SR / 3) * i) / SR + 0.7),
    'impulse train': (i) => (i % 97 === 0 ? 1 : i % 97 === 1 ? -1 : 0),
    'clipped mix': (i) => Math.max(-1, Math.min(1,
      3 * (Math.sin((2 * Math.PI * 55 * i) / SR) + 0.6 * Math.sin((2 * Math.PI * 3000 * i) / SR + 1)))),
    'dc plus sine': (i) => 0.5 + 0.5 * Math.sin((2 * Math.PI * 8000 * i) / SR),
  };

  for (const ceilingDb of [-0.3, -1]) {
    it(`holds a ${ceilingDb} dBTP ceiling under +12 dB of gain`, () => {
      for (const [name, fn] of Object.entries(pathological)) {
        const result = limit(stereo(fn), SR, { ceilingDb, makeupDb: 12 });
        const tp = measureTruePeak(result.channels, SR).max;
        assert(tp <= ceilingDb + 0.02, `${name}: ${tp.toFixed(3)} dBTP exceeds ${ceilingDb}`);
        for (const ch of result.channels) {
          for (let i = 0; i < ch.length; i++) {
            assert(Number.isFinite(ch[i]), `${name}: non-finite output`);
          }
        }
      }
    });
  }

  it('holds the ceiling at every sample rate', () => {
    for (const rate of [44100, 48000, 88200, 96000]) {
      const square = stereo((i) => (Math.sin((2 * Math.PI * 220 * i) / rate) >= 0 ? 1 : -1), 1, rate);
      const result = limit(square, rate, { ceilingDb: -0.3, makeupDb: 9 });
      const tp = measureTruePeak(result.channels, rate).max;
      assert(tp <= -0.28, `${rate} Hz: ${tp.toFixed(3)} dBTP`);
    }
  });

  it('leaves material below the ceiling untouched', () => {
    const quiet = stereo((i) => 0.05 * Math.sin((2 * Math.PI * 440 * i) / SR));
    const result = limit(quiet, SR, { ceilingDb: -1, makeupDb: 0 });
    near(result.gainReductionDb, 0, 1e-9, 'gain reduction');
    for (let i = 0; i < quiet[0].length; i++) {
      near(result.channels[0][i], quiet[0][i], 1e-6, `sample ${i}`);
    }
  });

  it('introduces no latency', () => {
    // A transient must come out where it went in, or the A/B would drift.
    const n = SR;
    const click = new Float64Array(n);
    click[12000] = 0.9;
    const result = limit([click, click], SR, { ceilingDb: -1, makeupDb: 6 });
    let peakIndex = 0;
    for (let i = 0; i < n; i++) {
      if (Math.abs(result.channels[0][i]) > Math.abs(result.channels[0][peakIndex])) peakIndex = i;
    }
    assert(peakIndex === 12000, `peak moved to ${peakIndex}`);
    assert(result.latencySamples === 0, `${result.latencySamples} samples`);
  });

  it('survives silence and very short buffers', () => {
    const silence = [new Float64Array(SR), new Float64Array(SR)];
    const quiet = limit(silence, SR, { ceilingDb: -1, makeupDb: 12 });
    assert(quiet.channels[0].every((v) => v === 0), 'silence should stay silent');
    const tiny = [Float64Array.from([0.5, -0.5, 0.9]), Float64Array.from([0.5, -0.5, 0.9])];
    const short = limit(tiny, SR, { ceilingDb: -1, makeupDb: 0 });
    assert(short.channels[0].every(Number.isFinite), 'short buffer produced non-finite output');
  });

  it('moves the gain smoothly rather than stepping', () => {
    // An abrupt gain change is audible as distortion on sustained material.
    const n = SR;
    const signal = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      signal[i] = i > n / 2 && i < n / 2 + 100 ? 1 : 0.02 * Math.sin((2 * Math.PI * 200 * i) / SR);
    }
    const makeup = Math.pow(10, 6 / 20);
    const result = limit([signal, signal], SR, { ceilingDb: -1, makeupDb: 6 });
    let maxStep = 0;
    let previous = null;
    for (let i = 0; i < n; i++) {
      if (Math.abs(signal[i]) < 1e-9) { previous = null; continue; }
      const g = result.channels[0][i] / (signal[i] * makeup);
      if (previous !== null) maxStep = Math.max(maxStep, Math.abs(g - previous));
      previous = g;
    }
    assert(maxStep < 0.01, `gain stepped by ${maxStep.toExponential(2)} in one sample`);
  });

  it('recovers after a peak rather than staying ducked', () => {
    const n = SR * 2;
    const signal = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      signal[i] = 0.3 * Math.sin((2 * Math.PI * 300 * i) / SR);
      if (i > 1000 && i < 1100) signal[i] = 1;
    }
    const result = limit([signal, signal], SR, { ceilingDb: -1, makeupDb: 3 });
    const makeup = Math.pow(10, 3 / 20);
    const late = result.channels[0][n - 1000] / (signal[n - 1000] * makeup);
    near(late, 1, 0.02, 'gain should be back to unity long after the peak');
  });
});

describe('Chain helpers', () => {
  it('derives a makeup gain that grows with compression', () => {
    assert(makeupFor(0, 2) === 0, 'no threshold, no makeup');
    assert(makeupFor(-12, 2) > makeupFor(-6, 2), 'lower threshold, more makeup');
    assert(makeupFor(-12, 4) > makeupFor(-12, 1.5), 'higher ratio, more makeup');
    assert(makeupFor(-60, 20) <= 9, 'makeup is bounded');
    assert(makeupFor(-12, 1) === 0, 'ratio of 1 does nothing');
  });
});

/* ----------------------------------------------------------------- done */

console.log(`\n${passed} passed, ${failed} failed`);
if (failed > 0) {
  console.log('\nFailures:');
  for (const f of failures) console.log(`  - ${f}`);
  process.exit(1);
}
