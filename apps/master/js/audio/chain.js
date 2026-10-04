/**
 * Builds the mastering chain inside an OfflineAudioContext.
 *
 * Stems -> per-stem gain/pan -> sum bus
 *       -> corrective EQ (8 bands)
 *       -> 3-band compressor (LR4 crossovers)
 *       -> glue compressor
 *       -> mid/side width
 *       -> soft-clip saturation
 *       -> look-ahead true-peak limiter
 *
 * Static settings come from the profiler's global pass; the automation list
 * is scheduled onto the same AudioParams so the chain tracks the arrangement.
 */

import { EQ_BANDS, CROSSOVERS } from '../dsp/features.js';
import { BUTTERWORTH_Q_DB } from '../dsp/response.js';

const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);

/**
 * Internal operating level, in LUFS.
 *
 * Compressor thresholds and the saturation knee are absolute levels, but
 * incoming stems can sit anywhere from -40 to 0 dBFS. So the bus is
 * normalised to this reference before any level-dependent stage, which makes
 * the profiler's thresholds mean "this far below program level" and makes
 * the whole chain behave the same whether the session was exported hot or
 * quiet. Output loudness is set afterwards, at the limiter.
 */
export const INTERNAL_REFERENCE_LUFS = -18;

/**
 * Linkwitz-Riley 4th order = two cascaded Butterworth sections.
 *
 * Note the Q value: BiquadFilterNode takes lowpass/highpass Q in *decibels*,
 * so a Butterworth section needs -3.01 dB, not 0.7071. Passing 0.7071 here
 * gives a resonant crossover, which puts an audible bump into every master
 * at each crossover frequency.
 */
function linkwitzRiley(ctx, type, freq) {
  const a = ctx.createBiquadFilter();
  const b = ctx.createBiquadFilter();
  a.type = type;
  b.type = type;
  a.frequency.value = freq;
  b.frequency.value = freq;
  a.Q.value = BUTTERWORTH_Q_DB;
  b.Q.value = BUTTERWORTH_Q_DB;
  a.connect(b);
  return { input: a, output: b, nodes: [a, b] };
}

/**
 * Soft-clip curve.
 *
 * Linear with unity slope up to a knee, then a tanh bend to a hard bound of
 * 1.0. `drive` only moves the knee down, so low-level material is passed
 * through untouched and the stage behaves like a peak rounder rather than a
 * distortion box. A naive `tanh(kx)/tanh(k)` would instead apply several dB
 * of gain to quiet signals and audibly squash everything above.
 */
function saturationCurve(drive, length = 8192) {
  const curve = new Float32Array(length);
  const knee = 1 - Math.min(0.55, drive * 0.55);
  const span = 1 - knee;
  for (let i = 0; i < length; i++) {
    const x = (i / (length - 1)) * 2 - 1;
    const a = Math.abs(x);
    let y;
    if (span <= 1e-6 || a <= knee) y = a;
    else y = knee + span * Math.tanh((a - knee) / span);
    curve[i] = x < 0 ? -y : y;
  }
  return curve;
}

/** Approximate the makeup gain needed to undo a compressor's level loss. */
export function makeupFor(threshold, ratio) {
  const reduction = -threshold * (1 - 1 / Math.max(1, ratio));
  return clamp(reduction * 0.6, 0, 9);
}

/** Mid/side width control built from a splitter, four gains and a merger. */
function widthStage(ctx, width) {
  const splitter = ctx.createChannelSplitter(2);
  const merger = ctx.createChannelMerger(2);

  // mid = (L + R) / 2, side = (L - R) / 2
  const midFromL = ctx.createGain(); midFromL.gain.value = 0.5;
  const midFromR = ctx.createGain(); midFromR.gain.value = 0.5;
  const sideFromL = ctx.createGain(); sideFromL.gain.value = 0.5;
  const sideFromR = ctx.createGain(); sideFromR.gain.value = -0.5;

  const mid = ctx.createGain(); mid.gain.value = 1;
  const side = ctx.createGain(); side.gain.value = width;

  splitter.connect(midFromL, 0);
  splitter.connect(midFromR, 1);
  splitter.connect(sideFromL, 0);
  splitter.connect(sideFromR, 1);
  midFromL.connect(mid);
  midFromR.connect(mid);
  sideFromL.connect(side);
  sideFromR.connect(side);

  // L = mid + side, R = mid - side
  const sideToR = ctx.createGain(); sideToR.gain.value = -1;
  side.connect(sideToR);
  mid.connect(merger, 0, 0);
  side.connect(merger, 0, 0);
  mid.connect(merger, 0, 1);
  sideToR.connect(merger, 0, 1);

  return { input: splitter, output: merger, widthParam: side.gain };
}

/**
 * Schedule a parameter from the automation timeline.
 * Values are ramped between section centres so nothing steps abruptly.
 */
function scheduleParam(param, automation, pick, { min = -Infinity, max = Infinity } = {}) {
  if (!automation || automation.length === 0) return;
  const first = clamp(pick(automation[0].params), min, max);
  param.setValueAtTime(first, 0);
  for (let i = 0; i < automation.length; i++) {
    const entry = automation[i];
    const value = clamp(pick(entry.params), min, max);
    const mid = (entry.time + (entry.endTime ?? entry.time + 0.5)) / 2;
    param.linearRampToValueAtTime(value, Math.max(0, mid));
  }
}

/**
 * Assemble the chain.
 *
 * @param {BaseAudioContext} ctx offline context to build into
 * @param {Array} stems [{buffer, gainDb, pan, mute}]
 * @param {object} params global parameters from the profiler
 * @param {Array} automation per-section parameters (may be empty)
 * @param {object} options {ceiling, makeupDb, lookaheadMs, release, useAutomation, bypass}
 * @returns {object} handles for the caller (limiter port, etc.)
 */
export function buildChain(ctx, stems, params, automation, options = {}) {
  const bus = ctx.createGain();
  bus.gain.value = 1;

  const sources = [];
  for (const stem of stems) {
    if (stem.mute || !stem.buffer) continue;
    const source = ctx.createBufferSource();
    source.buffer = stem.buffer;
    const gain = ctx.createGain();
    gain.gain.value = Math.pow(10, (stem.gainDb || 0) / 20);
    let tail = gain;
    source.connect(gain);
    if (stem.pan) {
      const panner = ctx.createStereoPanner();
      panner.pan.value = clamp(stem.pan, -1, 1);
      gain.connect(panner);
      tail = panner;
    }
    tail.connect(bus);
    sources.push(source);
  }

  // Normalise to the internal reference before anything level-dependent.
  const inputTrim = ctx.createGain();
  inputTrim.gain.value = Math.pow(10, clamp(options.inputTrimDb ?? 0, -40, 40) / 20);
  bus.connect(inputTrim);

  // --- Bypass path: sum only, for honest A/B against the processed version.
  if (options.bypass) {
    const trim = ctx.createGain();
    trim.gain.value = Math.pow(10, (options.makeupDb || 0) / 20);
    inputTrim.connect(trim);
    trim.connect(ctx.destination);
    return { sources, limiterNode: null, start: () => sources.forEach((s) => s.start(0)) };
  }

  // --- Corrective EQ ------------------------------------------------------
  let node = inputTrim;
  const eqNodes = [];
  EQ_BANDS.forEach((band, i) => {
    const filter = ctx.createBiquadFilter();
    filter.type = band.type;
    filter.frequency.value = band.freq;
    filter.Q.value = band.q;
    filter.gain.value = clamp(params.eq[i] ?? 0, -12, 12);
    if (options.useAutomation !== false) {
      scheduleParam(filter.gain, automation, (p) => p.eq[i], { min: -12, max: 12 });
    }
    node.connect(filter);
    node = filter;
    eqNodes.push(filter);
  });

  // --- 3-band compressor --------------------------------------------------
  const mbSum = ctx.createGain();
  const bandHandles = [];
  const splits = [
    { filters: [['lowpass', CROSSOVERS[0]]] },
    { filters: [['highpass', CROSSOVERS[0]], ['lowpass', CROSSOVERS[1]]] },
    { filters: [['highpass', CROSSOVERS[1]]] },
  ];
  splits.forEach((split, i) => {
    let head = null;
    let tail = null;
    for (const [type, freq] of split.filters) {
      const stage = linkwitzRiley(ctx, type, freq);
      if (!head) head = stage.input;
      else tail.connect(stage.input);
      tail = stage.output;
    }
    const comp = ctx.createDynamicsCompressor();
    const settings = params.mb[i];
    comp.threshold.value = clamp(settings.threshold, -60, 0);
    comp.ratio.value = clamp(settings.ratio, 1, 20);
    comp.knee.value = 6;
    // Low band needs slower timing or it modulates the bass pitch; the top
    // band needs to be quick enough to catch cymbal transients.
    comp.attack.value = [0.03, 0.012, 0.004][i];
    comp.release.value = [0.35, 0.2, 0.12][i];
    const makeup = ctx.createGain();
    makeup.gain.value = Math.pow(10, makeupFor(settings.threshold, settings.ratio) / 20);

    if (options.useAutomation !== false) {
      scheduleParam(comp.threshold, automation, (p) => p.mb[i].threshold, { min: -60, max: 0 });
      scheduleParam(comp.ratio, automation, (p) => p.mb[i].ratio, { min: 1, max: 20 });
    }

    node.connect(head);
    tail.connect(comp);
    comp.connect(makeup);
    makeup.connect(mbSum);
    bandHandles.push({ comp, makeup });
  });
  node = mbSum;

  // --- Glue compressor ----------------------------------------------------
  const glue = ctx.createDynamicsCompressor();
  glue.threshold.value = clamp(params.glue.threshold, -60, 0);
  glue.ratio.value = clamp(params.glue.ratio, 1, 20);
  glue.knee.value = 9;
  glue.attack.value = 0.02;
  glue.release.value = 0.25;
  if (options.useAutomation !== false) {
    scheduleParam(glue.threshold, automation, (p) => p.glue.threshold, { min: -60, max: 0 });
    scheduleParam(glue.ratio, automation, (p) => p.glue.ratio, { min: 1, max: 20 });
  }
  const glueMakeup = ctx.createGain();
  glueMakeup.gain.value = Math.pow(10, makeupFor(params.glue.threshold, params.glue.ratio) / 20);
  node.connect(glue);
  glue.connect(glueMakeup);
  node = glueMakeup;

  // --- Stereo width -------------------------------------------------------
  const width = widthStage(ctx, clamp(params.width ?? 1, 0.3, 2));
  if (options.useAutomation !== false) {
    scheduleParam(width.widthParam, automation, (p) => p.width, { min: 0.3, max: 2 });
  }
  node.connect(width.input);
  node = width.output;

  // --- Saturation ---------------------------------------------------------
  const drive = clamp(params.drive ?? 0, 0, 1);
  if (drive > 0.001) {
    const shaper = ctx.createWaveShaper();
    shaper.curve = saturationCurve(drive);
    shaper.oversample = '4x'; // keeps the harmonics it generates from folding
    node.connect(shaper);
    node = shaper;
  }

  // --- Limiter ------------------------------------------------------------
  let limiterNode = null;
  if (options.limiter !== false) {
    limiterNode = new AudioWorkletNode(ctx, 'true-peak-limiter', {
      numberOfInputs: 1,
      numberOfOutputs: 1,
      outputChannelCount: [2],
      processorOptions: {
        lookaheadMs: options.lookaheadMs ?? 5,
        channelCount: 2,
      },
      parameterData: {
        ceiling: options.ceiling ?? -1,
        release: options.release ?? 90,
        gain: options.makeupDb ?? 0,
      },
    });
    node.connect(limiterNode);
    limiterNode.connect(ctx.destination);
  } else {
    const trim = ctx.createGain();
    trim.gain.value = Math.pow(10, (options.makeupDb || 0) / 20);
    node.connect(trim);
    trim.connect(ctx.destination);
  }

  return {
    sources,
    limiterNode,
    eqNodes,
    bandHandles,
    glue,
    widthParam: width.widthParam,
    start: () => sources.forEach((s) => s.start(0)),
  };
}

/**
 * Gain the chain applies on its own, before the limiter's makeup: the
 * compressor makeups plus whatever the EQ adds on average. Used to seed the
 * loudness convergence so the first render lands close.
 */
export function estimateChainGainDb(params) {
  let mb = 0;
  for (let i = 0; i < 3; i++) {
    mb += makeupFor(params.mb[i].threshold, params.mb[i].ratio);
  }
  mb /= 3;
  const glue = makeupFor(params.glue.threshold, params.glue.ratio);
  const eq = params.eq.reduce((a, b) => a + b, 0) / params.eq.length;
  return mb + glue + eq * 0.5;
}

/** Latency the chain adds, in seconds (limiter look-ahead plus compressors). */
export function chainLatency(options = {}) {
  return (options.lookaheadMs ?? 5) / 1000;
}
