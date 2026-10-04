/**
 * Offline rendering.
 *
 * Two jobs:
 *   - sum the stems to a premaster, which is what gets analysed and what the
 *     A/B comparison plays against;
 *   - render the mastered version, converging on the target loudness.
 *
 * Loudness convergence needs iteration because limiting is non-linear: an
 * extra dB into the limiter does not come out as an extra dB of LUFS. We
 * render, measure, and use the observed slope to pick the next gain, which
 * normally lands inside 0.1 LU in two or three passes.
 */

import { measureLoudness, measureTruePeak, gainToDb } from '../dsp/loudness.js';
import { limit } from '../dsp/limiter.js';
import { buildChain, estimateChainGainDb, INTERNAL_REFERENCE_LUFS } from './chain.js';

const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);

/** Longest stem, in samples, at the working rate. */
export function programLength(stems) {
  let length = 0;
  for (const stem of stems) {
    if (stem.mute || !stem.buffer) continue;
    length = Math.max(length, stem.buffer.length);
  }
  return length;
}

async function createContext(sampleRate, length) {
  return new OfflineAudioContext({
    numberOfChannels: 2,
    length: Math.max(128, length),
    sampleRate,
  });
}

/** Channels of an AudioBuffer as a plain array, for the measurement code. */
export function channelsOf(buffer) {
  const out = [];
  for (let c = 0; c < buffer.numberOfChannels; c++) out.push(buffer.getChannelData(c));
  return out;
}

/** Drop `samples` from the front of a buffer, returning a new AudioBuffer. */
function trimLeading(buffer, samples, ctxFactory) {
  if (samples <= 0) return buffer;
  const length = Math.max(1, buffer.length - samples);
  const trimmed = ctxFactory(buffer.numberOfChannels, length, buffer.sampleRate);
  for (let c = 0; c < buffer.numberOfChannels; c++) {
    trimmed.copyToChannel(buffer.getChannelData(c).subarray(samples, samples + length), c);
  }
  return trimmed;
}

function makeBuffer(channels, length, sampleRate) {
  const ctx = new OfflineAudioContext({ numberOfChannels: channels, length, sampleRate });
  return ctx.createBuffer(channels, length, sampleRate);
}

const NEUTRAL_PARAMS = {
  eq: [0, 0, 0, 0, 0, 0, 0, 0],
  mb: [
    { threshold: 0, ratio: 1 },
    { threshold: 0, ratio: 1 },
    { threshold: 0, ratio: 1 },
  ],
  glue: { threshold: 0, ratio: 1 },
  width: 1,
  drive: 0,
};

const latencyCache = new Map();

/**
 * Measure how many samples the chain delays the signal by.
 *
 * The compressor nodes add an implementation-defined pre-delay that is not
 * exposed anywhere, so we send a quiet impulse through a neutrally-configured
 * chain and look at where it comes out. Knowing this is what lets the A/B
 * comparison line up. (The limiter contributes nothing here: it compensates
 * its own look-ahead.)
 */
export async function probeChainLatency(sampleRate, options = {}) {
  const key = `${sampleRate}:${options.lookaheadMs ?? 5}`;
  if (latencyCache.has(key)) return latencyCache.get(key);

  const length = Math.round(sampleRate * 0.3);
  const ctx = await createContext(sampleRate, length);
  const impulse = ctx.createBuffer(2, Math.round(sampleRate * 0.05), sampleRate);
  // Quiet enough that nothing in the chain reacts to it.
  impulse.getChannelData(0)[16] = 0.05;
  impulse.getChannelData(1)[16] = 0.05;

  const chain = buildChain(
    ctx,
    [{ buffer: impulse, gainDb: 0, pan: 0 }],
    NEUTRAL_PARAMS,
    [],
    { ...options, makeupDb: 0, ceiling: 0, useAutomation: false },
  );
  chain.start();
  const rendered = await ctx.startRendering();

  const data = rendered.getChannelData(0);
  let peakIndex = 0;
  let peak = 0;
  for (let i = 0; i < data.length; i++) {
    const a = Math.abs(data[i]);
    if (a > peak) { peak = a; peakIndex = i; }
  }
  // The impulse was placed at sample 16.
  const latency = Math.max(0, peakIndex - 16);
  latencyCache.set(key, latency);
  return latency;
}

/**
 * Sum the stems with their gain/pan, with no processing at all.
 * @returns {Promise<AudioBuffer>}
 */
export async function renderPremaster(stems, sampleRate) {
  const length = programLength(stems);
  if (length === 0) throw new Error('No audible stems to render');
  const ctx = await createContext(sampleRate, length);
  const bus = ctx.createGain();
  bus.gain.value = 1;
  for (const stem of stems) {
    if (stem.mute || !stem.buffer) continue;
    const source = ctx.createBufferSource();
    source.buffer = stem.buffer;
    const gain = ctx.createGain();
    gain.gain.value = Math.pow(10, (stem.gainDb || 0) / 20);
    source.connect(gain);
    if (stem.pan) {
      const panner = ctx.createStereoPanner();
      panner.pan.value = clamp(stem.pan, -1, 1);
      gain.connect(panner);
      panner.connect(bus);
    } else {
      gain.connect(bus);
    }
    source.start(0);
  }
  bus.connect(ctx.destination);
  return ctx.startRendering();
}

/**
 * Render the master, iterating on gain until the integrated loudness hits
 * the target.
 *
 * @param {object} job
 * @param {Array}  job.stems
 * @param {object} job.params      global profiler parameters
 * @param {Array}  job.automation  per-section parameters
 * @param {object} job.target      {lufs, ceiling}
 * @param {number} job.sampleRate
 * @param {object} job.options     {lookaheadMs, release, maxPasses, tolerance, limiter}
 * @param {Function} [job.onProgress]
 */
export async function renderMaster(job) {
  const {
    stems, params, automation = [], target, sampleRate,
    premasterLufs, options = {}, onProgress = () => {},
  } = job;

  const tolerance = options.tolerance ?? 0.1;
  const maxPasses = options.maxPasses ?? 5;
  const lookaheadMs = options.lookaheadMs ?? 5;
  const release = options.release ?? 90;
  const ceiling = target.ceiling ?? -1;

  const baseLength = programLength(stems);
  if (baseLength === 0) throw new Error('No audible stems to render');
  const latency = await probeChainLatency(sampleRate, { lookaheadMs, release });
  // Render long enough to flush the chain's delay plus a release tail.
  const renderLength = baseLength + latency + Math.round(sampleRate * 0.5);

  // Normalise the bus to the chain's internal reference, so the profiler's
  // thresholds land where it intended regardless of stem levels.
  const inputTrimDb = Number.isFinite(premasterLufs)
    ? clamp(INTERNAL_REFERENCE_LUFS - premasterLufs, -40, 40)
    : 0;

  // Seed the limiter gain from the reference level and the chain's own
  // contribution; the secant loop refines from there.
  let makeupDb = clamp(
    target.lufs - INTERNAL_REFERENCE_LUFS - estimateChainGainDb(params),
    -24, 36,
  );
  let slope = 0.8; // dLUFS per dB of input gain, refined as we go
  const passes = [];
  let best = null;

  for (let pass = 0; pass < maxPasses; pass++) {
    onProgress({ stage: 'render', pass: pass + 1, maxPasses, makeupDb });

    const ctx = await createContext(sampleRate, renderLength);
    const chain = buildChain(ctx, stems, params, automation, {
      ...options,
      inputTrimDb,
    });
    chain.start();
    const raw = await ctx.startRendering();
    const aligned = trimLeading(raw, latency, (ch, len, rate) => makeBuffer(ch, len, rate));

    // Limit the rendered buffer rather than a node inside the graph.
    const limited = limit(channelsOf(aligned), sampleRate, {
      ceilingDb: ceiling,
      lookaheadMs,
      releaseMs: release,
      makeupDb,
    });
    const buffer = makeBuffer(2, aligned.length, sampleRate);
    for (let c = 0; c < 2; c++) {
      buffer.copyToChannel(limited.channels[Math.min(c, limited.channels.length - 1)], c);
    }

    const channels = channelsOf(buffer);
    const loudness = measureLoudness(channels, sampleRate);
    const truePeak = measureTruePeak(channels, sampleRate);
    const measured = loudness.integrated;
    const error = target.lufs - measured;

    const result = {
      pass: pass + 1, makeupDb, loudness, truePeak, buffer, error,
      gainReductionDb: limited.gainReductionDb,
      reductionEnvelope: limited.reductionEnvelope,
    };
    passes.push({
      pass: pass + 1, makeupDb, lufs: measured, truePeak: truePeak.max, error,
    });

    if (!best || Math.abs(error) < Math.abs(best.error)) best = result;
    if (Math.abs(error) <= tolerance) break;
    if (pass === maxPasses - 1) break;

    // Secant update on the loudness-vs-gain curve.
    //
    // Under heavy limiting the slope collapses - an extra dB in can be worth
    // less than 0.2 LU out - so the floor has to be low or every step
    // undershoots and the loop crawls toward the target. The step itself is
    // bounded instead, which keeps a near-zero slope from launching the gain
    // somewhere absurd.
    if (passes.length >= 2) {
      const prev = passes[passes.length - 2];
      const dG = makeupDb - prev.makeupDb;
      const dL = measured - prev.lufs;
      if (Math.abs(dG) > 0.05 && dL !== 0) slope = clamp(dL / dG, 0.08, 1.2);
    }
    const step = clamp(error / slope, -6, 6);
    makeupDb = clamp(makeupDb + step, -24, 36);
  }

  return {
    buffer: best.buffer,
    loudness: best.loudness,
    truePeak: best.truePeak,
    samplePeak: gainToDb(
      channelsOf(best.buffer).reduce((m, ch) => {
        let p = 0;
        for (let i = 0; i < ch.length; i++) {
          const a = Math.abs(ch[i]);
          if (a > p) p = a;
        }
        return Math.max(m, p);
      }, 0),
    ),
    makeupDb: best.makeupDb,
    gainReductionDb: best.gainReductionDb,
    reductionEnvelope: best.reductionEnvelope,
    passes,
    inputTrimDb,
    latencySamples: latency,
    converged: Math.abs(best.error) <= tolerance,
  };
}
