/**
 * The profiler: turns analysis into mastering decisions.
 *
 * Two inferences happen per job:
 *   - one on the whole-program features, giving the static chain settings;
 *   - one batched over every ~0.5 s section, giving time-varying automation
 *     so a sparse verse and a dense chorus are not treated identically.
 *
 * The batched pass is the reason an accelerator is worth having: a four
 * minute track is several hundred rows through the network, dispatched as a
 * handful of NPU graph executions instead of hundreds of thousands of scalar
 * multiply-adds in JavaScript.
 */

import { FEATURE_DIM, PARAM_DIM } from '../dsp/features.js';
import { loadModel, parameterCount } from './mlp.js';
import { createRunner, describeDevice } from './npu.js';
import {
  TARGETS, masteringRulebook, paramsToVector, denormaliseParams, vectorToParams,
} from './rulebook.js';

const MODEL_URL = new URL('../../model/profiler.json', import.meta.url);

let cached = null;

/**
 * Load the shipped model and pick an execution backend. Cached for the
 * lifetime of the page.
 */
export async function getProfiler(options = {}) {
  if (cached && !options.reload) return cached;
  let model = null;
  let error = null;
  try {
    const response = await fetch(MODEL_URL, { cache: 'force-cache' });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    model = loadModel(await response.json());
  } catch (err) {
    error = err;
  }
  if (!model) {
    cached = {
      model: null,
      runner: null,
      backend: { device: 'rulebook', style: 'analytic', parameters: 0, notes: [String(error)] },
      describe: 'CPU (analytical rulebook)',
    };
    return cached;
  }
  const runner = await createRunner(model, options);
  cached = {
    model,
    runner,
    backend: runner.info,
    describe: describeDevice(runner.info),
    parameters: parameterCount(model),
    meta: model.meta,
  };
  return cached;
}

/** Re-probe backends, e.g. after the user toggles "prefer NPU" off. */
export async function resetProfiler() {
  if (cached?.runner?.dispose) cached.runner.dispose();
  cached = null;
}

const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);

/**
 * Smooth a sequence of automation vectors over time.
 *
 * Mastering moves that jump around every half second sound like pumping, so
 * each parameter is passed through a symmetric exponential filter and then
 * rate-limited. The limits are per-parameter because 2 dB of EQ movement per
 * second is audible while 2 dB of compressor threshold movement is not.
 */
function smoothAutomation(rows, count) {
  if (count <= 1) return rows;
  const alpha = 0.25;
  const smoothed = new Float64Array(count * PARAM_DIM);
  // Forward then backward pass gives a zero-phase result.
  for (let p = 0; p < PARAM_DIM; p++) {
    let acc = rows[p];
    for (let r = 0; r < count; r++) {
      acc += alpha * (rows[r * PARAM_DIM + p] - acc);
      smoothed[r * PARAM_DIM + p] = acc;
    }
    acc = smoothed[(count - 1) * PARAM_DIM + p];
    for (let r = count - 1; r >= 0; r--) {
      acc += alpha * (smoothed[r * PARAM_DIM + p] - acc);
      smoothed[r * PARAM_DIM + p] = acc;
    }
  }
  return smoothed;
}

/** Maximum change per second, in real parameter units. */
const RATE_LIMITS = [
  1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, // EQ, dB/s
  4, 4, 4,                                 // mb thresholds, dB/s
  0.5, 0.5, 0.5,                           // mb ratios per second
  4, 0.5,                                  // glue
  0.15, 0.1,                               // width, drive
];

function rateLimit(rows, count, sectionSec) {
  for (let r = 1; r < count; r++) {
    for (let p = 0; p < PARAM_DIM; p++) {
      const prev = rows[(r - 1) * PARAM_DIM + p];
      const max = RATE_LIMITS[p] * sectionSec;
      const cur = rows[r * PARAM_DIM + p];
      rows[r * PARAM_DIM + p] = clamp(cur, prev - max, prev + max);
    }
  }
  return rows;
}

/**
 * Produce the full mastering decision set.
 *
 * @param {object} analysis from features.analyseProgram()
 * @param {Array}  sections from features.analyseSections()
 * @param {object} target   one of rulebook.TARGETS
 * @param {object} options  {forceRulebook, sectionSec}
 */
export async function profile(analysis, sections, target = TARGETS.streaming, options = {}) {
  const started = (typeof performance !== 'undefined' ? performance : Date).now();
  const profiler = options.forceRulebook ? { model: null } : await getProfiler(options);
  const sectionSec = options.sectionSec ?? 0.5;

  // The rulebook is the reference path; it is also what the model imitates,
  // so both branches produce the same kind of answer.
  if (!profiler.model || !profiler.runner) {
    const global = masteringRulebook(analysis.raw, target);
    const automation = sections.map((s) => ({
      time: s.startTime,
      params: masteringRulebook(s.raw, target),
    }));
    return {
      global,
      automation,
      backend: profiler.backend || {
        device: 'rulebook', style: 'analytic', notes: ['model unavailable'],
      },
      describe: profiler.describe || 'CPU (analytical rulebook)',
      inferenceMs: (typeof performance !== 'undefined' ? performance : Date).now() - started,
      rows: sections.length + 1,
    };
  }

  const { runner } = profiler;

  // --- Global pass ---------------------------------------------------------
  const globalInput = new Float32Array(FEATURE_DIM);
  globalInput.set(analysis.features);
  const globalOut = await runner.run(globalInput, 1);
  const globalParams = vectorToParams(denormaliseParams(globalOut));
  // gainNeeded is measurement, not prediction: keep it exact.
  const rules = masteringRulebook(analysis.raw, target);
  globalParams.gainNeeded = rules.gainNeeded;
  globalParams.workload = rules.workload;

  // --- Batched automation pass --------------------------------------------
  let automation = [];
  if (sections.length > 0) {
    const batch = new Float32Array(sections.length * FEATURE_DIM);
    for (let i = 0; i < sections.length; i++) {
      batch.set(sections[i].features, i * FEATURE_DIM);
    }
    const raw = await runner.run(batch, sections.length);
    // Convert to real units before smoothing so limits are meaningful.
    const real = new Float64Array(sections.length * PARAM_DIM);
    for (let i = 0; i < sections.length; i++) {
      const d = denormaliseParams(raw.subarray(i * PARAM_DIM, (i + 1) * PARAM_DIM));
      real.set(d, i * PARAM_DIM);
    }
    const smooth = rateLimit(smoothAutomation(real, sections.length), sections.length, sectionSec);
    automation = sections.map((s, i) => ({
      time: s.startTime,
      endTime: s.endTime,
      params: vectorToParams(smooth.subarray(i * PARAM_DIM, (i + 1) * PARAM_DIM)),
    }));
  }

  const now = (typeof performance !== 'undefined' ? performance : Date).now();
  return {
    global: globalParams,
    automation,
    backend: profiler.backend,
    describe: profiler.describe,
    inferenceMs: now - started,
    rows: sections.length + 1,
    model: { parameters: profiler.parameters, meta: profiler.meta },
  };
}

/** Compare model output against the rulebook, for the diagnostics panel. */
export function compareWithRulebook(params, raw, target) {
  const reference = paramsToVector(masteringRulebook(raw, target));
  const actual = paramsToVector(params);
  let maxDiff = 0;
  let sum = 0;
  for (let i = 0; i < reference.length; i++) {
    const d = Math.abs(reference[i] - actual[i]);
    maxDiff = Math.max(maxDiff, d);
    sum += d;
  }
  return { maxDiff, meanDiff: sum / reference.length };
}
