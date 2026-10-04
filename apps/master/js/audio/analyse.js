/**
 * Main-thread wrapper around the analysis worker, with an in-thread fallback
 * for browsers that refuse module workers.
 */

import { analyseProgram, analyseSections } from '../dsp/features.js';

const WORKER_URL = new URL('./analysis-worker.js', import.meta.url);

let worker = null;
let nextId = 1;
const pending = new Map();

function ensureWorker() {
  if (worker !== null) return worker;
  try {
    worker = new Worker(WORKER_URL, { type: 'module' });
    worker.onmessage = (event) => {
      const entry = pending.get(event.data.id);
      if (!entry) return;
      pending.delete(event.data.id);
      if (event.data.ok) entry.resolve(event.data);
      else entry.reject(new Error(event.data.error));
    };
    worker.onerror = (event) => {
      // Reject everything in flight; subsequent calls use the fallback.
      for (const [, entry] of pending) entry.reject(new Error(event.message || 'worker error'));
      pending.clear();
      worker = false;
    };
  } catch {
    worker = false;
  }
  return worker;
}

/**
 * Analyse a premaster buffer.
 * @param {Array<Float32Array>} channels
 * @returns {Promise<object>} the worker payload shape
 */
export async function analyse(channels, sampleRate, options = {}) {
  const w = ensureWorker();
  if (w) {
    const id = nextId++;
    const copies = channels.map((c) => c.slice());
    const promise = new Promise((resolve, reject) => pending.set(id, { resolve, reject }));
    w.postMessage(
      {
        id,
        channels: copies,
        sampleRate,
        targetLufs: options.targetLufs ?? -14,
        sectionSec: options.sectionSec ?? 0.5,
      },
      copies.map((c) => c.buffer),
    );
    try {
      return await promise;
    } catch {
      // fall through to the synchronous path
    }
  }
  const started = performance.now();
  const analysis = analyseProgram(channels, sampleRate, { targetLufs: options.targetLufs ?? -14 });
  const sections = analyseSections(analysis, channels, sampleRate, options.sectionSec ?? 0.5);
  return {
    ok: true,
    elapsedMs: performance.now() - started,
    raw: analysis.raw,
    curve: analysis.curve,
    features: analysis.features,
    loudness: analysis.loudness,
    spectrum: analysis.spectrum,
    sections,
    inline: true,
  };
}
