/**
 * Native inference backend, used when the app is running inside its iOS or
 * macOS shell.
 *
 * WebKit has no WebNN implementation, and every browser and WebView on Apple
 * platforms is WebKit, so inside the native shell the web path has no route
 * to the Neural Engine. This bridges to a Core ML plugin that does.
 *
 * It presents exactly the interface `createRunner` expects, so the profiler
 * neither knows nor cares which backend answered. If the plugin is missing,
 * fails to load its model, or disagrees with the JavaScript reference, the
 * caller falls through to the next backend.
 *
 * Values cross the bridge as base64 little-endian float32 — a few hundred
 * sections is around 13,000 numbers per run, and JSON would be both slower
 * and lossy.
 */

import { forwardBatch, parameterCount } from './mlp.js';

/** True when running inside a Capacitor native shell rather than a browser. */
export function isNativeShell() {
  const cap = globalThis.Capacitor;
  if (!cap) return false;
  if (typeof cap.isNativePlatform === 'function') return cap.isNativePlatform();
  return Boolean(cap.isNative);
}

function resolvePlugin() {
  const cap = globalThis.Capacitor;
  if (!cap) return null;
  // Capacitor exposes natively-registered plugins both ways depending on
  // version; try the modern accessor first.
  if (typeof cap.registerPlugin === 'function') {
    try {
      const plugin = cap.registerPlugin('AshaProfiler');
      if (plugin) return plugin;
    } catch {
      // fall through to the legacy accessor
    }
  }
  return cap.Plugins?.AshaProfiler ?? null;
}

function toBase64(floats) {
  const bytes = new Uint8Array(floats.buffer, floats.byteOffset, floats.byteLength);
  let binary = '';
  const chunk = 0x8000; // stay under the argument limit of String.fromCharCode
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

function fromBase64(encoded) {
  const binary = atob(encoded);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}

/**
 * @returns {Promise<null|{device:string, run:Function, dispose:Function, info:object}>}
 */
export async function createNativeRunner(model, options = {}, notes = []) {
  if (!isNativeShell()) return null;
  const plugin = resolvePlugin();
  if (!plugin || typeof plugin.predict !== 'function') {
    notes.push('native: AshaProfiler plugin not registered');
    return null;
  }

  let details;
  try {
    details = await plugin.info();
  } catch (err) {
    notes.push(`native: info() failed (${err?.message ?? err})`);
    return null;
  }
  if (!details?.available) {
    notes.push(`native: ${details?.error || 'model unavailable'}`);
    return null;
  }
  if (details.featureDim !== model.featureDim || details.paramDim !== model.paramDim) {
    notes.push(`native: model shape ${details.featureDim}->${details.paramDim}`
      + ` does not match ${model.featureDim}->${model.paramDim}`);
    return null;
  }

  const runner = {
    device: 'coreml',
    info: {
      device: 'coreml',
      style: details.source || 'core ml',
      parameters: parameterCount(model),
      computeUnits: details.computeUnits,
      notes,
    },
    async run(batch, rows) {
      // Ensure a tightly-packed view: the bridge sends raw bytes.
      const packed = batch.length === rows * model.featureDim
        ? batch
        : batch.slice(0, rows * model.featureDim);
      const response = await plugin.predict({
        features: toBase64(packed instanceof Float32Array ? packed : Float32Array.from(packed)),
        rows,
      });
      const out = fromBase64(response.params);
      if (out.length < rows * model.paramDim) {
        throw new Error(`native returned ${out.length} values, expected ${rows * model.paramDim}`);
      }
      return out.subarray(0, rows * model.paramDim);
    },
    dispose() {},
  };

  // Same rule as the WebNN path: verify before trusting. A backend that
  // silently returns wrong numbers is worse than no backend at all.
  try {
    const probe = new Float32Array(model.featureDim * 3);
    for (let i = 0; i < probe.length; i++) probe[i] = Math.sin(i * 0.7) * 0.6;
    const got = await runner.run(probe, 3);
    const want = forwardBatch(model, probe, 3);
    let maxDiff = 0;
    for (let i = 0; i < want.length; i++) maxDiff = Math.max(maxDiff, Math.abs(got[i] - want[i]));
    runner.info.verification = maxDiff;
    if (!(maxDiff < 0.02)) {
      notes.push(`native: output mismatch vs reference (${maxDiff.toFixed(4)})`);
      return null;
    }
  } catch (err) {
    notes.push(`native: verification failed (${err?.message ?? err})`);
    return null;
  }

  return runner;
}
